"""Extract local document text in reading order for Studio training."""

from __future__ import annotations

import bz2
import codecs
import gzip
import json
import lzma
import posixpath
import re
from collections.abc import Iterator
from contextlib import closing
from dataclasses import dataclass
from email import policy
from email.parser import BytesParser
from html.parser import HTMLParser
from io import TextIOWrapper
from pathlib import Path
from threading import Event
from typing import BinaryIO
from urllib.parse import unquote, urlsplit
from zipfile import ZipFile

from .input_conversion import CONVERTER_SUFFIXES, converted_input, ocr_pdf
from .toki_pona import TOKI_PONA_SUFFIX

# Bound decompressed payloads and ODF expansions to prevent zip bombs and spreadsheet OOM.
_MAX_ARCHIVE_ENTRY_BYTES = 64 * 1024 * 1024
_MAX_ARCHIVE_TOTAL_BYTES = 256 * 1024 * 1024
_MAX_COMPRESSED_STREAM_BYTES = 256 * 1024 * 1024
_MAX_ODF_REPEATS = 1024
_MAX_ODF_DEPTH = 128
_MAX_ODF_CELLS = 2 * 1024 * 1024
_MAX_ODF_BYTES = 64 * 1024 * 1024
_MBOX_FROM_ESCAPE = re.compile(rb">+From ")


class _BoundedStream:
    """Read-only wrapper that aborts decompression once max_bytes is exceeded."""

    def __init__(self, stream: BinaryIO, max_bytes: int, label: str) -> None:
        self._stream = stream
        self._max_bytes = max_bytes
        self._remaining = max_bytes
        self._label = label
        self.bytes_read = 0

    def read(self, size: int = -1) -> bytes:
        if size == 0:
            return b""
        if size is None or size < 0:
            chunks = []
            while chunk := self._stream.read(min(1024 * 1024, self._remaining + 1)):
                self.bytes_read += len(chunk)
                self._remaining -= len(chunk)
                if self._remaining < 0:
                    raise ValueError(f"{self._label} exceeds the {self._max_bytes} byte decompression limit.")
                chunks.append(chunk)
            return b"".join(chunks)
        chunk = self._stream.read(min(size, self._remaining + 1))
        self.bytes_read += len(chunk)
        self._remaining -= len(chunk)
        if self._remaining < 0:
            raise ValueError(f"{self._label} exceeds the {self._max_bytes} byte decompression limit.")
        return chunk


def _read_zip_member(archive: ZipFile, name: str, max_entry_bytes: int, remaining_total: int) -> bytes:
    # Enforce both per-entry and cumulative archive limits without trusting ZipInfo headers.
    limit = max(0, min(max_entry_bytes, remaining_total))
    with archive.open(name) as member:
        return _BoundedStream(member, limit, f"Archive entry {name}").read()


def _verify_zip_bounds(source: BinaryIO, cancel: Event | None = None) -> None:
    """Verify actual decompressed member sizes before passing OOXML streams to third-party parsers."""
    start = source.tell()
    remaining = _MAX_ARCHIVE_TOTAL_BYTES
    try:
        with ZipFile(source) as archive:
            for info in archive.infolist():
                if cancel is not None and cancel.is_set():
                    return
                if info.is_dir():
                    continue
                limit = max(0, min(_MAX_ARCHIVE_ENTRY_BYTES, remaining))
                if info.file_size > limit:
                    raise ValueError(f"Archive entry {info.filename} exceeds the {limit} byte decompression limit.")
                with archive.open(info) as member:
                    bounded = _BoundedStream(member, limit, f"Archive entry {info.filename}")
                    while bounded.read(1024 * 1024):
                        if cancel is not None and cancel.is_set():
                            return
                    remaining -= bounded.bytes_read
    finally:
        source.seek(start)


class _HTMLText(HTMLParser):
    # Preserve boundaries between blocks without adding spaces inside inline markup.
    _blocks = frozenset("article blockquote br div h1 h2 h3 h4 h5 h6 hr li p pre section td th tr".split())
    _hidden = frozenset({"head", "script", "style", "template"})

    def __init__(self, skip_tags: frozenset[str]) -> None:
        super().__init__()
        self.parts: list[str] = []
        self.blocks: list[str] = []
        self.preformatted = False
        self.hidden: list[str] = []
        self.ignored = self._hidden | skip_tags

    def _flush_block(self) -> None:
        text = "".join(self.parts)
        self.parts.clear()
        if self.preformatted:
            if text:
                self.blocks.append(text)
        else:
            self.blocks.extend(line.strip() for line in text.split("\n") if line.strip())

    def _unwind_hidden(self, tag: str) -> None:
        # Pop back to the innermost matching tag so omitted inner end tags do not strand hidden state.
        for index in range(len(self.hidden) - 1, -1, -1):
            if self.hidden[index] == tag:
                del self.hidden[index:]
                return

    def handle_starttag(self, tag: str, attrs) -> None:
        # HTML5 implicitly closes <head> when <body> begins.
        if tag == "body" and "head" in self.hidden:
            self._unwind_hidden("head")
        if tag in self.ignored:
            self.hidden.append(tag)
        elif not self.hidden and tag == "pre" and not self.preformatted:
            self._flush_block()
            self.preformatted = True
        elif not self.hidden and tag in self._blocks:
            if not self.preformatted or tag == "br":
                self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in self.hidden:
            self._unwind_hidden(tag)
        elif not self.hidden and tag == "pre" and self.preformatted:
            self._flush_block()
            self.preformatted = False
        elif not self.hidden and not self.preformatted and tag in self._blocks:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self.hidden:
            self.parts.append(data if self.preformatted else re.sub(r"\s+", " ", data))


def _html_text(markup: str, *, skip_tags: frozenset[str] = frozenset()) -> str:
    parser = _HTMLText(skip_tags)
    parser.feed(markup)
    parser.close()
    parser._flush_block()
    return "\n".join(parser.blocks)


def unicode_bom(data: bytes) -> str | None:
    if data.startswith((codecs.BOM_UTF32_LE, codecs.BOM_UTF32_BE)):
        return "utf-32"
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return "utf-16"
    return None


def _markup_text(markup: bytes, *, skip_tags: frozenset[str] = frozenset()) -> str:
    # A BOM overrides any <meta charset> or <?xml encoding> declaration; UTF-8 BOM must strip via utf-8-sig.
    encoding = unicode_bom(markup)
    if encoding is None and markup.startswith(codecs.BOM_UTF8):
        encoding = "utf-8-sig"
    if encoding is None:
        declaration = re.search(
            rb"""(?:<meta\b[^>]*?charset|<\?xml\b[^>]*?encoding)\s*=\s*['"]?([a-zA-Z0-9_-]+)""",
            markup[:4096], re.I,
        )
        encoding = "utf-8-sig"
        if declaration:
            candidate = declaration[1].decode("ascii", errors="ignore")
            try:
                codecs.lookup(candidate)
                encoding = candidate
            except LookupError:
                pass
    return _html_text(markup.decode(encoding, errors="replace"), skip_tags=skip_tags)


def _html(source: BinaryIO) -> Iterator[str]:
    yield _markup_text(_BoundedStream(source, _MAX_ARCHIVE_ENTRY_BYTES, "HTML document").read())


def _epub(source: BinaryIO) -> Iterator[str]:
    from defusedxml.ElementTree import fromstring

    remaining = _MAX_ARCHIVE_TOTAL_BYTES
    with ZipFile(source) as book:
        container_bytes = _read_zip_member(book, "META-INF/container.xml", _MAX_ARCHIVE_ENTRY_BYTES, remaining)
        remaining -= len(container_bytes)
        container = fromstring(container_bytes)
        rootfile = container.find(".//{*}rootfile")
        if rootfile is None:
            raise ValueError("The EPUB has no package document.")
        raw_package = rootfile.attrib["full-path"]
        package_path = posixpath.normpath(raw_package)
        if raw_package.startswith("/") or package_path in {"", ".", ".."} or package_path.startswith(("/", "../")):
            raise ValueError("The EPUB refers to a package outside the book.")
        package_bytes = _read_zip_member(book, package_path, _MAX_ARCHIVE_ENTRY_BYTES, remaining)
        remaining -= len(package_bytes)
        package = fromstring(package_bytes)
        items = {item.attrib["id"]: item for item in package.findall("./{*}manifest/{*}item")}

        # The spine defines reading order independently of filenames or ZIP member order.
        for reference in package.findall("./{*}spine/{*}itemref"):
            if reference.get("linear") == "no":
                continue
            item = items[reference.attrib["idref"]]
            if item.get("media-type") not in {"application/xhtml+xml", "text/html"}:
                continue
            url = urlsplit(item.attrib["href"])
            path = posixpath.normpath(posixpath.join(posixpath.dirname(package_path), unquote(url.path)))
            if url.scheme or url.netloc or path in {"", ".", ".."} or path.startswith(("/", "../")):
                raise ValueError("The EPUB refers to a chapter outside the book.")
            chapter_bytes = _read_zip_member(book, path, _MAX_ARCHIVE_ENTRY_BYTES, remaining)
            remaining -= len(chapter_bytes)
            yield _markup_text(chapter_bytes)


def _zim(path: Path, cancel: Event) -> Iterator[str]:
    try:
        from libzim.reader import Archive
    except ImportError as exc:
        raise ValueError('Install ZIM support with python3 -m pip install -e ".[zim]".') from exc

    archive = Archive(path)
    skip_tags = frozenset({"nav", "footer", "noscript"})
    # libzim visits entries in cluster order. Inspect MIME types before loading article bytes.
    for entry in archive:
        if cancel.is_set():
            return
        if entry.is_redirect:
            continue
        item = entry.get_item()
        if item.mimetype.partition(";")[0].strip().lower() not in {"text/html", "application/xhtml+xml"}:
            continue
        if getattr(item, "size", 0) > _MAX_ARCHIVE_ENTRY_BYTES:
            raise ValueError(f"ZIM entry exceeds the {_MAX_ARCHIVE_ENTRY_BYTES} byte limit.")
        raw = bytes(item.content)
        if len(raw) > _MAX_ARCHIVE_ENTRY_BYTES:
            raise ValueError(f"ZIM entry exceeds the {_MAX_ARCHIVE_ENTRY_BYTES} byte limit.")
        text = _markup_text(raw, skip_tags=skip_tags)
        if text:
            # Some archives store the title only in the entry metadata or HTML head.
            title = entry.title.strip()
            yield f"{title}\n{text}" if title and title != text.partition("\n")[0] else text


def _pdf(source: BinaryIO, cancel: Event) -> Iterator[str]:
    from pypdf import PdfReader

    reader = PdfReader(source)
    if reader.is_encrypted and not reader.decrypt(""):
        raise ValueError("Provide an unlocked copy of the PDF.")
    found_text = False
    for page in reader.pages:
        if cancel.is_set():
            return
        text = page.extract_text()
        if text.strip():
            found_text = True
            yield text
    if not found_text and len(reader.pages) and not cancel.is_set():
        yield from ocr_pdf(source, len(reader.pages), cancel)


def _table_rows(rows) -> Iterator[str]:
    for cells in rows:
        yield "\t".join(cell.text for cell in cells).rstrip("\t")


def _slide_shapes(shapes) -> Iterator[str]:
    from pptx.enum.shapes import MSO_SHAPE_TYPE

    for shape in shapes:
        if shape.shape_type == MSO_SHAPE_TYPE.GROUP:
            yield from _slide_shapes(shape.shapes)
        elif shape.has_text_frame:
            yield shape.text
        elif shape.has_table:
            yield from _table_rows(row.cells for row in shape.table.rows)


def _powerpoint(source: BinaryIO, cancel: Event | None = None) -> Iterator[str]:
    from pptx.package import Package
    from pptx.parts.presentation import PresentationPart

    _verify_zip_bounds(source, cancel)
    if cancel is not None and cancel.is_set():
        return
    # The public opener excludes some Office variants with the same slide structure.
    part = Package.open(source).main_document_part
    if not isinstance(part, PresentationPart):
        raise ValueError("This file has no PowerPoint presentation.")
    for slide in part.presentation.slides:
        if cancel is not None and cancel.is_set():
            return
        yield from _slide_shapes(slide.shapes)


def _word(source: BinaryIO, cancel: Event | None = None) -> Iterator[str]:
    from docx.package import Package
    from docx.parts.document import DocumentPart
    from docx.text.paragraph import Paragraph

    _verify_zip_bounds(source, cancel)
    if cancel is not None and cancel.is_set():
        return
    package = Package.open(source)
    part = package.main_document_part
    if not isinstance(part, DocumentPart):
        # The templates and macro-enabled variants use the same document-body XML.
        if part.content_type not in {
            "application/vnd.openxmlformats-officedocument.wordprocessingml.template.main+xml",
            "application/vnd.ms-word.document.macroEnabled.main+xml",
            "application/vnd.ms-word.template.macroEnabledTemplate.main+xml",
        }:
            raise ValueError("This file has no Word document.")
        part = DocumentPart.load(part.partname, part.content_type, part.blob, package)
    for block in part.document.iter_inner_content():
        if cancel is not None and cancel.is_set():
            return
        if isinstance(block, Paragraph):
            yield block.text
        else:
            yield from _table_rows(row.cells for row in block.rows)


def _excel(source: BinaryIO, cancel: Event | None = None) -> Iterator[str]:
    from openpyxl import load_workbook

    _verify_zip_bounds(source, cancel)
    if cancel is not None and cancel.is_set():
        return
    workbook = load_workbook(source, read_only=True, data_only=True, keep_links=False)
    try:
        for sheet in workbook.worksheets:
            if cancel is not None and cancel.is_set():
                return
            # Some producers write incorrect used-range metadata. Stream the actual rows.
            sheet.reset_dimensions()
            for row in sheet.values:
                if cancel is not None and cancel.is_set():
                    return
                yield "\t".join("" if cell is None else str(cell) for cell in row).rstrip("\t")
    finally:
        workbook.close()


_ODF_OFFICE = "{urn:oasis:names:tc:opendocument:xmlns:office:1.0}"
_ODF_TEXT = "{urn:oasis:names:tc:opendocument:xmlns:text:1.0}"
_ODF_TABLE = "{urn:oasis:names:tc:opendocument:xmlns:table:1.0}"
_ODF_PARAGRAPHS = frozenset({_ODF_TEXT + "p", _ODF_TEXT + "h"})


def _odf_repeat_count(raw: str | None) -> int:
    if raw is None:
        return 1
    return min(max(0, int(raw)), _MAX_ODF_REPEATS)


def _odf_inline(node, *, depth: int = 0, budget: list[int] | None = None) -> str:
    if depth > _MAX_ODF_DEPTH:
        raise ValueError("OpenDocument structure exceeds maximum nesting depth.")
    if budget is None:
        budget = [_MAX_ODF_REPEATS]
    pieces = [node.text or ""]
    for child in node:
        if child.tag == _ODF_TEXT + "s":
            # Bound repeated space expansion per node and per paragraph.
            spaces = _odf_repeat_count(child.get(_ODF_TEXT + "c"))
            if spaces > 1:
                extra = min(spaces - 1, budget[0])
                budget[0] -= extra
                spaces = 1 + extra
            pieces.append(" " * spaces)
        elif child.tag == _ODF_TEXT + "tab":
            pieces.append("\t")
        elif child.tag == _ODF_TEXT + "line-break":
            pieces.append("\n")
        else:
            pieces.append(_odf_inline(child, depth=depth + 1, budget=budget))
        pieces.append(child.tail or "")
    return "".join(pieces)


@dataclass
class _ODFBudget:
    """Document-wide expansion budget blocking multiplicative row x column ODF bombs."""

    remaining_cells: int
    remaining_bytes: int

    def consume(self, *, cells: int = 0, text_bytes: int = 0) -> None:
        self.remaining_cells -= cells
        self.remaining_bytes -= text_bytes
        if self.remaining_cells < 0 or self.remaining_bytes < 0:
            raise ValueError("OpenDocument content exceeds the maximum expansion budget.")


def _odf_content(node, *, depth: int = 0, budget: _ODFBudget | None = None,
                 in_cell: bool = False) -> Iterator[str]:
    if depth > _MAX_ODF_DEPTH:
        raise ValueError("OpenDocument structure exceeds maximum nesting depth.")
    if budget is None:
        budget = _ODFBudget(_MAX_ODF_CELLS, _MAX_ODF_BYTES)
    if node.tag in _ODF_PARAGRAPHS:
        text = _odf_inline(node, depth=depth + 1)
        # Charge paragraph bytes incrementally even inside cells so huge cell payloads cannot bypass the cap.
        budget.consume(text_bytes=len(text.encode("utf-8")))
        yield text
    elif node.tag == _ODF_TABLE + "table-row":
        cells: list[str] = []
        empty = 0
        repeat_budget = _MAX_ODF_REPEATS
        for cell in node:
            if cell.tag not in {_ODF_TABLE + "table-cell", _ODF_TABLE + "covered-table-cell"}:
                continue
            value = " ".join(_odf_content(cell, depth=depth + 1, budget=budget, in_cell=True)).strip()
            if not value:
                value = next((cell.attrib[_ODF_OFFICE + key] for key in
                              ("string-value", "value", "date-value", "time-value", "boolean-value")
                              if _ODF_OFFICE + key in cell.attrib), "")
            repeats = _odf_repeat_count(cell.get(_ODF_TABLE + "number-columns-repeated"))
            if value:
                # ODF compresses repeated cells; skip trailing empties and bound row repeat expansion.
                if empty:
                    extra_empty = min(empty - 1, repeat_budget)
                    repeat_budget -= extra_empty
                    count_empty = 1 + extra_empty
                    budget.consume(cells=count_empty, text_bytes=count_empty)
                    cells.extend([""] * count_empty)
                    empty = 0
                if repeats > 1:
                    extra = min(repeats - 1, repeat_budget)
                    repeat_budget -= extra
                    repeats = 1 + extra
                value_bytes = len(value.encode("utf-8"))
                budget.consume(cells=repeats, text_bytes=(repeats - 1) * value_bytes + repeats)
                cells.extend([value] * repeats)
            else:
                empty = min(empty + repeats, _MAX_ODF_REPEATS)
        if cells:
            row = "\t".join(cells)
            row_repeats = _odf_repeat_count(node.get(_ODF_TABLE + "number-rows-repeated"))
            if row_repeats > 1:
                extra_rows = row_repeats - 1
                budget.consume(cells=extra_rows * len(cells), text_bytes=extra_rows * len(row.encode("utf-8")))
            for _ in range(row_repeats):
                yield row
    elif node.tag != _ODF_OFFICE + "annotation":
        for child in node:
            yield from _odf_content(child, depth=depth + 1, budget=budget, in_cell=in_cell)


def _odf_flat(source: BinaryIO) -> Iterator[str]:
    from defusedxml.ElementTree import parse

    bounded = source if isinstance(source, _BoundedStream) else _BoundedStream(
        source, _MAX_ARCHIVE_ENTRY_BYTES, "OpenDocument file"
    )
    body = parse(bounded).getroot().find(_ODF_OFFICE + "body")
    if body is None:
        raise ValueError("This file has no OpenDocument body.")
    yield from _odf_content(body)


def _odf(source: BinaryIO) -> Iterator[str]:
    with ZipFile(source) as archive, archive.open("content.xml") as contents:
        yield from _odf_flat(_BoundedStream(contents, _MAX_ARCHIVE_ENTRY_BYTES, "ODF content.xml"))


def _fictionbook(source: BinaryIO) -> Iterator[str]:
    from defusedxml.ElementTree import parse

    bounded = source if isinstance(source, _BoundedStream) else _BoundedStream(
        source, _MAX_ARCHIVE_ENTRY_BYTES, "FictionBook document"
    )
    root = parse(bounded).getroot()
    for body in root.findall("./{*}body"):
        for element in body.iterfind(".//{*}p"):
            yield "".join(element.itertext())


def _fictionbook_zip(source: BinaryIO) -> Iterator[str]:
    remaining = _MAX_ARCHIVE_TOTAL_BYTES
    with ZipFile(source) as archive:
        for name in sorted(archive.namelist()):
            if name.lower().endswith(".fb2"):
                with archive.open(name) as book:
                    bounded = _BoundedStream(
                        book, max(0, min(_MAX_ARCHIVE_ENTRY_BYTES, remaining)), f"FB2 entry {name}",
                    )
                    yield from _fictionbook(bounded)
                    remaining -= bounded.bytes_read


def _message_text(message) -> Iterator[str]:
    if message["subject"]:
        yield str(message["subject"])
    body = message.get_body(preferencelist=("plain", "html"))
    if body is not None:
        try:
            content = body.get_content()
        except (LookupError, UnicodeDecodeError):
            # Fall back to lossy UTF-8 decoding so one malformed message does not abort an mbox.
            payload = body.get_payload(decode=True)
            if isinstance(payload, bytes):
                if body.get_content_type() == "text/html":
                    yield _markup_text(payload)
                    return
                content = payload.decode("utf-8", errors="replace")
            else:
                content = str(payload or "")
        yield _html_text(content) if body.get_content_type() == "text/html" else content


def _email(source: BinaryIO) -> Iterator[str]:
    yield from _message_text(BytesParser(policy=policy.default).parse(source))


def _mbox(source: BinaryIO) -> Iterator[str]:
    from io import BytesIO

    parser = BytesParser(policy=policy.default)
    total_bytes = 0
    # mbox escapes body lines beginning with "From ". Buffer one message at a time.
    with BytesIO() as message:
        for line in source:
            total_bytes += len(line)
            if total_bytes > _MAX_ARCHIVE_TOTAL_BYTES:
                raise ValueError(f"MBOX archive exceeds the {_MAX_ARCHIVE_TOTAL_BYTES} byte limit.")
            if line.startswith(b"From "):
                if message.tell():
                    yield from _message_text(parser.parsebytes(message.getvalue()))
                    message.seek(0)
                    message.truncate()
            else:
                if message.tell() + len(line) > _MAX_ARCHIVE_ENTRY_BYTES:
                    raise ValueError(f"MBOX message exceeds the {_MAX_ARCHIVE_ENTRY_BYTES} byte limit.")
                # Fast-skip the regex on lines that do not start with ">".
                message.write(line[1:] if line.startswith(b">") and _MBOX_FROM_ESCAPE.match(line) else line)
        if message.tell():
            yield from _message_text(parser.parsebytes(message.getvalue()))


def _notebook(source: BinaryIO) -> Iterator[str]:
    bounded = _BoundedStream(source, _MAX_ARCHIVE_ENTRY_BYTES, "Jupyter notebook")
    for cell in json.load(bounded)["cells"]:
        if cell.get("cell_type") in {"code", "markdown", "raw"}:
            cell_source = cell["source"]
            # Avoid character-by-character "".join() when nbformat stores source as a single str.
            yield cell_source if isinstance(cell_source, str) else "".join(cell_source)


def _svg(source: BinaryIO) -> Iterator[str]:
    from defusedxml.ElementTree import parse

    bounded = _BoundedStream(source, _MAX_ARCHIVE_ENTRY_BYTES, "SVG document")
    for element in parse(bounded).getroot().iterfind(".//{*}text"):
        yield "".join(element.itertext())


def _arrow(source: BinaryIO, suffix: str) -> Iterator[str]:
    try:
        from pyarrow import ipc, parquet
    except ImportError as exc:
        raise ValueError('Install the columnar extra with pip install -e ".[columnar]".') from exc

    if suffix == ".parquet":
        with closing(parquet.ParquetFile(source)) as table:
            yield from _record_lines(table.iter_batches(batch_size=1024))
    else:
        from pyarrow import ArrowInvalid

        try:
            reader = ipc.open_file(source)
        except ArrowInvalid:
            source.seek(0)
            with ipc.open_stream(source) as reader:
                yield from _record_lines(reader)
        else:
            with reader:
                yield from _record_lines(reader.get_batch(index) for index in range(reader.num_record_batches))


def _record_lines(batches) -> Iterator[str]:
    # Train on named records, including nested field values and nulls.
    for batch in batches:
        for record in batch.to_pylist():
            yield json.dumps(record, ensure_ascii=False, default=str)


_EXTRACTORS = {
    ".pptx": _powerpoint,
    **dict.fromkeys((".ppsx", ".potx", ".pptm"), _powerpoint),
    ".docx": _word,
    **dict.fromkeys((".dotx", ".docm", ".dotm"), _word),
    ".xlsx": _excel,
    **dict.fromkeys((".xlsm", ".xltx", ".xltm"), _excel),
    ".epub": _epub,
    **dict.fromkeys((".html", ".htm", ".xhtml", ".xht"), _html),
    **dict.fromkeys((".odt", ".ott", ".odp", ".otp", ".ods", ".ots", ".odg", ".otg"), _odf),
    **dict.fromkeys((".fodt", ".fodp", ".fods", ".fodg"), _odf_flat),
    ".fb2": _fictionbook,
    ".fbz": _fictionbook_zip,
    **dict.fromkeys((".eml", ".mht", ".mhtml"), _email),
    ".mbox": _mbox,
    ".ipynb": _notebook,
    ".svg": _svg,
}
# These formats are already textual. Keep their original separators, quoting, and offsets.
TEXT_SUFFIXES = frozenset("""
    .txt .text .log .md .markdown .mdx .rst .adoc .asciidoc .org .tex .latex .bib
    .csv .tsv .tab .psv .json .jsonl .ndjson .yaml .yml .toml .xml .rss .atom
    .ini .cfg .conf .properties .sql .srt .vtt .ass .ssa .lrc .smi .ttml .dfxp
    .py .pyi .js .jsx .mjs .cjs .ts .tsx .css .scss .sass .less .vue .svelte
    .c .h .cc .cpp .cxx .hpp .cs .java .kt .kts .scala .go .rs .swift
    .rb .php .pl .pm .lua .r .rmd .qmd .jl .sh .bash .zsh .fish .ps1 .bat .cmd
    .dart .ex .exs .erl .hrl .hs .clj .cljs .lisp .scm .zig .m .mm .f .f90 .asm .s
    .vb .vbs .tcl .groovy .gradle .cmake .tf .hcl .proto .graphql .gql .diff .patch
""".split())
_COMPRESSION = {".gz": lambda source: gzip.GzipFile(fileobj=source), ".bz2": bz2.BZ2File, ".xz": lzma.LZMAFile}
COMPRESSED_SUFFIXES = frozenset(_COMPRESSION)
_COLUMNAR_SUFFIXES = frozenset({".parquet", ".arrow", ".feather", ".ipc"})
DOCUMENT_SUFFIXES = frozenset(_EXTRACTORS) | CONVERTER_SUFFIXES | _COLUMNAR_SUFFIXES | {".pdf", ".zim"}
ITA2_SUFFIX = ".ita2"
BINARY_CORPUS_SUFFIXES = frozenset({ITA2_SUFFIX, TOKI_PONA_SUFFIX})
INPUT_SUFFIXES = TEXT_SUFFIXES | DOCUMENT_SUFFIXES | COMPRESSED_SUFFIXES | BINARY_CORPUS_SUFFIXES


def is_compressed_text(path: Path) -> bool:
    return path.suffix.lower() in _COMPRESSION and Path(path.stem).suffix.lower() in TEXT_SUFFIXES


def is_supported_input(path: Path) -> bool:
    return path.suffix.lower() in DOCUMENT_SUFFIXES | TEXT_SUFFIXES | BINARY_CORPUS_SUFFIXES or is_compressed_text(path)


_CANCELLABLE_EXTRACTORS = {
    ".docx": _word,
    ".docm": _word,
    ".dotx": _word,
    ".dotm": _word,
    ".pptx": _powerpoint,
    ".pptm": _powerpoint,
    ".ppsx": _powerpoint,
    ".potx": _powerpoint,
    ".xlsx": _excel,
    ".xlsm": _excel,
    ".xltx": _excel,
    ".xltm": _excel,
}


def _parts(path: Path, source: BinaryIO, suffix: str, cancel: Event) -> Iterator[str]:
    if suffix == ".pdf":
        yield from _pdf(source, cancel)
    elif suffix == ".zim":
        # The archive reader opens the original file by path without copying the archive.
        yield from _zim(path, cancel)
    elif suffix in CONVERTER_SUFFIXES:
        with closing(converted_input(source, suffix, cancel)) as results:
            for kind, result in results:
                if kind == ".txt":
                    yield from TextIOWrapper(result, encoding="utf-8", errors="replace")
                elif kind in _CANCELLABLE_EXTRACTORS:
                    yield from _CANCELLABLE_EXTRACTORS[kind](result, cancel)
                else:
                    yield from _EXTRACTORS[kind](result)
    elif suffix in _COLUMNAR_SUFFIXES:
        yield from _arrow(source, suffix)
    elif suffix in _CANCELLABLE_EXTRACTORS:
        yield from _CANCELLABLE_EXTRACTORS[suffix](source, cancel)
    else:
        yield from _EXTRACTORS[suffix](source)


def _copy_text(source: BinaryIO, output: BinaryIO, cancel: Event) -> None:
    prefix = source.read(4)
    encoding = unicode_bom(prefix)
    if encoding:
        decoder = codecs.getincrementaldecoder(encoding)()
        output.write(decoder.decode(prefix).encode("utf-8"))
        while not cancel.is_set() and (chunk := source.read(1024 * 1024)):
            output.write(decoder.decode(chunk).encode("utf-8"))
        if not cancel.is_set():
            output.write(decoder.decode(b"", final=True).encode("utf-8"))
    else:
        output.write(prefix)
        while not cancel.is_set() and (chunk := source.read(1024 * 1024)):
            output.write(chunk)


def extract_text(path: Path, source: BinaryIO, output: BinaryIO, cancel: Event) -> None:
    """Write UTF-8 text a page, paragraph, chapter, or row at a time."""
    suffix = path.suffix.lower()
    try:
        if suffix in _COMPRESSION:
            if not is_compressed_text(path):
                raise ValueError("Use a compressed text filename such as data.csv.gz or data.jsonl.xz.")
            with _COMPRESSION[suffix](source) as compressed:
                _copy_text(
                    _BoundedStream(compressed, _MAX_COMPRESSED_STREAM_BYTES, f"Compressed stream {path.name}"),
                    output, cancel,
                )
        elif suffix not in DOCUMENT_SUFFIXES:
            _copy_text(source, output, cancel)
        else:
            with closing(_parts(path, source, suffix, cancel)) as parts:
                while not cancel.is_set():
                    part = next(parts, None)
                    if part is None:
                        break
                    # Preserve indentation at the start of preformatted HTML and code cells.
                    part = part.strip("\r\n")
                    if part.strip():
                        output.write(part.encode("utf-8") + b"\n")
    except Exception as exc:
        if not cancel.is_set():
            raise ValueError(f"Could not extract text from {path}. {exc}") from exc

    if not cancel.is_set() and output.tell() == 0:
        hint = " Run OCR or choose a PDF with a text layer." if suffix == ".pdf" else ""
        raise ValueError(f"No extractable text found in {path}.{hint}")
