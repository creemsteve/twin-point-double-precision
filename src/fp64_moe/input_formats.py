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


class _HTMLText(HTMLParser):
    # Preserve boundaries between blocks without adding spaces inside inline markup.
    _blocks = frozenset("article blockquote br div h1 h2 h3 h4 h5 h6 hr li p pre section td th tr".split())
    _hidden = frozenset({"head", "script", "style", "template"})

    def __init__(self, skip_tags: frozenset[str]) -> None:
        super().__init__()
        self.parts: list[str] = []
        self.hidden: list[str] = []
        self.ignored = self._hidden | skip_tags

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag in self.ignored:
            self.hidden.append(tag)
        elif not self.hidden and tag in self._blocks:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if self.hidden and self.hidden[-1] == tag:
            self.hidden.pop()
        elif not self.hidden and tag in self._blocks:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self.hidden:
            self.parts.append(re.sub(r"\s+", " ", data))


def _html_text(markup: str, *, skip_tags: frozenset[str] = frozenset()) -> str:
    parser = _HTMLText(skip_tags)
    parser.feed(markup)
    parser.close()
    return "\n".join(line.strip() for line in "".join(parser.parts).split("\n") if line.strip())


def unicode_bom(data: bytes) -> str | None:
    if data.startswith((codecs.BOM_UTF32_LE, codecs.BOM_UTF32_BE)):
        return "utf-32"
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return "utf-16"
    return None


def _markup_text(markup: bytes, *, skip_tags: frozenset[str] = frozenset()) -> str:
    declaration = re.search(
        rb"""(?:<meta\b[^>]*?charset|<\?xml\b[^>]*?encoding)\s*=\s*['"]?([a-zA-Z0-9_-]+)""",
        markup[:4096], re.I,
    )
    encoding = unicode_bom(markup) or (declaration[1].decode("ascii") if declaration else "utf-8-sig")
    return _html_text(markup.decode(encoding), skip_tags=skip_tags)


def _html(source: BinaryIO) -> Iterator[str]:
    yield _markup_text(source.read())


def _epub(source: BinaryIO) -> Iterator[str]:
    from defusedxml.ElementTree import fromstring

    with ZipFile(source) as book:
        container = fromstring(book.read("META-INF/container.xml"))
        rootfile = container.find(".//{*}rootfile")
        if rootfile is None:
            raise ValueError("The EPUB has no package document.")
        package_path = rootfile.attrib["full-path"]
        package = fromstring(book.read(package_path))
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
            if url.scheme or url.netloc or path.startswith(("/", "../")):
                raise ValueError("The EPUB refers to a chapter outside the book.")
            yield _markup_text(book.read(path))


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
        text = _markup_text(bytes(item.content), skip_tags=skip_tags)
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


def _powerpoint(source: BinaryIO) -> Iterator[str]:
    from pptx.package import Package
    from pptx.parts.presentation import PresentationPart

    # The public opener excludes some Office variants with the same slide structure.
    part = Package.open(source).main_document_part
    if not isinstance(part, PresentationPart):
        raise ValueError("This file has no PowerPoint presentation.")
    for slide in part.presentation.slides:
        yield from _slide_shapes(slide.shapes)


def _word(source: BinaryIO) -> Iterator[str]:
    from docx.package import Package
    from docx.parts.document import DocumentPart
    from docx.text.paragraph import Paragraph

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
        if isinstance(block, Paragraph):
            yield block.text
        else:
            yield from _table_rows(row.cells for row in block.rows)


def _excel(source: BinaryIO) -> Iterator[str]:
    from openpyxl import load_workbook

    workbook = load_workbook(source, read_only=True, data_only=True, keep_links=False)
    try:
        for sheet in workbook.worksheets:
            # Some producers write incorrect used-range metadata. Stream the actual rows.
            sheet.reset_dimensions()
            for row in sheet.values:
                yield "\t".join("" if cell is None else str(cell) for cell in row).rstrip("\t")
    finally:
        workbook.close()


_ODF_OFFICE = "{urn:oasis:names:tc:opendocument:xmlns:office:1.0}"
_ODF_TEXT = "{urn:oasis:names:tc:opendocument:xmlns:text:1.0}"
_ODF_TABLE = "{urn:oasis:names:tc:opendocument:xmlns:table:1.0}"
_ODF_PARAGRAPHS = frozenset({_ODF_TEXT + "p", _ODF_TEXT + "h"})


def _odf_inline(node) -> str:
    pieces = [node.text or ""]
    for child in node:
        if child.tag == _ODF_TEXT + "s":
            pieces.append(" " * int(child.get(_ODF_TEXT + "c", 1)))
        elif child.tag == _ODF_TEXT + "tab":
            pieces.append("\t")
        elif child.tag == _ODF_TEXT + "line-break":
            pieces.append("\n")
        else:
            pieces.append(_odf_inline(child))
        pieces.append(child.tail or "")
    return "".join(pieces)


def _odf_content(node) -> Iterator[str]:
    if node.tag in _ODF_PARAGRAPHS:
        yield _odf_inline(node)
    elif node.tag == _ODF_TABLE + "table-row":
        cells = []
        empty = 0
        for cell in node:
            if cell.tag not in {_ODF_TABLE + "table-cell", _ODF_TABLE + "covered-table-cell"}:
                continue
            value = " ".join(_odf_content(cell)).strip()
            if not value:
                value = next((cell.attrib[_ODF_OFFICE + key] for key in
                              ("string-value", "value", "date-value", "time-value", "boolean-value")
                              if _ODF_OFFICE + key in cell.attrib), "")
            repeats = int(cell.get(_ODF_TABLE + "number-columns-repeated", 1))
            if value:
                # ODF compresses repeated cells. Skip trailing empties after the last value.
                cells.extend([""] * empty)
                cells.extend([value] * repeats)
                empty = 0
            else:
                empty += repeats
        if cells:
            row = "\t".join(cells)
            for _ in range(int(node.get(_ODF_TABLE + "number-rows-repeated", 1))):
                yield row
    elif node.tag != _ODF_OFFICE + "annotation":
        for child in node:
            yield from _odf_content(child)


def _odf_flat(source: BinaryIO) -> Iterator[str]:
    from defusedxml.ElementTree import parse

    body = parse(source).getroot().find(_ODF_OFFICE + "body")
    if body is None:
        raise ValueError("This file has no OpenDocument body.")
    yield from _odf_content(body)


def _odf(source: BinaryIO) -> Iterator[str]:
    with ZipFile(source) as archive, archive.open("content.xml") as contents:
        yield from _odf_flat(contents)


def _fictionbook(source: BinaryIO) -> Iterator[str]:
    from defusedxml.ElementTree import parse

    root = parse(source).getroot()
    for body in root.findall("./{*}body"):
        for element in body.iterfind(".//{*}p"):
            yield "".join(element.itertext())


def _fictionbook_zip(source: BinaryIO) -> Iterator[str]:
    with ZipFile(source) as archive:
        for name in sorted(archive.namelist()):
            if name.lower().endswith(".fb2"):
                with archive.open(name) as book:
                    yield from _fictionbook(book)


def _message_text(message) -> Iterator[str]:
    if message["subject"]:
        yield str(message["subject"])
    body = message.get_body(preferencelist=("plain", "html"))
    if body is not None:
        content = body.get_content()
        yield _html_text(content) if body.get_content_type() == "text/html" else content


def _email(source: BinaryIO) -> Iterator[str]:
    yield from _message_text(BytesParser(policy=policy.default).parse(source))


def _mbox(source: BinaryIO) -> Iterator[str]:
    from io import BytesIO

    parser = BytesParser(policy=policy.default)
    # mbox escapes body lines beginning with "From ". Buffer one message at a time.
    with BytesIO() as message:
        for line in source:
            if line.startswith(b"From "):
                if message.tell():
                    yield from _message_text(parser.parsebytes(message.getvalue()))
                    message.seek(0)
                    message.truncate()
            else:
                message.write(line[1:] if re.match(rb">+From ", line) else line)
        if message.tell():
            yield from _message_text(parser.parsebytes(message.getvalue()))


def _notebook(source: BinaryIO) -> Iterator[str]:
    for cell in json.load(source)["cells"]:
        if cell.get("cell_type") in {"code", "markdown", "raw"}:
            yield "".join(cell["source"])


def _svg(source: BinaryIO) -> Iterator[str]:
    from defusedxml.ElementTree import parse

    for element in parse(source).getroot().iterfind(".//{*}text"):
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
                    yield from TextIOWrapper(result, encoding="utf-8")
                else:
                    yield from _EXTRACTORS[kind](result)
    elif suffix in _COLUMNAR_SUFFIXES:
        yield from _arrow(source, suffix)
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
                _copy_text(compressed, output, cancel)
        elif suffix not in DOCUMENT_SUFFIXES:
            _copy_text(source, output, cancel)
        else:
            with closing(_parts(path, source, suffix, cancel)) as parts:
                while not cancel.is_set():
                    part = next(parts, None)
                    if part is None:
                        break
                    part = part.strip(" \r\n")
                    if part.strip():
                        output.write(part.encode("utf-8") + b"\n")
    except Exception as exc:
        if not cancel.is_set():
            raise ValueError(f"Could not extract text from {path}. {exc}") from exc

    if not cancel.is_set() and output.tell() == 0:
        hint = " Run OCR or choose a PDF with a text layer." if suffix == ".pdf" else ""
        raise ValueError(f"No extractable text found in {path}.{hint}")
