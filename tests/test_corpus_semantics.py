import bz2
import codecs
import gzip
import lzma
import os
import sys
import time
from contextlib import closing
from io import BytesIO
from threading import Event
from zipfile import ZipFile

import numpy as np
import pytest

from fp64_moe import input_conversion, input_formats, studio


def test_ita2_training_stream_matches_export_even_for_unmapped_characters(tmp_path):
    source = tmp_path / "source.txt"
    source.write_bytes("TOKI 42 🙂\r\nPONA".encode("utf-8"))
    destination = tmp_path / "corpus.ita2"
    studio.export_corpus((source,), destination, Event(), pdf_cache=tmp_path / "cache",
                         progress=lambda _: None, tokenizer_name="ita2")
    results = []
    for path in (source, destination):
        with closing(studio._FileCorpus((path,), Event())) as corpus, BytesIO() as tokens:
            studio._write_ita2_stream(corpus, corpus.size, tokens, Event(), lambda _: None)
            results.append(tokens.getvalue())
    assert results[0] == results[1]
    assert "?" in studio.ITA2Tokenizer().decode(results[0])


def test_preformatted_html_keeps_indentation_and_newlines_in_export(tmp_path):
    source = tmp_path / "example.html"
    source.write_text("<pre>  first\n\n    <code>second</code><br>  third</pre><p>After   code.</p>")
    destination = tmp_path / "corpus.txt"
    studio.export_corpus((source,), destination, Event(), pdf_cache=tmp_path / "cache", progress=lambda _: None)
    assert destination.read_bytes() == b"  first\n\n    second\n  third\nAfter code.\n"


@pytest.mark.parametrize("tokenizer,passage,suffix", [("byte", "a", ".txt"), ("ita2", "T", ".ita2"),
                                                       ("toki-pona", "a", ".tp4")])
def test_studio_separate_validation_uses_full_training_corpus(tmp_path, tokenizer, passage, suffix):
    source = tmp_path / "source.txt"
    source.write_text(passage * 9)
    validation = tmp_path / "validation.txt"
    validation.write_text(passage * 144)
    exported = tmp_path / ("held-out" + suffix)
    studio.export_corpus((validation,), exported, Event(), pdf_cache=tmp_path / "cache",
                         progress=lambda _: None, tokenizer_name=tokenizer)
    trainer = studio.TrainingStudio(tmp_path / "runs")
    trainer.start(studio.TrainingSettings(source="file", input_paths=(source,), validation_path=exported,
                                           tokenizer=tokenizer, context=8, steps=1))
    trainer.worker.join(timeout=15)
    result = trainer.snapshot()
    assert result["status"] == "complete", result["error"]
    unit = "bytes" if tokenizer == "byte" else "tokens"
    assert result["settings"][f"training_{unit}"] == 9
    assert result["settings"][f"validation_{unit}"] == 144
    assert result["settings"]["validation_windows"] == 16
    assert result["history"][0]["validation"] > 0


def test_studio_rejects_validation_file_in_training_inputs(tmp_path):
    source = tmp_path / "source.txt"
    source.write_text("training corpus text\n" * 10)
    trainer = studio.TrainingStudio(tmp_path / "runs")
    trainer.start(studio.TrainingSettings(source="file", input_paths=(tmp_path,), validation_path=source,
                                           context=8, steps=1))
    trainer.worker.join(timeout=15)
    result = trainer.snapshot()
    assert result["status"] == "failed"
    assert "outside the training inputs" in result["error"]


def test_validation_windows_do_not_overlap_at_large_offsets():
    start = 2**55 + 11
    stop = start + 1177
    windows = studio.validation_window_starts(start, stop, 32)
    assert len(windows) == 16
    assert windows[0] == start
    assert windows[-1] + 32 == stop
    assert np.all(np.diff(windows) >= 32)


def test_odf_caps_large_repeats_and_nesting(tmp_path):
    # Verify large ODF repeat attributes are bounded instead of exhausting memory or disk.
    fods = tmp_path / "sheet.fods"
    fods.write_text(
        """
        <office:document xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0"
                         xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0"
                         xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0">
          <office:body><office:spreadsheet><table:table>
            <table:table-row table:number-rows-repeated="1048576">
              <table:table-cell><text:p>a<text:s text:c="1000000"/>b</text:p></table:table-cell>
              <table:table-cell table:number-columns-repeated="16384"><text:p>x</text:p></table:table-cell>
            </table:table-row>
            <table:table-row table:number-rows-repeated="1048576">
              <table:table-cell table:number-columns-repeated="16384"/>
            </table:table-row>
          </table:table></office:spreadsheet></office:body>
        </office:document>
        """,
        encoding="utf-8",
    )
    with fods.open("rb") as source, BytesIO() as out:
        input_formats.extract_text(fods, source, out, Event())
        rows = out.getvalue().decode("utf-8").splitlines()

    assert len(rows) == input_formats._MAX_ODF_REPEATS
    cells = rows[0].split("\t")
    assert len(cells) == 1 + input_formats._MAX_ODF_REPEATS
    space_run = cells[0].removeprefix("a").removesuffix("b")
    assert len(space_run) == input_formats._MAX_ODF_REPEATS

    # Verify excessive ODF nesting raises ValueError rather than RecursionError.
    depth = input_formats._MAX_ODF_DEPTH + 10
    nested = (
        '<office:document xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0"'
        ' xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0">'
        "<office:body><office:text><text:p>"
        + ("<text:span>" * depth)
        + "deep"
        + ("</text:span>" * depth)
        + "</text:p></office:text></office:body></office:document>"
    ).encode("utf-8")
    with pytest.raises(ValueError, match="maximum nesting depth"):
        list(input_formats._odf_flat(BytesIO(nested)))


def test_html5_omitted_head_end_tag_and_nested_hidden_unwind():
    html = (
        "<!doctype html><html>"
        "<head><title>Hidden Title</title><meta charset='utf-8'>"
        "<body><p>Body paragraph</p></body></html>"
    )
    assert input_formats._html_text(html) == "Body paragraph"

    # Unclosed <template> inside <nav> must still close when </nav> arrives.
    nested = "<nav><template>hidden</nav><p>After nav</p>"
    assert input_formats._html_text(nested, skip_tags=frozenset({"nav"})) == "After nav"


def test_markup_text_strips_utf8_bom_with_meta_charset_and_handles_bad_entries():
    payload = codecs.BOM_UTF8 + b'<meta charset="utf-8"><p>Clean text</p>'
    extracted = input_formats._markup_text(payload)
    assert extracted == "Clean text"
    assert not extracted.startswith("\ufeff")

    # Unknown charset and invalid UTF-8 bytes fall back safely instead of raising.
    malformed_html = b'<meta charset="nonexistent-charset"><p>Hi \xff there</p>'
    assert "Hi \ufffd there" == input_formats._markup_text(malformed_html)

    # An mbox with one malformed charset message still yields subsequent valid messages.
    mbox = BytesIO(
        b"From a@example.com Sat Jan  1 00:00:00 2000\n"
        b"Subject: First\nContent-Type: text/plain; charset=bogus-charset\n\nBody \xff one.\n"
        b"From b@example.com Sat Jan  1 00:00:01 2000\n"
        b"Subject: Second\n\nBody two.\n"
    )
    parts = list(input_formats._mbox(mbox))
    assert parts == ["First", "Body \ufffd one.\n", "Second", "Body two.\n"]


def test_epub_traversal_and_decompression_caps(tmp_path, monkeypatch):
    # Exact ".." chapter href and parent package path must be rejected.
    bad_chapter = tmp_path / "bad_chapter.epub"
    with ZipFile(bad_chapter, "w") as book:
        book.writestr("META-INF/container.xml", '<container><rootfiles><rootfile full-path="book.opf"/></rootfiles></container>')
        book.writestr("book.opf", '<package><manifest><item id="c" href=".." media-type="application/xhtml+xml"/></manifest><spine><itemref idref="c"/></spine></package>')
    with bad_chapter.open("rb") as source, pytest.raises(ValueError, match="outside the book"):
        list(input_formats._epub(source))

    bad_pkg = tmp_path / "bad_pkg.epub"
    with ZipFile(bad_pkg, "w") as book:
        book.writestr("META-INF/container.xml", '<container><rootfiles><rootfile full-path="../evil.opf"/></rootfiles></container>')
    with bad_pkg.open("rb") as source, pytest.raises(ValueError, match="outside the book"):
        list(input_formats._epub(source))

    # Tight decompression caps raise ValueError on oversized compressed streams and archive members.
    monkeypatch.setattr(input_formats, "_MAX_ARCHIVE_ENTRY_BYTES", 32)
    monkeypatch.setattr(input_formats, "_MAX_COMPRESSED_STREAM_BYTES", 32)

    gz_path = tmp_path / "big.txt.gz"
    gz_path.write_bytes(gzip.compress(b"x" * 64))
    with gz_path.open("rb") as source, BytesIO() as out, pytest.raises(ValueError, match="decompression limit"):
        input_formats.extract_text(gz_path, source, out, Event())

    bz2_path = tmp_path / "big.txt.bz2"
    bz2_path.write_bytes(bz2.compress(b"x" * 64))
    with bz2_path.open("rb") as source, BytesIO() as out, pytest.raises(ValueError, match="decompression limit"):
        input_formats.extract_text(bz2_path, source, out, Event())

    xz_path = tmp_path / "big.txt.xz"
    xz_path.write_bytes(lzma.compress(b"x" * 64))
    with xz_path.open("rb") as source, BytesIO() as out, pytest.raises(ValueError, match="decompression limit"):
        input_formats.extract_text(xz_path, source, out, Event())

    big_ods = tmp_path / "big.ods"
    with ZipFile(big_ods, "w") as archive:
        archive.writestr("content.xml", "<office:document-content>" + ("x" * 64) + "</office:document-content>")
    with big_ods.open("rb") as source, pytest.raises(ValueError, match="decompression limit"):
        list(input_formats._odf(source))


def test_input_conversion_run_fast_exit_and_ocr_sliding_window(tmp_path, monkeypatch):
    # Five fast exits must complete well under 5 * 100ms (no 100ms polling sleep per call).
    cmd = ["/bin/sh", "-c", "exit 0"] if os.name == "posix" else [sys.executable, "-c", ""]
    cancel = Event()
    start = time.monotonic()
    for _ in range(5):
        assert input_conversion._run(cmd, cancel, tmp_path) is True
    assert time.monotonic() - start < 0.3

    # Verify sliding-window ocr_pdf preserves page order even when later pages finish first.
    monkeypatch.setattr(input_conversion, "_tool", lambda names, app_paths, hint: names[0])
    monkeypatch.setattr(input_conversion, "_stage", lambda source, path, cancel: None)
    monkeypatch.setattr(os, "cpu_count", lambda: 4)

    def fake_run(command, stop, workspace, *, env=None):
        if command[0] == "tesseract":
            image_path = command[1]
            page_num = int(image_path.rsplit("-", 1)[1].split(".")[0])
            if page_num == 1:
                time.sleep(0.05)
            out_txt = workspace / f"page-{page_num}.txt"
            out_txt.write_text(f"page-{page_num}", encoding="utf-8")
        return True

    monkeypatch.setattr(input_conversion, "_run", fake_run)
    results = list(input_conversion.ocr_pdf(BytesIO(b"%PDF-1.4"), 4, Event()))
    assert results == ["page-1", "page-2", "page-3", "page-4"]


def test_ooxml_zip_bomb_rejection_for_docx_xlsx_pptx(tmp_path, monkeypatch):
    # Enforce per-entry and cumulative decompression bounds on OOXML formats before third-party parsing.
    monkeypatch.setattr(input_formats, "_MAX_ARCHIVE_ENTRY_BYTES", 64)
    monkeypatch.setattr(input_formats, "_MAX_ARCHIVE_TOTAL_BYTES", 128)

    for suffix in (".docx", ".xlsx", ".pptx"):
        bomb = tmp_path / f"bomb{suffix}"
        with ZipFile(bomb, "w") as archive:
            archive.writestr("payload.xml", "x" * 128)
        with bomb.open("rb") as source, BytesIO() as out, pytest.raises(ValueError, match="decompression limit"):
            input_formats.extract_text(bomb, source, out, Event())

    # Cumulative limit must also reject multiple entries individually below _MAX_ARCHIVE_ENTRY_BYTES.
    multi = tmp_path / "cumulative.docx"
    with ZipFile(multi, "w") as archive:
        archive.writestr("part1.xml", "a" * 50)
        archive.writestr("part2.xml", "b" * 50)
        archive.writestr("part3.xml", "c" * 50)
    with multi.open("rb") as source, BytesIO() as out, pytest.raises(ValueError, match="decompression limit"):
        input_formats.extract_text(multi, source, out, Event())


def test_odf_multiplicative_repeat_budget_cap(tmp_path):
    # Repeated 1024 x 1024 rows across multiple table rows must hit the document-wide cell/byte budget.
    row_xml = (
        '<table:table-row table:number-rows-repeated="1024">'
        '<table:table-cell table:number-columns-repeated="1024"><text:p>cell</text:p></table:table-cell>'
        "</table:table-row>"
    )
    fods = tmp_path / "bomb.fods"
    fods.write_text(
        '<office:document xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0"'
        ' xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0"'
        ' xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0">'
        "<office:body><office:spreadsheet><table:table>"
        + (row_xml * 4)
        + "</table:table></office:spreadsheet></office:body></office:document>",
        encoding="utf-8",
    )
    with fods.open("rb") as source, BytesIO() as out, pytest.raises(ValueError, match="expansion budget"):
        input_formats.extract_text(fods, source, out, Event())


def test_mbox_from_unescape_and_notebook_string_source():
    mbox = BytesIO(
        b"From a@example.com Sat Jan  1 00:00:00 2000\n"
        b"Subject: Escaped\n\n"
        b"Normal line\n"
        b">From quoted sender\n"
        b">>From doubly quoted\n"
        b">regular quote\n"
    )
    assert list(input_formats._mbox(mbox)) == [
        "Escaped",
        "Normal line\nFrom quoted sender\n>From doubly quoted\n>regular quote\n",
    ]

    notebook = BytesIO(
        b'{"cells": ['
        b'{"cell_type": "code", "source": "print(1)"},'
        b'{"cell_type": "markdown", "source": ["# Title\\n", "Body"]},'
        b'{"cell_type": "raw", "source": "raw-text"}'
        b"]}"
    )
    assert list(input_formats._notebook(notebook)) == ["print(1)", "# Title\nBody", "raw-text"]


def test_input_conversion_run_caps_log_size(tmp_path, monkeypatch):
    monkeypatch.setattr(input_conversion, "_MAX_CONVERTER_LOG_BYTES", 256)
    cmd = [
        sys.executable,
        "-c",
        "import sys; sys.stdout.write('A' * 10000 + 'TAIL_MARKER'); sys.stdout.flush(); sys.exit(2)",
    ]
    with pytest.raises(ValueError, match="TAIL_MARKER") as exc_info:
        input_conversion._run(cmd, Event(), tmp_path)
    assert len(str(exc_info.value)) <= 256


def test_odf_cell_paragraph_budget_enforced_incrementally() -> None:
    import xml.etree.ElementTree as ET
    from fp64_moe import input_formats

    # Build one table-cell containing multiple paragraphs whose combined bytes exceed a tiny budget.
    ns_table = "{urn:oasis:names:tc:opendocument:xmlns:table:1.0}"
    ns_text = "{urn:oasis:names:tc:opendocument:xmlns:text:1.0}"
    row = ET.Element(ns_table + "table-row")
    cell = ET.SubElement(row, ns_table + "table-cell")
    for _ in range(5):
        p = ET.SubElement(cell, ns_text + "p")
        p.text = "x" * 20

    budget = input_formats._ODFBudget(remaining_cells=100, remaining_bytes=50)
    with pytest.raises(ValueError, match="OpenDocument"):
        list(input_formats._odf_content(row, budget=budget))


def test_verify_zip_bounds_respects_cancel() -> None:
    import io
    from threading import Event
    from zipfile import ZipFile
    from fp64_moe.input_formats import _verify_zip_bounds

    buf = io.BytesIO()
    with ZipFile(buf, "w") as zf:
        zf.writestr("a.xml", b"hello" * 100)
    buf.seek(0)
    cancel = Event()
    cancel.set()
    # Should return immediately without reading or raising, and rewind stream.
    _verify_zip_bounds(buf, cancel)
    assert buf.tell() == 0


def test_input_conversion_run_kills_process_group_even_after_leader_exits(tmp_path) -> None:
    import os
    import signal
    import sys
    import time
    from threading import Event
    from fp64_moe.input_conversion import _run

    if os.name != "posix":
        pytest.skip("POSIX process group test")

    pid_file = tmp_path / "child.pid"
    script = (
        "import os, subprocess, sys, time\n"
        f"p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])\n"
        f"open({str(pid_file)!r}, 'w').write(str(p.pid))\n"
    )
    assert _run([sys.executable, "-c", script], Event(), tmp_path) is True
    child_pid = int(pid_file.read_text(encoding="utf-8"))
    # Give kernel a brief moment to reap SIGKILLed descendant.
    for _ in range(20):
        try:
            os.kill(child_pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.05)
    else:
        os.kill(child_pid, signal.SIGKILL)
        pytest.fail("Orphaned descendant process survived _run()")
