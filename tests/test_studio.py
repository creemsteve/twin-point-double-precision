import bz2
import gzip
import io
import lzma
import os
import subprocess
import sys
from concurrent.futures import CancelledError
from contextlib import closing
from pathlib import Path
from threading import Event
from zipfile import ZipFile

import pytest

from fp64_moe import studio


@pytest.mark.parametrize("stop_early", [False, True])
def test_training_publishes_periodic_checkpoints(tmp_path, monkeypatch, stop_early):
    trainer = studio.TrainingStudio(tmp_path / "checkpoints")
    original_train_step = studio.train_step
    calls = 0

    def train_step(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 3:
            # The step-two checkpoint must already be published during training.
            run = trainer.snapshot()
            checkpoint = Path(run["checkpoint"])
            assert run["status"] == "training"
            assert checkpoint.name.endswith("-step-0002")
            studio.FP64MoETransformer.load_checkpoint(checkpoint)
            if stop_early:
                trainer.stop(run["id"])
        return original_train_step(*args, **kwargs)

    monkeypatch.setattr(studio, "train_step", train_step)
    settings = studio.TrainingSettings(text="Training sample. " * 30, context=8, steps=6)
    trainer.start(settings)
    trainer.worker.join(timeout=10)
    run = trainer.snapshot()

    checkpoints = set(trainer.output_dir.iterdir())
    latest = Path(run["checkpoint"])
    if stop_early:
        assert run["status"] == "cancelled", run["error"]
        assert checkpoints == {latest}
    else:
        assert run["status"] == "complete", run["error"]
        assert {path.name[-10:] for path in checkpoints - {latest}} == {"-step-0002", "-step-0004"}
    studio.FP64MoETransformer.load_checkpoint(latest)


def test_train_on_a_mixed_format_folder(tmp_path):
    from docx import Document
    from openpyxl import Workbook
    from pptx import Presentation
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    folder = tmp_path / "inputs"
    folder.mkdir()
    csv_bytes = 'term,definition\n"café","coffee, in French"\n'.encode()
    (folder / "01.CSV").write_bytes(csv_bytes)
    (folder / "02.html").write_text("<head><title>Hidden</title></head><p>Web &amp; words</p>", encoding="utf-8")

    pdf = PdfWriter()
    for text in ("First PDF page", "Second PDF page"):
        page = pdf.add_blank_page(width=200, height=200)
        font = DictionaryObject({
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        })
        page[NameObject("/Resources")] = DictionaryObject({
            NameObject("/Font"): DictionaryObject({NameObject("/F1"): font}),
        })
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 12 Tf 10 100 Td ({text}) Tj ET".encode())
        page.replace_contents(stream)
    pdf.write(folder / "03.pdf")
    pdf.close()

    slides = Presentation()
    for text in ("First slide", "Second slide"):
        slide = slides.slides.add_slide(slides.slide_layouts[5])
        slide.shapes.title.text = text
    slides.save(folder / "04.pptx")

    with ZipFile(folder / "05.epub", "w") as book:
        book.writestr("META-INF/container.xml", '<container><rootfiles><rootfile full-path="book/book.opf"/>'
                      '</rootfiles></container>')
        book.writestr("book/book.opf", '<package><manifest>'
                      '<item id="a" href="a.xhtml" media-type="application/xhtml+xml"/>'
                      '<item id="z" href="z%20chapter.xhtml" media-type="application/xhtml+xml"/>'
                      '</manifest><spine><itemref idref="z"/><itemref idref="a"/></spine></package>')
        book.writestr("book/a.xhtml", "<p>Second chapter</p>")
        book.writestr("book/z chapter.xhtml", "<p>First <b>chapter</b></p>")

    document = Document()
    document.add_paragraph("Word paragraph")
    document.add_table(rows=1, cols=2).rows[0].cells[1].text = "Word table"
    document.save(folder / "06.docx")

    workbook = Workbook()
    workbook.active.append(("Excel row", 42))
    workbook.save(folder / "07.xlsx")
    workbook.close()

    expected = b"\n".join((csv_bytes, b"Web & words\n", b"First PDF page\nSecond PDF page\n",
                           b"First slide\nSecond slide\n", b"First chapter\nSecond chapter\n",
                           b"Word paragraph\n\tWord table\n", b"Excel row\t42\n"))
    with closing(studio._FileCorpus((folder,), Event())) as corpus:
        assert corpus.read(corpus.size) == expected
        corpus.seek(len(csv_bytes) - 2)
        assert corpus.read(12) == expected[len(csv_bytes) - 2:len(csv_bytes) + 10]
        staged = corpus.files[-1][0]
        assert staged.exists()
    assert not staged.exists()

    trainer = studio.TrainingStudio(tmp_path / "checkpoints")
    trainer.start(studio.TrainingSettings(source="file", input_paths=(folder,), context=8, steps=1))
    trainer.worker.join(timeout=10)
    run = trainer.snapshot()
    assert run["status"] == "complete", run["error"]
    assert run["settings"]["dataset_bytes"] == len(expected)


def test_malformed_document_reports_original_path(tmp_path):
    path = tmp_path / "broken.epub"
    path.write_bytes(b"not an EPUB")
    with pytest.raises(ValueError, match=r"Could not extract text from .*broken\.epub"):
        studio._FileCorpus((path,), Event())


def test_expanded_formats_in_one_training_corpus(tmp_path):
    for name, compress in (("a.csv.gz", gzip.compress), ("b.tsv.bz2", bz2.compress),
                           ("c.jsonl.xz", lzma.compress)):
        (tmp_path / name).write_bytes(compress(b"first,second\r\n"))
    (tmp_path / "ignored.tar.gz").write_bytes(b"not a training format")
    (tmp_path / "d.tsv").write_bytes("town\tZürich\n".encode("utf-16"))
    (tmp_path / "e.fods").write_text("""
        <office:document xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0"
                         xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0"
                         xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0">
          <office:body><office:spreadsheet><table:table>
            <table:table-row table:number-rows-repeated="2">
              <table:table-cell><text:p>Quarter<text:s/>one</text:p></table:table-cell>
              <table:table-cell table:number-columns-repeated="2"/>
              <table:table-cell office:value="12.5"/>
              <table:table-cell table:number-columns-repeated="100000"/>
            </table:table-row>
          </table:table></office:spreadsheet></office:body>
        </office:document>
        """, encoding="utf-8")
    with ZipFile(tmp_path / "f.odp", "w") as document:
        document.writestr("content.xml", """
            <office:document-content xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0"
                                     xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0">
              <office:body><office:presentation><text:h>Slide one</text:h>
                <text:p>Slide two</text:p></office:presentation></office:body>
            </office:document-content>
            """)
    (tmp_path / "g.eml").write_bytes(b"Subject: A note\r\nContent-Type: text/html\r\n\r\n<p>A &amp; B</p>")
    (tmp_path / "h.ipynb").write_text(
        '{"cells":[{"cell_type":"markdown","source":["# Example"]},'
        '{"cell_type":"code","source":["print(1)"],"outputs":[{"text":"ignored"}]}]}', encoding="utf-8",
    )
    (tmp_path / "i.fb2").write_text(
        '<FictionBook><body><section><p>A <emphasis>short</emphasis> book</p></section></body></FictionBook>',
        encoding="utf-8",
    )
    (tmp_path / "j.py").write_bytes(b"print('training text')\n")
    (tmp_path / "k.mbox").write_bytes(
        b"From sender Sat Jan  1 00:00:00 2000\nSubject: First\n\n>From the message body.\n"
        b"From sender Sat Jan  1 00:00:01 2000\nSubject: Second\n\nAnother message.\n",
    )
    expected = b"\n".join((
        b"first,second\r\n", b"first,second\r\n", b"first,second\r\n", "town\tZürich\n".encode(),
        b"Quarter one\t\t\t12.5\n" * 2, b"Slide one\nSlide two\n",
        b"A note\nA & B\n", b"# Example\nprint(1)\n", b"A short book\n", b"print('training text')\n",
        b"First\nFrom the message body.\nSecond\nAnother message.\n",
    ))
    with closing(studio._FileCorpus((tmp_path,), Event())) as corpus:
        assert corpus.read(corpus.size) == expected
    trainer = studio.TrainingStudio(tmp_path / "checkpoints")
    trainer.start(studio.TrainingSettings(source="file", input_paths=(tmp_path,), context=8, steps=1))
    trainer.worker.join(timeout=10)
    run = trainer.snapshot()
    assert run["status"] == "complete", run["error"]
    assert run["settings"]["dataset_bytes"] == len(expected)


def test_word_and_powerpoint_variants_use_their_main_content_type(tmp_path):
    from docx import Document
    from pptx import Presentation

    document = Document()
    document.add_paragraph("Word template body")
    slides = Presentation()
    slides.slides.add_slide(slides.slide_layouts[5]).shapes.title.text = "PowerPoint slideshow"
    variants = (
        (document, "template.dotx", b"wordprocessingml.document.main", b"wordprocessingml.template.main"),
        (document, "word.docm", b"openxmlformats-officedocument.wordprocessingml.document.main",
         b"ms-word.document.macroEnabled.main"),
        (slides, "slides.ppsx", b"presentationml.presentation.main", b"presentationml.slideshow.main"),
    )
    for package, filename, before, after in variants:
        sample = io.BytesIO()
        package.save(sample)
        with ZipFile(sample) as original, ZipFile(tmp_path / filename, "w") as variant:
            for name in original.namelist():
                contents = original.read(name)
                variant.writestr(name, contents.replace(before, after) if name == "[Content_Types].xml" else contents)
    with closing(studio._FileCorpus((tmp_path,), Event())) as corpus:
        assert corpus.read(corpus.size) == b"PowerPoint slideshow\n\nWord template body\n\nWord template body\n"


def test_train_from_a_zim_archive_in_a_folder(tmp_path):
    writer = pytest.importorskip("libzim.writer")

    class ArchiveItem(writer.Item):
        def __init__(self, path, title, mime_type, content):
            super().__init__()
            self.path = path
            self.title = title
            self.mime_type = mime_type
            self.content = content

        def get_path(self):
            return self.path

        def get_title(self):
            return self.title

        def get_mimetype(self):
            return self.mime_type

        def get_contentprovider(self):
            return writer.StringProvider(self.content)

        def get_hints(self):
            return {writer.Hint.FRONT_ARTICLE: self.mime_type.startswith("text/html")}

    archive = tmp_path / "wikipedia.ZIM"
    with writer.Creator(archive) as creator:
        creator.set_mainpath("Aurora")
        creator.add_item(ArchiveItem(
            "Aurora", "Aurora", "text/html",
            "<head><title>Hidden title</title></head><nav>Previous article</nav>"
            "<h1>Aurora</h1><p>Light &amp; color appear in the night sky.</p>",
        ))
        creator.add_item(ArchiveItem(
            "Café", "Café", "text/html",
            "<article><p>A café serves coffee and other drinks.</p></article><footer>Footer text</footer>",
        ))
        creator.add_item(ArchiveItem("photo.jpg", "Photo", "image/jpeg", "MEDIA_PAYLOAD"))
        creator.add_redirection("Northern_lights", "Northern lights", "Aurora", {})

    expected_articles = {
        "Aurora": "Light & color appear in the night sky.",
        "Café": "A café serves coffee and other drinks.",
    }
    with closing(studio._FileCorpus((tmp_path,), Event())) as corpus:
        lines = corpus.read(corpus.size).decode().splitlines()
        assert len(lines) == 4
        assert dict(zip(lines[::2], lines[1::2])) == expected_articles

    trainer = studio.TrainingStudio(tmp_path / "checkpoints")
    trainer.start(studio.TrainingSettings(source="file", input_paths=(tmp_path,), context=8, steps=1))
    trainer.worker.join(timeout=10)
    run = trainer.snapshot()
    assert run["status"] == "complete", run["error"]
    assert run["settings"]["dataset_bytes"] == len(("\n".join(lines) + "\n").encode())


def test_columnar_formats_in_a_training_corpus(tmp_path):
    arrow = pytest.importorskip("pyarrow")
    from pyarrow import ipc, parquet

    table = arrow.table({"name": ["Lin"], "scores": [[3, 5]]})
    parquet.write_table(table, tmp_path / "a.parquet")
    with ipc.new_file(str(tmp_path / "b.feather"), table.schema) as writer:
        writer.write_table(table)
    with ipc.new_stream(str(tmp_path / "c.arrow"), table.schema) as writer:
        writer.write_table(table)
    with closing(studio._FileCorpus((tmp_path,), Event())) as corpus:
        expected = b'{"name": "Lin", "scores": [3, 5]}\n'
        assert corpus.read(corpus.size) == b"\n".join([expected] * 3)


def test_dataset_scan_preserves_utf8_and_split_across_chunks(tmp_path, monkeypatch):
    monkeypatch.setattr(studio, "DATA_CHUNK_BYTES", 7)
    # Both the UTF-8 character and candidate line splits cross read boundaries.
    corpus = bytearray(b"x" * 100)
    corpus[6:9] = "€".encode()
    corpus[87] = corpus[91] = ord("\n")
    trainer = studio.TrainingStudio(tmp_path)
    run = studio.Run(id="test", summary={})

    class BoundedReader(io.BytesIO):
        def read(self, size=-1):
            assert 0 < size <= 7
            return super().read(size)

    # The two newlines are equidistant from the 90% split. Keep the earlier one.
    assert trainer._scan_dataset(BoundedReader(corpus), len(corpus), 8, run) == 88
    assert run.scanned_bytes == len(corpus)

    # The final read must reject an incomplete code point.
    corpus[-1] = 0xE2
    with pytest.raises(ValueError, match="UTF-8 plain text"):
        trainer._scan_dataset(BoundedReader(corpus), len(corpus), 8, run)

    class CancellingReader(BoundedReader):
        def read(self, size=-1):
            run.cancel.set()
            return super().read(size)

    assert trainer._scan_dataset(CancellingReader(corpus), len(corpus), 8, run) is None
    assert run.scanned_bytes == 7


def test_cached_pdf_split_respects_context_window(tmp_path):
    text = bytearray(b"x" * 1000)
    text[896] = text[901] = ord("\n")
    source = tmp_path / "extracted.txt"
    source.write_bytes(text)
    trainer = studio.TrainingStudio(tmp_path)
    run = studio.Run(id="test", summary={})

    with closing(studio._FileCorpus((source,), run.cancel)) as corpus:
        corpus.scan_cache_path = tmp_path / "extracted.scan.json"
        split = trainer._scan_dataset(corpus, corpus.size, 99, run)
        assert split == 897
        corpus.save_scan_split(split, 99)
        assert corpus.cached_scan_split(99) == split
        # A shorter window admits the closer candidate at 902.
        assert corpus.cached_scan_split(90) is None
        corpus.seek(0)
        assert trainer._scan_dataset(corpus, corpus.size, 90, run) == 902


def test_train_from_file_beyond_the_paste_limit(tmp_path):
    path = tmp_path / "large corpus.txt"
    line = "Kept outside the paste buffer.\n".encode()
    with path.open("wb") as data:
        chunk = line * 1024
        for _ in range(studio.MAX_DATA_BYTES // len(chunk) + 1):
            data.write(chunk)
    size = path.stat().st_size
    assert size > studio.MAX_DATA_BYTES

    trainer = studio.TrainingStudio(tmp_path / "checkpoints")
    settings = studio.TrainingSettings(source="file", file_path=path, context=8, steps=1)
    trainer.start(settings)
    trainer.worker.join(timeout=10)
    run = trainer.snapshot()

    assert run["status"] == "complete", run["error"]
    assert run["scanned_bytes"] == size
    assert run["settings"]["dataset_bytes"] == size
    assert run["settings"]["training_bytes"] + run["settings"]["validation_bytes"] == size
    assert run["history"][0]["validation"] is not None
    assert (Path(run["checkpoint"]) / "weights_fp64.npz").is_file()


@pytest.mark.parametrize("tokenizer,suffix", [("byte", ".txt"), ("ita2", ".ita2"), ("toki-pona", ".tp4")])
def test_train_from_a_direct_corpus(tmp_path, tokenizer, suffix):
    text = tmp_path / "source.txt"
    text.write_text("mi toki pona. sina toki pona.\n" * 10, encoding="utf-8")
    corpus = tmp_path / f"corpus{suffix}"
    studio.export_corpus((text,), corpus, Event(), pdf_cache=tmp_path / "cache",
                         progress=lambda _: None, tokenizer_name=tokenizer)
    trainer = studio.TrainingStudio(tmp_path / "checkpoints")
    trainer.start(studio.TrainingSettings(source="corpus", file_path=corpus, tokenizer=tokenizer,
                                         input_paths=(tmp_path / "missing-input.txt",), steps=1, context=8))
    trainer.worker.join(timeout=10)
    run = trainer.snapshot()

    assert run["status"] == "complete", run["error"]
    assert run["settings"]["dataset_bytes"] == corpus.stat().st_size
    assert run["history"][0]["validation"] is not None


def test_train_from_multiple_files_and_folders(tmp_path):
    notes = tmp_path / "notes"
    nested = notes / "nested"
    nested.mkdir(parents=True)
    research = tmp_path / "research"
    research.mkdir()
    first = tmp_path / "first.md"
    second = notes / "second.TXT"
    third = nested / "third.text"
    fourth = research / "fourth.txt"
    primary_files = (first, second, third, fourth)
    for path in primary_files:
        path.write_text(f"UTF-8 input from {path.name} with a € sign.", encoding="utf-8")
    (notes / "ignore.bin").write_bytes(b"\xff")
    # Selecting the same file and its containing folder should include its text once.
    sources = (first, notes, research, third)
    expected = b"\n".join(path.read_bytes() for path in primary_files)
    with closing(studio._FileCorpus(sources, Event())) as corpus:
        assert corpus.read(corpus.size) == expected
        boundary = first.stat().st_size
        corpus.seek(boundary - 3)
        assert corpus.read(9) == expected[boundary - 3:boundary + 6]

    trainer = studio.TrainingStudio(tmp_path / "checkpoints")
    trainer.start(studio.TrainingSettings(source="file", input_paths=sources, steps=1, context=8))
    trainer.worker.join(timeout=10)
    run = trainer.snapshot()

    assert run["status"] == "complete", run["error"]
    assert run["scanned_bytes"] == run["settings"]["dataset_bytes"] == len(expected)
    assert run["history"][0]["validation"] is not None


def test_invalid_utf8_at_file_boundary_reports_the_file(tmp_path, monkeypatch):
    monkeypatch.setattr(studio, "DATA_CHUNK_BYTES", 9)
    first = tmp_path / "bad.txt"
    first.write_bytes(b"x" * 8 + b"\xe2")
    second = tmp_path / "other.txt"
    second.write_bytes(b"\x82\xac" + b"y" * 20)
    # The separator prevents adjacent files from forming a valid code point together.
    trainer = studio.TrainingStudio(tmp_path)
    run = studio.Run(id="test", summary={})
    with closing(studio._FileCorpus((first, second), run.cancel)) as corpus:
        with pytest.raises(ValueError, match="Affected file: .*bad\\.txt"):
            trainer._scan_dataset(corpus, corpus.size, 9, run)


def test_export_corpus_reports_progress_and_matches_training_input(tmp_path):
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    first = inputs / "a.txt"
    first.write_bytes(b"First source")
    with gzip.open(inputs / "b.txt.gz", "wb") as compressed:
        compressed.write("Deuxième source".encode())
    destination = tmp_path / "corpus.txt"
    updates = []

    result = studio.export_corpus((inputs, first), destination, Event(),
                                  pdf_cache=tmp_path / "cache", progress=updates.append)

    expected = "First source\nDeuxième source".encode()
    assert destination.read_bytes() == expected
    assert [update.path.name for update in updates if update.stage == "importing"] == ["a.txt", "b.txt.gz"]
    assert updates[-1].stage == "writing"
    assert updates[-1].processed_bytes == updates[-1].total_bytes == len(expected)
    assert result == studio.InputProgress("complete", 2, destination, len(expected), len(expected))


@pytest.mark.parametrize("append", [False, True])
def test_export_corpus_preserves_existing_output_on_cancellation_and_invalid_text(tmp_path, append):
    source = tmp_path / "input.txt"
    source.write_bytes(b"Valid input")
    destination = tmp_path / "corpus.txt"
    destination.write_bytes(b"Original corpus")
    cancel = Event()

    def stop_after_write(update):
        if update.stage == "writing" and update.processed_bytes:
            cancel.set()

    with pytest.raises(CancelledError):
        studio.export_corpus((source,), destination, cancel, pdf_cache=tmp_path / "cache",
                             progress=stop_after_write, append=append)

    source.write_bytes(b"Invalid UTF-8: \xff")
    with pytest.raises(ValueError, match="input.txt"):
        studio.export_corpus((source,), destination, Event(), pdf_cache=tmp_path / "cache",
                             progress=lambda _: None, append=append)

    assert destination.read_bytes() == b"Original corpus"
    assert not list(tmp_path.glob(".fp64-corpus-*"))


@pytest.mark.parametrize("initial", [b"", b"Original corpus"])
def test_append_corpus_updates_existing_file_in_place(tmp_path, initial):
    destination = tmp_path / "corpus.txt"
    destination.write_bytes(initial)
    inode = destination.stat().st_ino
    first = tmp_path / "first.txt"
    first.write_text("Café", encoding="utf-8")
    second = tmp_path / "second.txt"
    second.write_text("Second source", encoding="utf-8")
    additions = (b"\n" if initial else b"") + "Café\nSecond source".encode()

    result = studio.export_corpus((first, second), destination, Event(),
                                  pdf_cache=tmp_path / "cache", progress=lambda _: None, append=True)
    assert result.total_bytes == len(additions)
    assert destination.read_bytes() == initial + additions
    assert destination.stat().st_ino == inode


def test_append_corpus_rolls_back_after_writing_to_destination(tmp_path, monkeypatch):
    monkeypatch.setattr(studio, "DATA_CHUNK_BYTES", 5)
    destination = tmp_path / "corpus.txt"
    destination.write_bytes(b"Original corpus")
    source = tmp_path / "source.txt"
    source.write_bytes(b"Appended content")
    cancel = Event()

    def stop_after_content(update):
        if update.stage == "appending" and update.processed_bytes > 1:
            cancel.set()

    with pytest.raises(CancelledError):
        studio.export_corpus((source,), destination, cancel, pdf_cache=tmp_path / "cache",
                             progress=stop_after_content, append=True)

    # Retrying the append after cancellation adds each byte exactly once.
    assert destination.read_bytes() == b"Original corpus"
    studio.export_corpus((source,), destination, Event(), pdf_cache=tmp_path / "cache",
                         progress=lambda _: None, append=True)
    assert destination.read_bytes() == b"Original corpus\nAppended content"


@pytest.mark.parametrize("tokenizer,suffix,invalid,message", [
    ("byte", ".txt", b"incomplete \xe2\x82", "existing UTF-8 corpus"),
    ("ita2", ".ita2", b"\x01\x20", "Invalid ITA2 data"),
])
def test_append_rejects_a_malformed_existing_corpus(tmp_path, monkeypatch, tokenizer, suffix, invalid, message):
    monkeypatch.setattr(studio, "DATA_CHUNK_BYTES", 1)
    source = tmp_path / "source.txt"
    source.write_bytes(b"Valid content")
    destination = tmp_path / f"corpus{suffix}"
    destination.write_bytes(invalid)

    with pytest.raises(ValueError, match=message):
        studio.export_corpus((source,), destination, Event(), pdf_cache=tmp_path / "cache",
                             progress=lambda _: None, tokenizer_name=tokenizer, append=True)
    assert destination.read_bytes() == invalid
    assert not studio._append_journal_path(destination).exists()


def test_export_folder_skips_generated_artifacts_and_the_destination(tmp_path):
    source = tmp_path / "book.txt"
    source.write_bytes(b"Book contents")
    checkpoint = tmp_path / "checkpoints"
    checkpoint.mkdir()
    (checkpoint / "weights_fp64.npz").touch()
    (checkpoint / "config.json").write_bytes(b"checkpoint config")
    report = checkpoint / "quac-answers-20260206-010203-000004.json"
    report.write_bytes(b"generated benchmark answers")
    destination = tmp_path / "corpus.txt"
    destination.write_bytes(b"Old corpus")
    options = dict(pdf_cache=tmp_path / "cache", progress=lambda _: None)

    result = studio.export_corpus((tmp_path,), destination, Event(), **options)
    assert destination.read_bytes() == b"Book contents"
    assert result.sources == (source,)
    studio.export_corpus((tmp_path,), destination, Event(), **options)
    assert destination.read_bytes() == b"Book contents"

    with pytest.raises(ValueError, match="explicitly selected input"):
        studio.export_corpus((tmp_path, destination), destination, Event(), **options)
    studio.export_corpus((report,), destination, Event(), **options)
    assert destination.read_bytes() == b"generated benchmark answers"


def test_interrupted_corpus_append_recovers_on_retry(tmp_path):
    source = tmp_path / "source.txt"
    source.write_bytes(b"Added content")
    destination = tmp_path / "corpus.txt"
    destination.write_bytes(b"Original")
    inode = destination.stat().st_ino
    # Terminate without unwinding Python so the restart has to use the journal.
    script = """
import os, sys
from pathlib import Path
from threading import Event
from fp64_moe import studio
root = Path(sys.argv[1])
def exit_after_first_write(event):
    if event.stage == 'appending' and event.processed_bytes:
        os._exit(5)
studio.export_corpus((root / 'source.txt',), root / 'corpus.txt', Event(),
                     pdf_cache=root / 'cache', progress=exit_after_first_write, append=True)
"""
    env = os.environ | {"PYTHONPATH": str(Path(studio.__file__).resolve().parents[1])}
    dead = subprocess.run([sys.executable, "-c", script, str(tmp_path)], env=env, timeout=15)
    assert dead.returncode == 5
    assert destination.read_bytes() == b"Original\n"
    journal = studio._append_journal_path(destination)
    assert journal.is_file()

    with pytest.raises(ValueError, match="Interrupted corpus append"):
        studio._FileCorpus((destination,), Event())
    options = dict(pdf_cache=tmp_path / "cache", progress=lambda _: None)
    with pytest.raises(ValueError, match="Interrupted corpus append"):
        studio.export_corpus((source,), destination, Event(), **options)
    studio.export_corpus((source,), destination, Event(), **options, append=True)
    assert destination.read_bytes() == b"Original\nAdded content"
    assert destination.stat().st_ino == inode
    assert not journal.exists()


@pytest.mark.skipif(os.name == "nt", reason="POSIX directory publication lock")
def test_corpus_replacement_cannot_race_an_append_before_its_journal(tmp_path):
    source = tmp_path / "source.txt"
    source.write_bytes(b"Added content")
    destination = tmp_path / "corpus.txt"
    destination.write_bytes(b"Original")
    attempted = False

    def attempt_replacement(update):
        nonlocal attempted
        if not attempted and update.stage == "validating":
            attempted = True
            assert not studio._append_journal_path(destination).exists()
            with pytest.raises(BlockingIOError, match="Another corpus update is active"):
                studio.export_corpus((source,), destination, Event(), pdf_cache=tmp_path / "cache",
                                     progress=lambda _: None)

    studio.export_corpus((source,), destination, Event(), pdf_cache=tmp_path / "cache",
                         progress=attempt_replacement, append=True)
    assert attempted
    assert destination.read_bytes() == b"Original\nAdded content"


def _make_short_write_proxy(real_file, *, max_chunk: int = 3, pre_results: list[object] | None = None):
    """Wrap a raw FileIO handle to simulate short writes, None (EAGAIN), and BlockingIOError."""
    pending = list(pre_results or [])

    class ShortWriteProxy:
        def write(self, data):
            if pending:
                action = pending.pop(0)
                if isinstance(action, BaseException):
                    raise action
                if action is None or action == 0:
                    return action
            # Slice to at most max_chunk bytes per write to force multi-pass memoryview loops.
            return real_file.write(bytes(data[:max_chunk]))

        def __getattr__(self, name):
            return getattr(real_file, name)

        def __enter__(self):
            real_file.__enter__()
            return self

        def __exit__(self, *args):
            return real_file.__exit__(*args)

    return ShortWriteProxy()


def test_append_corpus_handles_short_writes_and_eagain(tmp_path, monkeypatch):
    import builtins
    import errno

    destination = tmp_path / "corpus.txt"
    destination.write_bytes(b"Original")
    inode = destination.stat().st_ino
    source = tmp_path / "source.txt"
    source.write_bytes(b"Appended content from short writes")
    real_open = builtins.open

    def patched_open(file, mode="r", *args, **kwargs):
        handle = real_open(file, mode, *args, **kwargs)
        if Path(file) == destination and mode == "r+b":
            return _make_short_write_proxy(
                handle,
                max_chunk=3,
                pre_results=[None, BlockingIOError(errno.EAGAIN, "temporarily unavailable")],
            )
        return handle

    monkeypatch.setattr(studio, "open", patched_open, raising=False)
    studio.export_corpus(
        (source,), destination, Event(), pdf_cache=tmp_path / "cache",
        progress=lambda _: None, append=True,
    )
    assert destination.read_bytes() == b"Original\nAppended content from short writes"
    assert destination.stat().st_ino == inode


@pytest.mark.parametrize("failure", ["zero", "blocked"])
def test_append_corpus_raises_and_rolls_back_on_stalled_writes(tmp_path, monkeypatch, failure):
    import builtins

    destination = tmp_path / "corpus.txt"
    destination.write_bytes(b"Original")
    source = tmp_path / "source.txt"
    source.write_bytes(b"Appended content")
    real_open = builtins.open

    def patched_open(file, mode="r", *args, **kwargs):
        handle = real_open(file, mode, *args, **kwargs)
        if Path(file) == destination and mode == "r+b":
            pre = [0] if failure == "zero" else [None] * 25
            return _make_short_write_proxy(handle, max_chunk=3, pre_results=pre)
        return handle

    monkeypatch.setattr(studio, "open", patched_open, raising=False)
    with pytest.raises(OSError, match="Could not finish writing"):
        studio.export_corpus(
            (source,), destination, Event(), pdf_cache=tmp_path / "cache",
            progress=lambda _: None, append=True,
        )
    assert destination.read_bytes() == b"Original"


@pytest.mark.skipif(os.name == "nt", reason="POSIX symlinks and directory publication lock")
def test_export_corpus_symlink_locks_destination_parent(tmp_path):
    real_dir = tmp_path / "real_dir"
    link_dir = tmp_path / "link_dir"
    real_dir.mkdir()
    link_dir.mkdir()
    target = real_dir / "target.txt"
    target.write_bytes(b"Original target")
    destination = link_dir / "corpus.txt"
    destination.symlink_to(target)
    source = tmp_path / "source.txt"
    source.write_bytes(b"Updated corpus")

    # Holding the lock on destination.parent must block export_corpus even when destination is a symlink.
    with studio._lock_corpus_publication(link_dir):
        with pytest.raises(BlockingIOError, match="Another corpus update is active"):
            studio.export_corpus(
                (source,), destination, Event(), pdf_cache=tmp_path / "cache", progress=lambda _: None,
            )

    # Holding the lock on the symlink target's directory does not conflict with replacing the link in link_dir.
    with studio._lock_corpus_publication(real_dir):
        studio.export_corpus(
            (source,), destination, Event(), pdf_cache=tmp_path / "cache", progress=lambda _: None,
        )

    assert not destination.is_symlink()
    assert destination.read_bytes() == b"Updated corpus"
    assert target.read_bytes() == b"Original target"


def test_file_corpus_prepare_fsyncs_before_linking_pdf_cache(tmp_path, monkeypatch):
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    pdf_path = tmp_path / "sample.pdf"
    pdf = PdfWriter()
    page = pdf.add_blank_page(width=200, height=200)
    font = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica"),
    })
    page[NameObject("/Resources")] = DictionaryObject({NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})})
    stream = DecodedStreamObject()
    stream.set_data(b"BT /F1 12 Tf 10 100 Td (Cached PDF text) Tj ET")
    page.replace_contents(stream)
    pdf.write(pdf_path)
    pdf.close()

    cache_dir = tmp_path / "pdf-cache"
    events: list[str] = []
    real_fsync = os.fsync
    real_link = os.link

    def tracked_fsync(fd):
        events.append("fsync")
        return real_fsync(fd)

    def tracked_link(src, dst):
        events.append("link")
        return real_link(src, dst)

    monkeypatch.setattr(studio.os, "fsync", tracked_fsync)
    monkeypatch.setattr(studio.os, "link", tracked_link)
    with closing(studio._FileCorpus((pdf_path,), Event(), pdf_cache=cache_dir)) as corpus:
        assert corpus.read(corpus.size) == b"Cached PDF text\n"
    assert events == ["fsync", "link"]


def test_downsample_chart_series_preserves_endpoints_extrema_and_gaps():
    from fp64_moe.studio_ui import _downsample_chart_series

    dense = [float(i % 10) for i in range(1000)]
    dense[0] = 42.0
    dense[512] = -99.0
    dense[777] = 123.0
    dense[-1] = -7.0
    sampled = _downsample_chart_series(dense, 50)
    assert sampled[0] == (0, 42.0)
    assert sampled[-1] == (999, -7.0)
    assert (512, -99.0) in sampled
    assert (777, 123.0) in sampled
    assert len(sampled) <= 102

    sparse = [None, None, 2.0, None, None, None, 1.5, None, None, None]
    sampled_sparse = _downsample_chart_series(sparse, 2)
    assert sampled_sparse == [(0, None), (2, 2.0), (3, None), (6, 1.5), (7, None)]


def _build_studio_window(tmp_path, monkeypatch, *, preferences_path: Path | None = None):
    """Create a withdrawn TrainingWindow for headless UI tests, skipping if Tk has no display."""
    import tkinter as tk
    from fp64_moe import studio_ui

    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"Tk display unavailable: {exc}")
    root.withdraw()
    pref_file = preferences_path or (tmp_path / "home" / ".fp64-moe" / "studio-settings.json")
    monkeypatch.setattr(studio_ui, "_preferences_path", lambda: pref_file)
    window = studio_ui.TrainingWindow(root, output_dir=tmp_path / "checkpoints", settings_dir=pref_file.parent)
    return studio_ui, root, window


def test_draw_chart_offsets_legends_and_caches_redraws(tmp_path, monkeypatch):
    studio_ui, root, window = _build_studio_window(tmp_path, monkeypatch)
    try:
        root.update_idletasks()
        # Verify multi-series legend items have distinct vertical positions.
        studio_ui.TrainingWindow._draw_chart(
            window.loss_chart,
            [("Train", [1.0, 0.8], studio_ui.COLORS["blue"]),
             ("Validation", [1.2, 0.9], studio_ui.COLORS["red"])],
            value_label="cross-entropy",
        )
        legend_y = {}
        for item in window.loss_chart.find_all():
            if window.loss_chart.type(item) == "text":
                text = window.loss_chart.itemcget(item, "text")
                if text in {"Train", "Validation"}:
                    legend_y[text] = window.loss_chart.coords(item)[1]
        assert legend_y == {"Train": 7.0, "Validation": 19.0}

        # Verify _draw_training_graphs caches by (run_id, len(history), width, height).
        draw_calls = 0
        original_draw = studio_ui.TrainingWindow._draw_chart

        def counted_draw(*args, **kwargs):
            nonlocal draw_calls
            draw_calls += 1
            return original_draw(*args, **kwargs)

        monkeypatch.setattr(window, "_draw_chart", counted_draw)
        window._chart_cache_keys.clear()
        history = [{"step": 1, "loss": 1.0, "validation": None, "tokens_per_second": 50.0}]
        window._draw_training_graphs(history, run_id="run-1")
        assert draw_calls == 2

        # Cache hits must return early without iterating history to build O(N) series lists.
        class NoIterList(list):
            def __iter__(self):
                raise AssertionError("history should not be iterated on chart cache hit")

        window._draw_training_graphs(NoIterList(history), run_id="run-1")
        assert draw_calls == 2
        history.append({"step": 2, "loss": 0.9, "validation": 1.1, "tokens_per_second": 55.0})
        window._draw_training_graphs(history, run_id="run-1")
        assert draw_calls == 4
    finally:
        window._close()


def test_save_preferences_resolves_symlinks_and_skips_double_write(tmp_path, monkeypatch):
    if os.name == "nt":
        pytest.skip("POSIX symlink home test")
    real_home = tmp_path / "real_home"
    link_home = tmp_path / "link_home"
    real_home.mkdir()
    link_home.symlink_to(real_home)
    pref_via_symlink = link_home / ".fp64-moe" / "studio-settings.json"

    studio_ui, root, window = _build_studio_window(tmp_path, monkeypatch, preferences_path=pref_via_symlink)
    try:
        writes: list[Path] = []
        real_write = studio_ui._atomic_write_json

        def tracked_write(target: Path, payload: dict) -> None:
            writes.append(target)
            real_write(target, payload)

        monkeypatch.setattr(studio_ui, "_atomic_write_json", tracked_write)
        window._save_preferences()
        assert len(writes) == 1
        saved = studio_ui._load_preferences(pref_via_symlink)
        assert "settings_dir" not in saved
        assert not list(pref_via_symlink.parent.glob("*.tmp"))
    finally:
        window._close()


def test_studio_ui_generate_queue_labels_validation_and_scroll_scope(tmp_path, monkeypatch):
    import tkinter as tk
    from types import SimpleNamespace

    studio_ui, root, window = _build_studio_window(tmp_path, monkeypatch)
    try:
        # 1. Checkpoint directory label bindings and "stopping" status guard.
        monkeypatch.setattr(window.trainer, "snapshot", lambda: {
            "id": "r1", "status": "stopping", "settings": {"steps": 1}, "history": [],
            "elapsed": 0.1, "active_stage": None, "input_progress": None,
            "scanned_bytes": 0, "stage_seconds": {}, "checkpoint": None, "error": None,
        })
        infos: list[tuple[str, str]] = []
        monkeypatch.setattr(studio_ui.messagebox, "showinfo", lambda title, msg, **_kw: infos.append((title, msg)))
        window._choose_checkpoint_dir()
        assert infos and infos[-1][0] == "Training in progress"

        new_dir = str(tmp_path / "updated_checkpoints")
        window.checkpoint_dir.set(new_dir)
        assert window.footer_checkpoint_label.cget("text") == new_dir

        # 2. _model_size_changed reports actual ValueError details.
        custom_label = next(label for label, (preset, _) in window.model_sizes.items() if preset == "custom")
        window.model_size.set(custom_label)
        window.custom_hidden_dim.set("33")
        window._model_size_changed()
        assert "head_dim must be even" in window.model_detail.get()

        # 3. _scroll_training_page ignores Toplevel popups and delta=0 swipes.
        popup = tk.Toplevel(root)
        popup.withdraw()
        scrolled: list[tuple[int, str]] = []
        monkeypatch.setattr(window.training_canvas, "yview_scroll", lambda n, what: scrolled.append((n, what)))
        assert window._scroll_training_page(SimpleNamespace(widget=popup, delta=120, num=None)) is None
        assert window._scroll_training_page(SimpleNamespace(widget=window.training_canvas, delta=0, num=None)) is None
        assert scrolled == []
        assert window._scroll_training_page(SimpleNamespace(widget=window.training_canvas, delta=-120, num=None)) == "break"
        assert scrolled == [(1, "units")]
        popup.destroy()

        # 4. _generate posts via queue without calling root.after from the worker thread,
        #    and only enables generate_button when a checkpoint exists and no run is active.
        monkeypatch.setattr(window.trainer, "snapshot", lambda: {
            "id": "r1", "status": "complete", "settings": {"steps": 1}, "history": [],
            "elapsed": 0.2, "active_stage": None, "input_progress": None,
            "scanned_bytes": 0, "stage_seconds": {}, "checkpoint": str(tmp_path / "ckpt"), "error": None,
        })
        monkeypatch.setattr(window.trainer, "generate", lambda _req: {"text": "generated output"})
        orig_after = root.after
        monkeypatch.setattr(root, "after", lambda *_args, **_kwargs: "noop-job")
        window.prompt.set("Hello")
        window._generate()
        # Wait for the generation worker to enqueue its result, then drain on the main thread.
        item = window._generation_queue.get(timeout=5)
        window._generation_queue.put(item)
        window._drain_generation_queue()
        assert window.generated.get("1.0", "end-1c") == "generated output"
        assert str(window.generate_button.cget("state")) == "normal"

        # If a new training run is active when generation finishes, button stays disabled.
        monkeypatch.setattr(window.trainer, "snapshot", lambda: {
            "id": "r2", "status": "training", "settings": {"steps": 1}, "history": [],
            "elapsed": 0.1, "active_stage": None, "input_progress": None,
            "scanned_bytes": 0, "stage_seconds": {}, "checkpoint": str(tmp_path / "ckpt"), "error": None,
        })
        window._generation_queue.put(("r2", "ok", "stale"))
        window._drain_generation_queue()
        assert str(window.generate_button.cget("state")) == "disabled"
        monkeypatch.setattr(root, "after", orig_after)
    finally:
        window._close()


def test_validation_loop_stops_on_cancel_and_skips_partial_result(tmp_path, monkeypatch):
    trainer = studio.TrainingStudio(tmp_path / "checkpoints")
    original_ce = studio.cross_entropy_loss
    val_calls = 0

    def cancelling_ce(*args, **kwargs):
        nonlocal val_calls
        val_calls += 1
        if val_calls == 1:
            trainer.stop(trainer.run.id)
        return original_ce(*args, **kwargs)

    monkeypatch.setattr(studio, "cross_entropy_loss", cancelling_ce)
    settings = studio.TrainingSettings(
        text="Validation cancellation test text. " * 30,
        context=8,
        steps=3,
        validation_interval=1,
    )
    trainer.start(settings)
    trainer.worker.join(timeout=10)
    run = trainer.snapshot()
    assert run is not None
    assert run["status"] == "cancelled", run["error"]
    assert run["settings"]["validation_windows"] > 1
    assert val_calls == 1
    assert len(run["history"]) == 1
    assert run["history"][0]["validation"] is None


def test_snapshot_since_step_and_serve_pipes(tmp_path, monkeypatch):
    import json

    trainer = studio.TrainingStudio(tmp_path / "checkpoints")
    trainer.start(studio.TrainingSettings(text="Training sample. " * 30, context=8, steps=4))
    trainer.worker.join(timeout=10)

    full = trainer.snapshot()
    assert full is not None
    assert [entry["step"] for entry in full["history"]] == [1, 2, 3, 4]
    assert [entry["step"] for entry in trainer.snapshot(since_step=0)["history"]] == [1, 2, 3, 4]
    assert [entry["step"] for entry in trainer.snapshot(since_step=2)["history"]] == [3, 4]
    assert trainer.snapshot(since_step=4)["history"] == []
    assert trainer.snapshot(since_step=99)["history"] == []
    with pytest.raises(TypeError):
        trainer.snapshot(since_step=True)  # type: ignore[arg-type]

    # Verify serve_pipes supports optional since_step and rejects invalid payloads.
    pipe_studio = studio.TrainingStudio(tmp_path / "pipe_checkpoints")
    pipe_studio.start(studio.TrainingSettings(text="Training sample. " * 30, context=8, steps=4))
    pipe_studio.worker.join(timeout=10)

    monkeypatch.setattr(studio, "TrainingStudio", lambda _out: pipe_studio)
    requests = "\n".join([
        json.dumps({"id": 1, "command": "snapshot"}),
        json.dumps({"id": 2, "command": "snapshot", "payload": {"since_step": 2}}),
        json.dumps({"id": 3, "command": "snapshot", "payload": {"since_step": 4}}),
        json.dumps({"id": 4, "command": "snapshot", "payload": {"since_step": "bad"}}),
    ]) + "\n"
    stdout = io.StringIO()
    monkeypatch.setattr(sys, "stdin", io.StringIO(requests))
    monkeypatch.setattr(sys, "stdout", stdout)
    studio.serve_pipes(tmp_path / "pipe_checkpoints")

    responses = [json.loads(line) for line in stdout.getvalue().splitlines()]
    assert [entry["step"] for entry in responses[0]["result"]["history"]] == [1, 2, 3, 4]
    assert [entry["step"] for entry in responses[1]["result"]["history"]] == [3, 4]
    assert responses[2]["result"]["history"] == []
    assert "error" in responses[3]


def test_ocr_pdf_bounds_inflight_and_completed_pages(monkeypatch):
    from threading import Lock, Thread
    from fp64_moe import input_conversion

    monkeypatch.setattr(input_conversion, "_tool", lambda names, *_args: names[0])
    monkeypatch.setattr(input_conversion.os, "cpu_count", lambda: 4)

    lock = Lock()
    started_pages: list[int] = []
    completed_ocr: set[int] = set()
    release_page1 = Event()
    buffer_filled = Event()

    def fake_run(command: list[str], cancel: Event, _workspace: Path, *, env=None) -> bool:
        del env
        if command[0] == "pdftoppm":
            page = int(command[command.index("-f") + 1])
            with lock:
                started_pages.append(page)
            if page == 1:
                release_page1.wait(timeout=5)
            return not cancel.is_set()
        if command[0] == "tesseract":
            image_path = Path(command[1])
            page = int(image_path.stem.split("-")[1])
            image_path.with_suffix(".txt").write_text(f"page-{page}", encoding="utf-8")
            with lock:
                completed_ocr.add(page)
                if len(completed_ocr) >= 7:
                    buffer_filled.set()
            return True
        raise AssertionError(f"Unexpected command: {command}")

    monkeypatch.setattr(input_conversion, "_run", fake_run)

    results: list[str] = []
    errors: list[BaseException] = []
    cancel = Event()

    def consume() -> None:
        try:
            results.extend(input_conversion.ocr_pdf(io.BytesIO(b"%PDF-dummy"), pages=20, cancel=cancel))
        except BaseException as exc:  # pragma: no cover - re-raised below
            errors.append(exc)

    worker = Thread(target=consume, daemon=True)
    worker.start()
    try:
        # Wait until pages 2..8 complete while page 1 is stalled (total 8 == workers * 2).
        assert buffer_filled.wait(timeout=5)
        # Allow a couple of poll cycles to verify page 9+ is NOT submitted while page 1 stalls.
        release_page1.wait(timeout=0.25)
        with lock:
            assert len(started_pages) <= 8
            assert max(started_pages) <= 8
    finally:
        release_page1.set()
        worker.join(timeout=5)

    assert not worker.is_alive()
    assert not errors
    assert results == [f"page-{i}" for i in range(1, 21)]


def test_pdf_scan_cache_hits_after_close_with_matching_ctime(tmp_path):
    import json
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    pdf_path = tmp_path / "cached.pdf"
    pdf = PdfWriter()
    page = pdf.add_blank_page(width=200, height=200)
    font = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica"),
    })
    page[NameObject("/Resources")] = DictionaryObject({NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})})
    stream = DecodedStreamObject()
    stream.set_data(b"BT /F1 12 Tf 10 100 Td (Cached scan line. " + b"A" * 120 + b") Tj ET")
    page.replace_contents(stream)
    pdf.write(pdf_path)
    pdf.close()

    cache_dir = tmp_path / "pdf-cache"
    with closing(studio._FileCorpus((pdf_path,), Event(), pdf_cache=cache_dir)) as corpus:
        assert corpus.scan_cache_path is not None
        extracted_cache = corpus.files[0][0]
        scan_cache = corpus.scan_cache_path
        corpus.save_scan_split(split=20, window=8)

    meta = json.loads(scan_cache.read_text(encoding="utf-8"))
    assert meta["ctime_ns"] == extracted_cache.stat().st_ctime_ns

    with closing(studio._FileCorpus((pdf_path,), Event(), pdf_cache=cache_dir)) as corpus2:
        assert corpus2.cached_scan_split(8) == 20


@pytest.mark.skipif(os.name == "nt", reason="POSIX symlinks and directory publication lock")
def test_export_corpus_append_symlink_locks_target_and_link_parents(tmp_path):
    real_dir = tmp_path / "real_dir"
    link_dir = tmp_path / "link_dir"
    real_dir.mkdir()
    link_dir.mkdir()
    target = real_dir / "target.txt"
    target.write_bytes(b"Original")
    destination = link_dir / "corpus.txt"
    destination.symlink_to(target)
    source = tmp_path / "source.txt"
    source.write_bytes(b"Appended")

    # Appending through a symlink must coordinate on both target.parent and destination.parent.
    for locked_dir in (real_dir, link_dir):
        with studio._lock_corpus_publication(locked_dir):
            with pytest.raises(BlockingIOError, match="Another corpus update is active"):
                studio.export_corpus(
                    (source,), destination, Event(), pdf_cache=tmp_path / "cache",
                    progress=lambda _: None, append=True,
                )

    studio.export_corpus(
        (source,), destination, Event(), pdf_cache=tmp_path / "cache",
        progress=lambda _: None, append=True,
    )
    assert target.read_bytes() == b"Original\nAppended"


def test_file_corpus_lru_fd_cache_bounds_open_handles(tmp_path):
    files = []
    for i in range(40):
        path = tmp_path / f"f{i:02d}.txt"
        path.write_bytes(f"file-{i:02d}".encode("ascii"))
        files.append(path)

    corpus = studio._FileCorpus(tuple(files), Event())
    opened_handles = []
    try:
        for i in range(40):
            corpus.seek(corpus.starts[i])
            assert corpus.read(7) == f"file-{i:02d}".encode("ascii")
            assert len(corpus._open_files) <= corpus._max_open_files
            opened_handles.append(corpus._open_files[i])
        assert len(corpus._open_files) == 32
    finally:
        corpus.close()
    assert len(corpus._open_files) == 0
    assert all(handle.closed for handle in opened_handles)


def test_serve_pipes_handles_snapshot_and_stop_while_generate_runs(tmp_path, monkeypatch):
    import json
    from queue import Queue
    from threading import Thread

    pipe_studio = studio.TrainingStudio(tmp_path / "pipe_checkpoints")
    started = Event()
    release_train = Event()

    def slow_fit(run, settings, data, size):
        started.set()
        release_train.wait(timeout=5)
        return None

    monkeypatch.setattr(pipe_studio, "_fit", slow_fit)
    run_id = pipe_studio.start(studio.TrainingSettings(text="Training sample. " * 30, context=8, steps=2))["id"]
    assert started.wait(timeout=5)

    generate_entered = Event()
    allow_generate = Event()

    def slow_generate(request):
        generate_entered.set()
        allow_generate.wait(timeout=5)
        return {"text": f"generated:{request.prompt}"}

    monkeypatch.setattr(pipe_studio, "generate", slow_generate)
    monkeypatch.setattr(studio, "TrainingStudio", lambda _out: pipe_studio)

    stdin_lines: Queue[str | None] = Queue()
    stdout_responses: Queue[dict] = Queue()

    class PipeStdin:
        def __iter__(self):
            while True:
                line = stdin_lines.get()
                if line is None:
                    return
                yield line

    class PipeStdout:
        def __init__(self) -> None:
            self._buf = ""

        def write(self, data: str) -> int:
            self._buf += data
            while "\n" in self._buf:
                line, self._buf = self._buf.split("\n", 1)
                if line:
                    stdout_responses.put(json.loads(line))
            return len(data)

        def flush(self) -> None:
            pass

    monkeypatch.setattr(sys, "stdin", PipeStdin())
    monkeypatch.setattr(sys, "stdout", PipeStdout())

    server = Thread(target=studio.serve_pipes, args=(tmp_path / "pipe_checkpoints",), daemon=True)
    server.start()
    try:
        stdin_lines.put(json.dumps({"id": "gen-1", "command": "generate", "payload": {"run_id": run_id, "prompt": "hi"}}) + "\n")
        assert generate_entered.wait(timeout=5)

        # While generate is blocked, snapshot and stop must still execute and respond immediately.
        stdin_lines.put(json.dumps({"id": "snap-1", "command": "snapshot"}) + "\n")
        stdin_lines.put(json.dumps({"id": "stop-1", "command": "stop", "payload": {"run_id": run_id}}) + "\n")

        immediate = [stdout_responses.get(timeout=5), stdout_responses.get(timeout=5)]
        by_id = {resp["id"]: resp for resp in immediate}
        assert set(by_id) == {"snap-1", "stop-1"}
        assert by_id["snap-1"]["result"]["id"] == run_id
        assert by_id["stop-1"]["result"] is None

        allow_generate.set()
        gen_resp = stdout_responses.get(timeout=5)
        assert gen_resp == {"id": "gen-1", "result": {"text": "generated:hi"}}
    finally:
        allow_generate.set()
        release_train.set()
        stdin_lines.put(None)
        server.join(timeout=5)
    assert not server.is_alive()


def test_studio_ui_qa_poll_zero_total_custom_settings_paste_stash_and_empty_dirs(tmp_path, monkeypatch):
    import tkinter as tk
    from queue import SimpleQueue

    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"Tk display unavailable: {exc}")
    root.withdraw()

    from fp64_moe import studio_ui

    pref_file = tmp_path / "home" / ".fp64-moe" / "studio-settings.json"
    studio_ui._atomic_write_json(pref_file, {"settings_dir": "   ", "checkpoint_dir": ""})
    monkeypatch.setattr(studio_ui, "_preferences_path", lambda: pref_file)

    window = studio_ui.TrainingWindow(root, output_dir=None, settings_dir=None)
    try:
        # 1. Empty/whitespace-only saved_settings_dir & checkpoint_dir fall back to ~/.fp64-moe.
        assert window.settings_dir == pref_file.parent.resolve()
        assert window.trainer.output_dir == (pref_file.parent / "checkpoints").resolve()

        # 2. _settings() does not cast custom fields when preset != "custom".
        practice_label = next(label for label, (preset, _) in window.model_sizes.items() if preset == "practice")
        window.model_size.set(practice_label)
        window.custom_hidden_dim.set("")
        window.custom_layers.set("not-an-int")
        parsed = window._settings()
        assert parsed.preset == "practice"
        assert parsed.custom_hidden_dim == 128

        # 3. Pasted text is preserved when toggling to sample mode and back to custom mode.
        window.source.set("custom")
        window._source_changed()
        window.data_text.delete("1.0", "end")
        window.data_text.insert("1.0", "User pasted corpus text")
        window.source.set("sample")
        window._source_changed()
        assert "Twin Point" in window.data_text.get("1.0", "end-1c") or window.data_text.get("1.0", "end-1c") != "User pasted corpus text"
        window.source.set("custom")
        window._source_changed()
        assert window.data_text.get("1.0", "end-1c") == "User pasted corpus text"

        # 4. _qa_poll guards total == 0 and coalesces bursts of progress updates per tick.
        window.qa_cancel = Event()
        progress_calls: list[float] = []
        orig_configure = window.qa_progress.configure
        monkeypatch.setattr(
            window.qa_progress,
            "configure",
            lambda **kw: (progress_calls.append(kw["value"]) if "value" in kw else None, orig_configure(**kw)),
        )
        orig_after = root.after
        monkeypatch.setattr(root, "after", lambda *_args, **_kwargs: "noop")
        queue: SimpleQueue = SimpleQueue()
        queue.put(("progress", (0, 0)))
        queue.put(("progress", (0, 0)))
        queue.put(("progress", (0, 0)))
        window._qa_poll(queue)
        assert progress_calls == [0.0]
        monkeypatch.setattr(root, "after", orig_after)

        # 5. _choose_settings_dir writes preferences once (no double write via variable trace).
        root.update()
        new_settings_dir = tmp_path / "new_settings"
        new_settings_dir.mkdir()
        monkeypatch.setattr(studio_ui.filedialog, "askdirectory", lambda **_kw: str(new_settings_dir))
        writes: list[Path] = []
        real_write = studio_ui._atomic_write_json
        monkeypatch.setattr(studio_ui, "_atomic_write_json", lambda p, d: (writes.append(p), real_write(p, d)))
        window._choose_settings_dir()
        assert window._preference_save_job is None
        root.update()
        assert len(writes) == 2  # target settings file + default pointer file, not repeated after 300ms
        assert window._preference_save_job is None

        # 6. _refresh uses incremental snapshot(since_step=...) and skips redundant widget work when idle.
        since_steps: list[int | None] = []
        fake_run = {
            "id": "run-inc", "status": "complete", "settings": {"steps": 2},
            "history": [
                {"step": 1, "loss": 1.5, "validation": None, "tokens_per_second": 40.0},
                {"step": 2, "loss": 1.2, "validation": None, "tokens_per_second": 45.0},
            ],
            "elapsed": 0.4, "active_stage": None, "input_progress": None,
            "scanned_bytes": 0, "stage_seconds": {"train": 0.3}, "checkpoint": None, "error": None,
        }

        def fake_snapshot(since_step=None):
            since_steps.append(since_step)
            if since_step is None or since_step <= 0:
                return dict(fake_run, history=list(fake_run["history"]))
            return dict(fake_run, history=[e for e in fake_run["history"] if e["step"] > since_step])

        monkeypatch.setattr(window.trainer, "snapshot", fake_snapshot)
        log_calls = 0
        orig_update_log = window._update_log

        def tracked_update_log(history):
            nonlocal log_calls
            log_calls += 1
            return orig_update_log(history)

        monkeypatch.setattr(window, "_update_log", tracked_update_log)
        orig_after = root.after
        monkeypatch.setattr(root, "after", lambda *_args, **_kwargs: "noop")
        window._refresh()
        assert log_calls == 1
        window._refresh()
        assert since_steps[-1] == 2
        assert log_calls == 1  # idle second refresh did not re-render log/widgets
        monkeypatch.setattr(root, "after", orig_after)
    finally:
        window._close()


def test_studio_ui_cli_settings_dir_does_not_overwrite_pointer_and_stop_button_states(tmp_path, monkeypatch) -> None:
    import json
    import tkinter as tk

    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"Tk display unavailable: {exc}")
    root.withdraw()

    from fp64_moe import studio_ui

    pref_file = tmp_path / "home" / ".fp64-moe" / "studio-settings.json"
    saved_dir = tmp_path / "saved_settings"
    cli_dir = tmp_path / "cli_settings"
    studio_ui._atomic_write_json(pref_file, {"settings_dir": str(saved_dir)})
    monkeypatch.setattr(studio_ui, "_preferences_path", lambda: pref_file)

    window = studio_ui.TrainingWindow(root, output_dir=None, settings_dir=cli_dir)
    try:
        assert window.settings_dir == cli_dir.resolve()
        window._save_preferences()
        assert (cli_dir / "studio-settings.json").is_file()
        assert json.loads(pref_file.read_text(encoding="utf-8"))["settings_dir"] == str(saved_dir)

        # Sample mode disables data_text; custom mode re-enables it.
        window.source.set("sample")
        window._source_changed()
        assert str(window.data_text.cget("state")) == "disabled"
        window.source.set("custom")
        window._source_changed()
        assert str(window.data_text.cget("state")) == "normal"

        # Invalid numeric field surfaces a clear field-level error.
        window.steps.set("abc")
        with pytest.raises(ValueError, match="Steps must be a whole number"):
            window._settings()
        window.steps.set("60")

        # stop_button is only enabled in preparing/training, disabled in stopping/saving.
        orig_after = root.after
        monkeypatch.setattr(root, "after", lambda *_args, **_kwargs: "noop")
        for status, expected_state in (
            ("preparing", "normal"),
            ("training", "normal"),
            ("stopping", "disabled"),
            ("saving", "disabled"),
        ):
            fake_run = {
                "id": f"run-{status}", "status": status, "settings": {"steps": 10},
                "history": [], "elapsed": 0.1, "active_stage": None, "input_progress": None,
                "scanned_bytes": 0, "stage_seconds": {}, "checkpoint": None, "error": None,
            }
            monkeypatch.setattr(window.trainer, "snapshot", lambda since_step=None, r=fake_run: dict(r))
            window._refresh()
            assert str(window.stop_button.cget("state")) == expected_state
        monkeypatch.setattr(root, "after", orig_after)
    finally:
        window._close()


def test_file_corpus_prepare_cleans_all_temp_files_and_studio_caches_generate_model(tmp_path, monkeypatch) -> None:
    import os
    from contextlib import closing
    from threading import Event
    from fp64_moe import studio

    pdf_a = tmp_path / "a.pdf"
    pdf_b = tmp_path / "b.pdf"
    pdf_a.write_bytes(b"%PDF-1.4\nA\n")
    pdf_b.write_bytes(b"%PDF-1.4\nB\n")
    cache_dir = tmp_path / "pdf-cache"

    monkeypatch.setattr(studio, "extract_text", lambda path, _src, out, _cancel: out.write(path.stem.encode("utf-8")))
    real_link = os.link

    def flaky_link(src: Path, dst: Path) -> None:
        if "b" in Path(src).read_text(encoding="utf-8"):
            raise OSError("simulated link failure")
        real_link(src, dst)

    monkeypatch.setattr(os, "link", flaky_link)
    with closing(studio._FileCorpus((pdf_a, pdf_b), Event(), pdf_cache=cache_dir)) as corpus:
        assert len(corpus.files) == 2
        # While corpus is open, temp file for pdf_b still exists; pdf_a was linked and unlinked.
        leftovers = [p for p in cache_dir.iterdir() if p.name.startswith("tmp")]
        assert len(leftovers) == 1
    # After __exit__ closes, ALL temporary files must be cleaned up.
    assert [p for p in cache_dir.iterdir() if p.name.startswith("tmp")] == []

    # TrainingStudio.generate() caches the loaded model until checkpoint/run changes.
    trainer = studio.TrainingStudio(tmp_path / "out")
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "weights_fp64.npz").write_bytes(b"weights")
    trainer.run = studio.Run(id="r1", summary={}, status="complete", checkpoint=ckpt)

    load_calls = 0

    class DummyModel:
        class config:
            tokenizer = "byte"
            vocab_size = 260
            max_seq_len = 128

    monkeypatch.setattr(
        studio.FP64MoETransformer,
        "load_checkpoint",
        staticmethod(lambda _p: (_ for _ in ()).throw(AssertionError("unexpected")) if False else DummyModel()),
    )

    def counting_load(_p):
        nonlocal load_calls
        load_calls += 1
        return DummyModel()

    monkeypatch.setattr(studio.FP64MoETransformer, "load_checkpoint", staticmethod(counting_load))
    monkeypatch.setattr(studio, "autoregressive_generate", lambda _m, prompt, **_kw: (prompt + [65], None))

    req = studio.SampleRequest(run_id="r1", prompt="hi")
    trainer.generate(req)
    trainer.generate(req)
    assert load_calls == 1

    # Touching weights invalidates the cached stat signature.
    (ckpt / "weights_fp64.npz").write_bytes(b"weights-updated")
    trainer.generate(req)
    assert load_calls == 2


def test_decode_corpus_preview_and_unpack_corpus_tp4_and_ita2(tmp_path):
    source = tmp_path / "source.txt"
    source.write_text("mi toki pona.\nsina lukin e telo.\n", encoding="utf-8")

    tp4_path = tmp_path / "corpus.tp4"
    studio.export_corpus(
        (source,), tp4_path, Event(), pdf_cache=tmp_path / "cache",
        progress=lambda _: None, tokenizer_name="toki-pona",
    )
    preview, truncated = studio.decode_corpus_preview(tp4_path)
    assert not truncated
    assert preview == "mi toki pona.\nsina lukin e telo.\n"

    short_preview, short_truncated = studio.decode_corpus_preview(tp4_path, max_bytes=10)
    assert short_truncated
    assert short_preview == "mi toki po"

    unpacked_tp4 = tmp_path / "unpacked_tp4.txt"
    written = studio.unpack_corpus(tp4_path, unpacked_tp4, Event())
    assert written == len(preview.encode("utf-8"))
    assert unpacked_tp4.read_text(encoding="utf-8") == preview

    ita2_src = tmp_path / "ita2_src.txt"
    ita2_src.write_text("HELLO 123.\n", encoding="utf-8")
    ita2_path = tmp_path / "corpus.ita2"
    studio.export_corpus(
        (ita2_src,), ita2_path, Event(), pdf_cache=tmp_path / "cache",
        progress=lambda _: None, tokenizer_name="ita2",
    )
    ita2_preview, ita2_trunc = studio.decode_corpus_preview(ita2_path)
    assert not ita2_trunc
    assert "HELLO 123." in ita2_preview

    unpacked_ita2 = tmp_path / "unpacked_ita2.txt"
    studio.unpack_corpus(ita2_path, unpacked_ita2, Event())
    assert unpacked_ita2.read_text(encoding="utf-8") == ita2_preview

    with pytest.raises(ValueError, match="different from the source"):
        studio.unpack_corpus(tp4_path, tp4_path, Event())


def test_studio_torch_training_and_speculative_benchmark(tmp_path):
    pytest.importorskip("torch")

    trainer = studio.TrainingStudio(tmp_path / "checkpoints")
    # Torch resident training rejects non-fp32 precision cleanly.
    trainer.start(studio.TrainingSettings(
        text="Training sample. " * 30, context=8, steps=1, precision="fp64", training_backend="torch",
    ))
    trainer.worker.join(timeout=10)
    failed = trainer.snapshot()
    assert failed["status"] == "failed"
    assert "fp32" in (failed["error"] or "")

    # FP32 resident PyTorch CPU training runs and logs MoE diagnostics.
    trainer.start(studio.TrainingSettings(
        text="Training sample. " * 30, context=8, steps=2, precision="fp32",
        training_backend="torch", torch_device="cpu",
    ))
    trainer.worker.join(timeout=20)
    run = trainer.snapshot()
    assert run["status"] == "complete", run["error"]
    assert run["settings"]["active_training_backend"] == "torch"
    assert len(run["history"]) == 2
    assert "aux_loss" in run["history"][0]
    assert "grad_norm" in run["history"][0]

    # Speculative benchmark helper compares speculative vs autoregressive on the trained checkpoint.
    report = studio.run_speculative_benchmark(
        target_ckpt=run["checkpoint"],
        prompt="Training",
        max_tokens=8,
        draft_steps=2,
        temperature=0.0,
    )
    assert report["exact_greedy_match"] is True
    assert report["speculative"]["generated_tokens"] > 0
    assert report["autoregressive"]["generated_tokens"] == report["speculative"]["generated_tokens"]


def test_studio_ui_new_tabs_backend_reload_speculative_and_server(tmp_path, monkeypatch):
    import socket
    import time
    import urllib.request
    import json
    from types import SimpleNamespace

    studio_ui, root, window = _build_studio_window(tmp_path, monkeypatch)
    try:
        # 1. Verify System tab live hardware vars and reload_backend toggle.
        assert window.sys_native_var.get()
        assert window.header_backend_var.get()
        monkeypatch.setenv("FP64_MOE_DISABLE_NATIVE", "0")
        window.force_fallback_var.set(True)
        window._apply_backend_config()
        assert window._hw["force_fallback"] is True
        assert window.sys_native_var.get() == "NumPy fallback"
        window.force_fallback_var.set(False)
        window._apply_backend_config()

        # 2. Training log includes aux_loss and grad_norm when available, and precision guidance updates.
        window.precision.set("int4")
        window._model_size_changed()
        assert "INT4 packs 2 signed nibbles/byte" in window.model_detail.get()
        window.training_backend.set("torch")
        window.precision.set("fp64")
        window._model_size_changed()
        assert "requires Precision set to fp32" in window.model_detail.get()
        window.training_backend.set("auto")

        window._update_log([
            {"step": 1, "loss": 5.1, "aux_loss": 0.02, "grad_norm": 1.5, "validation": 5.2, "tokens_per_second": 50.0}
        ])
        log_text = window.log.get("1.0", "end-1c")
        assert "aux 0.0200" in log_text
        assert "gnorm 1.50" in log_text

        # 3. Scroll routing works for Speculative & Serve and System tabs too.
        spec_scrolled = []
        monkeypatch.setattr(window.speculative_canvas, "yview_scroll", lambda n, w: spec_scrolled.append((n, w)))
        window.tabs.select(window.speculative_tab)
        assert window._scroll_training_page(SimpleNamespace(widget=window.speculative_canvas, delta=-120, num=None)) == "break"
        assert spec_scrolled == [(1, "units")]

        # 4. Speculative tokenizer switcher updates default prompt automatically.
        window.spec_tokenizer.set("toki-pona")
        assert window.spec_prompt.get() == studio_ui.TOKI_PONA_PROMPT
        window.spec_tokenizer.set("byte")
        assert window.spec_prompt.get() == "FP64 precision enables exact MoE routing:"

        # 5. External checkpoint generation works independently of an active training run.
        target, draft = studio.load_studio_models(preset="tiny", precision="fp64", tokenizer="byte")
        target_dir = target.save_checkpoint(tmp_path / "saved_target")
        draft_dir = draft.save_checkpoint(tmp_path / "saved_draft")
        window.gen_checkpoint.set(str(target_dir))
        window.gen_draft_checkpoint.set(str(draft_dir))
        window.gen_use_speculative.set(True)
        window.gen_max_tokens.set("6")
        window.gen_temperature.set("0.0")
        window.gen_draft_steps.set("2")
        window.prompt.set("Hello")
        window._update_generate_button()
        assert str(window.generate_button.cget("state")) == "normal"
        orig_after = root.after
        monkeypatch.setattr(root, "after", lambda *_args, **_kwargs: "noop")
        window._generate()
        item = window._generation_queue.get(timeout=10)
        window._generation_queue.put(item)
        window._drain_generation_queue()
        assert item[0] == "__external__" and item[1] == "ok"
        assert "Speculative" in window.generation_stats.get()
        monkeypatch.setattr(root, "after", orig_after)

        # 6. Local API Server starts, serves /health, updates metrics, and stops cleanly.
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        window.spec_source_mode.set("checkpoint")
        window.spec_target_ckpt.set(str(target_dir))
        window.spec_draft_ckpt.set(str(draft_dir))
        window.srv_host.set("127.0.0.1")
        window.srv_port.set(str(port))
        window._server_start()
        assert window._uvicorn_server is not None
        deadline = time.monotonic() + 10.0
        health_payload = None
        while time.monotonic() < deadline:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1.0) as resp:
                    health_payload = json.loads(resp.read().decode("utf-8"))
                    break
            except OSError:
                time.sleep(0.05)
        assert health_payload is not None
        assert health_payload["status"] == "ok"
        window._server_refresh_metrics()
        assert "Requests:" in window.srv_metrics_var.get()
        window._server_stop()
    finally:
        monkeypatch.setenv("FP64_MOE_DISABLE_NATIVE", "0")
        studio.BACKEND.reload()
        window._close()
