import bz2
import gzip
import io
import lzma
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
