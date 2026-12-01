"""Run optional local converters for training formats with native import tools."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from pathlib import Path
from threading import Event
from time import monotonic
from typing import BinaryIO

OFFICE_TARGETS = {
    **dict.fromkeys((".doc", ".dot", ".rtf", ".wps", ".wpd", ".pages"), "docx"),
    **dict.fromkeys((".ppt", ".pps", ".pot", ".ppsm", ".potm", ".key"), "pptx"),
    **dict.fromkeys((".xls", ".xlt", ".xlsb", ".numbers"), "xlsx"),
}
EBOOK_SUFFIXES = frozenset({".mobi", ".azw", ".azw3", ".azw4", ".prc", ".lit", ".lrf", ".chm"})
IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp", ".gif"})
CONVERTER_SUFFIXES = frozenset(OFFICE_TARGETS) | EBOOK_SUFFIXES | IMAGE_SUFFIXES


def _tool(names: tuple[str, ...], app_paths: tuple[str, ...], hint: str) -> str:
    for name in names:
        if executable := shutil.which(name):
            return executable
    for name in app_paths:
        candidate = Path(name).expanduser()
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    raise ValueError(hint)


def _run(command: list[str], cancel: Event, workspace: Path, *,
         env: dict[str, str] | None = None) -> bool:
    if cancel.is_set():
        return False
    # File-backed logs avoid a pipe deadlock while waiting for Stop or conversion to finish.
    deadline = monotonic() + 300
    with tempfile.TemporaryFile() as log, subprocess.Popen(
        command, cwd=workspace, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, env=env,
    ) as process:
        try:
            while process.poll() is None:
                if cancel.wait(0.1):
                    return False
                if monotonic() >= deadline:
                    raise ValueError("The local converter timed out.")
            if process.returncode:
                log.seek(max(0, log.seek(0, os.SEEK_END) - 4096))
                detail = log.read().decode("utf-8", errors="replace").strip()
                raise ValueError(detail or f"The local converter exited with code {process.returncode}.")
            return True
        finally:
            if process.poll() is None:
                process.kill()


def _stage(source: BinaryIO, path: Path, cancel: Event) -> None:
    with path.open("wb") as output:
        while not cancel.is_set() and (chunk := source.read(1024 * 1024)):
            output.write(chunk)


def _office_command(source: Path, target: str, workspace: Path) -> list[str]:
    soffice = _tool(
        ("libreoffice", "soffice.com", "soffice"),
        ("/Applications/LibreOffice.app/Contents/MacOS/soffice",
         str(Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "LibreOffice/program/soffice.com")),
        "Install LibreOffice to import this format, or export it to DOCX, PPTX, or XLSX.",
    )
    profile = workspace / "profile"
    (profile / "user").mkdir(parents=True)
    # Use a disposable profile with macros restricted to trusted locations.
    (profile / "user/registrymodifications.xcu").write_text(
        '<oor:items xmlns:oor="http://openoffice.org/2001/registry">'
        '<item oor:path="/org.openoffice.Office.Common/Security/Scripting">'
        '<prop oor:name="MacroSecurityLevel" oor:op="fuse"><value>3</value></prop>'
        '</item></oor:items>', encoding="utf-8",
    )
    return [soffice, f"-env:UserInstallation={profile.as_uri()}", "--headless",
            "--convert-to", target, "--outdir", str(workspace), str(source)]


def _ocr_command(source: Path, output: Path) -> list[str]:
    tesseract = _tool(("tesseract",), (), "Install Tesseract and add it to PATH to import image text.")
    return [tesseract, str(source), str(output.with_suffix(""))]


def ocr_pdf(source: BinaryIO, pages: int, cancel: Event) -> Iterator[str]:
    """Render and recognize a bounded group of pages, emitting them in document order."""
    renderer = _tool(("pdftoppm",), (), "Install Poppler and Tesseract, or add a text layer to the PDF.")
    tesseract = _tool(("tesseract",), (), "Install Tesseract and add it to PATH to import image text.")
    workers = min(pages, 4, os.cpu_count() or 1)
    if not workers:
        return
    with tempfile.TemporaryDirectory(prefix="fp64-ocr-") as directory:
        workspace = Path(directory).resolve()
        original = workspace / "input.pdf"
        source.seek(0)
        _stage(source, original, cancel)
        if cancel.is_set():
            return

        # Closing the generator also stops outstanding converters before removing their files.
        stop = Event()
        # Spread OCR across pages without Tesseract starting a thread team for each page.
        ocr_env = dict(os.environ, OMP_THREAD_LIMIT="1") if workers > 1 else None

        def recognize(page: int) -> str:
            image = workspace / f"page-{page}.png"
            output = image.with_suffix(".txt")
            render = [renderer, "-f", str(page), "-l", str(page), "-scale-to", "2200", "-png",
                      "-singlefile", str(original), str(image.with_suffix(""))]
            command = [tesseract, str(image), str(output.with_suffix(""))]
            try:
                if _run(render, stop, workspace) and _run(command, stop, workspace, env=ocr_env):
                    return output.read_text(encoding="utf-8")
                return ""
            finally:
                image.unlink(missing_ok=True)
                output.unlink(missing_ok=True)

        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="fp64-ocr") as pool:
            try:
                # Bound queued work and temporary images even if an early page is slow.
                for first in range(1, pages + 1, workers):
                    pending = [pool.submit(recognize, page)
                               for page in range(first, min(first + workers, pages + 1))]
                    for future in pending:
                        while not cancel.is_set():
                            try:
                                page_text = future.result(timeout=0.1)
                            except TimeoutError:
                                continue
                            break
                        else:
                            return
                        if cancel.is_set():
                            return
                        yield page_text
            finally:
                stop.set()


def converted_input(source: BinaryIO, suffix: str, cancel: Event) -> Iterator[tuple[str, BinaryIO]]:
    """Yield a readable standard-format version of a document, or text from an image."""
    with tempfile.TemporaryDirectory(prefix="fp64-convert-") as directory:
        workspace = Path(directory).resolve()
        original = workspace / f"input{suffix}"
        _stage(source, original, cancel)
        if cancel.is_set():
            return
        if suffix in OFFICE_TARGETS:
            target = OFFICE_TARGETS[suffix]
            converted = original.with_suffix(f".{target}")
            command = _office_command(original, target, workspace)
        elif suffix in EBOOK_SUFFIXES:
            calibre = _tool(("ebook-convert",), ("/Applications/calibre.app/Contents/MacOS/ebook-convert",),
                            "Install Calibre to import this format, or export the ebook to EPUB.")
            converted = original.with_suffix(".epub")
            command = [calibre, str(original), str(converted)]
        else:
            converted = original.with_suffix(".txt")
            command = _ocr_command(original, converted)
        if _run(command, cancel, workspace):
            if not converted.is_file():
                raise ValueError("The local converter produced no output. Try exporting the source in a supported format.")
            with converted.open("rb") as contents:
                yield converted.suffix, contents
