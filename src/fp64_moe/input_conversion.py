"""Run optional local converters for training formats with native import tools."""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import tempfile
from collections.abc import Iterator
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path
from threading import Event, Lock, Thread
from time import monotonic
from typing import BinaryIO

_MAX_CONVERTER_LOG_BYTES = 64 * 1024
_MAX_STAGE_BYTES = 256 * 1024 * 1024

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
    # Drain output through a bounded tail buffer so noisy converters cannot fill a pipe
    # or exhaust disk space while waiting for Stop or conversion to finish.
    deadline = monotonic() + 300
    tail = bytearray()
    tail_lock = Lock()
    with subprocess.Popen(
        command,
        cwd=workspace,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env=env,
        # Isolate POSIX child processes in a new session so timeout/cancel kills the whole group.
        start_new_session=(os.name == "posix"),
    ) as process:
        def drain_output() -> None:
            assert process.stdout is not None
            try:
                while chunk := process.stdout.read(8192):
                    with tail_lock:
                        tail.extend(chunk)
                        if len(tail) > _MAX_CONVERTER_LOG_BYTES:
                            del tail[:len(tail) - _MAX_CONVERTER_LOG_BYTES]
            except (OSError, ValueError):
                pass

        drainer = Thread(target=drain_output, name="fp64-converter-log", daemon=True)
        drainer.start()
        try:
            while True:
                if cancel.is_set():
                    return False
                remaining = deadline - monotonic()
                if remaining <= 0:
                    raise ValueError("The local converter timed out.")
                try:
                    # Wait directly on the child so fast commands return immediately without a 100ms sleep.
                    process.wait(timeout=min(0.1, remaining))
                    break
                except subprocess.TimeoutExpired:
                    continue
            if cancel.is_set():
                return False
            drainer.join(timeout=1.0)
            if process.returncode:
                with tail_lock:
                    detail = bytes(tail[-4096:]).decode("utf-8", errors="replace").strip()
                raise ValueError(detail or f"The local converter exited with code {process.returncode}.")
            return True
        finally:
            if os.name == "posix":
                # Always kill the whole POSIX process group so orphaned descendants cannot survive
                # even after the direct child process exits.
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                except OSError:
                    if process.poll() is None:
                        process.kill()
            if process.poll() is None:
                if os.name == "nt":
                    # Terminate the Windows process tree so worker children (e.g., soffice.bin)
                    # are not orphaned and holding workspace directory locks.
                    try:
                        subprocess.run(
                            ["taskkill", "/T", "/F", "/PID", str(process.pid)],
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                            check=False,
                            timeout=5,
                        )
                    except (OSError, subprocess.SubprocessError):
                        pass
                    if process.poll() is None:
                        process.kill()
                elif os.name != "posix":
                    process.kill()
                process.wait()
            elif os.name == "posix":
                process.wait()
            drainer.join(timeout=0.5)


def _stage(source: BinaryIO, path: Path, cancel: Event) -> None:
    total = 0
    with path.open("wb") as output:
        while not cancel.is_set() and (chunk := source.read(1024 * 1024)):
            total += len(chunk)
            if total > _MAX_STAGE_BYTES:
                raise ValueError(f"Staged input exceeds the {_MAX_STAGE_BYTES} byte limit.")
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
                    return output.read_text(encoding="utf-8", errors="replace")
                return ""
            finally:
                image.unlink(missing_ok=True)
                output.unlink(missing_ok=True)

        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="fp64-ocr") as pool:
            try:
                # Maintain a sliding window of in-flight pages while emitting results in page order.
                in_flight: dict[Future[str], int] = {}
                completed: dict[int, str] = {}
                next_submit = 1
                next_yield = 1
                while next_yield <= pages and not cancel.is_set():
                    # Gate submissions on both concurrency and buffered+in-flight count so a stalled
                    # early page cannot cause unbounded memory growth from completed later pages.
                    while (
                        next_submit <= pages
                        and len(in_flight) < workers
                        and len(in_flight) + len(completed) < workers * 2
                        and not cancel.is_set()
                    ):
                        in_flight[pool.submit(recognize, next_submit)] = next_submit
                        next_submit += 1
                    if not in_flight:
                        break
                    done, _ = wait(in_flight, timeout=0.1, return_when=FIRST_COMPLETED)
                    for future in done:
                        page = in_flight.pop(future)
                        completed[page] = future.result()
                    while next_yield in completed:
                        if cancel.is_set():
                            return
                        yield completed.pop(next_yield)
                        next_yield += 1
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
