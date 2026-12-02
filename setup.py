from __future__ import annotations

import os
import platform
import shlex
import shutil
import subprocess
import warnings
from pathlib import Path

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


class OptionalFP64BuildExt(build_ext):
    """Compile _libfp64_kernels.so when a C++20 compiler is available, else fall back to NumPy."""

    def get_ext_filename(self, ext_name: str) -> str:
        if ext_name == "fp64_moe._libfp64_kernels":
            # backend.py loads _libfp64_kernels.so without a Python SOABI suffix.
            return os.path.join("fp64_moe", "_libfp64_kernels.so")
        return super().get_ext_filename(ext_name)

    def build_extension(self, ext: Extension) -> None:
        if ext.name != "fp64_moe._libfp64_kernels":
            super().build_extension(ext)
            return

        # Always stage into build_lib so both wheel builds and inplace copies find the file.
        fullname = self.get_ext_fullname(ext.name)
        target_path = Path(self.build_lib) / self.get_ext_filename(fullname)
        target_path.parent.mkdir(parents=True, exist_ok=True)

        system = platform.system()
        machine = platform.machine().lower()
        cxx_env = os.environ.get("CXX")
        if cxx_env:
            cxx_cmd = shlex.split(cxx_env)
        else:
            # Prefer clang++ on Darwin so Homebrew GCC does not break -framework Accelerate.
            candidates = ("clang++", "g++", "c++") if system == "Darwin" else ("g++", "clang++", "c++")
            cxx_bin = next((shutil.which(name) for name in candidates if shutil.which(name)), None)
            cxx_cmd = [cxx_bin] if cxx_bin is not None else []
        if not cxx_cmd:
            warnings.warn(
                "No C++ compiler found; installing fp64_moe without native kernels (NumPy fallback).",
                RuntimeWarning,
                stacklevel=2,
            )
            return

        cmd = [*cxx_cmd, "-O3", "-std=c++20"]
        if system != "Windows":
            cmd.append("-fPIC")
        cmd.extend(["-shared", "-Wall", "-Wextra", "-Werror"])
        if system == "Darwin":
            cmd.append("-DACCELERATE_NEW_LAPACK")

        arch_flags = shlex.split(os.environ.get("ARCH_FLAGS", ""))
        portable = os.environ.get("FP64_MOE_PORTABLE") == "1"
        if arch_flags:
            cmd.extend(arch_flags)
        elif not portable:
            if machine in {"arm64", "aarch64"}:
                cmd.append("-mcpu=native")
            elif machine in {"x86_64", "amd64"}:
                cmd.extend(["-mavx2", "-mfma"])

        src_path = Path(__file__).resolve().parent / "csrc/fp64_kernels.cpp"
        cmd.extend([str(src_path), "-o", str(target_path)])
        if system == "Darwin":
            cmd.extend(["-framework", "Accelerate"])

        try:
            subprocess.run(cmd, check=True)
        except (OSError, subprocess.CalledProcessError) as exc:
            warnings.warn(
                f"Failed to compile native FP64 kernels ({exc}); falling back to NumPy.",
                RuntimeWarning,
                stacklevel=2,
            )

    def copy_extensions_to_source(self) -> None:
        build_py = self.get_finalized_command("build_py")
        for ext in self.extensions:
            fullname = self.get_ext_fullname(ext.name)
            filename = self.get_ext_filename(fullname)
            src_file = os.path.join(self.build_lib, filename)
            if not os.path.exists(src_file):
                continue
            package = ".".join(fullname.split(".")[:-1])
            package_dir = build_py.get_package_dir(package)
            dest_file = os.path.join(package_dir, os.path.basename(filename))
            self.copy_file(src_file, dest_file, level=self.verbose)

    def get_outputs(self) -> list[str]:
        # Omit the native extension from outputs when compiler fallback skipped building it.
        return [path for path in super().get_outputs() if os.path.exists(path)]


setup(
    ext_modules=[Extension("fp64_moe._libfp64_kernels", sources=["csrc/fp64_kernels.cpp"])],
    cmdclass={"build_ext": OptionalFP64BuildExt},
)
