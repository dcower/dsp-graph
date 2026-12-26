"""Shared thread-safe C++17 JIT kernel compiler and loader for `dsp_graph`."""

from __future__ import annotations

import ctypes
import hashlib
import logging
import os
import shutil
import subprocess
import tempfile
import threading
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

_LOG = logging.getLogger(__name__)
_LOCK = threading.Lock()
_CACHE: dict[tuple[str, str], Any] = {}

F32P = ctypes.POINTER(ctypes.c_float)


def f32_ptr(t: torch.Tensor) -> Any:
    """Return a `float*` ctypes pointer to a contiguous CPU float32 tensor."""
    return ctypes.cast(t.data_ptr(), F32P)


def _cache_dir(subdir: str) -> Path:
    base = Path(
        os.environ.get("DSP_GRAPH_CACHE_DIR") or (Path(tempfile.gettempdir()) / "dsp_graph_cache")
    )
    out = base / subdir
    out.mkdir(parents=True, exist_ok=True)
    return out


def compile_cpp_kernel(
    tag: str,
    src: str,
    signatures: Mapping[str, Sequence[Any]],
    *,
    extra_flags: Sequence[str] = (),
    cache_subdir: str = "cpp_kernels",
) -> Any:
    """Compile (or reuse cached) a C++17 shared library and bind `argtypes`.

    Returns the loaded `ctypes.CDLL`, or `None` if no compiler is available or compilation fails.
    """
    digest = hashlib.sha256(src.encode("utf-8")).hexdigest()[:16]
    key = (tag, digest)
    if key in _CACHE:
        return _CACHE[key]
    with _LOCK:
        if key in _CACHE:
            return _CACHE[key]
        try:
            cdir = _cache_dir(cache_subdir)
            so_path = cdir / f"libdsp_{tag}_{digest}.so"
            if not so_path.exists():
                compiler = shutil.which("c++") or shutil.which("clang++") or shutil.which("g++")
                if compiler is None:
                    _CACHE[key] = None
                    return None
                src_path = cdir / f"dsp_{tag}_{digest}.cpp"
                src_path.write_text(src, encoding="utf-8")
                tmp_so = cdir / f".tmp_{tag}_{digest}.so"
                subprocess.run(
                    [
                        compiler,
                        "-O3",
                        "-std=c++17",
                        "-shared",
                        "-fPIC",
                        *extra_flags,
                        str(src_path),
                        "-o",
                        str(tmp_so),
                    ],
                    check=True,
                    capture_output=True,
                )
                tmp_so.replace(so_path)
            lib = ctypes.CDLL(str(so_path))
            for sym, argtypes in signatures.items():
                getattr(lib, sym).argtypes = list(argtypes)
            _CACHE[key] = lib
            return lib
        except (OSError, subprocess.SubprocessError) as exc:
            _LOG.warning(
                "C++ kernel '%s' compile/load failed (%s); falling back to Torch", tag, exc
            )
            _CACHE[key] = None
            return None


__all__ = ["F32P", "compile_cpp_kernel", "f32_ptr"]
