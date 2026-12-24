"""Optional in-process ctypes/NumPy wrapper for upstream Apache-2.0 jpcima/ysfx.

Used exclusively for real-time JSFX <-> PyTorch parity verification when a compiled
`libysfx_bridge` shared library is present (built via `native/ysfx_bridge/build.sh`
or specified via the `DSP_GRAPH_YSFX_LIB` environment variable).
"""

from __future__ import annotations

import ctypes
import os
import sys
import threading
from collections.abc import Sequence
from pathlib import Path

import numpy as np


def _default_lib_name() -> str:
    if sys.platform == "darwin":
        return "libysfx_bridge.dylib"
    if sys.platform.startswith("win"):
        return "ysfx_bridge.dll"
    return "libysfx_bridge.so"


def find_ysfx_library(lib_path: str | Path | None = None) -> Path | None:
    """Locate libysfx_bridge across explicit arg, DSP_GRAPH_YSFX_LIB, and native/ysfx_bridge/."""
    if lib_path is not None:
        p = Path(lib_path).expanduser()
        return p if p.is_file() else None
    env_p = os.environ.get("DSP_GRAPH_YSFX_LIB", "").strip()
    if env_p:
        p = Path(env_p).expanduser()
        return p if p.is_file() else None
    lib_name = _default_lib_name()
    here = Path(__file__).resolve().parent
    for cand in (
        here.parents[1] / "native" / "ysfx_bridge" / lib_name,
        here / "native" / lib_name,
    ):
        if cand.is_file():
            return cand
    return None


def is_ysfx_available(lib_path: str | Path | None = None) -> bool:
    """Return True when a compiled libysfx_bridge binary is discoverable."""
    return find_ysfx_library(lib_path) is not None


_LIB_INSTANCE: ctypes.CDLL | None = None
_LIB_INSTANCE_PATH: Path | None = None
_INIT_LOCK = threading.Lock()
_LIB_WARMED = False
_SLIDER_META_LOCK = threading.Lock()
_SLIDER_META_CACHE: dict[tuple[str, int, int], tuple[list[int], dict[int, str]]] = {}


def _bind_lib_signatures(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.ysfx_bridge_create.argtypes = [ctypes.c_double, ctypes.c_uint32]
    lib.ysfx_bridge_create.restype = ctypes.c_void_p

    lib.ysfx_bridge_load_file.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p]
    lib.ysfx_bridge_load_file.restype = ctypes.c_int32

    lib.ysfx_bridge_set_slider.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_double]
    lib.ysfx_bridge_set_slider.restype = None

    lib.ysfx_bridge_get_slider.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    lib.ysfx_bridge_get_slider.restype = ctypes.c_double

    lib.ysfx_bridge_slider_exists.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    lib.ysfx_bridge_slider_exists.restype = ctypes.c_int32

    lib.ysfx_bridge_slider_name.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    lib.ysfx_bridge_slider_name.restype = ctypes.c_char_p

    lib.ysfx_bridge_init.argtypes = [ctypes.c_void_p]
    lib.ysfx_bridge_init.restype = None

    lib.ysfx_bridge_get_pdc_delay.argtypes = [ctypes.c_void_p]
    lib.ysfx_bridge_get_pdc_delay.restype = ctypes.c_double

    lib.ysfx_bridge_get_last_error.argtypes = [ctypes.c_void_p]
    lib.ysfx_bridge_get_last_error.restype = ctypes.c_char_p

    lib.ysfx_bridge_process_interleaved.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_uint32,
        ctypes.c_uint32,
    ]
    lib.ysfx_bridge_process_interleaved.restype = None

    lib.ysfx_bridge_destroy.argtypes = [ctypes.c_void_p]
    lib.ysfx_bridge_destroy.restype = None
    return lib


def _get_lib(lib_path: str | Path | None = None) -> ctypes.CDLL:
    global _LIB_INSTANCE, _LIB_INSTANCE_PATH
    resolved = find_ysfx_library(lib_path)
    if resolved is None:
        hint = (
            str(lib_path)
            if lib_path is not None
            else f"{_default_lib_name()} (set DSP_GRAPH_YSFX_LIB or run native/ysfx_bridge/build.sh)"
        )
        raise FileNotFoundError(f"libysfx_bridge not found: {hint}")
    if _LIB_INSTANCE is not None and lib_path is None and _LIB_INSTANCE_PATH == resolved:
        return _LIB_INSTANCE
    with _INIT_LOCK:
        if _LIB_INSTANCE is not None and lib_path is None and _LIB_INSTANCE_PATH == resolved:
            return _LIB_INSTANCE
        lib = _bind_lib_signatures(ctypes.CDLL(str(resolved)))
        if lib_path is None:
            _LIB_INSTANCE = lib
            _LIB_INSTANCE_PATH = resolved
        return lib


def _resolve_jsfx_and_root(
    jsfx_path: str | Path,
    search_path: str | Path | Sequence[str | Path] | None = None,
) -> tuple[Path, Path]:
    p = Path(jsfx_path).expanduser()
    roots: list[Path] = []
    if isinstance(search_path, (str, Path)):
        roots = [Path(search_path).expanduser().resolve()]
    elif search_path is not None:
        roots = [Path(r).expanduser().resolve() for r in search_path]
    else:
        default_jsfx = Path(__file__).resolve().parents[2] / "jsfx"
        if default_jsfx.is_dir():
            roots = [default_jsfx.resolve()]

    if p.is_file():
        rp = p.resolve()
        for rr in roots:
            try:
                rp.relative_to(rr)
                return rp, rr
            except ValueError:
                continue
        return rp, (roots[0] if roots else rp.parent)

    for rr in roots:
        cand = (rr / jsfx_path).resolve()
        if cand.is_file():
            return cand, rr
    raise FileNotFoundError(f"JSFX file not found: {jsfx_path}")


class JSFXProcessor:
    """In-process JSFX audio processor backed by libysfx_bridge."""

    def __init__(
        self,
        jsfx_path: str | Path,
        sr: int = 48000,
        block_size: int = 512,
        import_root: str | Path | None = None,
        lib_path: str | Path | None = None,
        search_path: str | Path | Sequence[str | Path] | None = None,
    ) -> None:
        self._lib = _get_lib(lib_path)
        resolved_path, inferred_root = _resolve_jsfx_and_root(jsfx_path, search_path=search_path)
        self.jsfx_path = resolved_path
        self.sr = int(sr)
        self.block_size = int(block_size)
        self._handle: int | None = None
        imp_root = (
            str(Path(import_root).expanduser().resolve())
            if import_root is not None
            else str(inferred_root)
        )

        global _LIB_WARMED
        if _LIB_WARMED:
            self._create_and_load(imp_root)
        else:
            need_run = False
            with _INIT_LOCK:
                if not _LIB_WARMED:
                    self._create_and_load(imp_root)
                    _LIB_WARMED = True
                else:
                    need_run = True
            if need_run:
                self._create_and_load(imp_root)

        try:
            st = self.jsfx_path.stat()
            meta_key: tuple[str, int, int] | None = (
                str(self.jsfx_path),
                int(st.st_mtime_ns),
                int(st.st_size),
            )
        except OSError:
            meta_key = None

        cached_meta = None
        if meta_key is not None:
            with _SLIDER_META_LOCK:
                cached_meta = _SLIDER_META_CACHE.get(meta_key)

        if cached_meta is not None:
            self._slider_indices = list(cached_meta[0])
            self._slider_names = dict(cached_meta[1])
        else:
            indices: list[int] = []
            names: dict[int, str] = {}
            for idx in range(64):
                if self._lib.ysfx_bridge_slider_exists(self._handle, idx):
                    indices.append(idx)
                    raw_name = self._lib.ysfx_bridge_slider_name(self._handle, idx)
                    names[idx] = raw_name.decode("utf-8", errors="replace") if raw_name else ""
            self._slider_indices = indices
            self._slider_names = names
            if meta_key is not None:
                with _SLIDER_META_LOCK:
                    _SLIDER_META_CACHE[meta_key] = (list(indices), dict(names))

    def _create_and_load(self, imp_root: str) -> None:
        handle = self._lib.ysfx_bridge_create(float(self.sr), self.block_size)
        if not handle:
            raise RuntimeError("ysfx_bridge_create returned NULL")
        self._handle = handle
        ok = self._lib.ysfx_bridge_load_file(
            self._handle,
            str(self.jsfx_path).encode("utf-8"),
            imp_root.encode("utf-8"),
        )
        if not ok:
            raw_err = self._lib.ysfx_bridge_get_last_error(self._handle)
            err = raw_err.decode("utf-8", errors="replace") if raw_err else "unknown error"
            self.close()
            raise RuntimeError(f"Failed to load/compile JSFX {self.jsfx_path}: {err}")

    @property
    def pdc_delay_samples(self) -> float:
        if not self._handle:
            return 0.0
        return float(self._lib.ysfx_bridge_get_pdc_delay(self._handle))

    @property
    def pdc_delay(self) -> int:
        return round(self.pdc_delay_samples)

    def get_sliders(self) -> dict[int, float]:
        if not self._handle:
            raise RuntimeError("JSFXProcessor is closed")
        return {
            idx: float(self._lib.ysfx_bridge_get_slider(self._handle, idx))
            for idx in self._slider_indices
        }

    def set_sliders(self, values: Sequence[float] | dict[int | str, float]) -> JSFXProcessor:
        if not self._handle:
            raise RuntimeError("JSFXProcessor is closed")
        if isinstance(values, dict):
            for k, v in values.items():
                if isinstance(k, int):
                    idx = k
                elif isinstance(k, str):
                    ks = k.strip().lower()
                    if ks.startswith("slider") and ks[6:].isdigit():
                        idx = int(ks[6:]) - 1
                    elif ks.isdigit():
                        idx = int(ks)
                    else:
                        matches = [i for i, nm in self._slider_names.items() if ks in nm.lower()]
                        if not matches:
                            raise KeyError(f"Unknown slider key {k!r} in {self.jsfx_path.name}")
                        idx = matches[0]
                else:
                    raise TypeError(f"Unsupported slider key type: {type(k)}")
                self._lib.ysfx_bridge_set_slider(self._handle, idx, float(v))
        else:
            for i, v in enumerate(values):
                self._lib.ysfx_bridge_set_slider(self._handle, i, float(v))
        return self

    def reset(self) -> None:
        if self._handle:
            self._lib.ysfx_bridge_init(self._handle)

    def process(
        self,
        audio_np: np.ndarray,
        reset: bool = False,
        compensate_pdc: bool = True,
    ) -> np.ndarray:
        if not self._handle:
            raise RuntimeError("JSFXProcessor is closed")
        arr = np.asarray(audio_np)
        orig_dtype = arr.dtype
        was_1d = arr.ndim == 1
        if was_1d:
            arr = arr[:, None]
        if arr.ndim != 2:
            raise ValueError(f"Expected 1D or 2D audio array, got shape {audio_np.shape}")
        n_frames, n_ch = arr.shape
        if n_frames == 0:
            return arr.copy()
        if reset:
            self.reset()
        pdc = self.pdc_delay if compensate_pdc else 0
        if pdc > 0:
            in_buf = np.zeros((n_frames + pdc, n_ch), dtype=np.float64)
            in_buf[:n_frames] = arr
        else:
            in_buf = np.ascontiguousarray(arr, dtype=np.float64)
        total_frames = in_buf.shape[0]
        out_buf = np.empty((total_frames, n_ch), dtype=np.float64)
        in_ptr = in_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        out_ptr = out_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        self._lib.ysfx_bridge_process_interleaved(self._handle, in_ptr, out_ptr, total_frames, n_ch)
        res = out_buf[pdc : pdc + n_frames] if pdc > 0 else out_buf
        if was_1d:
            res = res[:, 0]
        if np.issubdtype(orig_dtype, np.floating) and orig_dtype != np.float64:
            return res.astype(orig_dtype)
        return res

    def close(self) -> None:
        handle = getattr(self, "_handle", None)
        if handle:
            self._lib.ysfx_bridge_destroy(handle)
            self._handle = None

    def __enter__(self) -> JSFXProcessor:  # noqa: PYI034
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


class JSFXChain:
    """In-memory chain of JSFXProcessor instances."""

    def __init__(self, processors: Sequence[JSFXProcessor]) -> None:
        self.processors = list(processors)

    def process(
        self, audio_np: np.ndarray, reset: bool = False, compensate_pdc: bool = True
    ) -> np.ndarray:
        x = audio_np
        for proc in self.processors:
            x = proc.process(x, reset=reset, compensate_pdc=compensate_pdc)
        return x

    def close(self) -> None:
        for proc in self.processors:
            proc.close()

    def __enter__(self) -> JSFXChain:  # noqa: PYI034
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()


__all__ = ["JSFXChain", "JSFXProcessor", "find_ysfx_library", "is_ysfx_available"]
