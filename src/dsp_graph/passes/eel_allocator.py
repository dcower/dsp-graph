"""Unified EEL2 static memory allocator and case-insensitive identifier linter."""
from __future__ import annotations

import re
from dataclasses import dataclass, field


def next_pow2(n: int) -> int:
    """Return smallest power of two >= `max(1, n)`."""
    p = 1
    target = max(1, int(n))
    while p < target:
        p <<= 1
    return p


@dataclass(frozen=True)
class RingBufSpec:
    """Allocated power-of-2 ring buffer descriptor in EEL2 flat memory."""

    name: str
    size: int
    mask: int
    base: int
    stereo: bool


@dataclass
class EelMemAllocator:
    """Unified bump allocator supporting 64K-safe table blocks and power-of-2 rings."""

    cursor: int = 0
    rings: list[RingBufSpec] = field(default_factory=list)

    @property
    def total_words(self) -> int:
        return int(self.cursor)

    def sync(self, min_cursor: int) -> None:
        if int(min_cursor) > self.cursor:
            self.cursor = int(min_cursor)

    def alloc(self, size: int, *, align: int = 4, avoid_64k_cross: bool = True) -> int:
        """Allocate `size` contiguous words, avoiding 64K bank crossings by default."""
        sz = max(1, int(size))
        c = (self.cursor + align - 1) & ~(align - 1)
        if avoid_64k_cross and sz <= 65536 and ((c & 0xFFFF) + sz > 65536):
            c = (c + 0xFFFF) & ~0xFFFF
        self.cursor = c + sz
        return c

    def alloc_stereo_ring(self, name: str, delay_samps: int) -> RingBufSpec:
        """Allocate a stereo power-of-2 delay ring (`2 * max(8, next_pow2(delay_samps + 1))`)."""
        sz = max(8, next_pow2(int(delay_samps) + 1))
        base = self.cursor
        self.cursor += 2 * sz
        spec = RingBufSpec(name=name, size=sz, mask=sz - 1, base=base, stereo=True)
        self.rings.append(spec)
        return spec

    def alloc_mono_ring(self, name: str, size: int) -> RingBufSpec:
        """Allocate a mono ring buffer of `size` words (callers typically pass a power of 2)."""
        sz = max(1, int(size))
        base = self.cursor
        self.cursor += sz
        spec = RingBufSpec(name=name, size=sz, mask=sz - 1, base=base, stereo=False)
        self.rings.append(spec)
        return spec

    def emit_init_lines(self, *, force_memset: bool = False) -> list[str]:
        """Emit `@init` `memset` and ring base/index pointer assignments."""
        out: list[str] = []
        if self.rings or self.cursor > 0 or force_memset:
            if self.cursor > 0:
                out.append(f"memset(0, 0.0, {self.cursor});")
        for r in self.rings:
            if r.stereo:
                out.append(f"{r.name}_l = {r.base}; {r.name}_r = {r.base + r.size}; {r.name}_i = 0;")
            else:
                out.append(f"{r.name}_l = {r.base}; {r.name}_i = 0;")
        return out


_EEL_SECTION_RE = re.compile(r"^\s*@(?:init|slider|block|sample|serialize|gfx)\b", re.IGNORECASE)
_LINE_COMMENT_RE = re.compile(r"//[^\n]*")
_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_STRING_RE = re.compile(r'"(?:\\.|[^"\\])*"')
_IDENT_RE = re.compile(r"(?<![A-Za-z0-9_$])([A-Za-z_][A-Za-z0-9_]*)")
_HEX_RE = re.compile(r"\b0[xX][0-9A-Fa-f]+\b")

_EEL_KEYWORDS = frozenset(
    {
        "function",
        "local",
        "global",
        "instance",
        "this",
        "while",
        "loop",
        "return",
        "and",
        "or",
        "not",
        "import",
        "desc",
        "in_pin",
        "out_pin",
        "options",
        "slider",
        "spl0",
        "spl1",
        "spl2",
        "spl3",
        "srate",
        "num_ch",
        "samplesblock",
        "tempo",
        "pdc_delay",
        "pdc_bot_ch",
        "pdc_top_ch",
        "abs",
        "min",
        "max",
        "exp",
        "log",
        "log10",
        "sqrt",
        "invsqrt",
        "pow",
        "sin",
        "cos",
        "tan",
        "asin",
        "acos",
        "atan",
        "atan2",
        "floor",
        "ceil",
        "sign",
        "sqr",
        "rand",
        "memset",
        "memcpy",
        "freembuf",
        "fft",
        "ifft",
        "fft_permute",
        "fft_ipermute",
        "fft_real",
        "ifft_real",
        "convolve_c",
    }
)


def _strip_eel_noncode(jsfx_src: str) -> str:
    """Keep only `@section` bodies with comments, strings, and hex literals removed."""
    lines = jsfx_src.splitlines()
    start_idx = None
    for i, ln in enumerate(lines):
        if _EEL_SECTION_RE.match(ln):
            start_idx = i
            break
    if start_idx is None:
        return ""
    body = "\n".join(lines[start_idx:])
    body = _BLOCK_COMMENT_RE.sub(" ", body)
    body = _LINE_COMMENT_RE.sub(" ", body)
    body = _STRING_RE.sub('""', body)
    body = _HEX_RE.sub("0", body)
    # Remove @section directives themselves
    body = re.sub(r"^\s*@[A-Za-z_][A-Za-z0-9_]*", " ", body, flags=re.MULTILINE)
    return body


def lint_eel_case_collisions(jsfx_src: str) -> list[tuple[str, tuple[str, ...]]]:
    """Return sorted `(lower_key, distinct_spellings)` for EEL2 case-insensitive collisions."""
    body = _strip_eel_noncode(jsfx_src)
    by_lower: dict[str, set[str]] = {}
    for m in _IDENT_RE.finditer(body):
        tok = m.group(1)
        low = tok.lower()
        if low in _EEL_KEYWORDS:
            continue
        by_lower.setdefault(low, set()).add(tok)
    collisions: list[tuple[str, tuple[str, ...]]] = []
    for low in sorted(by_lower):
        forms = by_lower[low]
        if len(forms) >= 2:
            collisions.append((low, tuple(sorted(forms))))
    return collisions
