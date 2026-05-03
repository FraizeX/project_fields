"""
RegEx masker. ALWAYS run BEFORE templating so the miner sees stable text.

EDUCATIONAL NOTE
----------------
Two wins at once:
  1) Privacy — emails, IPs, hex tokens never reach the model or the DB.
  2) Signal cleanup — replacing per-block IDs with <BLOCK> collapses thousands
     of "different" lines into one logical template, shrinking the model's
     vocabulary and improving learning.
"""
import re
from dataclasses import dataclass

PATTERNS = [
    ("EMAIL", re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")),
    ("IP",    re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?\b")),
    ("BLOCK", re.compile(r"blk_-?\d+")),
    ("HEX",   re.compile(r"\b[0-9a-f]{16,}\b", re.IGNORECASE)),
    ("PATH",  re.compile(r"/(?:[\w.\-]+/)+[\w.\-]+")),
    ("NUM",   re.compile(r"\b\d{4,}\b")),
]


@dataclass
class Masker:
    enabled: bool = True

    def mask(self, text: str) -> str:
        if not self.enabled or not text:
            return text
        out = text
        for tag, pat in PATTERNS:
            out = pat.sub(f"<{tag}>", out)
        return out
