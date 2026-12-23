"""Page-relative offsets are shared by ingestion and dataset creation."""

import re
from bisect import bisect_right

HEADING = re.compile(
    r"(?m)^[ \t]*(?:#{1,6} +|(?:PART|CHAPTER|SECTION|APPENDIX)\b|"
    r"(?:\d+\[)?\d+[A-Z]?(?:\.\d+)*\.\s+[A-Z][^\n]{3,100}(?:\u2014|\.\s*\u2014)|"
    r"[A-Z][A-Z ]{5,70}$)"
)
BREAK = re.compile(r"\n\s*\n|(?<=[.!?])\s+|\n|[ \t]+")


def windows(text, size, overlap):
    """Prefer sentence/line boundaries near the limit, preserving exact overlap."""
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            lower = start + max(overlap + 1, int(size * 0.8))
            options = [m for m in BREAK.finditer(text, lower, end)]
            if options:
                end = min(
                    options,
                    key=lambda m: ("\n" not in m[0], text[m.start() - 1] not in ".?!", -m.end()),
                ).end()
        yield start, end
        if end == len(text):
            break
        start = end - overlap


def split_pages(pages, size=1000, overlap=200):
    if not 0 <= overlap < size:
        raise ValueError("Require 0 <= overlap < chunk size")
    parents, children = {}, []
    for page, text in enumerate(pages, 1):
        boundaries = sorted({0, *(m.start() for m in HEADING.finditer(text)), len(text)})
        start = 0
        for stop in boundaries[1:]:
            # Keep short headings and list items with their following text.
            if stop < len(text) and stop - start < size:
                continue
            for left, right in windows(text[start:stop], 3 * size, overlap):
                offset = start + left
                parent = text[offset : start + right]
                parent_id = f"p{page:03d}-parent-{offset:04d}"
                if not parent.strip():
                    continue
                parents[parent_id] = parent
                for a, b in windows(parent, size, overlap):
                    piece = parent[a:b]
                    if piece.strip():
                        children.append(
                            dict(
                                id=f"p{page:03d}-{offset+a:04d}",
                                page=page,
                                start=offset + a,
                                text=piece,
                                parent_id=parent_id,
                            )
                        )
            start = stop
    return parents, children
