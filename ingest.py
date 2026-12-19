"""PDF extraction and section-aware chunking."""
import re
from collections import Counter

import pymupdf

MAX_WORDS = 150        # keeps chunks within the embedding model's input limit
OVERLAP_SENTENCES = 1


def read_lines(page):
    """Return (text, font_size, is_bold) for every text line, in reading order."""
    lines = []
    for block in page.get_text("dict", sort=True)["blocks"]:
        for line in block.get("lines", []):
            spans = [s for s in line["spans"] if s["text"].strip()]
            if not spans:
                continue
            # Footnote markers are tiny superscript numbers glued to the next word
            # ("18Rs.25,000"), which corrupts amounts, so they are replaced by a space.
            text = " ".join("".join(
                " " if (s["flags"] & 1 and s["text"].strip().isdigit()) else s["text"]
                for s in spans
            ).split())
            spans = [s for s in spans if not (s["flags"] & 1 and s["text"].strip().isdigit())] or spans
            size = max(s["size"] for s in spans)
            bold = all(s["flags"] & 16 for s in spans)
            lines.append((text, size, bold))
    return lines


def is_heading(text, size, bold, body_size):
    if len(text.split()) > 10 or text.endswith((".", ",", ";")):
        return False
    return bold or size > body_size * 1.15


def split_sentences(text):
    for sentence in re.split(r"(?<=[.!?।])\s+", text):
        words = sentence.split()
        # Very long sentences (tables, lists) are cut by words
        for i in range(0, len(words), MAX_WORDS):
            yield " ".join(words[i:i + MAX_WORDS])


def pack(sentences):
    """Group whole sentences into chunks, repeating the last one as overlap."""
    current, size = [], 0
    for sentence in sentences:
        length = len(sentence.split())
        if current and size + length > MAX_WORDS:
            yield " ".join(current)
            current = current[-OVERLAP_SENTENCES:]
            size = sum(len(s.split()) for s in current)
            if size + length > MAX_WORDS:
                current, size = [], 0
        current.append(sentence)
        size += length
    if current:
        yield " ".join(current)


def chunk_pdf(path):
    """Return chunks as dicts with text, page and section."""
    with pymupdf.open(path) as doc:
        pages = [read_lines(page) for page in doc]

    sizes = Counter()
    for lines in pages:
        for text, size, _ in lines:
            sizes[round(size, 1)] += len(text)
    body_size = sizes.most_common(1)[0][0] if sizes else 0

    chunks, section = [], ""
    for page_number, lines in enumerate(pages, start=1):
        body, heading = [], []

        def emit():
            for text in pack(split_sentences(" ".join(body))):
                chunks.append({"text": text, "page": page_number, "section": section})
            body.clear()

        for text, size, bold in lines:
            if is_heading(text, size, bold, body_size):
                if not heading:
                    emit()  # close the previous section before the heading changes
                heading.append(text)
                section = " ".join(heading)  # a long heading may wrap onto 2 lines
            else:
                heading = []
                body.append(text)
        emit()
    return chunks
