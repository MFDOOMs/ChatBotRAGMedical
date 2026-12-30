"""Reading paper PDFs: the passages the search indexes, and the page image a citation opens."""
import re
import unicodedata

import pymupdf

PASSAGE_CHARS = 1200  # about one or two paragraphs: enough context to judge a claim, small enough to rank well
_REFERENCES = re.compile(r"^\s*(\d+\.?\s*)?(references|bibliography|literature cited|daftar pustaka)\s*$", re.I)


def clean(text: str) -> str:
    """Ligatures expanded, words split over two lines joined, whitespace collapsed."""
    text = unicodedata.normalize("NFKC", text).replace("\u00ad", "")
    text = re.sub(r"(?<=[a-z])-\s*\n\s*(?=[a-z])", "", text)
    return re.sub(r"\s+", " ", text).strip()


_REFERENCE_ENTRY = re.compile(r"\b(19|20)\d\d;\s?\d")  # "2021;16:e0252989": some papers have no heading above the list


def _is_prose(block: str) -> bool:
    """Running text, not a table cell, a figure label, a page header or reference entries."""
    if len(_REFERENCE_ENTRY.findall(block)) >= 2:
        return False
    words, lines = len(block.split()), max(1, len(block.strip().splitlines()))
    digits = sum(c.isdigit() for c in block) / max(1, len(block))
    return words >= 20 and words / lines >= 4 and digits < 0.15


def passages(pdf_path: str) -> list[tuple[int, str]]:
    """(page number, text) for each passage, stopping at the reference list: a paper's own citations are titles of
    other studies, so they match many questions and support no claim. A passage never crosses a page, which is what
    makes its page number exact."""
    out: list[tuple[int, str]] = []
    with pymupdf.open(pdf_path) as doc:
        for number, page in enumerate(doc, start=1):
            current = ""
            for block in page.get_text("blocks"):
                raw = block[4]
                # The heading is sometimes its own block and sometimes the first line of the first entry.
                if _REFERENCES.match(raw.strip().split("\n")[0]):
                    if current:
                        out.append((number, current))
                    return out
                if not _is_prose(raw):
                    continue
                text = clean(raw)
                if current and len(current) + len(text) > PASSAGE_CHARS:
                    out.append((number, current))
                    current = ""
                current = f"{current} {text}".strip()
            if current:
                out.append((number, current))
    return out


def tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", clean(text).lower())


_REF_MARK = re.compile(r"\[[\d\s,;\u2013-]+\]")  # "[19-21]": the model leaves these out when it copies a sentence


def find_quote(quote: str, passage: str) -> str | None:
    """The passage's own words for a quote, or None if it is not there. Reference marks, case, spacing and
    punctuation may differ; the words and their order may not."""
    want = "".join(tokens(_REF_MARK.sub(" ", clean(quote))))
    hidden = {i for m in _REF_MARK.finditer(passage) for i in range(*m.span())}
    kept = [i for i, ch in enumerate(passage) if i not in hidden and re.match(r"[a-z0-9]", ch.lower())]
    at = "".join(passage[i].lower() for i in kept).find(want) if want else -1
    if at < 0:
        return None
    end = kept[at + len(want) - 1] + 1
    # Keep the reference mark and full stop that close the sentence.
    return passage[kept[at]:end] + re.match(r"[)%]?(\s?\[[\d\s,;\u2013-]+\])?[.]?", passage[end:]).group()


def quote_rects(page: pymupdf.Page, quote: str) -> list[pymupdf.Rect]:
    """Where a quote sits on the page, one box per line. Matches words in reading order instead of searching for
    the string, so line breaks, hyphenation and ligatures don't matter. Empty when the quote is not there."""
    want = "".join(tokens(quote))
    letters, owner = "", []  # every letter on the page, and the word it came from
    words = page.get_text("words", sort=False)
    for i, w in enumerate(words):
        part = "".join(tokens(w[4]))
        letters += part
        owner += [i] * len(part)
    at = letters.find(want) if want else -1
    if at < 0:
        return []
    lines: dict[tuple, pymupdf.Rect] = {}
    for i in dict.fromkeys(owner[at:at + len(want)]):
        w = words[i]
        lines[w[5:7]] = lines.get(w[5:7], pymupdf.Rect(w[:4])) | pymupdf.Rect(w[:4])
    return list(lines.values())


def page_png(pdf_path: str, page_number: int, quote: str | None, dpi: int = 130, crop: bool = False) -> tuple[bytes, float]:
    """The page as an image with the quote marked, and how far down the page the quote starts (0 to 1).
    crop=True keeps only the part around the quote, at the width of its column."""
    with pymupdf.open(pdf_path) as doc:
        page = doc[page_number - 1]
        rects = quote_rects(page, quote or "")
        for rect in rects:
            page.draw_rect(rect + (-1, -1, 1, 1), color=None, fill=(1, 0.86, 0.2), fill_opacity=0.55)
        top = min((r.y0 for r in rects), default=0) / page.rect.height
        clip = None
        if crop and rects:
            box = pymupdf.Rect(rects[0])
            for rect in rects:
                box |= rect
            height, middle = box.width * 1.1, (box.y0 + box.y1) / 2
            clip = pymupdf.Rect(box.x0 - 14, middle - height / 2, box.x1 + 14, middle + height / 2) & page.rect
        return page.get_pixmap(dpi=dpi, clip=clip).tobytes("png"), round(top, 3)
