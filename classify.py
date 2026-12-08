import math
import re

from geometry import bbox_center, bbox_overlap_height, bbox_overlap_width, block_bbox


HEURISTIC_HEADING_MAX_CHARS = 120
HEADING_NUMBER_TITLE_MAX_GAP_PT = 90.0
NORMAL_TRANSLATED_CLASSES = {"body", "heading", "subheading", "title"}
ENGLISH_FUNCTION_WORDS = {
    "a", "an", "and", "are", "as", "be", "because", "by", "can", "for", "from",
    "has", "have", "if", "in", "is", "it", "not", "of", "on", "or", "that",
    "the", "their", "then", "there", "this", "to", "we", "which", "with",
}
VISUAL_CAPTION_NUMBER_PATTERN = r"\d+[0-9il]*(?:[-‐‑‒–—.]\d+[0-9il]*)?"
STRUCTURAL_ALL_CAPS_HEADINGS = {
    "ABSTRACT", "ACKNOWLEDGEMENTS", "ACKNOWLEDGMENTS", "APPENDIX", "BACKGROUND",
    "BIBLIOGRAPHY", "CONCLUSION", "CONCLUSIONS", "DISCUSSION", "EVALUATION",
    "EXPERIMENTS", "IMPLEMENTATION", "IMPLEMENTATIONS", "INTRODUCTION",
    "LIMITATIONS", "METHODOLOGY", "METHODS", "PRELIMINARIES", "REFERENCES",
    "RELATED WORK", "RESULTS",
}
REFERENCE_MARKER_RE = r"(?:\[\d{1,3}\]|\d{1,3}\.)"
REFERENCE_AUTHOR_TOKEN_RE = r"[^\W\d_][^\s,;:()\[\]{}]*"
REFERENCE_YEAR_RE = r"(?:18|19|20)\d{2}[a-z]?"
REFERENCE_VENUE_CUES = (
    "proceedings", "conference", "journal", "transactions", "workshop", "symposium",
    "association for computational", "international conference", "advances in neural",
    "machine learning", "natural language", "empirical methods", "technical report",
    "arxiv", "corr", "acl", "emnlp", "naacl", "conll", "iclr", "nips", "neurips", "bulletin",
)
REFERENCE_VENUE_CUE_RE = re.compile(
    r"\b(" + "|".join(re.escape(cue) for cue in sorted(REFERENCE_VENUE_CUES, key=len, reverse=True)) + r")\b",
    flags=re.I,
)
_REFERENCE_LOCATOR_RE = re.compile(
    r"(?i)\b(?:\d{1,4}\s*\(\d{1,4}\)\s*:\s*\d{1,5}|(?:pages?|pp\.?)\s*\d{1,5}|"
    r"\d{1,5}\s*[–-]\s*\d{1,5}|(?:abs|arXiv):\d{4}\.\d{4,5}(?:v\d+)?|abs/\d{4}\.\d{4,5}(?:v\d+)?|doi:\S+)\b"
)
STANDALONE_HEADING_NUMBER_RE = re.compile(r"\d+(?:\.\d+)*\.?")
_NON_HEADING_PAIR_CLASSES = {
    "page_number", "header_footer", "journal_footer", "reference", "figure_region", "formula_region",
}
PSEUDOCODE_COMPACT_MARKERS = (
    ":=", "returns(", "return(", "decide(", "universal(", "endif", "endfor",
    "enddecide", "foreachprocess", "mine:", "inv:",
)
_PSEUDOCODE_LINE_MARKERS = PSEUDOCODE_COMPACT_MARKERS + ("create(", "endwhile", "new:", "before:", "after:")
_PSEUDOCODE_ROW_MARKERS = PSEUDOCODE_COMPACT_MARKERS + (
    "swap(", "deq(", "enq(", "peek(", "forqin", "thenreturn", "elsereturn",
    "new:create", "before:create", "after:null", "seq:",
)
_CODE_LINE_PATTERNS = tuple(re.compile(pattern) for pattern in (
    r"^(?:import\s+[A-Za-z_][\w.]*(?:\s+as\s+[A-Za-z_]\w*)?$|from\s+[A-Za-z_][\w.]*\s+import\s+.+)",
    r"^(?:[A-Za-z_][\w.-]*\s+)?--?[A-Za-z0-9][\w-]*(?:[=\s]\S+)*\s*\\?$",
    r"\b(?:reinterpret_cast|static_cast|sizeof|cuda::|std::|__global__|__launch_bounds__)\b",
    r"[A-Za-z_][\w:<>]*\s*\([^)]*$",
    r"(?:;|::|->|<<|>>|#include|[{}])",
    r"[A-Za-z_][\w.>\-]*\s*=\s*[^=]",
    r"(?i)^(?:(?:if|then|else|while|return|end|do)\b|for\b.+\bdo\b)",
    r"\b(?:if|while|for|switch)\s*\(",
    r"^(?:auto|const|static|std::|nixl_[A-Za-z_]+)\b",
))
_BLOCK_ONLY_CODE_PATTERNS = tuple(re.compile(pattern) for pattern in (
    r"^[A-Za-z_][A-Za-z0-9_.-]*:\s*(?:[A-Za-z0-9_.-]+|true|false|\.\.\.|\{.*)?$",
    r"^(?:#\s*[.\s]{8,}$|/\S+|\d+(?:\.\d+)?%\s+\S+)",
    r"\.so(?:\.\d+)?\b",
))


def normalize_text(text: str) -> str:
    text = text.replace("\xad", "")
    text = re.sub(r"\s+\n", "\n", text)
    text = re.sub(r"\n\s+", "\n", text)
    return re.sub(r"[ \t]+", " ", text).strip()


def cjk_char_count(text: str) -> int:
    return len(re.findall(r"[\u4e00-\u9fff]", text))


def latin_words(text: str) -> list[str]:
    return re.findall(r"[A-Za-z][A-Za-z-]{2,}", normalize_text(text))


def english_function_word_count(text: str) -> int:
    return sum(1 for word in latin_words(text) if word.lower() in ENGLISH_FUNCTION_WORDS)


def compact_alpha_text(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", normalize_text(text).lower())


def is_page_number(text: str) -> bool:
    return bool(re.fullmatch(r"[·•]?\s*\d{1,3}\s*[·•.]?", text.strip()))


def is_decorated_ocr_page_number_text(text: str, *, allow_cjk_noise: bool = False) -> bool:
    compact = re.sub(r"\s+", "", normalize_text(text))
    if not compact or len(compact) > 7 or not re.fullmatch(r"\D{0,3}\d{1,3}\D{0,3}", compact):
        return False
    if re.search(r"[A-Za-z()\[\]{}]", compact) or not re.search(r"[·•.]", compact):
        return False
    noise = re.sub(r"[\d·•.]", "", compact)
    if cjk_char_count(noise):
        return allow_cjk_noise and len(noise) == 1
    return len(noise) <= 2


def is_trivial_keep(text: str) -> bool:
    stripped = text.strip()
    return not stripped or is_page_number(stripped) or bool(re.fullmatch(r"https?://\S+", stripped))


def _matches_caption_line(text: str, prefix_pattern: str) -> bool:
    normalized = re.sub(r"\s+", "", normalize_text(text).lower())
    return bool(re.match(rf"^{prefix_pattern}{VISUAL_CAPTION_NUMBER_PATTERN}[:.|]", normalized))


def is_table_caption(text: str) -> bool:
    return _matches_caption_line(normalize_text(text).split("\n", 1)[0], "table")


def is_visual_caption(text: str) -> bool:
    return _matches_caption_line(normalize_text(text).split("\n", 1)[0], r"(?:fig\.?|figure|table)")


def contains_visual_caption(text: str) -> bool:
    lines = [line.strip() for line in normalize_text(text).lower().split("\n") if line.strip()]
    for idx, line in enumerate(lines):
        if not _matches_caption_line(line, r"(?:fig\.?|figure|table)"):
            continue
        if idx == 0:
            return True
        prefix = " ".join(lines[:idx])
        if len(re.findall(r"[A-Za-z]{3,}", prefix)) < 8 and not re.search(r"[.!?][\"')\]）】”’]*", prefix):
            return True
    return False


def is_standalone_equation_label(text: str) -> bool:
    return bool(re.fullmatch(r"\(\d{1,2}\)", re.sub(r"\s+", "", normalize_text(text))))


def is_formula_like(text: str) -> bool:
    stripped = normalize_text(text)
    if not stripped or re.fullmatch(r"https?://\S+", stripped, flags=re.I):
        return False
    compact = re.sub(r"\s+", "", stripped)
    lower_compact = compact.lower()
    if re.fullmatch(r"\(\d{1,2}\)|i[∈e]s", lower_compact):
        return True
    if any(term in lower_compact for term in ("argmin", "available_bw", "segment_size*cwnd")):
        return True
    symbol_count = len(re.findall(r"[=+\-−*/_|{}()[\]<>≤≥∈∉∑Σαβγπσϕφμ]", compact))
    word_count = len(re.findall(r"[A-Za-z]{3,}", stripped))
    if word_count >= 3 and re.search(r"\bis\b", stripped, flags=re.I) and symbol_count <= 4:
        return False
    return len(compact) >= 8 and symbol_count >= 3 and word_count <= 3


def is_formula_or_code_block(text: str) -> bool:
    normalized = normalize_text(text)
    if not normalized:
        return False
    if is_code_listing_block(normalized) or is_formula_like(normalized):
        return True
    symbol_count = len(re.findall(r"[=^∀∃<>≤≥∧∨()[\],]", normalized))
    latin_count = len(re.findall(r"[A-Za-z]", normalized))
    word_count = len(re.findall(r"[A-Za-z]{2,}", normalized))
    if (len(normalized) > 120 and word_count >= 12) or (word_count >= 2 and not re.search(r"[=^∀∃<>≤≥∧∨]", normalized)):
        return False
    if word_count >= 4 and re.search(r"\bis\b", normalized, flags=re.I) and symbol_count < 8:
        return False
    return symbol_count >= 3 and latin_count <= max(30, len(normalized) * 0.8)


def is_numeric_metric_cell(text: str) -> bool:
    normalized = normalize_text(text)
    if not normalized or cjk_char_count(normalized) > 0 or len(normalized) > 120 or not re.search(r"\d", normalized):
        return False
    if len(latin_words(normalized)) > 8 or english_function_word_count(normalized) >= 2 or is_prose_row_text(normalized):
        return False
    if re.search(r"[.!?][\"')\]）】”’]*\s+[A-Z][a-z]", normalized):
        return False
    return bool(
        "%" in normalized
        or normalized.startswith("~")
        or re.search(r"(?i)\b\d+(?:\.\d+)?\s*(?:[KMGTPE]?i?B|GB/s|MB/s|KB/s|TB/s|ms|ns|us|µs|s|%)\b", normalized)
        or re.search(r"\d+(?:\.\d+)?\s*[x×]", normalized, flags=re.I)
    )


def is_fragmented_narrow_table_cell(block) -> bool:
    text = normalize_text(block.get("text", ""))
    lines = [line.strip() for line in text.split("\n") if line.strip()]
    if len(lines) < 3 or cjk_char_count(text) > 0:
        return False
    if block.get("xMax", 0) - block.get("xMin", 0) > 95.0 or block.get("yMax", 0) - block.get("yMin", 0) < 42.0:
        return False
    if any(len(line) > 18 for line in lines) or sum(" " in line for line in lines) > 1:
        return False
    joined = " ".join(lines)
    return not re.search(r"[.!?。！？]", joined) and bool(re.search(r"[A-Za-z0-9]", joined))


def should_preserve_as_image(block) -> bool:
    if block.get("preserve_image"):
        return True
    text = block.get("text", "")
    return (
        is_visual_caption(text)
        or is_formula_like(text)
        or is_numeric_metric_cell(text)
        or is_fragmented_narrow_table_cell(block)
    )


def is_reference_heading(text: str) -> bool:
    return bool(re.fullmatch(r"(?i)references|bibliography", normalize_text(text)))


def flattened_bibliography_text(text: str) -> str:
    normalized = re.sub(r"(?<=\w)-\n(?=\w)", "", normalize_text(text))
    return re.sub(r"\s+", " ", normalized).strip()


def _reference_marker_and_body(text: str, *, first_line_only: bool = False) -> tuple[str, str] | None:
    source = text if first_line_only else normalize_text(text)
    body_pattern = r"[^\n]+" if first_line_only else r".+$"
    match = re.match(rf"^[^\S\n]*(?P<marker>{REFERENCE_MARKER_RE})[^\S\n]*(?P<body>{body_pattern})", source, flags=0 if first_line_only else re.S)
    if not match:
        return None
    marker, body = match.group("marker"), match.group("body").strip()
    if not marker.startswith("[") and not re.match(r"[^\W\d_]", body):
        return None
    return marker, body if first_line_only else flattened_bibliography_text(body)


def looks_like_reference_item_line(text: str) -> bool:
    parsed = _reference_marker_and_body(text, first_line_only=True)
    if not parsed:
        return False
    marker, body = parsed
    bracketed = marker.startswith("[")
    first_word_match = re.match(r"([A-Za-z][A-Za-z-]*)\b", body)
    if bracketed and first_word_match:
        first_word = first_word_match.group(1)
        if first_word[0].islower() and first_word.lower() not in {"da", "de", "del", "den", "der", "la", "le", "van", "von"}:
            return False
    comma_match = re.match(rf"{REFERENCE_AUTHOR_TOKEN_RE}(?:[ \t]+{REFERENCE_AUTHOR_TOKEN_RE}){{0,6}}\s*,", body)
    if comma_match:
        if bracketed:
            return True
        return bool(
            re.match(rf"{REFERENCE_AUTHOR_TOKEN_RE},[ \t]*(?:[A-Z]\.?\s*){{1,4}}", body)
            or author_segment_looks_like_reference(comma_match.group(0).rstrip(", \t"))
        )
    period_match = re.match(rf"(?P<author>{REFERENCE_AUTHOR_TOKEN_RE}(?:[ \t]+{REFERENCE_AUTHOR_TOKEN_RE}){{0,5}})\.[ \t]+\S", body)
    if not period_match:
        return False
    author_words = re.findall(r"[^\W\d_]+", period_match.group("author"))
    if not author_words or (not bracketed and (len(author_words) < 2 or not author_segment_looks_like_reference(period_match.group("author")))):
        return False
    return not (len(author_words) >= 2 and all(word.isupper() and len(word) > 1 for word in author_words))


def author_segment_looks_like_reference(authors: str) -> bool:
    authors = authors.strip()
    if not (4 <= len(authors) <= 220) or re.match(r"(?i)^(the|this|that|we|our|in|for|from|appendix|table|figure)\b", authors):
        return False
    name_words = re.findall(r"\b[A-Z][A-Za-zÀ-ÖØ-öø-ÿ'’-]{1,}\b", authors)
    if len(name_words) < 2:
        return False
    if re.fullmatch(r"[A-Z][A-Za-zÀ-ÖØ-öø-ÿ'’-]{1,}(?:\s+[A-Z]\.?)?\s+[A-Z][A-Za-zÀ-ÖØ-öø-ÿ'’-]{1,}", authors):
        return True
    return (
        "," in authors
        or bool(re.search(r"(?i)\b(?:and|et\s+al)\b|\b[A-Z]\.", authors))
        or len(name_words) >= 3
    )


def _has_reference_venue(text: str) -> bool:
    match = REFERENCE_VENUE_CUE_RE.search(text)
    if not match:
        return False
    prefix = text[: match.start()]
    return any(sep in prefix for sep in (". ", "; ", ", ", ": ")) or prefix.lower().startswith("in ")


def _reference_match(text: str) -> tuple[bool, bool, bool]:
    """Return (reference_like, start_like, has_marker) without building unused field dicts."""
    normalized = strip_journal_footer_lines(normalize_text(text))
    flat = flattened_bibliography_text(normalized)
    marker_body = _reference_marker_and_body(normalized)
    has_marker = marker_body is not None
    if marker_body is not None:
        _, flat = marker_body
    author_year = re.match(rf"^(?P<authors>.{{4,220}}?)\.\s*(?P<date>{REFERENCE_YEAR_RE})\.\s*(?P<rest>.+)$", flat)
    if author_year and author_segment_looks_like_reference(author_year.group("authors")):
        return True, True, has_marker
    has_date = bool(re.search(rf"\b{REFERENCE_YEAR_RE}\b", flat))
    has_venue = _has_reference_venue(flat)
    has_locator = bool(_REFERENCE_LOCATOR_RE.search(flat))
    if has_marker:
        return bool(flat and (has_date or has_venue or has_locator)), False, True
    if has_date:
        return bool(len(flat) <= 240 and not is_prose_row_text(flat) and has_venue), False, False
    return bool(len(flat) <= 260 and not is_prose_row_text(flat) and has_venue and has_locator), False, False


def looks_like_reference_item(text: str) -> bool:
    normalized = normalize_text(text)
    return any(looks_like_reference_item_line(line) for line in normalized.splitlines()) or _reference_match(normalized)[0]


def starts_reference_item(text: str) -> bool:
    normalized = normalize_text(text)
    for line in normalized.splitlines():
        if line.strip():
            return looks_like_reference_item_line(line) or _reference_match(normalized)[1]
    return False


def is_journal_footer_text(text: str) -> bool:
    key = compact_alpha_text(text)
    return bool(
        key
        and "acm" in key
        and ("transactions" in key or "transactlons" in key)
        and any(token in key for token in ("programming", "programmmg", "languagesandsystems", "lanwages"))
        and "vol" in key
        and re.search(r"(?:19|20)\d{2}", key)
    )


def strip_journal_footer_lines(text: str) -> str:
    lines = text.split("\n")
    cleaned = [
        line for idx, line in enumerate(lines)
        if not (
            idx >= max(0, len(lines) - 3)
            and (
                is_journal_footer_text(line)
                or re.search(r"(?i)ACM\s+Transactions|Programming\s+Languages\s+and\s+Systems", line)
            )
        )
    ]
    return normalize_text("\n".join(cleaned))


def is_running_header_text(text: str) -> bool:
    return bool(
        is_page_number(text)
        or is_decorated_ocr_page_number_text(text, allow_cjk_noise=True)
        or re.fullmatch(r"[A-Z][A-Za-z-]+(?:\s+[A-Z][A-Za-z-]+){0,3}", text)
    )


def is_running_header_fragment(block) -> bool:
    text = normalize_text(block.get("text", ""))
    return (
        block.get("page", 1) > 1
        and block["yMin"] < 62.0
        and (block["yMax"] - block["yMin"]) <= 28.0
        and len(text) <= 140
        and is_running_header_text(text)
    )


def _is_header_footer_block(block, text: str) -> bool:
    if re.sub(r"\s+", "", text.lower()) == "checkforupdates" or is_running_header_fragment(block):
        return True
    page = block.get("page", 1)
    if page == 1 and block["yMin"] > 540 and len(text) < 50:
        return True
    if page == 1 and block["yMin"] <= 72.0 and len(text) <= 180:
        lower = text.lower()
        if (
            re.fullmatch(r"\(?20\d{2}\)?\s+\d{1,4}:\d{1,5}", text)
            or re.match(r"(?i)^(?:journal|proceedings)\s+of\b", text)
            or (
                any(marker in lower for marker in ("journal of", "transactions on", "proceedings of", "vol.", "issn"))
                and re.search(r"\b20\d{2}\b|\bvol\.|\bno\.", lower)
            )
        ):
            return True
    return page > 1 and block["yMin"] > 700.0 and len(text) <= 40 and bool(re.fullmatch(r"[A-Z][A-Z0-9&./-]{1,16}\s+20\d{2}", text))


def mark_running_headers(pages, lines_by_page=None):
    """Attach source evidence before cleaning merged header/body blocks."""
    seen: dict[str, set[int]] = {}
    for page_num, blocks in pages:
        for block in blocks:
            lines = normalize_text(block.get("text", "")).splitlines()
            if page_num > 1 and block["yMin"] < 62 and lines and is_running_header_text(lines[0]):
                seen.setdefault(lines[0], set()).add(page_num)
    result = []
    for page_num, blocks in pages:
        page_rows = (lines_by_page or {}).get(page_num, [])
        marked = []
        for block in blocks:
            lines = normalize_text(block.get("text", "")).splitlines()
            header = lines[0] if len(lines) > 1 else ""
            confirmed = bool(header and len(seen.get(header, ())) >= 2 and block["yMin"] < 62 and page_num > 1)
            if header and page_rows:
                rows = sorted(
                    [row for row in page_rows
                     if block["yMin"] - 1 <= row["bbox"][1] and row["bbox"][3] <= block["yMax"] + 1
                     and block["xMin"] - 1 <= row["bbox"][0] and row["bbox"][2] <= block["xMax"] + 1],
                    key=lambda row: (row["bbox"][1], row["bbox"][0]),
                )
                if len(rows) >= 2 and normalize_text(rows[0]["text"]) == header:
                    box = rows[0]["bbox"]
                    confirmed |= (
                        is_running_header_fragment({"page": page_num, "yMin": box[1], "yMax": box[3], "text": header})
                        and rows[1]["bbox"][1] - box[3] >= max(8.0, box[3] - box[1])
                    )
            marked.append({**block, "running_header": header} if confirmed else block)
        result.append((page_num, marked))
    return result


def same_reference_column(block, seed) -> bool:
    width = min(block["xMax"] - block["xMin"], seed["xMax"] - seed["xMin"])
    overlap_ratio = bbox_overlap_width(block_bbox(block), block_bbox(seed)) / width if width > 0 else 0.0
    return overlap_ratio >= 0.35 or abs(block["xMin"] - seed["xMin"]) <= 36.0


def block_looks_like_reference_continuation(block) -> bool:
    text = flattened_bibliography_text(block.get("text", ""))
    if not text or is_page_number(text) or is_heading_text(text) or is_visual_caption(text) or text.startswith(("•", "-", "–")):
        return False
    ref_like, start_like, has_marker = _reference_match(text)
    if ref_like and not start_like and not has_marker:
        return True
    if len(text) > 360 and not ref_like:
        return False
    lower = text.lower()
    if any(cue in lower for cue in REFERENCE_VENUE_CUES) or re.search(r"\b(?:pages?\s+\d|pp\.\s*\d|arxiv:\d|abs/\d)", lower):
        return True
    return len(text) <= 260 and bool(re.match(r"^[a-z][^.!?]{8,}[.!?]\s+(?:in|journal|proceedings|pages?)\b", lower))


def reference_block_ids(blocks) -> set[str]:
    sorted_blocks = sorted(blocks, key=lambda item: (item["yMin"], item["xMin"]))
    heading_y = next((b["yMin"] for b in sorted_blocks if is_reference_heading(b.get("text", ""))), None)
    if heading_y is not None:
        return {
            b["id"] for b in sorted_blocks
            if b["yMin"] >= heading_y and normalize_text(b.get("text", "")) and not is_page_number(normalize_text(b.get("text", "")))
        }
    seed_blocks = [
        b for b in sorted_blocks
        if (text := normalize_text(b.get("text", ""))) and not is_page_number(text)
        and (starts_reference_item(text) or looks_like_reference_item(text))
    ]
    ids = {b["id"] for b in seed_blocks}
    if not seed_blocks:
        return ids
    for b in sorted_blocks:
        text = normalize_text(b.get("text", ""))
        if text and not is_page_number(text) and b["id"] not in ids:
            if block_looks_like_reference_continuation(b) and any(same_reference_column(b, seed) for seed in seed_blocks):
                ids.add(b["id"])
    return ids


def apply_reference_continuation(blocks, classes: dict[str, str], in_reference_section: bool):
    non_page = [
        b for b in sorted(blocks, key=lambda item: (item["yMin"], item["xMin"]))
        if (text := normalize_text(b.get("text", ""))) and not is_page_number(text)
    ]
    top_blocks = [b for b in non_page[:8] if b["yMin"] <= 260.0]
    force_reference_page = in_reference_section and any(
        starts_reference_item(b.get("text", "")) or looks_like_reference_item(b.get("text", "")) or block_looks_like_reference_continuation(b)
        for b in top_blocks
    )
    if force_reference_page:
        classes = dict(classes)
        for block_id in reference_block_ids(blocks):
            classes[block_id] = "reference"
    return classes, ("reference" in classes.values()), force_reference_page


def same_heading_line(block, other) -> bool:
    vertical = bbox_overlap_height(block_bbox(block), block_bbox(other))
    min_height = max(1.0, min(block["yMax"] - block["yMin"], other["yMax"] - other["yMin"]))
    return vertical / min_height >= 0.45 and 0 <= other["xMin"] - block["xMax"] <= HEADING_NUMBER_TITLE_MAX_GAP_PT


def short_heading_text(text: str) -> str:
    first_line = normalize_text(text).split("\n", 1)[0].strip()
    if not first_line or len(first_line) > HEURISTIC_HEADING_MAX_CHARS:
        return ""
    if first_line.count(".") > 2 and not re.match(r"^\d+(?:\.\d+)*\.?\s+", first_line):
        return ""
    return first_line


def _starts_heading_title(text: str, *, allow_period: bool = False) -> bool:
    title = short_heading_text(text)
    return bool(title and re.match(r"[A-Z]", title) and (allow_period or not title.endswith(".")))


def heuristic_heading_from_block(block):
    text = short_heading_text(block.get("text", ""))
    if not text:
        return None
    if re.fullmatch(r"(?i)abstract|acknowledg(?:e)?ments?|references|bibliography", text) or re.match(r"(?i)^appendix(?:\s|$)", text):
        return 1, text
    match = re.match(r"^(\d+(?:\.\d+)*)(?:\.)?\s+(.+)$", text)
    if not match:
        return None
    title = match.group(2).strip()
    if not _starts_heading_title(title) or re.match(r"(?i)question:", title):
        return None
    return min(4, match.group(1).count(".") + 1), text


def standalone_heading_number_text(text: str) -> str:
    candidate = normalize_text(text).split("\n", 1)[0].strip()
    if not STANDALONE_HEADING_NUMBER_RE.fullmatch(candidate):
        return ""
    number = candidate.rstrip(".")
    parts = [int(part) for part in number.split(".") if part.isdigit()]
    if not parts or not (0 < parts[0] <= 30) or any(part > 99 for part in parts[1:]):
        return ""
    return number


def has_appendix_heading_title_to_right(block, blocks) -> bool:
    candidate = normalize_text(block.get("text", "")).split("\n", 1)[0].strip().rstrip(".")
    if not re.fullmatch(r"[A-Z](?:\.\d+){0,3}", candidate):
        return False
    return any(
        other["id"] != block["id"] and same_heading_line(block, other) and _starts_heading_title(other.get("text", ""))
        for other in blocks
    )


def has_standalone_heading_number_to_left(block, blocks) -> bool:
    return any(
        other["id"] != block["id"]
        and standalone_heading_number_text(other.get("text", ""))
        and same_heading_line(other, block)
        for other in blocks
    )


def is_standalone_heading_pair_member(block, blocks) -> bool:
    if standalone_heading_number_text(block.get("text", "")) and any(
        other["id"] != block["id"]
        and same_heading_line(block, other)
        and _starts_heading_title(other.get("text", ""), allow_period=True)
        for other in blocks
    ):
        return True
    return has_standalone_heading_number_to_left(block, blocks)


def standalone_heading_number_pairs(blocks, classes: dict[str, str] | None = None):
    pairs, used_ids = [], set()
    sorted_blocks = sorted(blocks, key=lambda item: (item.get("block_index", 0), item["yMin"], item["xMin"]))
    for block in sorted_blocks:
        if block["id"] in used_ids or should_preserve_as_image(block):
            continue
        number_text = standalone_heading_number_text(block.get("text", ""))
        if not number_text:
            continue
        candidates = []
        for other in sorted_blocks:
            if other["id"] == block["id"] or other["id"] in used_ids or should_preserve_as_image(other):
                continue
            if classes and classes.get(other["id"]) in _NON_HEADING_PAIR_CLASSES:
                continue
            if not same_heading_line(block, other):
                continue
            title = short_heading_text(other.get("text", ""))
            if not (_starts_heading_title(title) and not is_reference_heading(title) and not contains_visual_caption(title) and not re.match(r"(?i)question:", title)):
                continue
            center_delta = abs(bbox_center(block_bbox(block))[1] - bbox_center(block_bbox(other))[1])
            candidates.append((other["xMin"] - block["xMax"], center_delta, other.get("block_index", 0), other))
        if candidates:
            title_block = min(candidates, key=lambda item: item[:3])[3]
            pairs.append((block, title_block, number_text))
            used_ids.update((block["id"], title_block["id"]))
    return pairs


def is_heading_text(text: str) -> bool:
    first = normalize_text(text).split("\n", 1)[0].strip()
    if is_reference_heading(first):
        return False
    compact = re.sub(r"\s+", "", first)
    if re.match(r"^\d+(?:\.\d+)+(?:[A-Z]|[I1l]/O|1/O|I/O)", compact):
        return True
    if re.match(r"^\d+(?:\.\d+)*(?:\.[A-Z][A-Z0-9 /&-]{2,80}$|\.?[ \t]+[A-Z](?:[A-Za-z0-9 ,/&().-]{2,80}|[A-Za-z0-9 /&-]+)$)", first):
        return True
    if re.fullmatch(r"[A-Z][A-Z0-9 /&-]{3,80}", first):
        return 2 <= len(first.split()) <= 8 or first in STRUCTURAL_ALL_CAPS_HEADINGS
    return False


def is_title_block(block) -> bool:
    text = normalize_text(block.get("text", ""))
    if block.get("page") != 1 or not text or len(text) > 180 or block["yMin"] >= 150:
        return False
    if re.search(r"[@]|https?://|arxiv:", text, flags=re.I) or re.search(r"[.!?][\"')\]）】”’]*\s*$", text):
        return False
    words = latin_words(text)
    if len(words) < 3 and not (block["yMin"] < 90 and len(words) >= 2):
        return False
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) > 3:
        return False
    if "\n" in text:
        return block["yMax"] <= 185 and any(len(line) >= 24 for line in lines)
    return block["yMin"] < 120 and len(text) <= 140


def _book_chapter_title_candidate(block) -> bool:
    text = normalize_text(block.get("text", ""))
    if not text or len(text) > 140 or is_page_number(text) or is_reference_heading(text) or is_visual_caption(text):
        return False
    if is_formula_like(text) or re.search(r"[@]|https?://|arxiv:", text, flags=re.I) or re.search(r"[.!?][\"')\]）】”’]*\s*$", text):
        return False
    if not (1 <= len(latin_words(text)) <= 12):
        return False
    return source_requires_chinese_translation(text) or bool(re.fullmatch(r"[A-Z][A-Za-z0-9 ,/&().:'-]{1,139}", text))


def book_chapter_heading_ids(blocks) -> tuple[set[str], set[str]]:
    """Detect book chapter openers split as 'Chapter N' plus a following title."""
    label_ids: set[str] = set()
    title_ids: set[str] = set()
    sorted_blocks = sorted(blocks, key=lambda item: (item["yMin"], item["xMin"]))
    for idx, block in enumerate(sorted_blocks):
        if not re.fullmatch(r"(?i)chapter\s+\d{1,3}", normalize_text(block.get("text", ""))):
            continue
        candidates = [
            (other["yMin"] - block["yMax"], abs((other["xMin"] + other["xMax"]) - (block["xMin"] + block["xMax"])), other)
            for other in sorted_blocks[idx + 1 : idx + 5]
            if -2.0 <= other["yMin"] - block["yMax"] <= 90.0
            and abs(other["xMin"] - block["xMin"]) <= 48.0
            and other["yMax"] - other["yMin"] >= 10.0
            and _book_chapter_title_candidate(other)
        ]
        if candidates:
            label_ids.add(block["id"])
            title_ids.add(min(candidates, key=lambda item: item[:2])[2]["id"])
    return label_ids, title_ids


def should_preserve_first_page_metadata_as_image(block) -> bool:
    text = normalize_text(block.get("text", ""))
    if block.get("page") != 1 or not text:
        return False
    if block["xMax"] <= 70.0 and block["yMin"] < 600.0 and "arXiv:" in text:
        return True
    if not (80.0 <= block["yMin"] <= 380.0) or len(text) > 220:
        return False
    if "@" in text:
        return bool(re.search(r"[A-Za-z]", text))
    return (
        140.0 <= block["yMin"] <= 340.0
        and text.lower() not in {"abstract", "introduction", "references"}
        and not re.search(r"\d|[:;!?]", text)
        and 1 <= len(re.findall(r"[A-Za-z][A-Za-z.'-]*", text)) <= 5
        and english_function_word_count(text) == 0
    )


def is_code_like_line(line: str) -> bool:
    line = line.strip()
    if not line:
        return False
    if line.startswith("//") or any(marker in re.sub(r"\s+", "", line.lower()) for marker in _PSEUDOCODE_LINE_MARKERS):
        return True
    if re.search(r"\b(?:python|numactl|ncu|nsys|pip|conda|torchrun)\b", line) and "--" in line:
        return True
    if line.endswith((",", ";", "\\")) and re.search(r"[()<>*_:]", line):
        return True
    if any(pattern.search(line) for pattern in _CODE_LINE_PATTERNS):
        return True
    return bool(re.fullmatch(r"[A-Za-z_][\w.>\-]*(?:\([^)]*\))?;?", line) and re.search(r"[._:]", line))


def is_code_listing_block(text: str) -> bool:
    lines = [line.strip() for line in normalize_text(text).split("\n") if line.strip()]
    if len(lines) < 2:
        return False
    code_markers = sum(is_code_like_line(line) for line in lines)
    if len(lines) >= 5:
        block_markers = sum(is_code_like_line(line) or any(p.search(line) for p in _BLOCK_ONLY_CODE_PATTERNS) for line in lines)
    else:
        block_markers = code_markers
    prose_like = sum(
        (len(re.findall(r"[A-Za-z][A-Za-z-]{2,}", line)) >= 5
         and any(w.lower() in ENGLISH_FUNCTION_WORDS for w in re.findall(r"[A-Za-z]+", line)))
        or bool(re.match(r"(?i)^\s*(?:proof|theorem|lemma|corollary|for our|informally)\b", line))
        for line in lines
    )
    if prose_like >= max(2, len(lines) // 3) and block_markers < max(3, len(lines) * 0.55):
        return False
    return code_markers >= max(2, math.ceil(len(lines) * 0.35)) or (
        len(lines) >= 5 and block_markers >= max(3, math.ceil(len(lines) * 0.50))
    )


def is_code_row_text(text: str) -> bool:
    lines = [line.strip() for line in normalize_text(text).split("\n") if line.strip()]
    if not lines or len(lines) > 2:
        return False
    if all(re.match(r"^(?:[A-Za-z_][\w.:>\-]*\s*)?=\s*[^=].*;?$", line) or is_code_like_line(line) for line in lines):
        return True
    compact = re.sub(r"\s+", "", " ".join(lines).lower())
    return any(marker in compact for marker in _PSEUDOCODE_ROW_MARKERS) or bool(
        re.match(r"(?i)^(?:(?:if|then|else|while|return|end)\b|for\b.+\bdo\b)", lines[0])
    )


def is_code_line_number_block(text: str) -> bool:
    lines = [line.strip() for line in normalize_text(text).split("\n") if line.strip()]
    return bool(lines) and len(lines) <= 20 and all(re.fullmatch(r"\d{1,3}", line) for line in lines)


def is_prose_row_text(text: str) -> bool:
    normalized = normalize_text(text)
    if not normalized or is_code_row_text(normalized) or is_code_line_number_block(normalized):
        return False
    if cjk_char_count(normalized) >= 4 or (len(latin_words(normalized)) >= 5 and english_function_word_count(normalized) >= 1):
        return True
    return bool(re.match(r"(?i)^\s*(?:proof|theorem|lemma|corollary|claim|because|therefore|first|second|now|we|the)\b", normalized))


def is_visual_row_text(text: str) -> bool:
    normalized = normalize_text(text)
    return (
        contains_visual_caption(normalized)
        or is_formula_or_code_block(normalized)
        or is_numeric_metric_cell(normalized)
        or is_code_row_text(normalized)
        or is_code_line_number_block(normalized)
    )


def is_body_enumeration_line(text: str) -> bool:
    return bool(re.match(r"^\(\d+\)\s+[A-Za-z][A-Za-z0-9() ]+\bis\b", normalize_text(text)))


def is_non_prose_identifier_text(text: str) -> bool:
    normalized = normalize_text(text)
    if not normalized or all(re.fullmatch(r"https?://\S+", token, flags=re.I) for token in normalized.split()):
        return True
    if normalized.startswith(("©", "Copyright ")) or "all rights reserved" in normalized.lower():
        return True
    if is_formula_or_code_block(normalized) or is_code_row_text(normalized):
        return True
    words = latin_words(normalized)
    if not words or english_function_word_count(normalized) > 0:
        return False
    if len(normalized) <= 90 and not re.search(r"[.!?]\s+[A-Z]", normalized):
        return True
    return (
        len(normalized) <= 180
        and len(words) >= 6
        and not re.search(r"[.!?]", normalized)
        and all(re.fullmatch(r"[A-Z][A-Za-zÀ-ÖØ-öø-ÿ-]+", word) for word in words)
    )


def source_requires_chinese_translation(text: str) -> bool:
    cleaned = strip_journal_footer_lines(text)
    if is_body_enumeration_line(cleaned):
        return True
    if is_non_prose_identifier_text(cleaned) or len(latin_words(cleaned)) < 4:
        return False
    if re.fullmatch(r"\d+(?:\.\d+)*\.?\s+(?:[A-Z][A-Za-z0-9-]*\s*){2,8}", normalize_text(cleaned)):
        return False
    return len(cleaned) >= 30 or english_function_word_count(cleaned) >= 1


def translation_appears_untranslated(source_text: str, translated_text: str) -> bool:
    translated = strip_journal_footer_lines(translated_text)
    if not source_requires_chinese_translation(source_text):
        return False
    if not translated:
        return True
    source_compact = compact_alpha_text(strip_journal_footer_lines(source_text))
    if source_compact and source_compact == compact_alpha_text(translated):
        return True
    chinese_chars = cjk_char_count(translated)
    words = latin_words(translated)
    function_words = english_function_word_count(translated)
    latin_chars = sum(len(word) for word in words)
    if chinese_chars >= 20 or (chinese_chars >= 8 and chinese_chars >= latin_chars * 0.35):
        return False
    return (
        (chinese_chars == 0 and len(words) >= 3)
        or (function_words >= 3 and chinese_chars < 5)
        or (len(translated) >= 80 and function_words >= 6 and latin_chars > max(40, chinese_chars * 1.2))
    )


def classify_blocks(blocks, visual_regions) -> dict[str, str]:
    classes = {}
    visual_ids = {source_id for region in visual_regions for source_id in region["source_ids"]}
    references = reference_block_ids(blocks)
    chapter_label_ids, chapter_title_ids = book_chapter_heading_ids(blocks)
    for block in sorted(blocks, key=lambda item: (item["yMin"], item["xMin"])):
        text = normalize_text(block.get("text", ""))
        if not text:
            continue
        bid = block["id"]
        if is_page_number(text) or ((block["yMin"] < 70.0 or block["yMin"] > 560.0) and is_decorated_ocr_page_number_text(text, allow_cjk_noise=True)):
            classes[bid] = "page_number"
        elif block["yMin"] > 560 and is_journal_footer_text(text) and not strip_journal_footer_lines(text).strip():
            classes[bid] = "journal_footer"
        elif _is_header_footer_block(block, text):
            classes[bid] = "header_footer"
        elif bid in references:
            classes[bid] = "reference"
        elif bid in chapter_label_ids:
            classes[bid] = "heading"
        elif bid in chapter_title_ids:
            classes[bid] = "title"
        elif bid in visual_ids:
            classes[bid] = "formula_region" if is_formula_or_code_block(text) else "figure_region"
        elif is_reference_heading(text) or starts_reference_item(text):
            classes[bid] = "reference"
        elif is_formula_like(text):
            classes[bid] = "formula_region"
        elif is_heading_text(text):
            classes[bid] = "heading"
        elif is_title_block(block):
            classes[bid] = "title"
        else:
            classes[bid] = "body"
    return classes
