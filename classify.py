import math
import re

HEURISTIC_HEADING_MAX_CHARS = 120
HEADING_NUMBER_TITLE_MAX_GAP_PT = 90.0
NORMAL_TRANSLATED_CLASSES = {"body", "heading", "subheading", "title", "caption", "footnote"}
ENGLISH_FUNCTION_WORDS = frozenset(
    "a an and are as be because by can for from has have if in is it not of on or that the their then there this to we where which with".split()
)
STRUCTURAL_ALL_CAPS_HEADINGS = {
    "ABSTRACT", "ACKNOWLEDGEMENTS", "ACKNOWLEDGMENTS", "APPENDIX", "BACKGROUND", "BIBLIOGRAPHY", "CONCLUSION",
    "CONCLUSIONS", "DISCUSSION", "EVALUATION", "EXPERIMENTS", "IMPLEMENTATION", "IMPLEMENTATIONS", "INTRODUCTION",
    "LIMITATIONS", "METHODOLOGY", "METHODS", "PRELIMINARIES", "REFERENCES", "RELATED WORK", "RESULTS",
}
_URL_RE = re.compile(r"https?://\S+", flags=re.I)
_SENTENCE_END_RE = re.compile(r"[.!?][\"')\]）】”’]*")
_CAPTION_NUM = r"\d+[0-9il]*(?:[-‐‑‒–—.]\d+[0-9il]*)?"
_CAPTION_RE = re.compile(rf"^(?:fig\.?|figure|table){_CAPTION_NUM}[:.|]")
_TABLE_CAPTION_RE = re.compile(rf"^table{_CAPTION_NUM}[:.|]")
_CAPTION_SPACE_RE = re.compile(r"^(?:Fig\.?|Figure|Table)\s+\d+(?:[-‐‑‒–—.]\d+)?\s+([A-Z])")
_TABLE_CAPTION_SPACE_RE = re.compile(r"^Table\s+\d+(?:[-‐‑‒–—.]\d+)?\s+([A-Z])")
_CAPTION_PROSE_VERB_RE = re.compile(r"^(?:Fig\.?|Figure|Table)\s+\d+(?:[-‐‑‒–—.]\d+)?\s+(?:shows?|summarizes?|lists?|compares?|presents?|illustrates?|depicts?|reports?|gives?|provides?|describes?|contrasts?|maps?|captures?)\b", flags=re.I)
_AFFILIATION_RE = re.compile(r"(?i)\b(?:university|institute|laboratory|department|college|school|faculty|corresponding\s+author|correspondence|disclaimer|all\s+rights\s+reserved)\b|[†‡*]")
_HEADER_TITLE_RE = re.compile(r"[A-Z][A-Za-z-]+(?:\s+[A-Z][A-Za-z-]+){0,3}")
_REF_YEAR_RE = r"(?:18|19|20)\d{2}[a-z]?"
_REF_VENUE_RE = re.compile(
    r"\b(?:proceedings|conference|journal|transactions|workshop|symposium|"
    r"association for computational|international conference|advances in neural|"
    r"machine learning|natural language|empirical methods|technical report|"
    r"arxiv|corr|acl|emnlp|naacl|conll|iclr|nips|neurips|bulletin)\b",
    flags=re.I,
)
_REF_LOCATOR_RE = re.compile(
    r"(?i)\b(?:\d{1,4}\s*\(\d{1,4}\)\s*:\s*\d{1,5}|(?:pages?|pp\.?)\s*\d{1,5}|"
    r"\d{1,5}\s*[–-]\s*\d{1,5}|(?:abs|arXiv):\d{4}\.\d{4,5}(?:v\d+)?|abs/\d{4}\.\d{4,5}(?:v\d+)?|doi:\S+)\b"
)
_CODE_LINE_PATTERNS = tuple(re.compile(p) for p in (
    r":=|;|::|->|<<|>>|#include|[{}]",
    r"^(?:import\s+[A-Za-z_][\w.]*(?:\s+as\s+[A-Za-z_]\w*)?$|from\s+[A-Za-z_][\w.]*\s+import\s+.+)",
    r"^(?:[A-Za-z_][\w.-]*\s+)?--[A-Za-z0-9][\w-]*(?:[=\s]\S+)*\s*\\?$",
    r"[A-Za-z_][\w.>\-]*\s*=\s*[^=]",
    r"(?i)^(?:(?:if|then|else|while|return|end[a-z]*|do|procedure)\b|for\b.+\bdo\b)",
    r"\b(?:if|while|for|switch)\s*\(",
    r"^(?:auto|const|static|def|class)\b",
    r"^[A-Za-z_][\w:<>]*\s*\([^)]*\)\s*(?:returns?\b|[:{;]?$)",
))
_NON_HEADING_PAIR_CLASSES = {"page_number", "header_footer", "reference", "figure_region", "formula_region"}


def normalize_text(text: str) -> str:
    return re.sub(r"[ \t]+", " ", re.sub(r"\n\s+", "\n", re.sub(r"\s+\n", "\n", text.replace("\xad", "")))).strip()


def _flatten_ref_text(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"(?<=\w)-\n(?=\w)", "", normalize_text(text))).strip()


def _nonempty_lines(text: str) -> list[str]:
    return [ln.strip() for ln in normalize_text(text).split("\n") if ln.strip()]


def cjk_char_count(text: str) -> int:
    return len(re.findall(r"[\u4e00-\u9fff]", text))


def latin_words(text: str) -> list[str]:
    return re.findall(r"[A-Za-z][A-Za-z-]{2,}", normalize_text(text))


def english_function_word_count(text: str) -> int:
    return sum(1 for w in latin_words(text) if w.lower() in ENGLISH_FUNCTION_WORDS)


def compact_alpha_text(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", normalize_text(text).lower())


def is_page_number(text: str) -> bool:
    s = normalize_text(text)
    if re.fullmatch(r"[·•]?\s*\d{1,3}\s*[·•.]?", s):
        return True
    c = re.sub(r"\s+", "", s)
    return 0 < len(c) <= 6 and bool(re.fullmatch(r"\D{0,2}\d{1,3}\D{0,2}", c)) and not re.search(r"[A-Za-z()\[\]{}]", c) and bool(re.search(r"[·•.]", c))


def is_trivial_keep(text: str) -> bool:
    s = text.strip()
    return not s or is_page_number(s) or bool(_URL_RE.fullmatch(s))


def is_visual_caption(text: str, *, table_only: bool = False, block=None) -> bool:
    first = normalize_text(text).split("\n", 1)[0].strip()
    if not first:
        return False
    pat = _TABLE_CAPTION_RE if table_only else _CAPTION_RE
    if pat.match(re.sub(r"\s+", "", first.lower())):
        return True
    space_pat = _TABLE_CAPTION_SPACE_RE if table_only else _CAPTION_SPACE_RE
    if space_pat.match(first) and not _CAPTION_PROSE_VERB_RE.match(first):
        if block is None or block.get("lead_bold") or float(block.get("font_size") or 0) <= 9.5:
            return True
    return False


def contains_visual_caption(text: str, *, block=None) -> bool:
    lines = _nonempty_lines(text)
    for idx, line in enumerate(lines):
        if not is_visual_caption(line, block=block if idx == 0 else None):
            continue
        if idx == 0:
            return True
        prefix = " ".join(lines[:idx])
        if len(re.findall(r"[A-Za-z]{3,}", prefix)) < 8 and not _SENTENCE_END_RE.search(prefix):
            return True
    return False


def is_standalone_equation_label(text: str) -> bool:
    return bool(re.fullmatch(r"[.,;]?\(\d{1,3}\)", re.sub(r"\s+", "", normalize_text(text))))


def is_formula_like(text: str) -> bool:
    s = normalize_text(text)
    if not s or _URL_RE.fullmatch(s):
        return False
    compact = re.sub(r"\s+", "", s)
    if re.fullmatch(r"[.,;]?\(\d{1,3}\)|i[∈e]s", compact.lower()) or "argmin" in compact.lower():
        return True
    symbols, words = len(re.findall(r"[=+\-−*/_|{}()[\]<>≤≥∈∉∑Σαβγπσϕφμ]", compact)), len(re.findall(r"[A-Za-z]{3,}", s))
    return not (words >= 3 and re.search(r"(?<![A-Za-z])is(?![A-Za-z])", s, flags=re.I) and symbols <= 4) and len(compact) >= 8 and symbols >= 3 and words <= 3


def is_code_like_line(line: str) -> bool:
    s = line.strip()
    return bool(s) and (
        s.startswith("//") or any(p.search(s) for p in _CODE_LINE_PATTERNS)
        or (s.endswith((",", ";", "\\")) and bool(re.search(r"[()<>*_:]", s)))
        or (bool(re.fullmatch(r"[A-Za-z_][\w.>\-]*(?:\([^)]*\))?;?", s)) and bool(re.search(r"[._:]", s)))
    )


def is_code_listing_block(text: str) -> bool:
    lines = _nonempty_lines(text)
    if len(lines) < 2:
        return False
    code_hits = sum(is_code_like_line(ln) for ln in lines)
    prose_hits = sum((len(latin_words(ln)) >= 5 and english_function_word_count(ln) >= 1)
                     or bool(re.match(r"(?i)^\s*(?:proof|theorem|lemma|corollary|for our|informally)\b", ln)) for ln in lines)
    return not (prose_hits >= max(2, len(lines) // 3) and code_hits < max(3, len(lines) * 0.55)) and code_hits >= max(2, math.ceil(len(lines) * 0.35))


def is_code_line_number_block(text: str) -> bool:
    lines = _nonempty_lines(text)
    return 0 < len(lines) <= 20 and all(re.fullmatch(r"\d{1,3}", ln) for ln in lines)


def is_formula_or_code_block(text: str, *, block=None) -> bool:
    s = normalize_text(text)
    if not s:
        return False
    if is_code_listing_block(s) or is_formula_like(s):
        return True
    if is_prose_row_text(s):
        return False
    if block is not None and block.get("has_math_font") and not is_visual_caption(s, block=block) and not is_heading_text(s, block=block):
        return True
    symbols, words = len(re.findall(r"[=^∀∃<>≤≥∧∨()[\],]", s)), len(re.findall(r"[A-Za-z]{2,}", s))
    return (not ((len(s) > 120 and words >= 12) or (words >= 2 and not re.search(r"[=^∀∃<>≤≥∧∨]", s))
                 or (words >= 4 and re.search(r"(?<![A-Za-z])is(?![A-Za-z])", s, flags=re.I) and symbols <= 7))
            and symbols >= 3 and len(re.findall(r"[A-Za-z]", s)) <= max(30, len(s) * 0.8))


def is_numeric_metric_cell(text: str) -> bool:
    s = normalize_text(text)
    if not s or cjk_char_count(s) > 0 or len(s) > 120 or not re.search(r"\d", s):
        return False
    if len(latin_words(s)) > 8 or english_function_word_count(s) >= 2 or is_prose_row_text(s) or re.search(r"[.!?][\"')\]）】”’]*\s+[A-Z][a-z]", s):
        return False
    return bool("%" in s or s.startswith("~")
                or re.search(r"(?i)\b\d+(?:\.\d+)?\s*(?:[KMGTPE]?i?B|GB/s|MB/s|KB/s|TB/s|ms|ns|us|µs|s|%)\b", s)
                or re.search(r"\d+(?:\.\d+)?\s*[x×]", s, flags=re.I))


_INLINE_PROSE_FUNC_RE = re.compile(
    r"(?<![A-Za-z])(?:" + "|".join(sorted(ENGLISH_FUNCTION_WORDS | {"let"})) + r")(?![A-Za-z])",
    flags=re.I,
)
_STRUCTURAL_EXEMPT_HEADER_RE = re.compile(r"(?i)appendix|references|bibliography|abstract|introduction|acknowledg(?:e)?ments?")


def _is_inline_math_prose_sentence(text: str) -> bool:
    if len(latin_words(text)) < 5 or re.search(r":=|;|::|->|<<|>>|#include", text):
        return False
    return len(_INLINE_PROSE_FUNC_RE.findall(text)) >= 2 and bool(re.search(r"[:.!?]\s*$", text))


def is_prose_row_text(text: str) -> bool:
    s = normalize_text(text)
    if not s or is_code_line_number_block(s):
        return False
    lines = _nonempty_lines(s)
    if len(lines) <= 2 and all(is_code_like_line(ln) for ln in lines):
        return _is_inline_math_prose_sentence(s)
    return (cjk_char_count(s) >= 4 or (len(latin_words(s)) >= 5 and english_function_word_count(s) >= 1)
            or bool(re.match(r"(?i)^\s*(?:proof|theorem|lemma|corollary|claim|because|therefore|first|second|now|we|the)\b", s)))


def should_preserve_as_image(block) -> bool:
    text = block.get("text", "")
    return bool(block.get("preserve_image") or block.get("is_rotated")) or is_visual_caption(text, block=block) or is_formula_like(text) or is_numeric_metric_cell(text)


def is_reference_heading(text: str) -> bool:
    return bool(re.fullmatch(r"(?i)references|bibliography", normalize_text(text)))


def _author_looks_like_ref(a: str) -> bool:
    a = a.strip()
    if not (4 <= len(a) <= 220) or re.match(r"(?i)^(the|this|that|we|our|in|for|from|appendix|table|figure)\b", a):
        return False
    names = re.findall(r"\b[A-Z][A-Za-zÀ-ÖØ-öø-ÿ'’-]{1,}\b", a)
    if len(names) < 2 or all(w.isupper() and len(w) > 1 for w in names):
        return False
    return "," in a or len(names) >= 3 or bool(re.search(r"(?i)\b(?:and|et\s+al)\b|\b[A-Z]\.", a)) or bool(
        re.fullmatch(r"[A-Z][A-Za-zÀ-ÖØ-öø-ÿ'’-]{1,}(?:\s+[A-Z]\.?)?\s+[A-Z][A-Za-zÀ-ÖØ-öø-ÿ'’-]{1,}", a)
    )


def looks_like_reference_item(text: str) -> bool:
    norm = normalize_text(text)
    for line in norm.splitlines():
        if not (m := re.match(r"^\s*(\[\d{1,3}\]|\d{1,3}\.)\s*(.+)$", line)):
            continue
        br, body = m.group(1).startswith("["), m.group(2).strip()
        if (not br and not re.match(r"[^\W\d_]", body)) or (
            br and (fw := re.match(r"([A-Za-z][A-Za-z-]*)\b", body)) and fw.group(1)[0].islower()
            and fw.group(1).lower() not in {"da", "de", "del", "den", "der", "la", "le", "van", "von"}
        ):
            continue
        if (cm := re.match(r"([^\W\d_][^\s,;:()\[\]{}]*(?:[ \t]+[^\W\d_][^\s,;:()\[\]{}]*){0,6})\s*([,.])[ \t]+\S", body)):
            lead, sep = cm.group(1), cm.group(2)
            ws = re.findall(r"[^\W\d_]+", lead)
            if ws and not (len(ws) >= 2 and all(w.isupper() and len(w) > 1 for w in ws)):
                if br or (sep == "," and re.match(r"[^\W\d_][^\s,;:()\[\]{}]*,[ \t]*(?:[A-Z]\.?\s*){1,4}", body)) or _author_looks_like_ref(lead):
                    return True
    flat = _flatten_ref_text(norm)
    marker = re.match(r"^(?:\[\d{1,3}\]|\d{1,3}\.)\s*(.+)$", flat)
    body = marker.group(1) if marker else flat
    if (ay := re.match(rf"^(.{{4,220}}?)\.\s*{_REF_YEAR_RE}\.\s*.+$", body)) and _author_looks_like_ref(ay.group(1)):
        return True
    vm = _REF_VENUE_RE.search(body)
    has_venue = bool(vm and (any(sep in body[:vm.start()] for sep in (". ", "; ", ", ", ": ")) or body[:vm.start()].lower().startswith("in ")))
    has_date, has_loc = bool(re.search(rf"\b{_REF_YEAR_RE}\b", body)), bool(_REF_LOCATOR_RE.search(body))
    has_url = bool(_URL_RE.search(body))
    ends_with_year = bool(re.search(rf"(?:,\s*|\.\s*|\s+){_REF_YEAR_RE}\.?(?:\s+(?:Accessed|Updated|Survey|GitHub|November|October|January|February|March|April|May|June|July|August|September|December|Official|Verified)\b.*)?$", body))
    first_seg = body.split(".", 1)[0].strip() if "." in body else ""
    if marker:
        return bool(body and (has_date or has_venue or has_loc or has_url))
    if len(body) <= 520 and has_url and has_date and not is_heading_text(body):
        return True
    if len(body) <= 520 and ends_with_year and first_seg and (_author_looks_like_ref(first_seg) or (len(first_seg) <= 40 and bool(re.fullmatch(r"[A-Z][A-Za-z0-9.&,\s-]+", first_seg)) and "." in body[len(first_seg) + 1:])):
        return True
    return len(body) <= 260 and not is_prose_row_text(body) and has_venue and (has_date or has_loc)


def block_looks_like_reference_continuation(block) -> bool:
    flat = _flatten_ref_text(block.get("text", ""))
    if not flat or is_page_number(flat) or is_heading_text(flat, block=block) or is_visual_caption(flat, block=block) or flat.startswith(("•", "-", "–")):
        return False
    if len(flat) > 360 and not looks_like_reference_item(flat):
        return False
    return bool(_REF_VENUE_RE.search(flat) or _REF_LOCATOR_RE.search(flat) or (_URL_RE.search(flat) and re.search(rf"\b{_REF_YEAR_RE}\b", flat))
                or (len(flat) <= 260 and re.match(r"^[a-z][^.!?]{8,}[.!?]\s+(?:in|journal|proceedings|pages?)\b", flat.lower())))


def _same_reference_column(a, b) -> bool:
    w = min(a["xMax"] - a["xMin"], b["xMax"] - b["xMin"])
    return abs(a["xMin"] - b["xMin"]) <= 36.0 or (w > 0 and max(0.0, min(a["xMax"], b["xMax"]) - max(a["xMin"], b["xMin"])) / w >= 0.35)


def reference_block_ids(blocks) -> set[str]:
    ordered = sorted(blocks, key=lambda b: (b["yMin"], b["xMin"]))
    if (hy := next((b["yMin"] for b in ordered if is_reference_heading(b.get("text", ""))), None)) is not None:
        return {b["id"] for b in ordered if b["yMin"] >= hy and (t := normalize_text(b.get("text", ""))) and not is_page_number(t)}
    seeds = [b for b in ordered if (t := normalize_text(b.get("text", ""))) and not is_page_number(t) and not is_heading_text(t, block=b) and not is_title_block(b) and looks_like_reference_item(t)]
    ids = {b["id"] for b in seeds}
    for b in ordered:
        t = normalize_text(b.get("text", ""))
        if seeds and t and not is_page_number(t) and b["id"] not in ids and block_looks_like_reference_continuation(b):
            if any(_same_reference_column(b, s) for s in seeds):
                ids.add(b["id"])
    return ids


def apply_reference_continuation(blocks, classes: dict[str, str], in_reference_section: bool):
    ordered = sorted(blocks, key=lambda b: (b["yMin"], b["xMin"]))
    non_pg = [b for b in ordered if (t := normalize_text(b.get("text", ""))) and not is_page_number(t)]
    top = non_pg[:8]
    starts_new_section = bool(non_pg and (
        classes.get(non_pg[0]["id"]) in {"title", "heading"}
        or re.match(r"(?i)^appendix\b", normalize_text(non_pg[0].get("text", "")))
    ) and not is_reference_heading(non_pg[0].get("text", "")))
    force_ref = in_reference_section and not starts_new_section and any(
        b["yMin"] <= 260.0 and (looks_like_reference_item(b.get("text", "")) or block_looks_like_reference_continuation(b))
        for b in top
    )
    if force_ref:
        ref_ids = reference_block_ids(blocks)
        ref_blocks = [b for b in non_pg if b["id"] in ref_ids]
        stop_y = next((b["yMin"] for b in non_pg if b["id"] not in ref_ids and (
            classes.get(b["id"]) in {"title", "heading"} or re.match(r"(?i)^appendix\b", normalize_text(b.get("text", "")))
        ) and (not ref_blocks or any(_same_reference_column(b, s) for s in ref_blocks))), None)
        for b in non_pg:
            if b["id"] in ref_ids or classes.get(b["id"]) in {"page_number", "header_footer", "figure_region", "formula_region", "title", "heading"}:
                continue
            if stop_y is not None and b["yMin"] >= stop_y:
                continue
            if ref_blocks and not any(_same_reference_column(b, s) for s in ref_blocks):
                continue
            t = normalize_text(b.get("text", ""))
            if not is_visual_caption(t, block=b) and not re.match(r"(?i)^appendix\b", t):
                ref_ids.add(b["id"])
        classes = {**classes, **{bid: "reference" for bid in ref_ids}}
    return classes, ("reference" in classes.values() and not starts_new_section), force_ref


def _strip_running_page_number(text: str, page_num: int | None = None) -> tuple[str, bool]:
    flat = " ".join(normalize_text(text).split())
    if not flat:
        return "", False
    for pat, body_idx, num_idx in (
        (r"^(\d{1,4})\s+(.+)$", 2, 1),
        (r"^(.+?)\s+(\d{1,4})$", 1, 2),
    ):
        if m := re.match(pat, flat):
            body, num_str = m.group(body_idx).strip(), m.group(num_idx)
            if body and not is_page_number(body):
                return body, (page_num is not None and int(num_str) == page_num)
    return flat, False


def _is_protected_structural_header(block: dict, text: str) -> bool:
    return bool(
        (block.get("is_bold") and float(block.get("font_size") or 0) >= 11.5)
        or _STRUCTURAL_EXEMPT_HEADER_RE.fullmatch(text)
    )


def is_running_header_fragment(block, *, body_font_size: float | None = None) -> bool:
    t = normalize_text(block.get("text", ""))
    if not t or _is_protected_structural_header(block, t):
        return False
    if block.get("is_running_header"):
        return True
    page = block.get("page", 1)
    h = block["yMax"] - block["yMin"]
    if page > 1 and block["yMin"] < 62.0 and h <= 28.0 and len(t) <= 140 and bool(is_page_number(t) or _HEADER_TITLE_RE.fullmatch(t)):
        return True
    if page > 1 and block["yMin"] <= 70.0 and h <= 24.0 and len(t) <= 150 and not block.get("is_bold"):
        stripped, matches_page = _strip_running_page_number(t, page)
        fsize = float(block.get("font_size") or 0.0)
        if matches_page and stripped and body_font_size and 0 < fsize <= body_font_size - 0.8:
            return True
    return False


def _is_header_footer_block(block, text: str, *, body_font_size: float | None = None) -> bool:
    if re.sub(r"\s+", "", text.lower()) == "checkforupdates" or is_running_header_fragment(block, body_font_size=body_font_size):
        return True
    page = block.get("page", 1)
    if page == 1 and block["yMin"] <= 72.0 and len(text) <= 180:
        low = text.lower()
        return bool(re.fullmatch(r"\(?20\d{2}\)?\s+\d{1,4}:\d{1,5}", text) or re.match(r"(?i)^(?:journal|proceedings)\s+of\b", text)
                    or (any(m in low for m in ("journal of", "transactions on", "proceedings of", "vol.", "issn")) and re.search(r"\b20\d{2}\b|\bvol\.|\bno\.", low)))
    return page > 1 and block["yMin"] > 700.0 and len(text) <= 40 and bool(re.fullmatch(r"[A-Z][A-Z0-9&./-]{1,16}\s+20\d{2}", text))


def _estimate_body_font_size(pages) -> float | None:
    counts: dict[float, int] = {}
    for _, blocks in pages:
        for b in blocks:
            sz = float(b.get("font_size") or 0.0)
            if sz > 0 and not b.get("is_bold") and not b.get("is_rotated"):
                n = len(normalize_text(b.get("text", "")))
                if n >= 45:
                    key = round(sz, 1)
                    counts[key] = counts.get(key, 0) + n
    return max(counts.items(), key=lambda kv: kv[1])[0] if counts else None


def _running_header_band_key(pnum: int, block: dict, page_h: float, body_font_size: float | None = None) -> tuple[str, int, str] | None:
    if pnum <= 1 or (block["yMax"] - block["yMin"]) > 28.0:
        return None
    t = normalize_text(block.get("text", ""))
    if not t or len(t) > 160 or _is_protected_structural_header(block, t):
        return None
    top_lim = min(70.0, page_h * 0.095)
    bot_lim = max(page_h - 60.0, page_h * 0.915)
    band = "top" if block["yMin"] <= top_lim else "bot" if block["yMin"] >= bot_lim else ""
    if not band:
        return None
    stripped, has_page_num = _strip_running_page_number(t, pnum)
    if not stripped or is_page_number(stripped):
        return None
    fsize = float(block.get("font_size") or 0.0)
    if body_font_size and fsize > 0:
        if block.get("is_bold") and fsize >= body_font_size - 0.2:
            return None
        extreme_margin = (band == "top" and block["yMin"] < 62.0) or (band == "bot" and block["yMin"] >= page_h - 45.0)
        if fsize > body_font_size - 0.5 and not has_page_num and not extreme_margin:
            return None
    return (band, round(block["yMin"] / 6.0), stripped.lower())


def mark_running_headers(pages, lines_by_page=None, page_sizes=None):
    """Attach source evidence for merged header/body blocks and repeating margin headers/footers."""
    seen: dict[str, set[int]] = {}
    band_seen: dict[tuple[str, int, str], set[int]] = {}
    body_sz = _estimate_body_font_size(pages)
    for pnum, blocks in pages:
        page_h = float((page_sizes or {}).get(pnum, (612.0, 792.0))[1])
        for b in blocks:
            lines = normalize_text(b.get("text", "")).splitlines()
            if pnum > 1 and b["yMin"] < 62 and lines and (is_page_number(lines[0]) or _HEADER_TITLE_RE.fullmatch(lines[0])):
                seen.setdefault(lines[0], set()).add(pnum)
            if (bkey := _running_header_band_key(pnum, b, page_h, body_sz)) is not None:
                band_seen.setdefault(bkey, set()).add(pnum)
    result = []
    for pnum, blocks in pages:
        page_h = float((page_sizes or {}).get(pnum, (612.0, 792.0))[1])
        prows, marked = (lines_by_page or {}).get(pnum, []), []
        for b in blocks:
            lines = normalize_text(b.get("text", "")).splitlines()
            header = lines[0] if len(lines) > 1 else ""
            ok = bool(header and len(seen.get(header, ())) >= 2 and b["yMin"] < 62 and pnum > 1)
            if header and prows:
                rows = sorted([r for r in prows if b["yMin"] - 1 <= r["bbox"][1] and r["bbox"][3] <= b["yMax"] + 1
                               and b["xMin"] - 1 <= r["bbox"][0] and r["bbox"][2] <= b["xMax"] + 1], key=lambda r: (r["bbox"][1], r["bbox"][0]))
                if len(rows) >= 2 and normalize_text(rows[0]["text"]) == header:
                    box = rows[0]["bbox"]
                    ok |= is_running_header_fragment({"page": pnum, "yMin": box[1], "yMax": box[3], "text": header}) and rows[1]["bbox"][1] - box[3] >= max(8.0, box[3] - box[1])
            bkey = _running_header_band_key(pnum, b, page_h, body_sz)
            standalone_hdr = bool(bkey is not None and len(band_seen.get(bkey, ())) >= 2)
            updated = {**b, "running_header": header} if ok else b
            marked.append({**updated, "is_running_header": True} if standalone_hdr else updated)
        result.append((pnum, marked))
    return result


def same_heading_line(a, b) -> bool:
    ov = max(0.0, min(a["yMax"], b["yMax"]) - max(a["yMin"], b["yMin"]))
    return ov / max(1.0, min(a["yMax"] - a["yMin"], b["yMax"] - b["yMin"])) >= 0.45 and 0 <= b["xMin"] - a["xMax"] <= HEADING_NUMBER_TITLE_MAX_GAP_PT


def standalone_heading_number_text(text: str) -> str:
    cand = normalize_text(text).split("\n", 1)[0].strip()
    if not re.fullmatch(r"\d+(?:\.\d+)*\.?", cand):
        return ""
    num = cand.rstrip(".")
    parts = [int(p) for p in num.split(".") if p.isdigit()]
    return num if parts and 0 < parts[0] <= 30 and all(p <= 99 for p in parts[1:]) else ""


def _heading_title_line(text: str) -> str:
    first = normalize_text(text).split("\n", 1)[0].strip()
    if not first or len(first) > HEURISTIC_HEADING_MAX_CHARS or (first.count(".") > 2 and not re.match(r"^\d+(?:\.\d+)*\.?\s+", first)):
        return ""
    return first if re.match(r"[A-Z]", first) and not first.endswith(".") else ""


def standalone_heading_number_pairs(blocks, classes: dict[str, str] | None = None):
    pairs, used = [], set()
    ordered = sorted(blocks, key=lambda b: (b.get("block_index", 0), b["yMin"], b["xMin"]))
    for blk in ordered:
        if blk["id"] in used or should_preserve_as_image(blk) or not (num := standalone_heading_number_text(blk.get("text", ""))):
            continue
        by = (blk["yMin"] + blk["yMax"]) / 2
        cands = [
            (o["xMin"] - blk["xMax"], abs(by - (o["yMin"] + o["yMax"]) / 2), o.get("block_index", 0), o)
            for o in ordered
            if o["id"] != blk["id"] and o["id"] not in used and not should_preserve_as_image(o)
            and not (classes and classes.get(o["id"]) in _NON_HEADING_PAIR_CLASSES) and same_heading_line(blk, o)
            and (title := _heading_title_line(o.get("text", ""))) and not is_reference_heading(title) and not contains_visual_caption(title) and not re.match(r"(?i)question:", title)
        ]
        if cands:
            chosen = min(cands, key=lambda it: it[:3])[3]
            pairs.append((blk, chosen, num))
            used.update((blk["id"], chosen["id"]))
    return pairs


def joined_heading_text(text: str) -> str:
    """Join split number/letter heading prefix on line 1 with its title on line 2."""
    lines = _nonempty_lines(text)
    if not lines:
        return ""
    if len(lines) >= 2 and re.fullmatch(r"(?:\d+(?:\.\d+)*|[A-Z](?:\.\d+)*)\.?", lines[0]) and _heading_title_line(lines[1]):
        return f"{lines[0]} {lines[1]}"
    return lines[0]


def is_heading_text(text: str, *, block=None, body_font_size: float | None = None) -> bool:
    lines = _nonempty_lines(text)
    if not lines:
        return False
    has_typo = block is not None and ("is_bold" in block or "font_size" in block)
    flat_all = " ".join(lines)
    if has_typo and len(flat_all) > 180:
        return False
    if block is not None:
        if block.get("is_running_header"):
            return False
        fsize = float(block.get("font_size") or 0.0)
        if body_font_size and fsize > 0 and fsize <= body_font_size - 0.8 and not block.get("is_bold"):
            return False
    split_prefix = len(lines) >= 2 and bool(re.fullmatch(r"(?:\d+(?:\.\d+)*|[A-Z](?:\.\d+)*)\.?", lines[0])) and bool(_heading_title_line(lines[1]))
    first = f"{lines[0]} {lines[1]}" if split_prefix else lines[0]
    if not first or len(first) > HEURISTIC_HEADING_MAX_CHARS or is_reference_heading(first):
        return False
    # Reject run-in subsubsections and numbered list items with inline prose on line 1 (e.g. "3.2.1 Agent Modules. At the system level...").
    if re.match(r"^\d+(?:\.\d+)*\.?\s+[^.\n]+[.!?]\s+[A-Z]", first):
        return False
    first_body = re.sub(r"^(?:\d+(?:\.\d+)*|[A-Z](?:\.\d+)*)\.?\s+", "", first)
    if block is not None and block.get("is_bold") is False and re.search(r"[.:]\s+[A-Z][a-z]+", first_body):
        return False
    rest_lines = lines[2:] if split_prefix else lines[1:]
    if has_typo and rest_lines and not block.get("is_bold"):
        rest_text = " ".join(rest_lines)
        if len(lines) >= 4 or (is_prose_row_text(rest_text) and _SENTENCE_END_RE.search(rest_text)):
            return False
    if re.fullmatch(r"(?i)abstract|acknowledg(?:e)?ments?", first) or re.match(r"(?i)^appendix(?:\s|$)", first) or re.match(r"^\d+(?:\.\d+)+(?:[A-Z]|[I1l]/O)", re.sub(r"\s+", "", first)):
        return True
    if m := re.match(r"^\d+(?:\.\d+)*(?:\.[A-Z][A-Z0-9 /&-]{2,80}$|\.?[ \t]+(.+)$)", first):
        return m.group(1) is None or (bool(_heading_title_line(m.group(1))) and not re.match(r"(?i)question:", m.group(1)))
    if m := re.match(r"^[A-Z](?:\.\d+)+\.?[ \t]+(.+)$", first):
        return bool(_heading_title_line(m.group(1)))
    if m := re.match(r"^[A-Z]\.?[ \t]+(.+)$", first):
        if (split_prefix or (block and block.get("is_bold"))) and _heading_title_line(m.group(1)) and len(lines) <= 2:
            return True
    return bool(re.fullmatch(r"[A-Z][A-Z0-9 /&-]{3,80}", first)) and (2 <= len(first.split()) <= 8 or first in STRUCTURAL_ALL_CAPS_HEADINGS)


def is_title_block(block, *, max_p1_font_size: float | None = None) -> bool:
    text = normalize_text(block.get("text", ""))
    if not text or len(text) > 180 or re.search(r"[@]|https?://|arxiv:", text, flags=re.I) or re.search(r"[.!?][\"')\]）】”’]*\s*$", text):
        return False
    fsize = float(block.get("font_size") or 0.0)
    if re.fullmatch(r"(?i)appendix", text) and block.get("is_bold") and fsize >= 14.0:
        return True
    if block.get("page") != 1 or block["yMin"] >= 150 or _AFFILIATION_RE.search(text) or re.match(r"^\d+[A-Z]", text):
        return False
    if fsize > 0 and max_p1_font_size and fsize < max_p1_font_size * 0.82:
        return False
    words, lines = latin_words(text), _nonempty_lines(text)
    if (len(words) < 3 and not (block["yMin"] < 90 and len(words) >= 2)) or len(lines) > 3:
        return False
    if fsize > 0 and block.get("is_bold"):
        return block["yMax"] <= 185
    return (block["yMax"] <= 185 and any(len(ln) >= 24 for ln in lines)) if "\n" in text else (block["yMin"] < 120 and len(text) <= 140)


def is_non_prose_identifier_text(text: str) -> bool:
    s = normalize_text(text)
    if not s or all(_URL_RE.fullmatch(t) for t in s.split()) or s.startswith(("©", "Copyright ")) or "all rights reserved" in s.lower() or is_formula_or_code_block(s):
        return True
    words = latin_words(s)
    if not words or english_function_word_count(s) > 0:
        return False
    return (len(s) <= 90 and not re.search(r"[.!?]\s+[A-Z]", s)) or (
        len(s) <= 180 and len(words) >= 6 and not re.search(r"[.!?]", s) and all(re.fullmatch(r"[A-Z][A-Za-zÀ-ÖØ-öø-ÿ-]+", w) for w in words)
    )


def source_requires_chinese_translation(text: str) -> bool:
    s = normalize_text(text)
    if re.match(r"^\(\d+\)\s+[A-Za-z][A-Za-z0-9() ]+\bis\b", s):
        return True
    if is_non_prose_identifier_text(s) or len(latin_words(s)) < 4 or re.fullmatch(r"\d+(?:\.\d+)*\.?\s+(?:[A-Z][A-Za-z0-9-]*\s*){2,8}", s):
        return False
    return len(s) >= 30 or english_function_word_count(s) >= 1


def translation_appears_untranslated(source_text: str, translated_text: str) -> bool:
    if not source_requires_chinese_translation(source_text):
        return False
    tr = normalize_text(translated_text)
    if not tr or (compact_alpha_text(source_text) and compact_alpha_text(source_text) == compact_alpha_text(tr)):
        return True
    zh, words, func = cjk_char_count(tr), latin_words(tr), english_function_word_count(tr)
    latin_chars = sum(len(w) for w in words)
    return not (zh >= 20 or (zh >= 8 and zh >= latin_chars * 0.35)) and (
        (zh == 0 and len(words) >= 3) or (func >= 3 and zh < 5) or (len(tr) >= 80 and func >= 6 and latin_chars > max(40, zh * 1.2))
    )


def _is_footnote_block(block, text: str, body_font_size: float | None) -> bool:
    if not body_font_size or not block.get("font_size"):
        return False
    fsize = float(block["font_size"])
    if fsize > body_font_size - 0.8:
        return False
    if block.get("page") == 1 and (block["yMin"] <= 480.0 or block["yMin"] >= 650.0):
        return True
    return block["yMin"] >= 620.0


def classify_blocks(blocks, visual_regions, *, body_font_size: float | None = None) -> dict[str, str]:
    classes, visual_ids, references = {}, {sid for r in visual_regions for sid in r["source_ids"]}, reference_block_ids(blocks)
    p1_sizes = [float(b["font_size"]) for b in blocks if b.get("page") == 1 and b.get("font_size") and not b.get("is_rotated") and not is_page_number(b.get("text", ""))]
    max_p1_size = max(p1_sizes) if p1_sizes else None
    for b in sorted(blocks, key=lambda item: (item["yMin"], item["xMin"])):
        if not (text := normalize_text(b.get("text", ""))):
            continue
        bid = b["id"]
        classes[bid] = (
            "page_number" if is_page_number(text) else "header_footer" if _is_header_footer_block(b, text, body_font_size=body_font_size)
            else "reference" if bid in references
            else ("formula_region" if is_formula_or_code_block(text, block=b) else "figure_region") if bid in visual_ids
            else "formula_region" if is_formula_like(text)
            else "caption" if is_visual_caption(text, block=b)
            else "title" if is_title_block(b, max_p1_font_size=max_p1_size)
            else "heading" if is_heading_text(text, block=b, body_font_size=body_font_size)
            else "footnote" if _is_footnote_block(b, text, body_font_size)
            else "body"
        )
    return classes
