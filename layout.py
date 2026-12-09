from collections import Counter
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path

from classify import (
    cjk_char_count, is_heading_text, is_page_number, is_reference_heading,
    is_title_block, is_visual_caption, joined_heading_text, looks_like_reference_item, normalize_text,
)
from render_plan import (
    PageRenderPlan, RenderItem, TEXT_PROTECTED_GAP_PT, TEXT_RENDER_KINDS,
    bbox_area, bbox_center, bbox_intersection, bbox_overlap_area, bbox_overlap_height,
    bbox_overlap_width, bbox_significantly_overlaps_protected, bbox_union, clamp_bbox, subtract_bbox,
)

VENDOR_ROOT = Path(__file__).resolve().parent / "vendor"
VECTOR_FONT, SERIF_VECTOR_FONT, MATH_VECTOR_FONT = "china-s", "china-ss", "MathF"
MATH_VECTOR_FONT_PATHS = (
    "/System/Library/Fonts/Supplemental/STIXTwoMath.otf",
    "/usr/share/fonts/opentype/stix-word/STIXMath-Regular.otf",
    "/usr/share/fonts/truetype/noto/NotoSansMath-Regular.ttf",
    "/usr/share/texmf/fonts/opentype/public/lm-math/latinmodern-math.otf",
)
BODY_TEXT_BOX_CUSHION_PT, BODY_FLOW_MIN_GAP_PT, BODY_FLOW_MAX_GAP_PT, BODY_FLOW_TOP_MAX_GAP_PT = 5.0, 3.0, 12.0, 14.0
TEXT_FIT_EPSILON_PT, TEXT_VERTICAL_EXPANSION_GAP_PT, SHRINK_FIT_MIN_FONT_SIZE = 0.01, 2.0, 5.0
EXPANDABLE_TEXT_STYLE_NAMES = {"body", "heading", "subheading", "title", "caption", "footnote", "reference"}
TEXT_FLOW_STYLE_NAMES = {"body", "heading", "subheading", "caption", "footnote", "reference"}
_LATIN_TOKEN_RE = re.compile(r"[A-Za-z0-9\u00C0-\u00FF][A-Za-z0-9\u00C0-\u00FF._+:/%#?=&~×,;()'\"-]*")
_PDF_TOKEN_RE = re.compile(r"\s+|[A-Za-z0-9\u00C0-\u00FF][A-Za-z0-9\u00C0-\u00FF._+:/%#?=&~×,;()'\"-]*|[!-/:-@\[-`{-~]+|[\u4e00-\u9fff]+|[^\sA-Za-z0-9\u00C0-\u00FF\u4e00-\u9fff]", flags=re.S)
_LATIN_FONT_RE = re.compile(r"[A-Za-z0-9\u00C0-\u00FF._+:/%#?=&~×,;()[\]'\" -]+")
_NO_LINE_START = frozenset("。，、；：！？）》】」』”’.,;:!?)]%")
_NO_LINE_END = frozenset("（《【「『“‘([")
_MATH_FITZ_FONT = None


@dataclass(frozen=True)
class TextStyle:
    font_size: float
    line_height_factor: float
    paragraph_spacing: float = 0.0
    min_line_height: float = 1.0
    cjk_font: str = VECTOR_FONT
    latin_font: str = "helv"
    bold: bool = False


DOCUMENT_STYLES = {
    "body": TextStyle(9.2, 1.22, 3.5, 1.08, cjk_font=SERIF_VECTOR_FONT, latin_font="tiro", bold=False),
    "heading": TextStyle(11.2, 1.18, 2.5, 1.12, cjk_font=VECTOR_FONT, latin_font="hebo", bold=True),
    "subheading": TextStyle(10.2, 1.18, 2.0, 1.12, cjk_font=VECTOR_FONT, latin_font="hebo", bold=True),
    "title": TextStyle(13.6, 1.15, 2.5, 1.10, cjk_font=VECTOR_FONT, latin_font="hebo", bold=True),
    "caption": TextStyle(8.6, 1.18, 2.5, 1.08, cjk_font=SERIF_VECTOR_FONT, latin_font="tiro", bold=False),
    "footnote": TextStyle(8.0, 1.15, 1.5, 1.05, cjk_font=SERIF_VECTOR_FONT, latin_font="tiro", bold=False),
    "reference": TextStyle(5.9, 1.10, 2.0, 1.0, cjk_font=SERIF_VECTOR_FONT, latin_font="tiro", bold=False),
    "page_number": TextStyle(9.0, 1.10, 0.0, 1.0, cjk_font=SERIF_VECTOR_FONT, latin_font="tiro", bold=False),
}
BODY_FONT_SIZE = DOCUMENT_STYLES["body"].font_size
STYLE_POLICY_CLASSIFICATION_STYLES = {
    "title": {"title"}, "heading": {"heading", "subheading"}, "subheading": {"subheading"},
    "body": {"body"}, "caption": {"caption"}, "footnote": {"footnote"},
    "reference": {"reference", "heading"}, "page_number": {"page_number"},
}


def load_fitz():
    if str(VENDOR_ROOT) not in sys.path:
        sys.path.insert(0, str(VENDOR_ROOT))
    try:
        import fitz
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError("PDF rendering requires PyMuPDF. Install it with: python3 -m pip install --target vendor pymupdf") from exc
    return fitz


def text_style(style_name: str, styles: dict[str, TextStyle] | None = None) -> TextStyle:
    table = styles or DOCUMENT_STYLES
    return table.get(style_name, table.get("body", DOCUMENT_STYLES["body"]))


def style_name_for_heading_text(text: str) -> str:
    joined = joined_heading_text(text)
    return "subheading" if re.match(r"^\s*(?:\d+|[A-Z])\.\d+", joined) else "heading"


def style_name_for_block(block, classification: str) -> str:
    if classification == "reference" and is_reference_heading(block.get("text", "")):
        return "heading"
    if classification == "heading":
        return style_name_for_heading_text(block.get("text", ""))
    return {
        "subheading": "subheading", "title": "title", "reference": "reference",
        "caption": "caption", "footnote": "footnote", "page_number": "page_number",
    }.get(classification, "body")


def _weighted_mode(samples: list[tuple[float, int]], default: float) -> float:
    if not samples:
        return default
    counts: Counter[float] = Counter()
    for sz, weight in samples:
        counts[round(float(sz), 1)] += max(1, int(weight))
    peak = counts.most_common(1)[0][0]
    # Smooth +/-0.1pt LaTeX microtype font-expansion jitter around the dominant size.
    near = [(sz, w) for sz, w in counts.items() if abs(sz - peak) <= 0.15]
    total_w = sum(w for _, w in near)
    return round(sum(sz * w for sz, w in near) / total_w, 1) if total_w else peak


def derive_document_styles(pages, *, base_styles: dict[str, TextStyle] | None = None) -> dict[str, TextStyle]:
    """Derive a single source-aligned, strictly ordered style table for the entire document."""
    base = dict(base_styles or DOCUMENT_STYLES)
    all_blocks = [b for page in pages for b in page if float(b.get("font_size") or 0.0) > 0.0 and not b.get("is_rotated")]
    if not all_blocks:
        return base

    body_samples, title_sizes, h1_samples, h2_samples, cap_samples, ref_samples, fn_samples, pg_samples = [], [], [], [], [], [], [], []
    in_ref = False
    p1_sizes = [float(b["font_size"]) for b in all_blocks if b.get("page") == 1 and not is_page_number(b.get("text", ""))]
    max_p1 = max(p1_sizes) if p1_sizes else None

    for page in pages:
        page_blocks = [b for b in page if float(b.get("font_size") or 0.0) > 0.0 and not b.get("is_rotated")]
        for b in page_blocks:
            text = normalize_text(b.get("text", ""))
            if not text:
                continue
            sz, nch = round(float(b["font_size"]), 1), len(text)
            if is_page_number(text):
                pg_samples.append((sz, 1))
                continue
            if is_reference_heading(text):
                in_ref = True
                h1_samples.append((sz, nch))
                continue
            if is_title_block(b, max_p1_font_size=max_p1):
                if re.fullmatch(r"(?i)appendix", text):
                    in_ref = False
                title_sizes.append(sz)
                continue
            if is_heading_text(text, block=b):
                if re.match(r"^[A-Z]\b", joined_heading_text(text)):
                    in_ref = False
                if style_name_for_heading_text(text) == "subheading":
                    h2_samples.append((sz, nch))
                else:
                    h1_samples.append((sz, nch))
                continue
            if is_visual_caption(text, block=b):
                cap_samples.append((sz, nch))
                continue
            if in_ref or looks_like_reference_item(text):
                ref_samples.append((sz, nch))
                continue
            if not b.get("is_bold") and nch >= 45:
                body_samples.append((sz, nch))

    body_sz = round(min(11.5, max(8.5, _weighted_mode(body_samples, base["body"].font_size))), 1)
    for b in all_blocks:
        text = normalize_text(b.get("text", ""))
        sz = round(float(b["font_size"]), 1)
        if text and not is_page_number(text) and sz <= body_sz - 0.8 and sz >= 7.0 and (b.get("yMin", 0) >= 620.0 or (b.get("page") == 1 and b.get("yMin", 0) <= 480.0)):
            if not is_visual_caption(text, block=b) and not looks_like_reference_item(text):
                fn_samples.append((sz, len(text)))

    sub_sz = round(_weighted_mode(h2_samples, max(body_sz + 0.5, round(body_sz * 1.05, 1))), 1)
    sub_sz = max(round(body_sz + 0.5, 1), sub_sz)
    h1_sz = round(_weighted_mode(h1_samples, max(sub_sz + 1.0, round(body_sz * 1.25, 1))), 1)
    h1_sz = max(round(sub_sz + 0.8, 1), h1_sz)
    title_sz = round(max(title_sizes) if title_sizes else max(h1_sz + 2.0, round(body_sz * 1.6, 1)), 1)
    title_sz = max(round(h1_sz + 1.5, 1), min(22.0, title_sz))
    cap_sz = round(min(body_sz, max(7.5, _weighted_mode(cap_samples, round(body_sz - 1.0, 1)))), 1)
    ref_sz = round(min(body_sz, max(5.9, _weighted_mode(ref_samples, round(body_sz - 1.0, 1)))), 1)
    fn_sz = round(min(cap_sz, max(7.0, _weighted_mode(fn_samples, round(max(7.5, body_sz - 2.0), 1)))), 1)
    pg_sz = round(min(body_sz, max(7.5, _weighted_mode(pg_samples, cap_sz))), 1)

    return {
        "title": TextStyle(title_sz, 1.16, 2.5, 1.10, cjk_font=VECTOR_FONT, latin_font="hebo", bold=True),
        "heading": TextStyle(h1_sz, 1.20, 2.5, 1.12, cjk_font=VECTOR_FONT, latin_font="hebo", bold=True),
        "subheading": TextStyle(sub_sz, 1.20, 2.0, 1.12, cjk_font=VECTOR_FONT, latin_font="hebo", bold=True),
        "body": TextStyle(body_sz, 1.24, 3.5, 1.10, cjk_font=SERIF_VECTOR_FONT, latin_font="tiro", bold=False),
        "caption": TextStyle(cap_sz, 1.20, 2.5, 1.08, cjk_font=SERIF_VECTOR_FONT, latin_font="tiro", bold=False),
        "footnote": TextStyle(fn_sz, 1.18, 1.5, 1.06, cjk_font=SERIF_VECTOR_FONT, latin_font="tiro", bold=False),
        "reference": TextStyle(ref_sz, 1.16, 2.0, 1.04, cjk_font=SERIF_VECTOR_FONT, latin_font="tiro", bold=False),
        "page_number": TextStyle(pg_sz, 1.10, 0.0, 1.0, cjk_font=SERIF_VECTOR_FONT, latin_font="tiro", bold=False),
    }


def _lines_height(lines, font_size: float, line_height_factor: float, paragraph_spacing: float = 0.0) -> float:
    if not lines:
        return 0.0
    text_lines = sum(1 for ln in lines if ln != [])
    return text_lines * font_size * line_height_factor + (len(lines) - text_lines) * paragraph_spacing


def fit_text_box(fitz, text: str, width: float, height: float, style: TextStyle, font_size: float | None = None):
    """Wrap text and return (lines, size, fit_spacing_or_None, min_height)."""
    size = font_size or style.font_size
    lines = wrap_mixed_pdf_text(fitz, text, max(1.0, width), size, style=style)
    lfs = (style.line_height_factor, style.min_line_height) if style.min_line_height < style.line_height_factor else (style.line_height_factor,)
    pss = (style.paragraph_spacing, 0.0) if style.paragraph_spacing > 0.0 else (0.0,)
    fit = next(((lf, ps) for ps in pss for lf in lfs if _lines_height(lines, size, lf, ps) <= height + TEXT_FIT_EPSILON_PT), None)
    return lines, size, fit, _lines_height(lines, size, style.min_line_height, 0.0)


def normalize_drawable_text(text: str) -> str:
    """Strip invisible variation selectors and normalize typographic apostrophes inside Latin words."""
    cleaned = re.sub(r"[\uFE00-\uFE0F]", "", text)
    return re.sub(r"(?<=[A-Za-z0-9])[\u2018\u2019](?=[A-Za-z0-9])", "'", cleaned)


def _is_math_symbol_char(ch: str) -> bool:
    cp = ord(ch)
    return (
        0x1D400 <= cp <= 0x1D7FF
        or 0x0370 <= cp <= 0x03FF
        or 0x2190 <= cp <= 0x21FF
        or 0x2200 <= cp <= 0x22FF
        or 0x2308 <= cp <= 0x230B
        or 0x27E8 <= cp <= 0x27E9
        or ch in "∗†‡¯ˆ˜ℓℎℏℝℕℤℚℂ𝔼ℙℵ"
    )


def pdf_token_font_spec(token: str, *, style: TextStyle | None = None) -> tuple[str, str | None]:
    if token and not token.isspace() and cjk_char_count(token) == 0 and any(_is_math_symbol_char(ch) for ch in token):
        path = next((p for p in MATH_VECTOR_FONT_PATHS if Path(p).exists()), None)
        return (MATH_VECTOR_FONT, path) if path else ("helv", None)
    latin_font = style.latin_font if style is not None else "helv"
    cjk_font = style.cjk_font if style is not None else VECTOR_FONT
    return (latin_font if _LATIN_FONT_RE.fullmatch(token) else cjk_font), None


def pdf_token_width(fitz, token: str, font_size: float, *, style: TextStyle | None = None) -> float:
    global _MATH_FITZ_FONT
    fontname, fontfile = pdf_token_font_spec(token, style=style)
    if fontfile is not None:
        _MATH_FITZ_FONT = _MATH_FITZ_FONT or fitz.Font(fontfile=fontfile)
        return _MATH_FITZ_FONT.text_length(token, fontsize=font_size)
    return fitz.get_text_length(token, fontname=fontname, fontsize=font_size)


def wrap_mixed_pdf_text(fitz, text: str, max_width: float, font_size: float, *, style: TextStyle | None = None) -> list[list[str]]:
    """Wrap mixed Latin/CJK text incrementally with Kinsoku punctuation rules."""
    def flush(units_list):
        trimmed = list(units_list)
        while trimmed and trimmed[-1][1] == " ":
            trimmed.pop()
        merged: list[tuple[str, str]] = []
        for fn, tok, _ in trimmed:
            if merged and merged[-1][0] == fn:
                merged[-1] = (fn, merged[-1][1] + tok)
            else:
                merged.append((fn, tok))
        return [t for _, raw in merged if (t := raw)]

    text = normalize_drawable_text(text)
    lines, paragraphs = [], [p.strip() for p in text.split("\n") if p.strip()]
    allowed = max_width + max(font_size * 0.65, max_width * 0.01)
    width_cache: dict[str, tuple[str, float]] = {}

    def tok_info(tok: str) -> tuple[str, float]:
        if tok not in width_cache:
            width_cache[tok] = (pdf_token_font_spec(tok, style=style)[0], pdf_token_width(fitz, tok, font_size, style=style))
        return width_cache[tok]

    for p_idx, paragraph in enumerate(paragraphs):
        split_cjk = bool(re.search(r"[\u4e00-\u9fff]", paragraph))
        units = [u for t in _PDF_TOKEN_RE.findall(paragraph) for u in ([" "] if t.isspace() else list(t) if (split_cjk and not _LATIN_TOKEN_RE.fullmatch(t)) else [t])]
        cur_units: list[tuple[str, str, float]] = []
        cur_w, idx = 0.0, 0
        while idx < len(units):
            tok = " " if units[idx].isspace() else units[idx]
            if tok == " " and (not cur_units or cur_units[-1][1] == " "):
                idx += 1
                continue
            tf, tw = tok_info(tok)
            cw = cur_w + tw
            if cur_units and cw > allowed:
                # Kinsoku: never start a line with closing/ending punctuation (including pairs like "）。").
                if tok in _NO_LINE_START:
                    if cw <= allowed + font_size * 0.9:
                        cur_units.append((tf, tok, tw))
                        cur_w, idx = cw, idx + 1
                        continue
                    # Pull back any trailing closing punctuation plus one preceding token to stay attached.
                    carry = [(tf, tok, tw)]
                    while len(cur_units) >= 2 and cur_units[-1][1] in _NO_LINE_START:
                        carry.append(cur_units.pop())
                    if len(cur_units) >= 2:
                        carry.append(cur_units.pop())
                        carry.reverse()
                        lines.append(flush(cur_units))
                        cur_units = carry
                        cur_w = sum(u[2] for u in cur_units)
                        idx += 1
                        continue
                    cur_units.extend(reversed(carry[1:]))
                carry_open = None
                if len(cur_units) >= 2 and cur_units[-1][1] in _NO_LINE_END:
                    carry_open = cur_units.pop()
                lines.append(flush(cur_units))
                cur_units = [carry_open] if carry_open else []
                cur_w = carry_open[2] if carry_open else 0.0
                if tok == " ":
                    idx += 1
                continue
            cur_units.append((tf, tok, tw))
            cur_w, idx = cw, idx + 1
        if cur_units:
            lines.append(flush(cur_units))
        if p_idx != len(paragraphs) - 1:
            lines.append([])
    return lines


def _horizontal_conflict(a, b) -> bool:
    ov = bbox_overlap_width(a, b)
    return ov > 0 and (ov >= max(1.0, min(a[2] - a[0], b[2] - b[0])) * 0.15 or ov >= 12.0)


def expand_text_boxes_to_fit(plan: PageRenderPlan, page_size, fitz=None, *, styles: dict[str, TextStyle] | None = None) -> None:
    fitz = fitz or load_fitz()
    for item in sorted(plan.items, key=lambda c: (c.bbox[1], c.bbox[0])):
        sname = item.style_name or "body"
        if item.kind not in TEXT_RENDER_KINDS or not item.text.strip() or sname not in EXPANDABLE_TEXT_STYLE_NAMES:
            continue
        _, _, fit, req = fit_text_box(fitz, item.text, item.bbox[2] - item.bbox[0], item.bbox[3] - item.bbox[1], text_style(sname, styles), item.font_size)
        if fit is not None or (needed := req + TEXT_FIT_EPSILON_PT - (item.bbox[3] - item.bbox[1])) <= 0:
            continue
        top, bot, cy = 0.0, page_size[1], bbox_center(item.bbox)[1]
        for other in plan.items:
            if other is not item and _horizontal_conflict(item.bbox, other.bbox):
                if other.bbox[3] <= item.bbox[1] or (other.bbox[1] < item.bbox[3] and bbox_center(other.bbox)[1] < cy):
                    top = max(top, other.bbox[3] + TEXT_VERTICAL_EXPANSION_GAP_PT)
                else:
                    bot = min(bot, other.bbox[1] - TEXT_VERTICAL_EXPANSION_GAP_PT)
        x0, y0, x1, y1 = item.bbox
        down = min(max(0.0, bot - y1), needed)
        item.bbox = clamp_bbox((x0, y0 - min(max(0.0, y0 - top), needed - down), x1, y1 + down), page_size)


def rebalance_body_text_flows(plan: PageRenderPlan, page_size, fitz=None, *, styles: dict[str, TextStyle] | None = None) -> None:
    fitz = fitz or load_fitz()
    cand = [i for i, it in enumerate(plan.items) if it.kind in TEXT_RENDER_KINDS and it.text.strip() and (it.style_name or "body") in TEXT_FLOW_STYLE_NAMES]
    lanes, lane_boxes = [], []
    for idx in sorted(cand, key=lambda i: (plan.items[i].bbox[0], plan.items[i].bbox[1])):
        eb = plan.items[idx].bbox
        t = next((j for j, lb in enumerate(lane_boxes) if (mw := min(lb[2] - lb[0], eb[2] - eb[0])) > 0 and bbox_overlap_width(lb, eb) >= mw * 0.50), None)
        if t is None:
            lanes.append([idx])
            lane_boxes.append(eb)
        else:
            lanes[t].append(idx)
            lane_boxes[t] = bbox_union([lane_boxes[t], eb])
    bg_barriers = []
    for d in plan.background_drawings:
        bx0, by0, bx1, by1 = (float(v) for v in d["bbox"])
        if d.get("kind") == "hrule":
            bg_barriers.append((bx0, by0, bx1, by1))
        else:
            bg_barriers.append((bx0, by1 - 0.5, bx1, by1 + 0.5))
    for lane in (sorted(ln, key=lambda i: plan.items[i].bbox[1]) for ln in lanes):
        anchors = [it.bbox for i, it in enumerate(plan.items) if i not in set(lane) and bbox_area(it.bbox) > 0] + bg_barriers
        groups = [[lane[0]]]
        for idx in lane[1:]:
            left, right = sorted((plan.items[groups[-1][-1]], plan.items[idx]), key=lambda x: x.bbox[1])
            if any(left.bbox[3] < ab[3] + 1.0 and ab[1] - 1.0 < right.bbox[1] and _horizontal_conflict(bbox_union([left.bbox, right.bbox]), ab) for ab in anchors):
                groups.append([idx])
            else:
                groups[-1].append(idx)
        for group in groups:
            items, gset = [plan.items[i] for i in group], set(group)
            if any(
                (a.style_name or "body") == "reference" and (b.style_name or "body") == "reference"
                and bbox_overlap_height(a.bbox, b.bbox) > 3.0 and bbox_overlap_area(a.bbox, b.bbox) > min(bbox_area(a.bbox), bbox_area(b.bbox)) * 0.12
                for idx_a, a in enumerate(items) for b in items[idx_a + 1:]
            ):
                continue
            gbox = bbox_union([it.bbox for it in items])
            top, bot, has_top, has_bot, blocked = 0.0, page_size[1], False, False, False
            other_anchors = [(o.bbox, 2.0 if o.kind == "original_image_clip" else TEXT_PROTECTED_GAP_PT) for i, o in enumerate(plan.items) if i not in gset and bbox_area(o.bbox) > 0]
            other_anchors.extend((b, TEXT_PROTECTED_GAP_PT) for b in bg_barriers)
            for obox, gap_pad in other_anchors:
                if not _horizontal_conflict(gbox, obox):
                    continue
                if obox[3] <= gbox[1] + 1.0 or (obox[3] <= gbox[3] and obox[1] <= gbox[1]):
                    top, has_top = max(top, obox[3] + gap_pad), True
                elif obox[1] >= gbox[3] - 1.0 or (obox[1] >= gbox[1] and obox[3] >= gbox[3]):
                    bot, has_bot = min(bot, obox[1] - gap_pad), True
                else:
                    blocked = True
                    break
            hard_bot = bot if has_bot else max(gbox[3], page_size[1] - 2.0)
            pref_bot = bot if has_bot else page_size[1] - min(18.0, max(0.0, page_size[1] - gbox[3]))
            bot = pref_bot if pref_bot > top + 12.0 else hard_bot
            if blocked or hard_bot <= top:
                continue
            orig_y, gaps, pref, mins = min(it.bbox[1] for it in items), max(0, len(items) - 1), [], []
            for it in items:
                st = text_style(it.style_name or "body", styles)
                lines, size, _, min_h = fit_text_box(fitz, it.text, it.bbox[2] - it.bbox[0], 0.0, st, it.font_size)
                pref.append(_lines_height(lines, size, st.line_height_factor, st.paragraph_spacing) + BODY_TEXT_BOX_CUSHION_PT)
                mins.append(min_h)

            def fit_span(span):
                if not gaps:
                    return (pref if pref[0] <= span else ([span] if mins[0] <= span else mins)), 0.0
                for hs in (pref, mins):
                    if (cap := (span - sum(hs)) / gaps) >= BODY_FLOW_MIN_GAP_PT:
                        return hs, min(BODY_FLOW_MAX_GAP_PT, cap)
                return mins, max(0.0, (span - sum(mins)) / gaps)

            start_y = max(top, min(orig_y, top + BODY_FLOW_TOP_MAX_GAP_PT)) if has_top else orig_y
            heights, gap = fit_span(bot - start_y)
            if sum(heights) + gap * gaps > bot - start_y + TEXT_FIT_EPSILON_PT and hard_bot > bot:
                bot = hard_bot
                heights, gap = fit_span(bot - start_y)
            if sum(heights) + gap * gaps > bot - start_y + TEXT_FIT_EPSILON_PT:
                if has_top:
                    start_y, (heights, gap) = top, fit_span(bot - top)
                elif sum(mins) <= bot - top + TEXT_FIT_EPSILON_PT:
                    gap = min(BODY_FLOW_MIN_GAP_PT, max(0.0, (bot - top - sum(mins)) / gaps)) if gaps else 0.0
                    start_y, heights = max(top, min(orig_y, bot - (sum(mins) + gap * gaps))), mins
            if sum(heights) + gap * gaps <= bot - start_y + TEXT_FIT_EPSILON_PT:
                y = start_y
                for it, h in zip(items, heights):
                    it.bbox = clamp_bbox((it.bbox[0], y, it.bbox[2], y + h), page_size)
                    y += h + gap


def fit_compact_body_items(plan: PageRenderPlan, fitz=None, *, styles: dict[str, TextStyle] | None = None) -> None:
    """Binary-search a compact font size in [5.0, body] for overflowing body items."""
    fitz, style = fitz or load_fitz(), text_style("body", styles)
    for item in plan.items:
        w, h = item.bbox[2] - item.bbox[0], item.bbox[3] - item.bbox[1]
        if item.kind != "translated_text" or not item.text.strip() or (item.style_name or "body") != "body" or fit_text_box(fitz, item.text, w, h, style, item.font_size)[2] is not None:
            continue
        lo, hi, best = int(round(SHRINK_FIT_MIN_FONT_SIZE * 10)), int(round((item.font_size or style.font_size) * 10)) - 1, None
        while lo <= hi:
            mid = (lo + hi) // 2
            if fit_text_box(fitz, item.text, w, h, style, mid / 10.0)[2] is not None:
                best, lo = mid, mid + 1
            else:
                hi = mid - 1
        if best is not None:
            item.font_size, item.fallback_reason = round(best / 10.0, 1), "body_flow_compact"


def avoid_image_overlaps(plan: PageRenderPlan, fitz=None, *, styles: dict[str, TextStyle] | None = None) -> None:
    """Keep translated text and its drawn lines clear of protected image clips."""
    fitz = fitz or load_fitz()
    images = [it for it in plan.items if it.kind == "original_image_clip"]
    for item in plan.items:
        if item.kind != "translated_text" or not item.text.strip():
            continue
        overlaps = [image for image in images if bbox_significantly_overlaps_protected(item.bbox, image.bbox)]
        if not overlaps:
            continue
        candidates = [item.bbox]
        for image in overlaps:
            x0, y0, x1, y1 = image.bbox
            gap = TEXT_PROTECTED_GAP_PT
            candidates = [part for candidate in candidates for part in subtract_bbox(candidate, (x0 - gap, y0 - gap, x1 + gap, y1 + gap))]
        style_name = item.style_name or "body"
        style = text_style(style_name, styles)
        size = item.font_size or style.font_size
        sizes = [size] if style_name != "body" else [n / 10 for n in range(round(size * 10), round(SHRINK_FIT_MIN_FONT_SIZE * 10) - 1, -1)]
        for size in sizes:
            fits = []
            for fragment in candidates:
                x0, y0, x1, y1 = fragment
                reserve = max(size * 1.1, (x1 - x0) * 0.02)
                for box in (fragment, (x0, y0, x1 - reserve, y1)):
                    if box[2] <= box[0]:
                        continue
                    lines, _, fit, _ = fit_text_box(fitz, item.text, box[2] - box[0], box[3] - box[1], style, size)
                    drawn_width = max((sum(pdf_token_width(fitz, run, size, style=style) for run in line) for line in lines), default=0.0)
                    if fit is not None and drawn_width <= x1 - x0 + TEXT_FIT_EPSILON_PT:
                        fits.append(box)
            if fits:
                item.bbox = max(fits, key=bbox_area)
                if size < (item.font_size or style.font_size):
                    item.font_size, item.fallback_reason = size, "body_flow_compact"
                break


def _heading_text_violates_purity(text: str) -> bool:
    norm = normalize_text(text)
    if not norm:
        return False
    if len(norm) > 180:
        return True
    body = re.sub(r"^(?:\d+(?:\.\d+)*|[A-Z](?:\.\d+)*)\.?\s+", "", norm)
    zh_ends = len(re.findall(r"[。！？]", body))
    en_ends = len(re.findall(r"[.!?](?:\s|$)", body))
    return zh_ends >= 2 or (zh_ends == 1 and len(norm) > 60) or (en_ends >= 2 and len(norm) > 80)


def text_item_style_issues(
    item: RenderItem, classifications: set[str], *, font_tolerance: float = 0.01,
    styles: dict[str, TextStyle] | None = None, check_heading_purity: bool = True,
) -> list[tuple[str, str]]:
    if item.kind not in TEXT_RENDER_KINDS:
        return []
    allowed = set().union(*(STYLE_POLICY_CLASSIFICATION_STYLES[c] for c in classifications if c in STYLE_POLICY_CLASSIFICATION_STYLES))
    if classifications == {"reference"} and not is_reference_heading(item.text):
        allowed = {"reference"}
    sname, issues = item.style_name or "body", []
    if allowed and sname not in allowed:
        issues.append(("style_hierarchy", f"has style {sname}, expected {'/'.join(sorted(allowed))}"))
    if check_heading_purity and sname in {"heading", "subheading"} and _heading_text_violates_purity(item.text):
        issues.append(("heading_purity", f"has style {sname} but text looks like multi-sentence or long prose ({len(normalize_text(item.text))} chars)"))
    default = text_style(sname, styles).font_size
    body_default = text_style("body", styles).font_size
    lo, hi = (SHRINK_FIT_MIN_FONT_SIZE, body_default) if (item.kind == "translated_text" and sname == "body") else (default, default)
    if item.font_size is None or not math.isfinite(item.font_size) or not lo - font_tolerance <= item.font_size <= hi + font_tolerance:
        issues.append(("body_font_consistency" if sname == "body" else "style_hierarchy",
                       f"has font size {None if item.font_size is None else float(item.font_size)}, expected {lo if lo == hi else f'{lo}..{hi}'}"))
    return issues


def validate_plan_style_policy(
    plan: PageRenderPlan, *, styles: dict[str, TextStyle] | None = None, check_heading_purity: bool = True,
) -> list[str]:
    classes = {e.block_id: e.classification for e in plan.coverage}
    return [f"page {plan.page_num} item {it.source_ids} {msg}" for it in plan.items
            for _, msg in text_item_style_issues(
                it, {classes[s] for s in it.source_ids if s in classes},
                styles=styles, check_heading_purity=check_heading_purity,
            )]


def validate_plan_text_fit(plan: PageRenderPlan, fitz=None, *, styles: dict[str, TextStyle] | None = None) -> list[str]:
    fitz = fitz or load_fitz()
    return [f"page {plan.page_num} text {it.source_ids or it.fallback_reason} needs {req:.1f}pt height but has {avail:.1f}pt for style {it.style_name or 'body'}"
            for it in plan.items if it.kind in TEXT_RENDER_KINDS and it.text.strip()
            for avail in (it.bbox[3] - it.bbox[1],)
            for _, _, fit, req in (fit_text_box(fitz, it.text, it.bbox[2] - it.bbox[0], avail, text_style(it.style_name or "body", styles), it.font_size),) if fit is None]


def validate_plan_drawn_geometry(plan: PageRenderPlan, page_size, fitz=None, *, styles: dict[str, TextStyle] | None = None) -> list[str]:
    """Check actual drawn line widths/heights against protected images and page boundaries."""
    fitz = fitz or load_fitz()
    images = [it for it in plan.items if it.kind == "original_image_clip"]
    w_page, h_page = page_size
    errors = []
    for it in plan.items:
        if it.kind not in TEXT_RENDER_KINDS or not it.text.strip():
            continue
        st = text_style(it.style_name or "body", styles)
        lines, size, fit, _ = fit_text_box(fitz, it.text, it.bbox[2] - it.bbox[0], it.bbox[3] - it.bbox[1], st, it.font_size)
        if fit is None:
            continue
        y, lh = it.bbox[1] + size, size * fit[0]
        for line in lines:
            if line == []:
                y += fit[1]
                continue
            lw = sum(pdf_token_width(fitz, run, size, style=st) for run in line)
            lbox = (it.bbox[0], y - size * 0.85, it.bbox[0] + lw, y + size * 0.15)
            if it.kind == "translated_text" and lbox[2] > w_page + 6.0:
                errors.append(f"page {plan.page_num} text {it.source_ids} drawn line exceeds page width ({lbox[2]:.1f} > {w_page:.1f})")
                break
            if lbox[3] > h_page + 1.0:
                errors.append(f"page {plan.page_num} text {it.source_ids} drawn line exceeds page height ({lbox[3]:.1f} > {h_page:.1f})")
                break
            if it.kind == "translated_text":
                la = max(1.0, bbox_area(lbox))
                for img in images:
                    if bbox_overlap_height(lbox, img.bbox) > 2.5 and bbox_overlap_area(lbox, img.bbox) > la * 0.08:
                        errors.append(f"page {plan.page_num} text {it.source_ids} drawn line overlaps protected {img.source_ids}")
                        break
            y += lh
    return errors
