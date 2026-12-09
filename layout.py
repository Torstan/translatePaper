import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path

from classify import cjk_char_count, normalize_text
from render_plan import (
    PageRenderPlan, RenderItem, TEXT_PROTECTED_GAP_PT, TEXT_RENDER_KINDS,
    bbox_area, bbox_center, bbox_overlap_width, bbox_union, clamp_bbox,
)

VENDOR_ROOT = Path(__file__).resolve().parent / "vendor"
VECTOR_FONT, MATH_VECTOR_FONT = "china-s", "MathF"
MATH_VECTOR_FONT_PATHS = (
    "/System/Library/Fonts/Supplemental/STIXTwoMath.otf",
    "/usr/share/fonts/opentype/stix-word/STIXMath-Regular.otf",
    "/usr/share/fonts/truetype/noto/NotoSansMath-Regular.ttf",
    "/usr/share/texmf/fonts/opentype/public/lm-math/latinmodern-math.otf",
)
BODY_TEXT_BOX_CUSHION_PT, BODY_FLOW_MIN_GAP_PT, BODY_FLOW_MAX_GAP_PT, BODY_FLOW_TOP_MAX_GAP_PT = 5.0, 3.0, 12.0, 14.0
TEXT_FIT_EPSILON_PT, TEXT_VERTICAL_EXPANSION_GAP_PT, SHRINK_FIT_MIN_FONT_SIZE = 0.01, 2.0, 5.0
EXPANDABLE_TEXT_STYLE_NAMES = {"body", "heading", "subheading", "title", "reference"}
TEXT_FLOW_STYLE_NAMES = {"body", "heading", "subheading"}
_LATIN_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+:/%#?=&~×,;()'\"-]*")
_PDF_TOKEN_RE = re.compile(r"\s+|[A-Za-z0-9][A-Za-z0-9._+:/%#?=&~×,;()'\"-]*|[!-/:-@\[-`{-~]+|[\u4e00-\u9fff]+|[^\sA-Za-z0-9\u4e00-\u9fff]", flags=re.S)
_MATH_FITZ_FONT = None


@dataclass(frozen=True)
class TextStyle:
    font_size: float
    line_height_factor: float
    paragraph_spacing: float = 0.0
    min_line_height: float = 1.0


DOCUMENT_STYLES = {
    "body": TextStyle(9.2, 1.22, 2.0, 1.08),
    "heading": TextStyle(11.2, 1.18, 2.0, 1.12),
    "subheading": TextStyle(10.2, 1.18, 1.5, 1.12),
    "title": TextStyle(13.6, 1.15, 2.0, 1.10),
    "reference": TextStyle(5.9, 1.10, 0.0, 1.0),
}
BODY_FONT_SIZE = DOCUMENT_STYLES["body"].font_size
STYLE_POLICY_CLASSIFICATION_STYLES = {
    "title": {"title"}, "heading": {"heading", "subheading"}, "subheading": {"subheading"},
    "body": {"body"}, "reference": {"reference"},
}


def load_fitz():
    if str(VENDOR_ROOT) not in sys.path:
        sys.path.insert(0, str(VENDOR_ROOT))
    try:
        import fitz
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError("PDF rendering requires PyMuPDF. Install it with: python3 -m pip install --target vendor pymupdf") from exc
    return fitz


def text_style(style_name: str) -> TextStyle:
    return DOCUMENT_STYLES.get(style_name, DOCUMENT_STYLES["body"])


def style_name_for_heading_text(text: str) -> str:
    return "subheading" if re.match(r"^\s*\d+\.\d+", normalize_text(text)) else "heading"


def style_name_for_block(block, classification: str) -> str:
    return style_name_for_heading_text(block.get("text", "")) if classification == "heading" else {"subheading": "subheading", "title": "title", "reference": "reference"}.get(classification, "body")


def _lines_height(lines, font_size: float, line_height_factor: float, paragraph_spacing: float = 0.0) -> float:
    return 0.0 if not lines else len(lines) * font_size * line_height_factor + sum(ln == [] for ln in lines) * paragraph_spacing


def fit_text_box(fitz, text: str, width: float, height: float, style: TextStyle, font_size: float | None = None):
    """Wrap text and return (lines, size, fit_spacing_or_None, min_height)."""
    size = font_size or style.font_size
    lines = wrap_mixed_pdf_text(fitz, text, max(1.0, width), size)
    lfs = (style.line_height_factor, style.min_line_height) if style.min_line_height < style.line_height_factor else (style.line_height_factor,)
    pss = (style.paragraph_spacing, 0.0) if style.paragraph_spacing > 0.0 else (0.0,)
    fit = next(((lf, ps) for ps in pss for lf in lfs if _lines_height(lines, size, lf, ps) <= height + TEXT_FIT_EPSILON_PT), None)
    return lines, size, fit, _lines_height(lines, size, style.min_line_height, 0.0)


def pdf_token_font_spec(token: str) -> tuple[str, str | None]:
    if token and not token.isspace() and cjk_char_count(token) == 0 and any(0x1D400 <= ord(ch) <= 0x1D7FF or ch in "∗†‡≤≥∑∏√∞≈≠⊕⊗∈∉∧∨∂∇" for ch in token):
        path = next((p for p in MATH_VECTOR_FONT_PATHS if Path(p).exists()), None)
        return (MATH_VECTOR_FONT, path) if path else ("helv", None)
    return ("helv" if re.fullmatch(r"[A-Za-z0-9._+:/%#?=&~×,;()[\]'\" -]+", token) else VECTOR_FONT), None


def pdf_token_width(fitz, token: str, font_size: float) -> float:
    global _MATH_FITZ_FONT
    fontname, fontfile = pdf_token_font_spec(token)
    if fontfile is not None:
        _MATH_FITZ_FONT = _MATH_FITZ_FONT or fitz.Font(fontfile=fontfile)
        return _MATH_FITZ_FONT.text_length(token, fontsize=font_size)
    return fitz.get_text_length(token, fontname=fontname, fontsize=font_size)


def wrap_mixed_pdf_text(fitz, text: str, max_width: float, font_size: float) -> list[list[str]]:
    """Wrap mixed Latin/CJK text and return contiguous same-font drawable runs per line."""
    flush = lambda runs: [t for i, (_, raw, _) in enumerate(runs) if (t := raw.rstrip(" ") if i == len(runs) - 1 else raw)]
    lines, paragraphs = [], [p.strip() for p in text.split("\n") if p.strip()]
    allowed = max_width + max(font_size * 1.1, max_width * 0.02)
    for p_idx, paragraph in enumerate(paragraphs):
        split_cjk = bool(re.search(r"[\u4e00-\u9fff]", paragraph))
        units = [u for t in _PDF_TOKEN_RE.findall(paragraph) for u in ([" "] if t.isspace() else list(t) if (split_cjk and not _LATIN_TOKEN_RE.fullmatch(t)) else [t])]
        runs, cur_w, idx = [], 0.0, 0
        while idx < len(units):
            tok = " " if units[idx].isspace() else units[idx]
            if tok == " " and (not runs or runs[-1][1].endswith(" ")):
                idx += 1
                continue
            tf = pdf_token_font_spec(tok)[0]
            same = bool(runs and runs[-1][0] == tf)
            nr = (runs[-1][1] + tok) if same else tok
            nw = pdf_token_width(fitz, nr, font_size)
            cw = (cur_w - runs[-1][2] + nw) if same else (cur_w + nw)
            if runs and cw > allowed:
                lines.append(flush(runs))
                runs, cur_w = [], 0.0
                idx += int(tok == " ")
                continue
            if same:
                runs[-1] = (tf, nr, nw)
            else:
                runs.append((tf, nr, nw))
            cur_w, idx = cw, idx + 1
        if runs:
            lines.append(flush(runs))
        if p_idx != len(paragraphs) - 1:
            lines.append([])
    return lines


def _horizontal_conflict(a, b) -> bool:
    ov = bbox_overlap_width(a, b)
    return ov > 0 and (ov >= max(1.0, min(a[2] - a[0], b[2] - b[0])) * 0.15 or ov >= 12.0)


def expand_text_boxes_to_fit(plan: PageRenderPlan, page_size, fitz=None) -> None:
    fitz = fitz or load_fitz()
    for item in sorted(plan.items, key=lambda c: (c.bbox[1], c.bbox[0])):
        sname = item.style_name or "body"
        if item.kind not in TEXT_RENDER_KINDS or not item.text.strip() or sname not in EXPANDABLE_TEXT_STYLE_NAMES:
            continue
        _, _, fit, req = fit_text_box(fitz, item.text, item.bbox[2] - item.bbox[0], item.bbox[3] - item.bbox[1], text_style(sname), item.font_size)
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


def rebalance_body_text_flows(plan: PageRenderPlan, page_size, fitz=None) -> None:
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
    for lane in (sorted(ln, key=lambda i: plan.items[i].bbox[1]) for ln in lanes):
        anchors = [it for i, it in enumerate(plan.items) if i not in set(lane) and bbox_area(it.bbox) > 0]
        groups = [[lane[0]]]
        for idx in lane[1:]:
            left, right = sorted((plan.items[groups[-1][-1]], plan.items[idx]), key=lambda x: x.bbox[1])
            if any(left.bbox[3] < a.bbox[3] and a.bbox[1] < right.bbox[1] and _horizontal_conflict(bbox_union([left.bbox, right.bbox]), a.bbox) for a in anchors):
                groups.append([idx])
            else:
                groups[-1].append(idx)
        for group in groups:
            items, gset = [plan.items[i] for i in group], set(group)
            gbox = bbox_union([it.bbox for it in items])
            top, bot, has_top, has_bot, blocked = 0.0, page_size[1], False, False, False
            for i, o in enumerate(plan.items):
                if i in gset or bbox_area(o.bbox) <= 0 or not _horizontal_conflict(gbox, o.bbox):
                    continue
                if o.bbox[3] <= gbox[1] or (o.bbox[3] <= gbox[3] and o.bbox[1] <= gbox[1]):
                    top, has_top = max(top, o.bbox[3] + TEXT_PROTECTED_GAP_PT), True
                elif o.bbox[1] >= gbox[3] or (o.bbox[1] >= gbox[1] and o.bbox[3] >= gbox[3]):
                    bot, has_bot = min(bot, o.bbox[1] - TEXT_PROTECTED_GAP_PT), True
                else:
                    blocked = True
                    break
            if blocked or bot <= top:
                continue
            orig_y, gaps, pref, mins = min(it.bbox[1] for it in items), max(0, len(items) - 1), [], []
            for it in items:
                st = text_style(it.style_name or "body")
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
            if sum(heights) + gap * gaps > bot - start_y + TEXT_FIT_EPSILON_PT:
                if has_top:
                    start_y, (heights, gap) = top, fit_span(bot - top)
                elif has_bot and sum(mins) <= bot - top + TEXT_FIT_EPSILON_PT:
                    gap = min(BODY_FLOW_MIN_GAP_PT, max(0.0, (bot - top - sum(mins)) / gaps)) if gaps else 0.0
                    start_y, heights = max(top, min(orig_y, bot - (sum(mins) + gap * gaps))), mins
            if sum(heights) + gap * gaps <= bot - start_y + TEXT_FIT_EPSILON_PT:
                y = start_y
                for it, h in zip(items, heights):
                    it.bbox = clamp_bbox((it.bbox[0], y, it.bbox[2], y + h), page_size)
                    y += h + gap


def fit_compact_body_items(plan: PageRenderPlan, fitz=None) -> None:
    """Binary-search a compact font size in [5.0, body] for overflowing body items."""
    fitz, style = fitz or load_fitz(), text_style("body")
    for item in plan.items:
        w, h = item.bbox[2] - item.bbox[0], item.bbox[3] - item.bbox[1]
        if item.kind != "translated_text" or not item.text.strip() or (item.style_name or "body") != "body" or fit_text_box(fitz, item.text, w, h, style, item.font_size)[2] is not None:
            continue
        lo, hi, best = int(round(SHRINK_FIT_MIN_FONT_SIZE * 10)), int(round((item.font_size or BODY_FONT_SIZE) * 10)) - 1, None
        while lo <= hi:
            mid = (lo + hi) // 2
            if fit_text_box(fitz, item.text, w, h, style, mid / 10.0)[2] is not None:
                best, lo = mid, mid + 1
            else:
                hi = mid - 1
        if best is not None:
            item.font_size, item.fallback_reason = round(best / 10.0, 1), "body_flow_compact"


def text_item_style_issues(item: RenderItem, classifications: set[str], *, font_tolerance: float = 0.01) -> list[tuple[str, str]]:
    if item.kind not in TEXT_RENDER_KINDS:
        return []
    allowed = set().union(*(STYLE_POLICY_CLASSIFICATION_STYLES[c] for c in classifications if c in STYLE_POLICY_CLASSIFICATION_STYLES))
    sname, issues = item.style_name or "body", []
    if allowed and sname not in allowed:
        issues.append(("style_hierarchy", f"has style {sname}, expected {'/'.join(sorted(allowed))}"))
    default = text_style(sname).font_size
    lo, hi = (SHRINK_FIT_MIN_FONT_SIZE, BODY_FONT_SIZE) if (item.kind == "translated_text" and sname == "body") else (default, default)
    if item.font_size is None or not math.isfinite(item.font_size) or not lo - font_tolerance <= item.font_size <= hi + font_tolerance:
        issues.append(("body_font_consistency" if sname == "body" else "style_hierarchy",
                       f"has font size {None if item.font_size is None else float(item.font_size)}, expected {lo if lo == hi else f'{lo}..{hi}'}"))
    return issues


def validate_plan_style_policy(plan: PageRenderPlan) -> list[str]:
    classes = {e.block_id: e.classification for e in plan.coverage}
    return [f"page {plan.page_num} item {it.source_ids} {msg}" for it in plan.items
            for _, msg in text_item_style_issues(it, {classes[s] for s in it.source_ids if s in classes})]


def validate_plan_text_fit(plan: PageRenderPlan, fitz=None) -> list[str]:
    fitz = fitz or load_fitz()
    return [f"page {plan.page_num} text {it.source_ids or it.fallback_reason} needs {req:.1f}pt height but has {avail:.1f}pt for style {it.style_name or 'body'}"
            for it in plan.items if it.kind in TEXT_RENDER_KINDS and it.text.strip()
            for avail in (it.bbox[3] - it.bbox[1],)
            for _, _, fit, req in (fit_text_box(fitz, it.text, it.bbox[2] - it.bbox[0], avail, text_style(it.style_name or "body"), it.font_size),) if fit is None]
