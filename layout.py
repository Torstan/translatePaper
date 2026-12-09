import math
import re
import sys
from dataclasses import dataclass, replace
from pathlib import Path

from classify import cjk_char_count, normalize_text
from geometry import (
    bbox_area, bbox_center, bbox_overlap_width, bbox_union, clamp_bbox,
    dedupe_boxes, expanded_bbox, subtract_bbox,
)
from regions import TEXT_PROTECTED_GAP_PT
from render_plan import (
    PageRenderPlan, RenderItem, TEXT_RENDER_KINDS,
    bbox_significantly_overlaps_protected, ledger_classifications,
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
_LATIN_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+:/%#?=&~×,;()'\"-]*")
_PDF_TOKEN_RE = re.compile(r"\s+|[A-Za-z0-9][A-Za-z0-9._+:/%#?=&~×,;()'\"-]*|[!-/:-@\[-`{-~]+|[\u4e00-\u9fff]+|[^\sA-Za-z0-9\u4e00-\u9fff]", flags=re.S)
_MATH_FONT_PATH_CACHE: dict[tuple[str, ...], str | None] = {}
_MATH_FITZ_FONT = None


@dataclass(frozen=True)
class TextStyle:
    font_size: float
    line_height_factor: float
    paragraph_spacing: float = 0.0
    min_line_height_factor: float | None = None
    min_paragraph_spacing: float | None = None

    @property
    def min_line_height(self) -> float:
        return self.line_height_factor if self.min_line_height_factor is None else self.min_line_height_factor

    @property
    def min_para_spacing(self) -> float:
        return self.paragraph_spacing if self.min_paragraph_spacing is None else self.min_paragraph_spacing


@dataclass(frozen=True)
class TextBoxFitPlan:
    lines: list[list[str]]
    font_size: float
    line_height_factor: float
    paragraph_spacing: float
    available_height: float


DOCUMENT_STYLES = {
    "body": TextStyle(9.2, 1.22, 2.0, 1.08, 0.0),
    "heading": TextStyle(11.2, 1.18, 2.0, 1.12, 0.0),
    "subheading": TextStyle(10.2, 1.18, 1.5, 1.12, 0.0),
    "title": TextStyle(13.6, 1.15, 2.0, 1.10, 0.0),
    "metadata": TextStyle(8.4, 1.15, 0.8, 1.10, 0.0),
    "footer": TextStyle(5.2, 1.05),
    "reference": TextStyle(5.9, 1.10, min_line_height_factor=1.0),
}
BODY_FONT_SIZE = DOCUMENT_STYLES["body"].font_size
TEXT_FLOW_STYLE_NAMES = {"body", "heading", "subheading"}
STYLE_POLICY_CLASSIFICATION_STYLES = {
    "title": {"title"}, "heading": {"heading", "subheading"}, "subheading": {"subheading"},
    "body": {"body"}, "reference": {"reference"}, "footer": {"footer"}, "header_footer": {"footer"}, "page_number": {"footer"},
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


def render_text_style_name(item: RenderItem) -> str:
    return item.style_name or "body"


def style_name_for_heading_text(text: str) -> str:
    return "subheading" if re.match(r"^\s*\d+\.\d+", normalize_text(text)) else "heading"


def style_name_for_block(block, classification: str) -> str:
    return style_name_for_heading_text(block.get("text", "")) if classification == "heading" else {"subheading": "subheading", "title": "title", "reference": "reference"}.get(classification, "body")


def text_height_for_lines(lines, font_size: float, line_height_factor: float, paragraph_spacing: float = 0.0) -> float:
    return 0.0 if not lines else len(lines) * font_size * line_height_factor + sum(ln == [] for ln in lines) * paragraph_spacing


def fitted_text_spacing(lines, font_size: float, rect_height: float, style: TextStyle) -> tuple[float, float] | None:
    lfs = [style.line_height_factor] + ([style.min_line_height] if style.min_line_height < style.line_height_factor else [])
    pss = [style.paragraph_spacing] + ([style.min_para_spacing] if style.min_para_spacing < style.paragraph_spacing else [])
    return next(((lf, ps) for ps in pss for lf in lfs if text_height_for_lines(lines, font_size, lf, ps) <= rect_height + TEXT_FIT_EPSILON_PT), None)


def text_box_fit_plan(fitz, text: str, width: float, height: float, style: TextStyle, *, font_size: float | None = None) -> TextBoxFitPlan | None:
    size = font_size or style.font_size
    lines = wrap_mixed_pdf_text(fitz, text, max(1.0, width), size)
    fit = fitted_text_spacing(lines, size, height, style)
    return None if fit is None else TextBoxFitPlan(lines, size, fit[0], fit[1], height)


def pdf_token_font_spec(token: str) -> tuple[str, str | None]:
    if token and not token.isspace() and cjk_char_count(token) == 0 and any(0x1D400 <= ord(ch) <= 0x1D7FF or ch in "∗†‡≤≥∑∏√∞≈≠⊕⊗∈∉∧∨∂∇" for ch in token):
        key = tuple(MATH_VECTOR_FONT_PATHS)
        if key not in _MATH_FONT_PATH_CACHE:
            _MATH_FONT_PATH_CACHE[key] = next((p for p in key if Path(p).exists()), None)
        return (MATH_VECTOR_FONT, _MATH_FONT_PATH_CACHE[key]) if _MATH_FONT_PATH_CACHE[key] else ("helv", None)
    return ("helv" if re.fullmatch(r"[A-Za-z0-9._+:/%#?=&~×,;()[\]'\" -]+", token) else VECTOR_FONT), None


def pdf_token_width(fitz, token: str, font_size: float) -> float:
    global _MATH_FITZ_FONT
    fontname, fontfile = pdf_token_font_spec(token)
    if fontfile is not None:
        if _MATH_FITZ_FONT is None:
            _MATH_FITZ_FONT = fitz.Font(fontfile=fontfile)
        return _MATH_FITZ_FONT.text_length(token, fontsize=font_size)
    return fitz.get_text_length(token, fontname=fontname, fontsize=font_size)


def drawable_pdf_line_tokens(line: list[str]) -> list[str]:
    merged: list[str] = []
    for tok in line:
        for part in (_PDF_TOKEN_RE.findall(tok) if tok else ()):
            if not part or (part.isspace() and merged and merged[-1].isspace()):
                continue
            if merged and pdf_token_font_spec(merged[-1])[0] == pdf_token_font_spec(part)[0]:
                merged[-1] += part
            else:
                merged.append(part)
    return merged


def wrap_mixed_pdf_text(fitz, text: str, max_width: float, font_size: float):
    lines, paragraphs = [], [p.strip() for p in text.split("\n") if p.strip()]
    allowed = max_width + max(font_size * 1.1, max_width * 0.02)
    for p_idx, paragraph in enumerate(paragraphs):
        split_cjk = bool(re.search(r"[\u4e00-\u9fff]", paragraph))
        units = [u for t in _PDF_TOKEN_RE.findall(paragraph) for u in ([" "] if t.isspace() else list(t) if (split_cjk and not _LATIN_TOKEN_RE.fullmatch(t)) else [t])]
        cur, runs, cur_w, idx = [], [], 0.0, 0
        while idx < len(units):
            tok = " " if units[idx].isspace() else units[idx]
            if tok == " " and (not cur or cur[-1].isspace()):
                if cur:
                    cur.append(tok)
                idx += 1
                continue
            tf = pdf_token_font_spec(tok)[0]
            if runs and runs[-1][0] == tf:
                nr = runs[-1][1] + tok
                nw = pdf_token_width(fitz, nr, font_size)
                cw = cur_w - runs[-1][2] + nw
            else:
                nr, nw = tok, pdf_token_width(fitz, tok, font_size)
                cw = cur_w + nw
            if cur and cw > allowed:
                while cur and cur[-1].isspace():
                    cur.pop()
                lines.append(cur)
                cur, runs, cur_w = [], [], 0.0
                if tok == " ":
                    idx += 1
                continue
            cur.append(tok)
            if runs and runs[-1][0] == tf:
                runs[-1] = (tf, nr, nw)
            else:
                runs.append((tf, nr, nw))
            cur_w, idx = cw, idx + 1
        if cur:
            lines.append(cur)
        if p_idx != len(paragraphs) - 1:
            lines.append([])
    return lines


def text_item_fit_metrics(item: RenderItem, fitz) -> tuple[tuple[float, float] | None, float, float]:
    st = text_style(render_text_style_name(item))
    size = item.font_size or st.font_size
    lines = wrap_mixed_pdf_text(fitz, item.text, max(1.0, item.bbox[2] - item.bbox[0]), size)
    avail = item.bbox[3] - item.bbox[1]
    return fitted_text_spacing(lines, size, avail, st), text_height_for_lines(lines, size, st.min_line_height, st.min_para_spacing), avail


def _horizontal_conflict(a, b) -> bool:
    ov = bbox_overlap_width(a, b)
    return ov > 0 and (ov >= max(1.0, min(a[2] - a[0], b[2] - b[0])) * 0.15 or ov >= 12.0)


def boxes_share_column(left, right, *, overlap_ratio: float = 0.50) -> bool:
    min_w = min(max(0.0, left[2] - left[0]), max(0.0, right[2] - right[0]))
    return min_w > 0 and bbox_overlap_width(left, right) >= min_w * overlap_ratio


def expand_text_boxes_to_fit(plan: PageRenderPlan, page_size, fitz=None) -> None:
    fitz = fitz or load_fitz()
    for item in sorted(plan.items, key=lambda c: (c.bbox[1], c.bbox[0])):
        if item.kind not in TEXT_RENDER_KINDS or not item.text.strip() or render_text_style_name(item) not in EXPANDABLE_TEXT_STYLE_NAMES:
            continue
        fit, req, avail = text_item_fit_metrics(item, fitz)
        if fit is not None or (needed := req + TEXT_FIT_EPSILON_PT - avail) <= 0:
            continue
        top, bot, cy = 0.0, page_size[1], bbox_center(item.bbox)[1]
        for other in plan.items:
            if other is item or not _horizontal_conflict(item.bbox, other.bbox):
                continue
            if other.bbox[3] <= item.bbox[1] or (other.bbox[1] < item.bbox[3] and bbox_center(other.bbox)[1] < cy):
                top = max(top, other.bbox[3] + TEXT_VERTICAL_EXPANSION_GAP_PT)
            else:
                bot = min(bot, other.bbox[1] - TEXT_VERTICAL_EXPANSION_GAP_PT)
        x0, y0, x1, y1 = item.bbox
        down = min(max(0.0, bot - y1), needed)
        item.bbox = clamp_bbox((x0, y0 - min(max(0.0, y0 - top), needed - down), x1, y1 + down), page_size)


def rebalance_body_text_flows(plan: PageRenderPlan, page_size, fitz=None) -> None:
    fitz = fitz or load_fitz()
    cand = [i for i, it in enumerate(plan.items) if it.kind in TEXT_RENDER_KINDS and it.text.strip() and render_text_style_name(it) in TEXT_FLOW_STYLE_NAMES]
    lanes, lane_boxes = [], []
    for idx in sorted(cand, key=lambda i: (plan.items[i].bbox[0], plan.items[i].bbox[1])):
        eb = plan.items[idx].bbox
        if (t := next((j for j, lb in enumerate(lane_boxes) if boxes_share_column(lb, eb)), None)) is None:
            lanes.append([idx])
            lane_boxes.append(eb)
        else:
            lanes[t].append(idx)
            lane_boxes[t] = bbox_union([lane_boxes[t], eb])
    for lane in [sorted(ln, key=lambda i: plan.items[i].bbox[1]) for ln in lanes]:
        anchors = [it for i, it in enumerate(plan.items) if i not in set(lane) and bbox_area(it.bbox) > 0]
        groups, cur = [], [lane[0]]
        for idx in lane[1:]:
            left, right = plan.items[cur[-1]], plan.items[idx]
            if right.bbox[1] < left.bbox[1]:
                left, right = right, left
            if any(left.bbox[3] < a.bbox[3] and a.bbox[1] < right.bbox[1] and _horizontal_conflict(bbox_union([left.bbox, right.bbox]), a.bbox) for a in anchors):
                groups.append(cur)
                cur = [idx]
            else:
                cur.append(idx)
        for group in groups + [cur]:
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
            orig_y = min(it.bbox[1] for it in items)
            start_y = max(top, min(orig_y, top + BODY_FLOW_TOP_MAX_GAP_PT)) if has_top else orig_y
            pref, mins = [], []
            for it in items:
                st = text_style(render_text_style_name(it))
                size = it.font_size or st.font_size
                lines = wrap_mixed_pdf_text(fitz, it.text, max(1.0, it.bbox[2] - it.bbox[0]), size)
                pref.append(text_height_for_lines(lines, size, st.line_height_factor, st.paragraph_spacing) + BODY_TEXT_BOX_CUSHION_PT)
                mins.append(text_height_for_lines(lines, size, st.min_line_height, st.min_para_spacing))
            gaps = max(0, len(items) - 1)

            def fit_span(span):
                if not gaps:
                    return (pref if pref[0] <= span else ([span] if mins[0] <= span else mins)), 0.0
                for hs in (pref, mins):
                    if (cap := (span - sum(hs)) / gaps) >= BODY_FLOW_MIN_GAP_PT:
                        return hs, min(BODY_FLOW_MAX_GAP_PT, cap)
                return mins, max(0.0, (span - sum(mins)) / gaps)

            span = bot - start_y
            heights, gap = fit_span(span)
            if sum(heights) + gap * gaps > span and has_top:
                start_y, span = top, bot - top
                heights, gap = fit_span(span)
            if sum(heights) + gap * gaps > span + TEXT_FIT_EPSILON_PT and not has_top and has_bot and sum(mins) <= bot - top + TEXT_FIT_EPSILON_PT:
                bg = min(BODY_FLOW_MIN_GAP_PT, max(0.0, (bot - top - sum(mins)) / gaps)) if gaps else 0.0
                if sum(mins) + bg * gaps <= bot - top + TEXT_FIT_EPSILON_PT:
                    start_y = max(top, min(orig_y, bot - (sum(mins) + bg * gaps)))
                    span, heights, gap = bot - start_y, mins, bg
            if sum(heights) + gap * gaps <= span + TEXT_FIT_EPSILON_PT:
                y = start_y
                for it, h in zip(items, heights):
                    it.bbox = clamp_bbox((it.bbox[0], y, it.bbox[2], y + h), page_size)
                    y += h + gap


def split_translated_text_around_protected(plan: PageRenderPlan, page_size=None, fitz=None) -> None:
    protected = [it for it in plan.items if it.kind == "original_image_clip"]
    if not protected:
        return
    overlaps = lambda box, items: any(bbox_significantly_overlaps_protected(box, it.bbox) for it in items)
    new_items = []
    for item in plan.items:
        if item.kind != "translated_text" or not overlaps(item.bbox, protected):
            new_items.append(item)
            continue
        segs = []
        if page_size is not None and 0 < (w := item.bbox[2] - item.bbox[0]) <= page_size[0] and 0 < (h := item.bbox[3] - item.bbox[1]) <= page_size[1]:
            cands = []
            for p in protected:
                if bbox_significantly_overlaps_protected(item.bbox, p.bbox):
                    px0, py0, px1, py1 = p.bbox
                    for cx0, cy0 in ((px0 - TEXT_PROTECTED_GAP_PT - w, item.bbox[1]), (px1 + TEXT_PROTECTED_GAP_PT, item.bbox[1]),
                                     (item.bbox[0], py0 - TEXT_PROTECTED_GAP_PT - h), (item.bbox[0], py1 + TEXT_PROTECTED_GAP_PT)):
                        x0, y0 = min(max(0.0, cx0), page_size[0] - w), min(max(0.0, cy0), page_size[1] - h)
                        if not overlaps((x0, y0, x0 + w, y0 + h), protected):
                            cands.append((x0, y0, x0 + w, y0 + h))
            anchors = [o for o in plan.items if o is not item and o.kind in TEXT_RENDER_KINDS and render_text_style_name(o) in {"footer", "reference", "heading", "subheading", "title"}]
            segs = sorted([c for c in dedupe_boxes(cands) if not overlaps(c, anchors)], key=lambda c: (abs(c[0] - item.bbox[0]) + abs(c[1] - item.bbox[1]), -bbox_area(c)))
        if not segs:
            segs = [item.bbox]
            for p in sorted(protected, key=lambda it: it.bbox[1]):
                excl = expanded_bbox(p.bbox, TEXT_PROTECTED_GAP_PT, TEXT_PROTECTED_GAP_PT)
                next_segs = [s for b in segs for s in (subtract_bbox(b, excl) if bbox_significantly_overlaps_protected(b, p.bbox) else [b]) if s[2] - s[0] >= 80.0 and s[3] - s[1] >= BODY_FONT_SIZE * 1.8]
                if not next_segs:
                    segs = [item.bbox]
                    break
                segs = next_segs
            segs = sorted(dedupe_boxes(segs), key=lambda b: (b[1], b[0]))
        if segs == [item.bbox]:
            new_items.append(item)
            continue
        paras = [p.strip() for p in item.text.split("\n") if p.strip()]
        units = ([s.strip() for s in re.split(r"(?<=[。！？；;])\s*", paras[0]) if s.strip()] or paras) if len(paras) == 1 else paras
        if len(segs) <= 1 or len(units) <= 1:
            chunks = [item.text]
        else:
            fitz_mod, st, chunks, start = fitz or load_fitz(), text_style(render_text_style_name(item)), [], 0
            for idx, seg in enumerate(segs):
                if idx == len(segs) - 1:
                    chunks.append("\n".join(units[start:]))
                    break
                best = start
                for end in range(start + 1, len(units) + 1):
                    if text_box_fit_plan(fitz_mod, "\n".join(units[start:end]), max(1.0, seg[2] - seg[0]), seg[3] - seg[1], st) is None:
                        break
                    best = end
                chunks.append("\n".join(units[start:best]))
                start = best
        new_items.extend([replace(item, source_ids=list(item.source_ids), bbox=seg, text=ch, fallback_reason=item.fallback_reason or "split_around_visual")
                          for seg, ch in zip(segs, chunks) if ch.strip()] or [item])
    plan.items = new_items


def fit_compact_body_items(plan: PageRenderPlan, fitz=None) -> None:
    """Binary-search a compact font size in [5.0, body] for overflowing body items."""
    fitz, style = fitz or load_fitz(), text_style("body")
    for item in plan.items:
        if item.kind != "translated_text" or not item.text.strip() or render_text_style_name(item) != "body" or text_item_fit_metrics(item, fitz)[0] is not None:
            continue
        w, h = max(1.0, item.bbox[2] - item.bbox[0]), item.bbox[3] - item.bbox[1]
        lo, hi, best = int(round(SHRINK_FIT_MIN_FONT_SIZE * 10)), int(round((item.font_size or BODY_FONT_SIZE) * 10)) - 1, None
        while lo <= hi:
            mid = (lo + hi) // 2
            if text_box_fit_plan(fitz, item.text, w, h, style, font_size=mid / 10.0) is not None:
                best, lo = mid, mid + 1
            else:
                hi = mid - 1
        if best is not None:
            item.font_size, item.fallback_reason = round(best / 10.0, 1), "body_flow_compact"


def text_item_style_issues(item: RenderItem, classifications: set[str], *, font_tolerance: float = 0.01) -> list[tuple[str, str]]:
    if item.kind not in TEXT_RENDER_KINDS:
        return []
    allowed = set().union(*(STYLE_POLICY_CLASSIFICATION_STYLES[c] for c in classifications if c in STYLE_POLICY_CLASSIFICATION_STYLES))
    sname, issues = render_text_style_name(item), []
    if allowed and sname not in allowed:
        issues.append(("style_hierarchy", f"has style {sname}, expected {'/'.join(sorted(allowed))}"))
    default = text_style(sname).font_size
    lo, hi = (SHRINK_FIT_MIN_FONT_SIZE, BODY_FONT_SIZE) if (item.kind == "translated_text" and sname == "body") else (default, default)
    if item.font_size is None or not math.isfinite(item.font_size) or not lo - font_tolerance <= item.font_size <= hi + font_tolerance:
        issues.append(("body_font_consistency" if sname == "body" else "style_hierarchy",
                       f"has font size {None if item.font_size is None else float(item.font_size)}, expected {lo if lo == hi else f'{lo}..{hi}'}"))
    return issues


def validate_plan_style_policy(plan: PageRenderPlan) -> list[str]:
    classes = ledger_classifications(plan)
    return [f"page {plan.page_num} item {it.source_ids} {msg}" for it in plan.items
            for _, msg in text_item_style_issues(it, {classes[s] for s in it.source_ids if s in classes})]


def validate_plan_text_fit(plan: PageRenderPlan, fitz=None) -> list[str]:
    fitz = fitz or load_fitz()
    return [f"page {plan.page_num} text {it.source_ids or it.fallback_reason} needs {req:.1f}pt height but has {avail:.1f}pt for style {render_text_style_name(it)}"
            for it in plan.items if it.kind in TEXT_RENDER_KINDS and it.text.strip()
            for fit, req, avail in (text_item_fit_metrics(it, fitz),) if fit is None]
