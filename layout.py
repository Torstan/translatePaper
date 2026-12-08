import re
import sys
from dataclasses import dataclass, replace
from pathlib import Path

from classify import cjk_char_count, normalize_text
from geometry import bbox_area, bbox_center, bbox_overlap_width, bbox_union, clamp_bbox
from render_plan import (
    PageRenderPlan, RenderItem, TEXT_RENDER_KINDS,
    bbox_significantly_overlaps_protected, ledger_classifications, slice_text_spans, text_content,
)
from regions import TEXT_PROTECTED_GAP_PT


TOOL_ROOT = Path(__file__).resolve().parent
VENDOR_ROOT = TOOL_ROOT / "vendor"
SOURCE_FONT_SCALE = 0.94
VECTOR_FONT = "china-s"
MATH_VECTOR_FONT = "MathF"
MATH_VECTOR_FONT_PATHS = (
    "/System/Library/Fonts/Supplemental/STIXTwoMath.otf",
    "/usr/share/fonts/opentype/stix-word/STIXMath-Regular.otf",
    "/usr/share/fonts/truetype/noto/NotoSansMath-Regular.ttf",
    "/usr/share/texmf/fonts/opentype/public/lm-math/latinmodern-math.otf",
)
BODY_TEXT_BOX_CUSHION_PT = 5.0
BODY_FLOW_MIN_GAP_PT = 3.0
BODY_FLOW_MAX_GAP_PT = 12.0
BODY_FLOW_TOP_MAX_GAP_PT = 14.0
BODY_FLOW_INTERNAL_SLACK_WARN_PT = 24.0
BODY_FLOW_VISIBLE_GAP_WARN_PT = 32.0
TEXT_FIT_EPSILON_PT = 0.01
TEXT_VERTICAL_EXPANSION_GAP_PT = 2.0
SHRINK_FIT_MIN_FONT_SIZE = 5.0
EXPANDABLE_TEXT_STYLE_NAMES = {"body", "heading", "subheading", "title"}
SOURCE_ADAPTED_FONT_MIN_DELTA_PT = 0.35
SOURCE_ADAPTED_BODY_MIN_LINES = 3
SOURCE_ADAPTED_HEADING_MIN_HEIGHT_FACTOR = 1.65
SOURCE_ADAPTED_FONT_MAX_BY_STYLE = {"body": 11.2, "subheading": 12.4, "heading": 13.2, "title": 15.4}
_LATIN_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+:/%#?=&~×,;()'\"-]*")
_PDF_TOKEN_RE = re.compile(
    r"\s+|[A-Za-z0-9][A-Za-z0-9._+:/%#?=&~×,;()'\"-]*|[!-/:-@\[-`{-~]+|[\u4e00-\u9fff]+|[^\sA-Za-z0-9\u4e00-\u9fff]",
    flags=re.S,
)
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
    required_height: float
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
DENSE_VISUAL_BODY_ROW_MAX_HEIGHT_PT = BODY_FONT_SIZE * 0.95
JOURNAL_FOOTER_FONT_SIZE = DOCUMENT_STYLES["footer"].font_size
TEXT_FLOW_STYLE_NAMES = {"body", "heading", "subheading"}
STYLE_POLICY_CLASSIFICATION_STYLES = {
    "title": {"title"}, "heading": {"heading", "subheading"}, "subheading": {"subheading"},
    "body": {"body"}, "reference": {"reference"}, "footer": {"footer"},
    "header_footer": {"footer"}, "journal_footer": {"footer"}, "page_number": {"footer"},
}
STYLE_POLICY_LAYOUT_ROLES = {
    "normal": set(DOCUMENT_STYLES), "body_flow": {"body"},
    "callout": {"heading", "body"}, "mixed_visual_body": {"body"},
    "embedded_heading": {"heading", "subheading", "body"}, "journal_footer": {"footer"},
}
STYLE_POLICY_SPLIT_SOURCE_CLASSES = {
    "body_flow": {"body", "figure_region", "table_region", "formula_region", "code_region", "unknown"},
    "callout": {"body", "title", "heading", "subheading"},
    "embedded_heading": {"body", "heading", "subheading"},
    "mixed_visual_body": {"body", "figure_region", "table_region", "formula_region", "code_region", "unknown"},
}
_STYLE_BY_CLASS = {"subheading": "subheading", "title": "title", "reference": "reference", "journal_footer": "footer"}


def load_fitz():
    if str(VENDOR_ROOT) not in sys.path:
        sys.path.insert(0, str(VENDOR_ROOT))
    try:
        import fitz
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            "PDF rendering requires PyMuPDF. Install it with: python3 -m pip install --target vendor pymupdf"
        ) from exc
    return fitz


def text_style(style_name: str) -> TextStyle:
    return DOCUMENT_STYLES.get(style_name, DOCUMENT_STYLES["body"])


def render_text_style_name(item: RenderItem) -> str:
    return item.style_name or "body"


def text_height_for_lines(lines, font_size: float, line_height_factor: float, paragraph_spacing: float = 0.0) -> float:
    if not lines:
        return 0.0
    return len(lines) * font_size * line_height_factor + sum(1 for line in lines if line == []) * paragraph_spacing


def fitted_text_spacing(lines, font_size: float, rect_height: float, style: TextStyle) -> tuple[float, float] | None:
    line_factors = [style.line_height_factor] + ([style.min_line_height] if style.min_line_height < style.line_height_factor else [])
    para_spacings = [style.paragraph_spacing] + ([style.min_para_spacing] if style.min_para_spacing < style.paragraph_spacing else [])
    for para_spacing in para_spacings:
        for line_factor in line_factors:
            if text_height_for_lines(lines, font_size, line_factor, para_spacing) <= rect_height + TEXT_FIT_EPSILON_PT:
                return line_factor, para_spacing
    return None


def text_box_fit_plan(fitz, text: str, width: float, height: float, style: TextStyle, *, font_size: float | None = None) -> TextBoxFitPlan | None:
    size = font_size or style.font_size
    lines = wrap_mixed_pdf_text(fitz, text, max(1.0, width), size)
    fit = fitted_text_spacing(lines, size, height, style)
    if fit is None:
        return None
    line_factor, para_spacing = fit
    return TextBoxFitPlan(lines, size, line_factor, para_spacing, text_height_for_lines(lines, size, line_factor, para_spacing), height)


def math_vector_font_path() -> str | None:
    key = tuple(MATH_VECTOR_FONT_PATHS)
    if key not in _MATH_FONT_PATH_CACHE:
        _MATH_FONT_PATH_CACHE[key] = next((path for path in key if Path(path).exists()), None)
    return _MATH_FONT_PATH_CACHE[key]


def pdf_token_uses_math_font(token: str) -> bool:
    if not token or token.isspace() or cjk_char_count(token) > 0:
        return False
    return any(0x1D400 <= ord(ch) <= 0x1D7FF or ch in "∗†‡≤≥∑∏√∞≈≠⊕⊗∈∉∧∨∂∇" for ch in token)


def pdf_token_font(token: str) -> str:
    if pdf_token_uses_math_font(token):
        return MATH_VECTOR_FONT if math_vector_font_path() is not None else "helv"
    return "helv" if re.fullmatch(r"[A-Za-z0-9._+:/%#?=&~×,;()[\]'\" -]+", token) else VECTOR_FONT


def pdf_token_fontfile(token: str) -> str | None:
    return math_vector_font_path() if pdf_token_uses_math_font(token) else None


def pdf_token_width(fitz, token: str, font_size: float) -> float:
    global _MATH_FITZ_FONT
    if pdf_token_uses_math_font(token):
        if _MATH_FITZ_FONT is None and (path := math_vector_font_path()) is not None:
            _MATH_FITZ_FONT = fitz.Font(fontfile=path)
        if _MATH_FITZ_FONT is not None:
            return _MATH_FITZ_FONT.text_length(token, fontsize=font_size)
    return fitz.get_text_length(token, fontname=pdf_token_font(token), fontsize=font_size)


def drawable_pdf_line_tokens(line: list[str]) -> list[str]:
    merged: list[str] = []
    for token in line:
        for part in (_PDF_TOKEN_RE.findall(token) if token else ()):
            if not part or (part.isspace() and merged and merged[-1].isspace()):
                continue
            if merged and pdf_token_font(merged[-1]) == pdf_token_font(part):
                merged[-1] += part
            else:
                merged.append(part)
    return merged


def wrap_mixed_pdf_text(fitz, text: str, max_width: float, font_size: float):
    lines = []
    paragraphs = [p.strip() for p in text.split("\n") if p.strip()]
    allowed_width = max_width + max(font_size * 1.1, max_width * 0.02)
    for paragraph_idx, paragraph in enumerate(paragraphs):
        split_cjk = bool(re.search(r"[\u4e00-\u9fff]", paragraph))
        units: list[str] = []
        for token in _PDF_TOKEN_RE.findall(paragraph):
            if token.isspace():
                units.append(" ")
            elif split_cjk and not _LATIN_TOKEN_RE.fullmatch(token):
                units.extend(token)
            else:
                units.append(token)
        current: list[str] = []
        idx = 0
        while idx < len(units):
            token = " " if units[idx].isspace() else units[idx]
            if token == " " and not current:
                idx += 1
                continue
            candidate_width = sum(pdf_token_width(fitz, part, font_size) for part in drawable_pdf_line_tokens([*current, token]))
            if current and candidate_width > allowed_width:
                while current and current[-1].isspace():
                    current.pop()
                lines.append(current)
                current = []
                if token == " ":
                    idx += 1
                continue
            current.append(token)
            idx += 1
        if current:
            lines.append(current)
        if paragraph_idx != len(paragraphs) - 1:
            lines.append([])
    return lines


def _wrapped_item_text(item: RenderItem, fitz):
    style = text_style(render_text_style_name(item))
    font_size = item.font_size or style.font_size
    return wrap_mixed_pdf_text(fitz, item.text, max(1.0, item.bbox[2] - item.bbox[0]), font_size), font_size, style


def text_item_fit_metrics(item: RenderItem, fitz) -> tuple[tuple[float, float] | None, float, float]:
    lines, size, style = _wrapped_item_text(item, fitz)
    available = item.bbox[3] - item.bbox[1]
    min_h = text_height_for_lines(lines, size, style.min_line_height, style.min_para_spacing)
    return fitted_text_spacing(lines, size, available, style), min_h, available


def preferred_text_height_for_item(item: RenderItem, fitz) -> float:
    lines, size, style = _wrapped_item_text(item, fitz)
    return text_height_for_lines(lines, size, style.line_height_factor, style.paragraph_spacing)


def _item_is_expandable_text(item: RenderItem) -> bool:
    return item.kind in TEXT_RENDER_KINDS and bool(item.text.strip()) and render_text_style_name(item) in EXPANDABLE_TEXT_STYLE_NAMES


def layout_horizontal_conflict(a, b) -> bool:
    overlap = bbox_overlap_width(a, b)
    return overlap > 0 and (overlap >= max(1.0, min(a[2] - a[0], b[2] - b[0])) * 0.15 or overlap >= 12.0)


def vertical_expansion_limits(item: RenderItem, items: list[RenderItem], page_size) -> tuple[float, float]:
    top_limit, bottom_limit = 0.0, page_size[1]
    item_cy = bbox_center(item.bbox)[1]
    for other in items:
        if other is item or not layout_horizontal_conflict(item.bbox, other.bbox):
            continue
        if other.bbox[3] <= item.bbox[1] or (other.bbox[1] < item.bbox[3] and bbox_center(other.bbox)[1] < item_cy):
            top_limit = max(top_limit, other.bbox[3] + TEXT_VERTICAL_EXPANSION_GAP_PT)
        else:
            bottom_limit = min(bottom_limit, other.bbox[1] - TEXT_VERTICAL_EXPANSION_GAP_PT)
    return top_limit, bottom_limit


def release_visual_clip_overcapture_for_text_fit(plan: PageRenderPlan, page_size, fitz=None) -> bool:
    """Trim padding blocking text fit and report whether a clip changed."""
    source_by_comp = {c.component_id: c.source_bbox for c in plan.components if c.component_kind == "visual" and c.component_id}
    visual_items = [item for item in plan.items if item.kind == "original_image_clip" and item.component_id in source_by_comp]
    if not visual_items:
        return False
    fitz = fitz or load_fitz()
    changed = False
    for text_item in sorted(plan.items, key=lambda c: (c.bbox[1], c.bbox[0])):
        if not _item_is_expandable_text(text_item):
            continue
        fit, required, _ = text_item_fit_metrics(text_item, fitz)
        if fit is not None:
            continue
        desired_bottom = text_item.bbox[1] + required + TEXT_FIT_EPSILON_PT
        desired_top = text_item.bbox[3] - required - TEXT_FIT_EPSILON_PT
        for visual in visual_items:
            if not layout_horizontal_conflict(text_item.bbox, visual.bbox):
                continue
            sbox = source_by_comp[visual.component_id]
            x0, y0, x1, y1 = visual.bbox
            ny0 = min(sbox[1], y1) if (text_item.bbox[3] - TEXT_FIT_EPSILON_PT <= y0 < desired_bottom + TEXT_VERTICAL_EXPANSION_GAP_PT and sbox[1] > y0 + TEXT_FIT_EPSILON_PT) else y0
            ny1 = max(sbox[3], y0) if (desired_top - TEXT_VERTICAL_EXPANSION_GAP_PT < y1 <= text_item.bbox[1] + TEXT_FIT_EPSILON_PT and sbox[3] < y1 - TEXT_FIT_EPSILON_PT) else y1
            if (ny0, ny1) != (y0, y1):
                visual.bbox = clamp_bbox((x0, ny0, x1, ny1), page_size)
                changed = True
    return changed


def expand_text_boxes_to_fit(plan: PageRenderPlan, page_size, fitz=None) -> None:
    fitz = fitz or load_fitz()
    for item in sorted(plan.items, key=lambda c: (c.bbox[1], c.bbox[0])):
        if not _item_is_expandable_text(item):
            continue
        fit, required, available = text_item_fit_metrics(item, fitz)
        needed = required + TEXT_FIT_EPSILON_PT - available
        if fit is not None or needed <= 0:
            continue
        top_limit, bottom_limit = vertical_expansion_limits(item, plan.items, page_size)
        x0, y0, x1, y1 = item.bbox
        grow_down = min(max(0.0, bottom_limit - y1), needed)
        grow_up = min(max(0.0, y0 - top_limit), needed - grow_down)
        item.bbox = clamp_bbox((x0, y0 - grow_up, x1, y1 + grow_down), page_size)


def item_is_body_layout_text(item: RenderItem) -> bool:
    if not (item.kind in TEXT_RENDER_KINDS and item.text.strip() and render_text_style_name(item) in TEXT_FLOW_STYLE_NAMES and item.layout_role != "callout"):
        return False
    text = normalize_text(item.text)
    return not (len(text) <= 80 and re.match(r"^(?:引理|定理|命题|推论)\s*\d+", text) and any(k in text for k in ("：", ":", "不变式", "断言")))


def boxes_share_column(left_box, right_box, *, overlap_ratio: float = 0.50) -> bool:
    min_width = min(max(0.0, left_box[2] - left_box[0]), max(0.0, right_box[2] - right_box[0]))
    return min_width > 0 and bbox_overlap_width(left_box, right_box) >= min_width * overlap_ratio


def cluster_vertical_lanes(entries, box_for, *, overlap_ratio: float = 0.50) -> list[list]:
    lanes: list[list] = []
    lane_boxes: list[tuple[float, float, float, float]] = []
    for entry in sorted(entries, key=lambda v: (box_for(v)[0], box_for(v)[1])):
        ebox = tuple(float(c) for c in box_for(entry))
        target = next((i for i, lbox in enumerate(lane_boxes) if boxes_share_column(lbox, ebox, overlap_ratio=overlap_ratio)), None)
        if target is None:
            lanes.append([entry])
            lane_boxes.append(ebox)
        else:
            lanes[target].append(entry)
            lane_boxes[target] = bbox_union([lane_boxes[target], ebox])
    return [sorted(lane, key=lambda v: box_for(v)[1]) for lane in lanes]


def body_layout_lanes(plan: PageRenderPlan) -> list[list[int]]:
    candidates = [idx for idx, item in enumerate(plan.items) if item_is_body_layout_text(item)]
    return cluster_vertical_lanes(candidates, lambda idx: plan.items[idx].bbox, overlap_ratio=0.50)


def split_body_layout_lane(plan: PageRenderPlan, lane: list[int]) -> list[list[int]]:
    if not lane:
        return []
    lane_set = set(lane)
    anchors = [item for idx, item in enumerate(plan.items) if idx not in lane_set and bbox_area(item.bbox) > 0]
    groups, current = [], [lane[0]]
    for idx in lane[1:]:
        left, right = plan.items[current[-1]], plan.items[idx]
        if right.bbox[1] < left.bbox[1]:
            left, right = right, left
        lane_box = bbox_union([left.bbox, right.bbox])
        if any(left.bbox[3] < a.bbox[3] and a.bbox[1] < right.bbox[1] and layout_horizontal_conflict(lane_box, a.bbox) for a in anchors):
            groups.append(current)
            current = [idx]
        else:
            current.append(idx)
    groups.append(current)
    return groups


def body_group_limits(plan: PageRenderPlan, group: list[int], page_size) -> tuple[float, float, bool, bool] | None:
    group_set = set(group)
    group_box = bbox_union([plan.items[idx].bbox for idx in group])
    top_limit, bottom_limit, has_top, has_bottom = 0.0, page_size[1], False, False
    for idx, other in enumerate(plan.items):
        if idx in group_set or bbox_area(other.bbox) <= 0 or not layout_horizontal_conflict(group_box, other.bbox):
            continue
        ob = other.bbox
        if ob[3] <= group_box[1] or (ob[3] <= group_box[3] and ob[1] <= group_box[1]):
            top_limit, has_top = max(top_limit, ob[3] + TEXT_PROTECTED_GAP_PT), True
        elif ob[1] >= group_box[3] or (ob[1] >= group_box[1] and ob[3] >= group_box[3]):
            bottom_limit, has_bottom = min(bottom_limit, ob[1] - TEXT_PROTECTED_GAP_PT), True
        else:
            return None
    return (top_limit, bottom_limit, has_top, has_bottom) if bottom_limit > top_limit else None


def _body_group_heights_and_gap(preferred: list[float], minimum: list[float], max_gap: float, available_span: float) -> tuple[list[float], float]:
    if len(minimum) <= 1:
        if preferred[0] <= available_span:
            return preferred, 0.0
        return ([available_span] if minimum[0] <= available_span else minimum), 0.0
    for heights in (preferred, minimum):
        cap = (available_span - sum(heights)) / (len(minimum) - 1)
        if cap >= BODY_FLOW_MIN_GAP_PT:
            return heights, min(max_gap, cap)
    return minimum, max(0.0, (available_span - sum(minimum)) / (len(minimum) - 1))


def rebalance_body_text_flows(plan: PageRenderPlan, page_size, fitz=None) -> None:
    fitz = fitz or load_fitz()
    for lane in body_layout_lanes(plan):
        for group in split_body_layout_lane(plan, lane):
            items = [plan.items[idx] for idx in group]
            limits = body_group_limits(plan, group, page_size)
            if limits is None:
                continue
            top_limit, bottom_limit, has_top, has_bottom = limits
            original_start = min(item.bbox[1] for item in items)
            start_y = max(top_limit, min(original_start, top_limit + BODY_FLOW_TOP_MAX_GAP_PT)) if has_top else original_start
            preferred, minimum = [], []
            for item in items:
                lines, size, style = _wrapped_item_text(item, fitz)
                preferred.append(text_height_for_lines(lines, size, style.line_height_factor, style.paragraph_spacing) + BODY_TEXT_BOX_CUSHION_PT)
                minimum.append(text_height_for_lines(lines, size, style.min_line_height, style.min_para_spacing))
            max_gap = BODY_FLOW_MAX_GAP_PT
            gaps = max(0, len(items) - 1)
            available_span = bottom_limit - start_y
            heights, gap = _body_group_heights_and_gap(preferred, minimum, max_gap, available_span)
            if sum(heights) + gap * gaps > available_span and has_top:
                start_y, available_span = top_limit, bottom_limit - top_limit
                heights, gap = _body_group_heights_and_gap(preferred, minimum, max_gap, available_span)
            if sum(heights) + gap * gaps > available_span + TEXT_FIT_EPSILON_PT and not has_top and has_bottom:
                full_span, req_min = bottom_limit - top_limit, sum(minimum)
                if req_min <= full_span + TEXT_FIT_EPSILON_PT:
                    back_gap = min(BODY_FLOW_MIN_GAP_PT, max(0.0, (full_span - req_min) / gaps)) if gaps else 0.0
                    req_span = req_min + back_gap * gaps
                    if req_span <= full_span + TEXT_FIT_EPSILON_PT:
                        start_y = max(top_limit, min(original_start, bottom_limit - req_span))
                        available_span, heights, gap = bottom_limit - start_y, minimum, back_gap
            if sum(heights) + gap * gaps > available_span + TEXT_FIT_EPSILON_PT:
                continue
            y = start_y
            for item, height in zip(items, heights):
                item.bbox = clamp_bbox((item.bbox[0], y, item.bbox[2], y + height), page_size)
                y += height + gap


def style_name_for_heading_text(text: str) -> str:
    return "subheading" if re.match(r"^\s*\d+\.\d+", normalize_text(text)) else "heading"


def style_name_for_block(block, classification: str) -> str:
    if classification == "heading":
        return style_name_for_heading_text(block.get("text", ""))
    return _STYLE_BY_CLASS.get(classification, "body")


def render_font_size_for_style(block, style_name: str) -> float:
    style = text_style(style_name)
    max_size = SOURCE_ADAPTED_FONT_MAX_BY_STYLE.get(style_name)
    if max_size is None:
        return style.font_size
    height = block["yMax"] - block["yMin"]
    line_count = max(1, normalize_text(block.get("text", "")).count("\n") + 1)
    allowed = (line_count >= SOURCE_ADAPTED_BODY_MIN_LINES and height >= BODY_FONT_SIZE * SOURCE_ADAPTED_BODY_MIN_LINES) if style_name == "body" else (height >= style.font_size * SOURCE_ADAPTED_HEADING_MIN_HEIGHT_FACTOR)
    if not allowed:
        return style.font_size
    target = max(6.0, min(max_size, (max(1.0, height) / line_count) / 1.25 * SOURCE_FONT_SCALE))
    return style.font_size if target < style.font_size + SOURCE_ADAPTED_FONT_MIN_DELTA_PT else round(max(style.font_size, target), 1)


def _overlaps_any(box, items) -> bool:
    return any(bbox_significantly_overlaps_protected(box, item.bbox) for item in items)


def _dedupe_boxes(boxes):
    unique, seen = [], set()
    for box in boxes:
        key = tuple(round(v, 3) for v in box)
        if key not in seen:
            seen.add(key)
            unique.append(box)
    return unique


def shifted_boxes_around_protected(box, protected_boxes, page_size) -> list[tuple[float, float, float, float]]:
    w, h = box[2] - box[0], box[3] - box[1]
    pw, ph = page_size
    if w <= 0.0 or h <= 0.0 or w > pw or h > ph:
        return []
    candidates = []
    for protected in protected_boxes:
        if not bbox_significantly_overlaps_protected(box, protected.bbox):
            continue
        px0, py0, px1, py1 = protected.bbox
        for cx0, cy0 in ((px0 - TEXT_PROTECTED_GAP_PT - w, box[1]), (px1 + TEXT_PROTECTED_GAP_PT, box[1]),
                         (box[0], py0 - TEXT_PROTECTED_GAP_PT - h), (box[0], py1 + TEXT_PROTECTED_GAP_PT)):
            x0, y0 = min(max(0.0, cx0), pw - w), min(max(0.0, cy0), ph - h)
            cand = (x0, y0, x0 + w, y0 + h)
            if not _overlaps_any(cand, protected_boxes):
                candidates.append(cand)
    return sorted(_dedupe_boxes(candidates), key=lambda c: (abs(c[0] - box[0]) + abs(c[1] - box[1]), -bbox_area(c)))


def text_segments_around_protected(box, protected_boxes) -> list[tuple[float, float, float, float]]:
    segments = [box]
    for protected in sorted(protected_boxes, key=lambda item: item.bbox[1]):
        pb = protected.bbox
        next_segments = []
        for s in segments:
            if not bbox_significantly_overlaps_protected(s, pb):
                next_segments.append(s)
                continue
            slices = (
                (s[0], s[1], s[2], min(s[3], pb[1] - TEXT_PROTECTED_GAP_PT)),
                (s[0], max(s[1], pb[3] + TEXT_PROTECTED_GAP_PT), s[2], s[3]),
                (s[0], s[1], min(s[2], pb[0] - TEXT_PROTECTED_GAP_PT), s[3]),
                (max(s[0], pb[2] + TEXT_PROTECTED_GAP_PT), s[1], s[2], s[3]),
            )
            next_segments.extend(seg for seg in slices if seg[2] - seg[0] >= 80.0 and seg[3] - seg[1] >= BODY_FONT_SIZE * 1.8)
        segments = next_segments
        if not segments:
            return [box]
    return sorted(_dedupe_boxes(segments), key=lambda item: (item[1], item[0]))


def distribute_text_across_segments(text: str, segments, style: TextStyle, fitz) -> list[str]:
    paragraphs = [p.strip() for p in text.split("\n") if p.strip()]
    units = ([piece.strip() for piece in re.split(r"(?<=[。！？；;])\s*", paragraphs[0]) if piece.strip()] or paragraphs) if len(paragraphs) == 1 else paragraphs
    if len(segments) <= 1 or len(units) <= 1:
        return [text]
    fitz = fitz or load_fitz()
    result, start = [], 0
    for idx, seg in enumerate(segments):
        if idx == len(segments) - 1:
            result.append("\n".join(units[start:]))
            break
        best_end = start
        for end in range(start + 1, len(units) + 1):
            if text_box_fit_plan(fitz, "\n".join(units[start:end]), max(1.0, seg[2] - seg[0]), seg[3] - seg[1], style) is None:
                break
            best_end = end
        result.append("\n".join(units[start:best_end]))
        start = best_end
    return result + [""] * (len(segments) - len(result))


def split_translated_text_around_protected(plan: PageRenderPlan, page_size=None, fitz=None) -> None:
    protected = [item for item in plan.items if item.kind == "original_image_clip"]
    if not protected:
        return
    new_items = []
    for item in plan.items:
        if item.kind != "translated_text" or not _overlaps_any(item.bbox, protected):
            new_items.append(item)
            continue
        segments = []
        if page_size is not None:
            segments = shifted_boxes_around_protected(item.bbox, protected, page_size)
            if segments:
                anchors = [o for o in plan.items if o is not item and o.kind in TEXT_RENDER_KINDS and render_text_style_name(o) in {"footer", "reference", "heading", "subheading", "title"}]
                segments = [seg for seg in segments if not _overlaps_any(seg, anchors)]
        segments = segments or text_segments_around_protected(item.bbox, protected)
        if len(segments) == 1 and segments[0] == item.bbox:
            new_items.append(item)
            continue
        texts = distribute_text_across_segments(item.text, segments, text_style(render_text_style_name(item)), fitz)
        replacements, offset = [], 0
        for seg, chunk in zip(segments, texts):
            if not chunk.strip():
                continue
            chunk_len = len(text_content(chunk))
            replacements.append(replace(
                item, source_ids=list(item.source_ids), bbox=seg, text=chunk,
                text_spans=slice_text_spans(item.text_spans, offset, offset + chunk_len),
                fallback_reason=item.fallback_reason or "split_around_visual",
            ))
            offset += chunk_len
        new_items.extend(replacements or [item])
    plan.items = new_items


def document_style_hierarchy_errors() -> list[str]:
    return [
        f"style hierarchy violation: {larger} font size {text_style(larger).font_size} must be greater than {smaller} font size {text_style(smaller).font_size}"
        for larger, smaller in (("title", "heading"), ("heading", "subheading"), ("subheading", "body"), ("body", "footer"), ("body", "reference"))
        if text_style(larger).font_size <= text_style(smaller).font_size
    ]


def text_item_font_size_bounds(item: RenderItem, style_name: str, classifications: set[str]) -> tuple[float, float] | None:
    default = text_style(style_name).font_size
    if item.font_policy == "document":
        return default, default
    if item.kind != "translated_text":
        return None
    if item.font_policy == "source_adapted" and style_name in SOURCE_ADAPTED_FONT_MAX_BY_STYLE:
        return round(default + SOURCE_ADAPTED_FONT_MIN_DELTA_PT, 1), SOURCE_ADAPTED_FONT_MAX_BY_STYLE[style_name]
    if style_name != "body":
        return None
    if item.font_policy == "compact_body_flow" and item.layout_role == "body_flow":
        return SHRINK_FIT_MIN_FONT_SIZE, BODY_FONT_SIZE
    if (item.font_policy == "dense_visual_row" and item.layout_role == "normal" and len(item.source_ids) == 1
            and classifications == {"body"} and 0 < item.bbox[3] - item.bbox[1] <= DENSE_VISUAL_BODY_ROW_MAX_HEIGHT_PT):
        return SHRINK_FIT_MIN_FONT_SIZE, BODY_FONT_SIZE
    return None


def text_item_style_issues(item: RenderItem, classifications: set[str], *, font_tolerance: float = 0.01) -> list[tuple[str, str]]:
    if item.kind not in TEXT_RENDER_KINDS:
        return []
    allowed_styles = set().union(*(STYLE_POLICY_CLASSIFICATION_STYLES[c] for c in classifications if c in STYLE_POLICY_CLASSIFICATION_STYLES))
    actual_name = render_text_style_name(item)
    issues = []
    role_styles = STYLE_POLICY_LAYOUT_ROLES.get(item.layout_role)
    if role_styles is None:
        issues.append(("style_hierarchy", f"has invalid layout role {item.layout_role}"))
    elif actual_name not in role_styles:
        issues.append(("style_hierarchy", f"has style {actual_name} outside layout role {item.layout_role}"))
    split_classes = STYLE_POLICY_SPLIT_SOURCE_CLASSES.get(item.layout_role)
    if split_classes is not None:
        if classifications and classifications <= split_classes:
            allowed_styles = role_styles
        else:
            issues.append(("style_hierarchy", f"has layout role {item.layout_role} incompatible with source roles {sorted(classifications)}"))
    if allowed_styles and actual_name not in allowed_styles:
        issues.append(("style_hierarchy", f"has style {actual_name}, expected {'/'.join(sorted(allowed_styles))}"))
    category = "body_font_consistency" if actual_name == "body" else "style_hierarchy"
    bounds = text_item_font_size_bounds(item, actual_name, classifications)
    if bounds is None:
        issues.append((category, f"has invalid font policy {item.font_policy} for {item.layout_role}/{actual_name}"))
    elif item.font_size is None or not bounds[0] - font_tolerance <= item.font_size <= bounds[1] + font_tolerance:
        expected = str(bounds[0]) if bounds[0] == bounds[1] else f"{bounds[0]}..{bounds[1]} for {item.font_policy}"
        issues.append((category, f"has font size {None if item.font_size is None else float(item.font_size)}, expected {expected}"))
    return issues


def validate_plan_style_policy(plan: PageRenderPlan) -> list[str]:
    errors = document_style_hierarchy_errors()
    classes = ledger_classifications(plan)
    for item in plan.items:
        item_classes = {classes[sid] for sid in item.source_ids if sid in classes}
        errors.extend(f"page {plan.page_num} item {item.source_ids} {msg}" for _, msg in text_item_style_issues(item, item_classes))
    return errors


def validate_plan_text_fit(plan: PageRenderPlan, fitz=None) -> list[str]:
    fitz = fitz or load_fitz()
    errors = []
    for item in plan.items:
        if item.kind in TEXT_RENDER_KINDS and item.text.strip():
            fit, required, available = text_item_fit_metrics(item, fitz)
            if fit is None:
                errors.append(
                    f"page {plan.page_num} text {item.source_ids or item.fallback_reason}"
                    f" needs {required:.1f}pt height but has {available:.1f}pt for style {render_text_style_name(item)}"
                )
    return errors
