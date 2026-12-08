import math
import re
from pathlib import Path
from statistics import median

from PIL import Image

from geometry import (
    bbox_area, bbox_center, bbox_contains_point, bbox_intersects, bbox_overlap_area,
    bbox_overlap_height as vertical_overlap, bbox_overlap_width as horizontal_overlap,
    bbox_union, block_bbox, clamp_bbox, clamped_expanded_bbox, expanded_bbox,
    page_to_pixel_crop_box,
)
from classify import (
    NORMAL_TRANSLATED_CLASSES, contains_visual_caption, english_function_word_count,
    has_appendix_heading_title_to_right, has_standalone_heading_number_to_left,
    heuristic_heading_from_block, is_body_enumeration_line, is_code_line_number_block,
    is_code_listing_block, is_code_row_text, is_formula_like, is_formula_or_code_block,
    is_fragmented_narrow_table_cell, is_heading_text, is_non_prose_identifier_text,
    is_numeric_metric_cell, is_page_number, is_prose_row_text, is_reference_heading,
    is_running_header_fragment, is_standalone_equation_label,
    is_standalone_heading_pair_member, is_table_caption, latin_words, normalize_text,
    reference_block_ids, should_preserve_as_image, source_requires_chinese_translation,
    standalone_heading_number_text,
)


FULL_PAGE_IMAGE_AREA_FRACTION = 0.70
EDGE_ICON_MAX_SIZE_PT = 40.0
IMAGE_ROW_GROUP_MIN_COUNT = 3
IMAGE_ROW_GROUP_MIN_SPAN_PT = 180.0
IMAGE_ROW_GROUP_CENTER_TOLERANCE_PT = 18.0
IMAGE_ROW_CLIP_PAD_X_PT = 2.0
IMAGE_ROW_CLIP_PAD_TOP_PT = 22.0
IMAGE_ROW_CLIP_PAD_BOTTOM_PT = 6.0
TEXT_PROTECTED_GAP_PT = 0.75
LARGE_PROSE_VISUAL_AVOID_AREA_PT = 12000.0
LARGE_PROSE_VISUAL_AVOID_HEIGHT_PT = 58.0
DIAGRAM_LABEL_VERTICAL_CLUSTER_GAP_PT = 140.0
VISUAL_CLIP_PIXEL_SEARCH_PAD_X_PT = 40.0
VISUAL_CLIP_PIXEL_SEARCH_PAD_Y_PT = 20.0
VISUAL_CLIP_PIXEL_FINAL_PAD_PT = 3.0
CODE_COMMENT_MARKER_MAX_GAP_PT = 72.0
CODE_COMMENT_MARKER_COLUMN_TOLERANCE_PT = 10.0
CODE_COMMENT_MARKER_CONTEXT_Y_PT = 180.0
_SKIP_PROSE_CLASSES = {"page_number", "header_footer", "journal_footer", "reference"}


def image_info_preserve_bbox(info, page_area: float):
    x0, y0, x1, y1 = tuple(info["bbox"])
    if x1 <= x0 or y1 <= y0 or ((x1 - x0) * (y1 - y0)) / page_area >= FULL_PAGE_IMAGE_AREA_FRACTION:
        return None
    if x0 <= 2 and (x1 - x0) <= EDGE_ICON_MAX_SIZE_PT and (y1 - y0) <= EDGE_ICON_MAX_SIZE_PT:
        return None
    return (x0, y0, x1, y1)


def valid_image_insert_bbox(bbox) -> bool:
    try:
        x0, y0, x1, y1 = (float(value) for value in bbox)
    except Exception:
        return False
    return all(math.isfinite(value) for value in (x0, y0, x1, y1)) and x1 > x0 and y1 > y0


def _cluster_horizontal_rows(items, bbox_fn, tolerance: float) -> list[list]:
    rows: list[list] = []
    for item in sorted(items, key=lambda entry: (bbox_center(bbox_fn(entry))[1], bbox_fn(entry)[0])):
        center_y = bbox_center(bbox_fn(item))[1]
        target = next((row for row in rows if abs(center_y - median(bbox_center(bbox_fn(x))[1] for x in row)) <= tolerance), None)
        if target is None:
            rows.append([item])
        else:
            target.append(item)
    return [sorted(row, key=lambda entry: bbox_fn(entry)[0]) for row in rows]


def grouped_image_row_clips(image_entries, page_size) -> list[dict]:
    clips = []
    for entries in _cluster_horizontal_rows(image_entries, lambda item: item["bbox"], IMAGE_ROW_GROUP_CENTER_TOLERANCE_PT):
        if len(entries) < IMAGE_ROW_GROUP_MIN_COUNT:
            continue
        row_bbox = bbox_union([entry["bbox"] for entry in entries])
        if row_bbox[2] - row_bbox[0] < IMAGE_ROW_GROUP_MIN_SPAN_PT:
            continue
        clips.append({
            "bbox": clamp_bbox((
                row_bbox[0] - IMAGE_ROW_CLIP_PAD_X_PT, row_bbox[1] - IMAGE_ROW_CLIP_PAD_TOP_PT,
                row_bbox[2] + IMAGE_ROW_CLIP_PAD_X_PT, row_bbox[3] + IMAGE_ROW_CLIP_PAD_BOTTOM_PT,
            ), page_size),
            "indices": {entry["index"] for entry in entries},
        })
    return clips


def merge_bbox_line_fragments(lines, *, tolerance=2.2, keep_empty=False) -> list[dict]:
    """Merge left-to-right fragments whose vertical centers describe one row."""
    filtered = [
        (line["bbox"], line["text"] if keep_empty else normalize_text(line.get("text", "")))
        for line in lines
        if keep_empty or normalize_text(line.get("text", ""))
    ]
    return [
        {"text": normalize_text(" ".join(text for _, text in row)), "bbox": bbox_union(box for box, _ in row)}
        for row in _cluster_horizontal_rows(filtered, lambda part: part[0], tolerance)
    ]


def load_optional_source_grayscale(path: str | Path | None, page_size) -> Image.Image | None:
    if path is None or not Path(path).exists() or min(page_size) <= 0:
        return None
    try:
        with Image.open(path) as source:
            return source.convert("L")
    except Exception:
        return None


def dark_pixel_bbox(image: Image.Image, bbox, page_size, *, darkness_threshold: int = 245):
    crop_box = page_to_pixel_crop_box(image.size, bbox, page_size)
    if crop_box[2] <= crop_box[0] or crop_box[3] <= crop_box[1]:
        return None
    with image.crop(crop_box) as crop, crop.point(lambda gray: 255 if gray < darkness_threshold else 0) as mask:
        bounds = mask.getbbox()
    if bounds is None:
        return None
    sx, sy = image.width / page_size[0], image.height / page_size[1]
    return ((crop_box[0] + bounds[0]) / sx, (crop_box[1] + bounds[1]) / sy,
            (crop_box[0] + bounds[2]) / sx, (crop_box[1] + bounds[3]) / sy)


def visual_clip_bbox(
    region_bbox, page_size, pad_x: float, pad_y: float, *, page_num: int = 1,
    source_image_path: Path | None = None, use_pixel_bounds: bool = False,
    pixel_search_pad_x: float = VISUAL_CLIP_PIXEL_SEARCH_PAD_X_PT,
    pixel_search_pad_y: float = VISUAL_CLIP_PIXEL_SEARCH_PAD_Y_PT,
    pixel_final_pad: float = VISUAL_CLIP_PIXEL_FINAL_PAD_PT,
) -> tuple[float, float, float, float]:
    base_bbox = clamped_expanded_bbox(region_bbox, page_size, pad_x=pad_x, pad_y=pad_y)
    if not use_pixel_bounds:
        return base_bbox
    search_box = clamped_expanded_bbox(base_bbox, page_size, pad_x=pixel_search_pad_x, pad_y=pixel_search_pad_y)
    if page_num > 1 and search_box[1] < 62.0 < search_box[3]:
        search_box = (search_box[0], 62.0, search_box[2], search_box[3])
    image = load_optional_source_grayscale(source_image_path, page_size)
    if image is None:
        return base_bbox
    with image:
        bounds = dark_pixel_bbox(image, search_box, page_size)
    if bounds is None:
        return base_bbox
    return clamped_expanded_bbox(clamp_bbox(bounds, page_size), page_size, pad_x=pixel_final_pad, pad_y=pixel_final_pad)


def _iter_cap_blocks(blocks, classes, visual_ids, *, allowed_classes=NORMAL_TRANSLATED_CLASSES, excluded_classes=()):
    for block in blocks:
        bid = block["id"]
        if bid in visual_ids:
            continue
        cls = classes.get(bid, "unknown")
        if allowed_classes is not None and cls not in allowed_classes:
            continue
        if cls in excluded_classes:
            continue
        text = normalize_text(block.get("text", ""))
        if text:
            yield block, cls, text, block_bbox(block)


def _apply_min_box(candidate, fallback, page_size):
    clamped = clamp_bbox(candidate, page_size)
    return clamped if clamped[2] - clamped[0] >= 20.0 and clamped[3] - clamped[1] >= 8.0 else fallback


def cap_visual_bbox_before_following_text(region_bbox, visual_bbox, blocks, classes, visual_ids):
    capped = visual_bbox
    for _, _, text, box in _iter_cap_blocks(blocks, classes, visual_ids):
        if source_requires_chinese_translation(text) and region_bbox[1] + 1.0 < box[1] < capped[3]:
            if horizontal_overlap(capped, box) >= min(capped[2] - capped[0], box[2] - box[0]) * 0.15:
                capped = (capped[0], capped[1], capped[2], max(capped[1], box[1] - 2.0))
    return capped


def cap_visual_bbox_after_preceding_text(region_bbox, visual_bbox, blocks, classes, visual_ids):
    capped = visual_bbox
    for _, _, _, box in _iter_cap_blocks(blocks, classes, visual_ids):
        if capped[1] < box[3] <= region_bbox[1] + 1.0:
            if horizontal_overlap(capped, box) >= min(capped[2] - capped[0], box[2] - box[0]) * 0.15:
                capped = (capped[0], min(capped[3], box[3]), capped[2], capped[3])
    return capped


def cap_visual_bbox_against_adjacent_translated_text(region_bbox, visual_bbox, blocks, classes, visual_ids, page_size):
    capped = visual_bbox
    region_cx = bbox_center(region_bbox)[0]
    for _, cls, text, box in _iter_cap_blocks(blocks, classes, visual_ids):
        if cls == "body" and is_non_prose_identifier_text(text):
            continue
        if vertical_overlap(capped, box) <= 6.0 or horizontal_overlap(capped, box) <= 0.0:
            continue
        x0, y0, x1, y1 = capped
        if bbox_center(box)[0] >= region_cx:
            x1 = min(x1, box[0] - TEXT_PROTECTED_GAP_PT)
        else:
            x0 = max(x0, box[2] + TEXT_PROTECTED_GAP_PT)
        capped = _apply_min_box((x0, y0, x1, y1), capped, page_size)
    return capped


def cap_visual_bbox_around_large_prose(region_bbox, blocks, classes, visual_ids, page_size):
    capped = region_bbox
    for block, _, text, box in _iter_cap_blocks(blocks, classes, visual_ids, allowed_classes=None, excluded_classes=_SKIP_PROSE_CLASSES):
        if not is_large_prose_block(block, text):
            continue
        if bbox_overlap_area(capped, box) <= min(bbox_area(capped), bbox_area(box)) * 0.05:
            continue
        rc, bc = bbox_center(capped), bbox_center(box)
        x0, y0, x1, y1 = capped
        if bc[0] >= rc[0] and box[0] > x0 + 12.0:
            x1 = min(x1, box[0] - TEXT_PROTECTED_GAP_PT)
        elif bc[0] < rc[0] and box[2] < x1 - 12.0:
            x0 = max(x0, box[2] + TEXT_PROTECTED_GAP_PT)
        elif bc[1] >= rc[1] and box[1] > y0 + 12.0:
            y1 = min(y1, box[1] - TEXT_PROTECTED_GAP_PT)
        elif bc[1] < rc[1] and box[3] < y1 - 12.0:
            y0 = max(y0, box[3] + TEXT_PROTECTED_GAP_PT)
        capped = _apply_min_box((x0, y0, x1, y1), capped, page_size)
    return capped


def formula_region_bbox_from_lines(region, bbox_lines, page_size) -> tuple[float, float, float, float] | None:
    if not bbox_lines:
        return None
    search = expanded_bbox(region["bbox"], pad_x=24.0, pad_y=4.0)
    candidates = [line for line in bbox_lines if bbox_contains_point(search, bbox_center(line["bbox"]))]
    formula_rows = [
        row for row in merge_bbox_line_fragments(candidates)
        if is_formula_or_code_block(row["text"]) and not is_body_enumeration_line(row["text"])
    ]
    return clamp_bbox(bbox_union([row["bbox"] for row in formula_rows]), page_size) if formula_rows else None


def block_is_visually_covered_by_region(block, region_bbox) -> bool:
    box = block_bbox(block)
    area = bbox_area(box)
    return bbox_contains_point(region_bbox, bbox_center(box)) or (area > 0 and bbox_overlap_area(box, region_bbox) >= area * 0.35)


def is_large_prose_block(block, text: str) -> bool:
    if not source_requires_chinese_translation(text) or not is_prose_row_text(text):
        return False
    box = block_bbox(block)
    return bbox_area(box) >= LARGE_PROSE_VISUAL_AVOID_AREA_PT or box[3] - box[1] >= LARGE_PROSE_VISUAL_AVOID_HEIGHT_PT or len(normalize_text(text)) >= 220


def nontranslated_blocks_covered_by_visual_region(blocks, classes, region_bbox, visual_ids) -> set[str]:
    return {
        block["id"]
        for block, cls, text, _ in _iter_cap_blocks(blocks, classes, visual_ids, allowed_classes=None, excluded_classes=_SKIP_PROSE_CLASSES)
        if not (cls in NORMAL_TRANSLATED_CLASSES and source_requires_chinese_translation(text))
        and not is_large_prose_block(block, text)
        and block_is_visually_covered_by_region(block, region_bbox)
    }


def translated_blocks_structurally_covered_by_visual_region(blocks, classes, region_bbox, visual_ids) -> set[str]:
    visual_boxes = [block_bbox(b) for b in blocks if b["id"] in visual_ids and block_is_visually_covered_by_region(b, region_bbox)]
    if not visual_boxes:
        return set()
    visual_bottom = max(box[3] for box in visual_boxes)
    return {
        block["id"]
        for block, _, text, box in _iter_cap_blocks(blocks, classes, visual_ids)
        if source_requires_chinese_translation(text) and box[1] < visual_bottom - 0.5 and block_is_visually_covered_by_region(block, region_bbox)
    }


def is_code_comment_delimiter_text(text: str) -> bool:
    normalized = normalize_text(text)
    return normalized in {"/*", "/**", "*/"} or bool(re.fullmatch(r"/{2,3}", normalized))


def is_code_comment_marker_text(text: str) -> bool:
    normalized = normalize_text(text)
    return normalized == "*" or is_code_comment_delimiter_text(normalized)


def code_comment_has_delimiter_context(candidate, blocks, search=None) -> bool:
    cbox = block_bbox(candidate)
    cy = bbox_center(cbox)[1]
    for marker in blocks:
        if not is_code_comment_delimiter_text(marker.get("text", "")):
            continue
        mbox = block_bbox(marker)
        if abs(mbox[0] - cbox[0]) <= CODE_COMMENT_MARKER_COLUMN_TOLERANCE_PT and abs(bbox_center(mbox)[1] - cy) <= CODE_COMMENT_MARKER_CONTEXT_Y_PT:
            if search is None or bbox_contains_point(search, bbox_center(mbox)):
                return True
    return False


def has_code_comment_marker_to_left(candidate, blocks, search=None) -> bool:
    cbox = block_bbox(candidate)
    for marker in blocks:
        if marker["id"] == candidate["id"] or not is_code_comment_marker_text(marker.get("text", "")):
            continue
        mbox = block_bbox(marker)
        min_h = max(1.0, min(mbox[3] - mbox[1], cbox[3] - cbox[1]))
        if (
            mbox[2] <= cbox[0] + 1.0
            and cbox[0] - mbox[2] <= CODE_COMMENT_MARKER_MAX_GAP_PT
            and vertical_overlap(mbox, cbox) >= min_h * 0.45
            and (search is None or bbox_contains_point(search, bbox_center(mbox)))
            and code_comment_has_delimiter_context(marker, blocks)
        ):
            return True
    return False


def _is_inline_code_comment_prose_text(text: str) -> bool:
    normalized = normalize_text(text)
    return bool(re.match(r"^\*\s+\S", normalized) and not re.match(r"^\*\s*(?:/|\\[A-Za-z@])", normalized) and len(latin_words(normalized)) >= 3)


def _is_code_comment_prose_block(candidate, blocks, search=None) -> bool:
    text = normalize_text(candidate.get("text", ""))
    return (
        ((len(latin_words(text)) >= 3 or is_prose_row_text(text)) and has_code_comment_marker_to_left(candidate, blocks, search))
        or (_is_inline_code_comment_prose_text(text) and code_comment_has_delimiter_context(candidate, blocks, search))
    )


def source_is_short_continuation_fragment(block) -> bool:
    text = normalize_text(block.get("text", ""))
    return bool(text and "\n" not in text and len(text) <= 30 and 0 < len(latin_words(text)) <= 2 and not source_requires_chinese_translation(text))


def _is_formula_atom_fragment(text: str) -> bool:
    compact = re.sub(r"\s+", "", normalize_text(text))
    return bool(compact and len(compact) <= 8 and (re.fullmatch(r"(?:[A-Za-zα-ωΑ-Ω][A-Za-z0-9α-ωΑ-Ω]*|d[A-Za-zα-ωΑ-Ω])", compact) or compact in {"∫", "∂", "√", "∑", "∏", "∞"}))


def _is_first_page_translatable_title_area_block(block) -> bool:
    if block.get("page") != 1:
        return False
    text = normalize_text(block.get("text", ""))
    if not text:
        return False
    if is_heading_text(text) or source_requires_chinese_translation(text):
        return True
    return (
        90.0 <= block["yMin"] <= 340.0
        and len(latin_words(text)) >= 4
        and block["xMax"] - block["xMin"] >= 220.0
        and not re.fullmatch(r"[A-Z][A-Z0-9 /&-]{3,80}", text)
    )


def _table_row_metrics(seed_box, candidate_box, text: str):
    w, h = candidate_box[2] - candidate_box[0], candidate_box[3] - candidate_box[1]
    wide_row = w >= max(240.0, max(1.0, seed_box[2] - seed_box[0]) * 0.65)
    sentences = len(re.findall(r"[.!?][\"')\]）】”’]*", text))
    return w, h, wide_row, sentences


def is_table_region_terminator(seed_box, candidate_box, text: str) -> bool:
    normalized = normalize_text(text)
    if not normalized or candidate_box[1] <= seed_box[3] + 12.0 or candidate_box[0] > seed_box[0] + 16.0:
        return False
    if standalone_heading_number_text(normalized) or heuristic_heading_from_block({"text": normalized}):
        return True
    _, h, wide_row, sentences = _table_row_metrics(seed_box, candidate_box, normalized)
    return wide_row and is_prose_row_text(normalized) and (h >= 30.0 or sentences >= 1 or len(normalized) >= 80)


def is_table_body_candidate(seed_box, candidate_box, text: str) -> bool:
    normalized = normalize_text(text)
    if not normalized:
        return False
    w, h, wide_row, sentences = _table_row_metrics(seed_box, candidate_box, normalized)
    indented = candidate_box[0] > seed_box[0] + 40.0
    if wide_row:
        if is_heading_text(normalized):
            return False
        if indented:
            return len(normalized) <= 800
        if (candidate_box[1] > seed_box[3] + 220.0 and is_prose_row_text(normalized)) or sentences >= 2 or h >= 30.0 or (is_prose_row_text(normalized) and len(normalized) > 110):
            return False
    if is_formula_or_code_block(normalized) or is_code_row_text(normalized) or is_code_line_number_block(normalized) or should_preserve_as_image({"text": normalized}):
        return True
    if indented and w <= 260.0 and h <= 180.0 and len(normalized) <= 520:
        return not (is_prose_row_text(normalized) and candidate_box[0] <= seed_box[0] + 160.0)
    if not wide_row:
        return not is_prose_row_text(normalized) and len(normalized) <= 220 and h <= 80.0
    return len(normalized) <= 220 and h <= 120.0


def _is_table_caption_continuation(seed_box, candidate_box, text: str) -> bool:
    normalized = normalize_text(text)
    if not normalized or len(normalized) > 180 or is_table_region_terminator(seed_box, candidate_box, normalized):
        return False
    if not (-2.0 <= candidate_box[1] - seed_box[3] <= 18.0) or re.match(r"(?i)^(?:the|this|we|our|in|for|from)\b", normalized):
        return False
    return horizontal_overlap(seed_box, candidate_box) >= max(20.0, min(seed_box[2] - seed_box[0], candidate_box[2] - candidate_box[0]) * 0.45)


def is_multiline_numeric_table_column(text: str, *, metric_values=False) -> bool:
    lines = [line.strip() for line in normalize_text(text).split("\n") if line.strip()]
    pattern = (r"[-+]?(?:\d+(?:,\d{3})*|\d*\.\d+)(?:%|[KMBkmb])?" if metric_values else
               r"[+-]?\d+(?:\.\d+)?(?:\s+[+-]?\d+(?:\.\d+)?){0,4}")
    return len(lines) >= 2 and all(re.fullmatch(pattern, line) for line in lines)


def is_adjacent_visual_table_row_cell(seed_box, candidate_box, text: str, *, include_metric_columns=False) -> bool:
    normalized = normalize_text(text)
    if not normalized:
        return False
    min_h = max(1.0, min(seed_box[3] - seed_box[1], candidate_box[3] - candidate_box[1]))
    if vertical_overlap(seed_box, candidate_box) < min_h * 0.45:
        return False
    if max(0.0, max(seed_box[0], candidate_box[0]) - min(seed_box[2], candidate_box[2])) > 130.0 or candidate_box[2] - candidate_box[0] > 360.0:
        return False
    if include_metric_columns and (is_numeric_metric_cell(normalized) or is_multiline_numeric_table_column(normalized, metric_values=True)):
        return True
    if standalone_heading_number_text(normalized) or heuristic_heading_from_block({"text": normalized}):
        return False
    return len(normalized) <= 520 and not is_prose_row_text(normalized) and not is_table_region_terminator(seed_box, candidate_box, normalized)


def _has_intervening_wide_prose_block(seed_box, candidate_box, blocks, excluded_ids: set[str]) -> bool:
    if vertical_overlap(seed_box, candidate_box) > 0:
        return False
    top, bottom = min(seed_box[3], candidate_box[3]), max(seed_box[1], candidate_box[1])
    if bottom <= top:
        return False
    for block in blocks:
        if block["id"] in excluded_ids or not (text := normalize_text(block.get("text", ""))):
            continue
        box = block_bbox(block)
        if box[2] - box[0] >= 240.0 and top <= (box[1] + box[3]) / 2.0 <= bottom and (is_prose_row_text(text) or len(text) >= 40):
            return True
    return False


def _table_cells_above_caption(seed, blocks, consumed: set[str]) -> bool:
    sbox = block_bbox(seed)
    for other in blocks:
        if other["id"] == seed["id"]:
            continue
        seen = other["id"] in consumed
        obox = block_bbox(other)
        if not (sbox[1] - (140.0 if seen else 180.0) <= obox[3] <= sbox[1] + 8.0) or horizontal_overlap(sbox, obox) <= 0:
            continue
        text = normalize_text(other.get("text", ""))
        if is_table_body_candidate(sbox, obox, text) or is_numeric_metric_cell(text) or (not seen and text and (is_multiline_numeric_table_column(text) or _is_visual_label_block(other))):
            return True
    return False


def _merge_adjacent_code_visual_regions(regions: list[dict]) -> list[dict]:
    if len(regions) < 2:
        return regions
    merged: list[dict] = []
    for region in sorted(regions, key=lambda item: (item["bbox"][1], item["bbox"][0])):
        if (
            merged and merged[-1].get("has_code_seed") and region.get("has_code_seed")
            and region["bbox"][1] <= merged[-1]["bbox"][3] + 4.0
            and horizontal_overlap(merged[-1]["bbox"], region["bbox"]) >= 20.0
        ):
            prev = merged[-1]
            prev["source_ids"] = list(dict.fromkeys([*prev["source_ids"], *region["source_ids"]]))
            prev["bbox"] = bbox_union([prev["bbox"], region["bbox"]])
            prev["has_code_comment_seed"] = prev.get("has_code_comment_seed") or region.get("has_code_comment_seed")
        else:
            merged.append(dict(region))
    return merged


def _is_visual_label_block(block, *, caption_box=None) -> bool:
    text = normalize_text(block.get("text", ""))
    if not text or contains_visual_caption(text) or is_running_header_fragment(block):
        return False
    box = block_bbox(block)
    w, h = box[2] - box[0], box[3] - box[1]
    if caption_box is not None:
        if is_page_number(text) or re.search(r"(?i)\b(?:abstract|introduction|references)\b", text):
            return False
        if box[3] >= caption_box[1] - 2.0 or w > 180.0 or h > 92.0 or len(text) > 120:
            return False
        if is_formula_or_code_block(text) or any(0x1D400 <= ord(c) <= 0x1D7FF for c in text) or text in {"…", "⊕"}:
            return True
        words = latin_words(text)
        return (
            (len(words) <= 1 and bool(re.fullmatch(r"[A-Za-z,.;:'\"!?()<>_\-/\s]{1,18}", text)))
            or (1 <= len(words) <= 4 and ((w <= 120.0 and h <= 55.0) or english_function_word_count(text) == 0))
            or bool(re.fullmatch(r"[A-Za-z0-9 ._+:/%#?=&~×,;()[\]'\"!-]{1,40}", text))
        )
    if _is_first_page_translatable_title_area_block(block):
        return False
    if is_multiline_numeric_table_column(text):
        return True
    if is_reference_heading(text) or standalone_heading_number_text(text) or is_prose_row_text(text):
        return False
    if is_heading_text(text) and not (h >= w * 1.6 or (len(text) <= 40 and w <= 180.0 and english_function_word_count(text) == 0)):
        return False
    if is_numeric_metric_cell(text) or is_fragmented_narrow_table_cell(block):
        return True
    compact = re.sub(r"\s+", "", text)
    if re.fullmatch(r"[\d,.]+", compact):
        return True
    if re.search(r"[.!?][\"')\]）】”’]*\s*$", text):
        return False
    if (len(compact) <= 28 and re.fullmatch(r"[\w\[\]#,+\-_/().·•]+", compact)) or is_non_prose_identifier_text(text):
        return True
    if "\n" in text and len(text) <= 180 and english_function_word_count(text) == 0:
        return True
    return len(latin_words(text)) <= 8 and english_function_word_count(text) == 0 and len(text) <= 120


def _expand_and_detect_diagram_regions(blocks, regions: list[dict]) -> list[dict]:
    sorted_blocks = sorted(blocks, key=lambda item: (item["yMin"], item["xMin"]))
    existing_ids = {sid for region in regions for sid in region["source_ids"]}
    for caption in sorted_blocks:
        if not contains_visual_caption(caption.get("text", "")):
            continue
        cbox = block_bbox(caption)
        search = (cbox[0] - 60.0, max(0.0, cbox[1] - 520.0), cbox[2] + 60.0, cbox[1] - 2.0)
        group = [
            b for b in sorted_blocks
            if b["id"] not in existing_ids and b["id"] != caption["id"]
            and bbox_contains_point(search, bbox_center(block_bbox(b)))
            and _is_visual_label_block(b, caption_box=cbox)
        ]
        if not group:
            continue
        clusters: list[list[dict]] = []
        bottom = None
        for b in group:
            box = block_bbox(b)
            if clusters and bottom is not None and box[1] - bottom > DIAGRAM_LABEL_VERTICAL_CLUSTER_GAP_PT:
                clusters.append([b])
                bottom = box[3]
            else:
                if not clusters:
                    clusters.append([])
                clusters[-1].append(b)
                bottom = max(bottom if bottom is not None else box[3], box[3])
        group = max(clusters, key=lambda items: bbox_union([block_bbox(b) for b in items])[3])
        if len(group) < 3:
            continue
        rbox = bbox_union([block_bbox(b) for b in group])
        rw, rh, gap = rbox[2] - rbox[0], rbox[3] - rbox[1], cbox[1] - rbox[3]
        if rw < 160.0 or (len(group) < 8 and (gap < 60.0 or rh > 180.0)) or (len(group) >= 8 and (rh < 80.0 or (rbox[1] > cbox[1] - 260.0 and rh < 180.0))):
            continue
        source_ids = [b["id"] for b in group]
        existing_ids.update(source_ids)
        regions.append({"source_ids": source_ids, "bbox": rbox, "has_code_seed": False, "has_caption_seed": False, "has_row_cell_seed": False, "has_diagram_seed": True})

    changed = bool(regions)
    while changed:
        changed = False
        for region in sorted(regions, key=lambda item: (item["bbox"][1], item["bbox"][0])):
            rbox = region["bbox"]
            group = [
                b for b in sorted_blocks
                if b["id"] not in existing_ids
                and not is_standalone_heading_pair_member(b, sorted_blocks)
                and _is_visual_label_block(b)
                and (box := block_bbox(b))[3] <= rbox[1] + 8.0
                and rbox[1] - box[3] <= 100.0
                and horizontal_overlap(rbox, box) >= min(4.0, max(0.5, (box[2] - box[0]) * 0.5))
            ]
            if group:
                region["source_ids"] = list(dict.fromkeys([*region["source_ids"], *(b["id"] for b in group)]))
                region["bbox"] = bbox_union([rbox, *(block_bbox(b) for b in group)])
                existing_ids.update(b["id"] for b in group)
                changed = True
    return regions


def build_visual_regions(blocks) -> list[dict]:
    regions, consumed = [], set()
    references = reference_block_ids(blocks)
    sorted_blocks = sorted(blocks, key=lambda item: (item["yMin"], item["xMin"]))
    texts = {b["id"]: normalize_text(b.get("text", "")) for b in sorted_blocks}
    for block in sorted_blocks:
        bid = block["id"]
        text = texts[bid]
        if bid in consumed or bid in references or not text:
            continue
        short_frag = source_is_short_continuation_fragment(block)
        appendix_marker = has_appendix_heading_title_to_right(block, sorted_blocks)
        explicit_image = (
            should_preserve_as_image(block)
            and not is_standalone_equation_label(text)
            and not is_body_enumeration_line(text)
            and (not short_frag or is_numeric_metric_cell(text))
            and not appendix_marker
        )
        has_caption = contains_visual_caption(text)
        caption_seed = has_caption and not is_large_prose_block(block, text)
        row_cell_seed = is_numeric_metric_cell(text) or is_fragmented_narrow_table_cell(block)
        code_comment_seed = is_code_comment_delimiter_text(text) or (
            (is_code_comment_marker_text(text) or _is_inline_code_comment_prose_text(text))
            and code_comment_has_delimiter_context(block, sorted_blocks)
        )
        non_prose_allowed = not (
            is_body_enumeration_line(text) or short_frag or appendix_marker
            or is_heading_text(text) or _is_first_page_translatable_title_area_block(block)
        )
        code_seed = non_prose_allowed and (is_code_listing_block(text) or (is_code_row_text(text) and not is_formula_like(text)) or code_comment_seed)
        formula_seed = non_prose_allowed and (is_formula_or_code_block(text) or is_code_row_text(text)) and not is_standalone_equation_label(text)
        if not (explicit_image or caption_seed or formula_seed or code_comment_seed):
            continue

        seed_box = block_bbox(block)
        table_seed = is_table_caption(text) and caption_seed
        has_table_cells_above = _table_cells_above_caption(block, sorted_blocks, consumed) if table_seed else False
        if table_seed:
            search = (seed_box[0] - 260.0, seed_box[1] - (140.0 if has_table_cells_above else 20.0),
                      seed_box[2] + 260.0, seed_box[3] + (28.0 if has_table_cells_above else 640.0))
        elif has_caption:
            search = (seed_box[0] - 180.0, seed_box[1] - 60.0, seed_box[2] + 180.0, seed_box[3] + 28.0)
        elif row_cell_seed:
            search = expanded_bbox(seed_box, pad_x=520.0, pad_y=110.0)
        elif code_seed:
            search = expanded_bbox(seed_box, pad_x=130.0, pad_y=28.0)
        elif is_formula_or_code_block(text):
            search = expanded_bbox(seed_box, pad_x=35.0, pad_y=18.0)
        else:
            search = expanded_bbox(seed_box, pad_x=10.0, pad_y=8.0)

        group, group_has_comment = [], False
        comment_search = expanded_bbox(search, pad_y=CODE_COMMENT_MARKER_CONTEXT_Y_PT)
        for other in sorted_blocks:
            oid, otext = other["id"], texts[other["id"]]
            if not otext or oid in consumed or is_running_header_fragment(other):
                continue
            if oid != bid and (oid in references or contains_visual_caption(otext) or _is_first_page_translatable_title_area_block(other)):
                continue
            obox = block_bbox(other)
            in_search = bbox_intersects(search, obox) and bbox_contains_point(search, bbox_center(obox))
            comment_prose = code_seed and _is_code_comment_prose_block(other, sorted_blocks, comment_search)
            if not (in_search or comment_prose):
                continue
            if row_cell_seed and oid != bid and _has_intervening_wide_prose_block(seed_box, obox, sorted_blocks, {bid, oid}):
                continue
            if row_cell_seed and is_adjacent_visual_table_row_cell(seed_box, obox, otext):
                group.append(other)
                continue
            if table_seed:
                if oid != bid:
                    if is_standalone_heading_pair_member(other, sorted_blocks):
                        continue
                    if is_table_region_terminator(seed_box, obox, otext):
                        break
                    if not _is_table_caption_continuation(seed_box, obox, otext) and (
                        (has_table_cells_above and is_large_prose_block(other, otext)) or not is_table_body_candidate(seed_box, obox, otext)
                    ):
                        continue
                group.append(other)
                continue
            visual_body_allowed = not is_standalone_equation_label(otext) and not source_is_short_continuation_fragment(other)
            visual_text = (
                contains_visual_caption(otext)
                or (visual_body_allowed and (is_formula_or_code_block(otext) or is_code_row_text(otext) or (should_preserve_as_image(other) and not is_body_enumeration_line(otext))))
                or (formula_seed and oid != bid and _is_formula_atom_fragment(otext))
            )
            code_line_num = code_seed and is_code_line_number_block(otext)
            if oid != bid and (
                ((standalone_heading_number_text(otext) or heuristic_heading_from_block({"text": otext})) and not code_line_num)
                or has_standalone_heading_number_to_left(other, sorted_blocks)
            ):
                continue
            if visual_text or code_line_num or comment_prose or (len(otext) <= 140 and (code_seed or not formula_seed)):
                group.append(other)
                group_has_comment = group_has_comment or comment_prose

        group = group or [block]
        if row_cell_seed:
            rbox = bbox_union([block_bbox(item) for item in group])
            gids = {item["id"] for item in group}
            for other in sorted_blocks:
                oid, otext = other["id"], texts[other["id"]]
                if oid in consumed or oid in gids or not otext:
                    continue
                obox = block_bbox(other)
                is_header = (
                    len(otext) <= 100 and not is_prose_row_text(otext)
                    and rbox[1] - 48.0 <= obox[3] <= rbox[1] + 6.0
                    and obox[3] - obox[1] <= 56.0 and horizontal_overlap(rbox, obox) >= 8.0
                )
                if is_adjacent_visual_table_row_cell(rbox, obox, otext) or is_header:
                    group.append(other)
                    gids.add(oid)
            group.sort(key=lambda item: (item["yMin"], item["xMin"]))
        consumed.update(item["id"] for item in group)
        record = {
            "source_ids": [item["id"] for item in group],
            "bbox": bbox_union([block_bbox(item) for item in group]),
            "has_code_seed": code_seed,
            "has_caption_seed": caption_seed,
            "has_row_cell_seed": row_cell_seed,
        }
        if code_seed and group_has_comment:
            record["has_code_comment_seed"] = True
        regions.append(record)
    return _expand_and_detect_diagram_regions(blocks, _merge_adjacent_code_visual_regions(regions))
