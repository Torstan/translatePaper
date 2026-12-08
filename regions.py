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
    NORMAL_TRANSLATED_CLASSES,
    contains_visual_caption,
    english_function_word_count,
    has_appendix_heading_title_to_right,
    has_standalone_heading_number_to_left,
    heuristic_heading_from_block,
    is_standalone_heading_pair_member,
    standalone_heading_number_text,
    is_body_enumeration_line,
    is_code_line_number_block,
    is_code_listing_block,
    is_code_row_text,
    is_formula_like,
    is_formula_or_code_block,
    is_fragmented_narrow_table_cell,
    is_heading_text,
    is_numeric_metric_cell,
    is_page_number,
    is_prose_row_text,
    is_running_header_fragment,
    is_standalone_equation_label,
    is_table_caption,
    is_non_prose_identifier_text,
    is_reference_heading,
    is_visual_caption,
    latin_words,
    normalize_text,
    reference_block_ids,
    should_preserve_as_image,
    source_requires_chinese_translation,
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


def bbox_to_px_box(bbox, dpi: int, page_width: int, page_height: int, pad: int = 3):
    x0, y0, x1, y1 = bbox
    scale = dpi / 72.0
    return (
        max(0, int(x0 * scale) - pad),
        max(0, int(y0 * scale) - pad),
        min(page_width, int(x1 * scale) + pad),
        min(page_height, int(y1 * scale) + pad),
    )


def block_to_px_box(block, dpi: int, page_width: int, page_height: int, pad: int = 2):
    return bbox_to_px_box(block_bbox(block), dpi, page_width, page_height, pad)


def build_ocr_preserve_groups(ocr_lines, page_width_px: int, page_height_px: int):
    groups = []
    preserved = set()

    for line in ocr_lines:
        if not is_visual_caption(line["text"]):
            continue
        if line["width_px"] >= page_width_px * 0.45:
            x0, x1 = 0, page_width_px
        elif line["center_x_px"] < page_width_px / 2:
            x0, x1 = 0, page_width_px * 0.52
        else:
            x0, x1 = page_width_px * 0.48, page_width_px
        y0 = max(0, line["y0_px"] - page_height_px * 0.16)
        y1 = line["y1_px"] + 24
        group = [
            candidate
            for candidate in ocr_lines
            if y0 <= candidate["y0_px"] <= y1
            and x0 <= candidate["center_x_px"] <= x1
        ]
        if group:
            groups.append(group)
            preserved.update(item["idx"] for item in group)

    for line in ocr_lines:
        if not is_formula_like(line["text"]):
            continue
        if line["center_x_px"] < page_width_px / 2:
            x0, x1 = 0, page_width_px * FORMULA_COLUMN_FRACTION
        else:
            x0, x1 = page_width_px * (1 - FORMULA_COLUMN_FRACTION), page_width_px
        y0 = max(0, line["y0_px"] - FORMULA_PAD_TOP_PX)
        y1 = min(page_height_px, line["y1_px"] + FORMULA_PAD_BOTTOM_PX)
        group = [
            candidate
            for candidate in ocr_lines
            if is_formula_like(candidate["text"])
            if y0 <= candidate["y0_px"] <= y1
            and min(candidate["x1_px"], x1) > max(candidate["x0_px"], x0)
        ]
        if group:
            group.append(
                {
                    "idx": -1,
                    "text": "",
                    "x0_px": x0,
                    "x1_px": x1,
                    "y0_px": y0,
                    "y1_px": y1,
                    "width_px": x1 - x0,
                    "center_x_px": (x0 + x1) / 2,
                }
            )
            groups.append(group)
            preserved.update(item["idx"] for item in group)

    return groups, preserved


def make_px_box(lines):
    return {
        "x0_px": min(line["x0_px"] for line in lines),
        "y0_px": min(line["y0_px"] for line in lines),
        "x1_px": max(line["x1_px"] for line in lines),
        "y1_px": max(line["y1_px"] for line in lines),
    }


def image_info_preserve_bbox(info, page_area: float):
    bbox = tuple(info["bbox"])
    x0, y0, x1, y1 = bbox
    if x1 <= x0 or y1 <= y0:
        return None
    if ((x1 - x0) * (y1 - y0)) / page_area >= FULL_PAGE_IMAGE_AREA_FRACTION:
        return None
    if x0 <= 2 and (x1 - x0) <= EDGE_ICON_MAX_SIZE_PT and (y1 - y0) <= EDGE_ICON_MAX_SIZE_PT:
        return None
    return bbox


def valid_image_insert_bbox(bbox) -> bool:
    try:
        x0, y0, x1, y1 = (float(value) for value in bbox)
    except Exception:
        return False
    return all(math.isfinite(value) for value in (x0, y0, x1, y1)) and x1 > x0 and y1 > y0


def grouped_image_row_clips(image_entries, page_size) -> list[dict]:
    rows = []
    for entry in sorted(image_entries, key=lambda item: (bbox_center(item["bbox"])[1], item["bbox"][0])):
        center_y = bbox_center(entry["bbox"])[1]
        target = None
        for row in rows:
            if abs(center_y - row["center_y"]) <= IMAGE_ROW_GROUP_CENTER_TOLERANCE_PT:
                target = row
                break
        if target is None:
            target = {"entries": [], "center_y": center_y}
            rows.append(target)
        target["entries"].append(entry)
        target["center_y"] = median(bbox_center(item["bbox"])[1] for item in target["entries"])

    clips = []
    for row in rows:
        entries = sorted(row["entries"], key=lambda item: item["bbox"][0])
        if len(entries) < IMAGE_ROW_GROUP_MIN_COUNT:
            continue
        row_bbox = bbox_union([entry["bbox"] for entry in entries])
        if row_bbox[2] - row_bbox[0] < IMAGE_ROW_GROUP_MIN_SPAN_PT:
            continue
        base = clamped_expanded_bbox(
            row_bbox,
            page_size,
            pad_x=IMAGE_ROW_CLIP_PAD_X_PT,
            pad_y=0.0,
        )
        clips.append(
            {
                "bbox": clamp_bbox(
                    (
                        base[0],
                        row_bbox[1] - IMAGE_ROW_CLIP_PAD_TOP_PT,
                        base[2],
                        row_bbox[3] + IMAGE_ROW_CLIP_PAD_BOTTOM_PT,
                    ),
                    page_size,
                ),
                "indices": {entry["index"] for entry in entries},
            }
        )
    return clips


def block_area_pt(block) -> float:
    return bbox_area(block_bbox(block))


def block_overlap_area_pt(a, b) -> float:
    return bbox_overlap_area(block_bbox(a), block_bbox(b))


def merge_bbox_line_fragments(lines, *, tolerance=2.2, keep_empty=False) -> list[dict]:
    """Merge left-to-right fragments whose vertical centers describe one row."""
    rows = []
    for line in sorted(lines, key=lambda line: (bbox_center(line["bbox"])[1], line["bbox"][0])):
        text = line["text"] if keep_empty else normalize_text(line.get("text", ""))
        if not text and not keep_empty:
            continue
        center_y = bbox_center(line["bbox"])[1]
        if not rows or center_y - median(bbox_center(box)[1] for box, _ in rows[-1]) > tolerance:
            rows.append([])
        rows[-1].append((line["bbox"], text))

    merged = []
    for row in rows:
        parts = sorted(row, key=lambda part: part[0][0])
        merged.append({
            "text": normalize_text(" ".join(text for _, text in parts)),
            "bbox": bbox_union(box for box, _ in parts),
        })
    return merged


def load_optional_source_grayscale(path: str | Path | None, page_size) -> Image.Image | None:
    """Return an owned grayscale image when this optional source can be decoded."""
    if path is None or not Path(path).exists() or min(page_size) <= 0:
        return None
    try:
        with Image.open(path) as source:
            return source.convert("L")
    except Exception:
        return None


def dark_pixel_bbox(image: Image.Image, bbox, page_size, *, darkness_threshold: int = 245):
    """Find the page-coordinate bounds of dark pixels in a borrowed grayscale image."""
    crop_box = page_to_pixel_crop_box(image.size, bbox, page_size)
    if crop_box[2] <= crop_box[0] or crop_box[3] <= crop_box[1]:
        return None
    with image.crop(crop_box) as crop, crop.point(lambda gray: 255 if gray < darkness_threshold else 0) as mask:
        bounds = mask.getbbox()
    if bounds is None:
        return None
    scale_x, scale_y = image.width / page_size[0], image.height / page_size[1]
    return (
        (crop_box[0] + bounds[0]) / scale_x, (crop_box[1] + bounds[1]) / scale_y,
        (crop_box[0] + bounds[2]) / scale_x, (crop_box[1] + bounds[3]) / scale_y,
    )


def dark_pixel_bbox_in_source_image(
    source_image_path: Path | None, search_box, page_size, *, darkness_threshold: int = 245,
) -> tuple[float, float, float, float] | None:
    image = load_optional_source_grayscale(source_image_path, page_size)
    if image is None:
        return None
    with image:
        bounds = dark_pixel_bbox(image, search_box, page_size, darkness_threshold=darkness_threshold)
    return clamp_bbox(bounds, page_size) if bounds is not None else None


def visual_clip_bbox(
    region_bbox,
    page_size,
    pad_x: float,
    pad_y: float,
    *,
    page_num: int = 1,
    source_image_path: Path | None = None,
    use_pixel_bounds: bool = False,
    pixel_search_pad_x: float = VISUAL_CLIP_PIXEL_SEARCH_PAD_X_PT,
    pixel_search_pad_y: float = VISUAL_CLIP_PIXEL_SEARCH_PAD_Y_PT,
    pixel_final_pad: float = VISUAL_CLIP_PIXEL_FINAL_PAD_PT,
) -> tuple[float, float, float, float]:
    base_bbox = clamped_expanded_bbox(region_bbox, page_size, pad_x=pad_x, pad_y=pad_y)
    if not use_pixel_bounds:
        return base_bbox
    search_box = clamped_expanded_bbox(
        base_bbox,
        page_size,
        pad_x=pixel_search_pad_x,
        pad_y=pixel_search_pad_y,
    )
    if page_num > 1 and search_box[1] < 62.0 < search_box[3]:
        search_box = (search_box[0], 62.0, search_box[2], search_box[3])
    pixel_bbox = dark_pixel_bbox_in_source_image(source_image_path, search_box, page_size)
    if pixel_bbox is None:
        return base_bbox
    return clamped_expanded_bbox(
        pixel_bbox,
        page_size,
        pad_x=pixel_final_pad,
        pad_y=pixel_final_pad,
    )


def cap_visual_bbox_before_following_text(region_bbox, visual_bbox, blocks, classes, visual_ids):
    capped = visual_bbox
    for block in blocks:
        if block["id"] in visual_ids:
            continue
        classification = classes.get(block["id"], "unknown")
        if classification not in NORMAL_TRANSLATED_CLASSES:
            continue
        text = normalize_text(block.get("text", ""))
        if not text:
            continue
        if not source_requires_chinese_translation(text):
            continue
        block_box = block_bbox(block)
        if block_box[1] <= region_bbox[1] + 1.0:
            continue
        if block_box[1] >= capped[3]:
            continue
        if horizontal_overlap(capped, block_box) < min(capped[2] - capped[0], block_box[2] - block_box[0]) * 0.15:
            continue
        capped = (capped[0], capped[1], capped[2], max(capped[1], block_box[1] - 2.0))
    return capped


def cap_visual_bbox_after_preceding_text(region_bbox, visual_bbox, blocks, classes, visual_ids):
    capped = visual_bbox
    for block in blocks:
        if block["id"] in visual_ids:
            continue
        classification = classes.get(block["id"], "unknown")
        if classification not in NORMAL_TRANSLATED_CLASSES:
            continue
        text = normalize_text(block.get("text", ""))
        if not text:
            continue
        block_box = block_bbox(block)
        if block_box[3] > region_bbox[1] + 1.0:
            continue
        if block_box[3] <= capped[1]:
            continue
        if horizontal_overlap(capped, block_box) < min(capped[2] - capped[0], block_box[2] - block_box[0]) * 0.15:
            continue
        capped = (capped[0], min(capped[3], block_box[3]), capped[2], capped[3])
    return capped


def cap_visual_bbox_against_adjacent_translated_text(region_bbox, visual_bbox, blocks, classes, visual_ids, page_size):
    capped = visual_bbox
    region_center_x = bbox_center(region_bbox)[0]
    for block in blocks:
        if block["id"] in visual_ids:
            continue
        classification = classes.get(block["id"])
        if classification not in NORMAL_TRANSLATED_CLASSES:
            continue
        text = normalize_text(block.get("text", ""))
        if not text:
            continue
        if classification == "body" and is_non_prose_identifier_text(text):
            continue
        block_box = block_bbox(block)
        if vertical_overlap(capped, block_box) <= 6.0:
            continue
        if horizontal_overlap(capped, block_box) <= 0.0:
            continue
        x0, y0, x1, y1 = capped
        block_center_x = bbox_center(block_box)[0]
        if block_center_x >= region_center_x:
            x1 = min(x1, block_box[0] - TEXT_PROTECTED_GAP_PT)
        else:
            x0 = max(x0, block_box[2] + TEXT_PROTECTED_GAP_PT)
        next_box = clamp_bbox((x0, y0, x1, y1), page_size)
        if next_box[2] - next_box[0] >= 20.0 and next_box[3] - next_box[1] >= 8.0:
            capped = next_box
    return capped


def formula_region_bbox_from_lines(region, bbox_lines, page_size) -> tuple[float, float, float, float] | None:
    if not bbox_lines:
        return None
    region_box = region["bbox"]
    search = expanded_bbox(region_box, pad_x=24.0, pad_y=4.0)
    candidates = []
    for line in bbox_lines:
        center = bbox_center(line["bbox"])
        if not (search[1] <= center[1] <= search[3]):
            continue
        if not (search[0] <= center[0] <= search[2]):
            continue
        candidates.append(line)
    if not candidates:
        return None
    formula_rows = [
        row
        for row in merge_bbox_line_fragments(candidates)
        if is_formula_or_code_block(row["text"]) and not is_body_enumeration_line(row["text"])
    ]
    if not formula_rows:
        return None
    return clamp_bbox(bbox_union([row["bbox"] for row in formula_rows]), page_size)


def block_is_visually_covered_by_region(block, region_bbox) -> bool:
    block_box = block_bbox(block)
    if bbox_contains_point(region_bbox, bbox_center(block_box)):
        return True
    block_area = bbox_area(block_box)
    return block_area > 0 and bbox_overlap_area(block_box, region_bbox) >= block_area * 0.35


def is_large_prose_block(block, text: str) -> bool:
    if not source_requires_chinese_translation(text) or not is_prose_row_text(text):
        return False
    block_box = block_bbox(block)
    return (
        bbox_area(block_box) >= LARGE_PROSE_VISUAL_AVOID_AREA_PT
        or block_box[3] - block_box[1] >= LARGE_PROSE_VISUAL_AVOID_HEIGHT_PT
        or len(normalize_text(text)) >= 220
    )


def nontranslated_blocks_covered_by_visual_region(blocks, classes, region_bbox, visual_ids) -> set[str]:
    covered = set()
    for block in blocks:
        block_id = block["id"]
        if block_id in visual_ids:
            continue
        text = normalize_text(block.get("text", ""))
        if not text:
            continue
        if classes.get(block_id) in {"page_number", "header_footer", "journal_footer", "reference"}:
            continue
        if classes.get(block_id) in {"title", "heading", "subheading", "body"} and source_requires_chinese_translation(text):
            continue
        if is_large_prose_block(block, text):
            continue
        if block_is_visually_covered_by_region(block, region_bbox):
            covered.add(block_id)
    return covered


def translated_blocks_structurally_covered_by_visual_region(blocks, classes, region_bbox, visual_ids) -> set[str]:
    visual_boxes = [
        block_bbox(block)
        for block in blocks
        if block["id"] in visual_ids and block_is_visually_covered_by_region(block, region_bbox)
    ]
    if not visual_boxes:
        return set()
    visual_bottom = max(box[3] for box in visual_boxes)

    covered = set()
    for block in blocks:
        block_id = block["id"]
        if block_id in visual_ids:
            continue
        if classes.get(block_id) not in NORMAL_TRANSLATED_CLASSES:
            continue
        text = normalize_text(block.get("text", ""))
        if not text or not source_requires_chinese_translation(text):
            continue
        block_box = block_bbox(block)
        if block_box[1] >= visual_bottom - 0.5:
            continue
        if block_is_visually_covered_by_region(block, region_bbox):
            covered.add(block_id)
    return covered


def cap_visual_bbox_around_large_prose(region_bbox, blocks, classes, visual_ids, page_size):
    capped = region_bbox
    for block in blocks:
        block_id = block["id"]
        if block_id in visual_ids or classes.get(block_id) in {"page_number", "header_footer", "journal_footer", "reference"}:
            continue
        text = normalize_text(block.get("text", ""))
        if not is_large_prose_block(block, text):
            continue
        block_box = block_bbox(block)
        if bbox_overlap_area(capped, block_box) <= min(bbox_area(capped), bbox_area(block_box)) * 0.05:
            continue
        region_center = bbox_center(capped)
        block_center = bbox_center(block_box)
        x0, y0, x1, y1 = capped
        if block_center[0] >= region_center[0] and block_box[0] > x0 + 12.0:
            x1 = min(x1, block_box[0] - TEXT_PROTECTED_GAP_PT)
        elif block_center[0] < region_center[0] and block_box[2] < x1 - 12.0:
            x0 = max(x0, block_box[2] + TEXT_PROTECTED_GAP_PT)
        elif block_center[1] >= region_center[1] and block_box[1] > y0 + 12.0:
            y1 = min(y1, block_box[1] - TEXT_PROTECTED_GAP_PT)
        elif block_center[1] < region_center[1] and block_box[3] < y1 - 12.0:
            y0 = max(y0, block_box[3] + TEXT_PROTECTED_GAP_PT)
        next_box = clamp_bbox((x0, y0, x1, y1), page_size)
        if next_box[2] - next_box[0] >= 20.0 and next_box[3] - next_box[1] >= 8.0:
            capped = next_box
    return capped


def is_code_comment_marker_text(text: str) -> bool:
    normalized = normalize_text(text)
    return normalized in {"*", "/*", "/**", "*/"} or bool(re.fullmatch(r"/{2,3}", normalized))


def is_code_comment_delimiter_text(text: str) -> bool:
    normalized = normalize_text(text)
    return normalized in {"/*", "/**", "*/"} or bool(re.fullmatch(r"/{2,3}", normalized))


def code_comment_has_delimiter_context(candidate, blocks, search=None) -> bool:
    candidate_box = block_bbox(candidate)
    candidate_center_y = bbox_center(candidate_box)[1]
    for marker in blocks:
        if not is_code_comment_delimiter_text(marker.get("text", "")):
            continue
        marker_box = block_bbox(marker)
        if abs(marker_box[0] - candidate_box[0]) > CODE_COMMENT_MARKER_COLUMN_TOLERANCE_PT:
            continue
        if search is not None and not bbox_contains_point(search, bbox_center(marker_box)):
            continue
        if abs(bbox_center(marker_box)[1] - candidate_center_y) <= CODE_COMMENT_MARKER_CONTEXT_Y_PT:
            return True
    return False


def is_inline_code_comment_prose_text(text: str) -> bool:
    normalized = normalize_text(text)
    if not re.match(r"^\*\s+\S", normalized):
        return False
    if re.match(r"^\*\s*(?:/|\\[A-Za-z@])", normalized):
        return False
    return len(latin_words(normalized)) >= 3


def has_code_comment_marker_to_left(candidate, blocks, search=None) -> bool:
    candidate_box = block_bbox(candidate)
    for marker in blocks:
        if marker["id"] == candidate["id"]:
            continue
        if not is_code_comment_marker_text(marker.get("text", "")):
            continue
        marker_box = block_bbox(marker)
        if marker_box[2] > candidate_box[0] + 1.0:
            continue
        min_height = max(1.0, min(marker_box[3] - marker_box[1], candidate_box[3] - candidate_box[1]))
        if vertical_overlap(marker_box, candidate_box) < min_height * 0.45:
            continue
        if candidate_box[0] - marker_box[2] > CODE_COMMENT_MARKER_MAX_GAP_PT:
            continue
        if search is not None and not bbox_contains_point(search, bbox_center(marker_box)):
            continue
        if not code_comment_has_delimiter_context(marker, blocks):
            continue
        return True
    return False


def is_code_comment_prose_block(candidate, blocks, search=None) -> bool:
    text = normalize_text(candidate.get("text", ""))
    wordy_comment_text = len(latin_words(text)) >= 3 or is_prose_row_text(text)
    return (
        (wordy_comment_text and has_code_comment_marker_to_left(candidate, blocks, search))
        or (
            is_inline_code_comment_prose_text(text)
            and code_comment_has_delimiter_context(candidate, blocks, search)
        )
    )


def source_is_short_continuation_fragment(block) -> bool:
    text = normalize_text(block.get("text", ""))
    if not text or "\n" in text or len(text) > 30:
        return False
    words = latin_words(text)
    return 0 < len(words) <= 2 and not source_requires_chinese_translation(text)


def is_formula_atom_fragment(text: str) -> bool:
    compact = re.sub(r"\s+", "", normalize_text(text))
    if not compact or len(compact) > 8:
        return False
    return bool(
        re.fullmatch(r"[A-Za-zα-ωΑ-Ω][A-Za-z0-9α-ωΑ-Ω]*", compact)
        or re.fullmatch(r"d[A-Za-zα-ωΑ-Ω]", compact)
        or compact in {"∫", "∂", "√", "∑", "∏", "∞"}
    )


def is_first_page_translatable_title_area_block(block) -> bool:
    if block.get("page") != 1:
        return False
    text = normalize_text(block.get("text", ""))
    if not text:
        return False
    if is_heading_text(text) or source_requires_chinese_translation(text):
        return True
    words = latin_words(text)
    return (
        90.0 <= block["yMin"] <= 340.0
        and len(words) >= 4
        and block["xMax"] - block["xMin"] >= 220.0
        and not re.fullmatch(r"[A-Z][A-Z0-9 /&-]{3,80}", text)
    )


def is_table_body_candidate(seed_box, candidate_box, text: str) -> bool:
    normalized = normalize_text(text)
    if not normalized:
        return False
    width = candidate_box[2] - candidate_box[0]
    height = candidate_box[3] - candidate_box[1]
    seed_width = max(1.0, seed_box[2] - seed_box[0])
    wide_row = width >= max(240.0, seed_width * 0.65)
    far_below_caption = candidate_box[1] > seed_box[3] + 220.0
    indented_from_caption = candidate_box[0] > seed_box[0] + 40.0
    sentence_count = len(re.findall(r"[.!?][\"')\]）】”’]*", normalized))

    if wide_row and is_heading_text(normalized):
        return False
    if wide_row and indented_from_caption:
        return len(normalized) <= 800
    if wide_row and far_below_caption and is_prose_row_text(normalized):
        return False
    if wide_row and (sentence_count >= 2 or height >= 30.0 or (is_prose_row_text(normalized) and len(normalized) > 110)):
        return False
    if is_formula_or_code_block(normalized) or is_code_row_text(normalized) or is_code_line_number_block(normalized):
        return True
    if should_preserve_as_image({"text": normalized}):
        return True
    if indented_from_caption and width <= 260.0 and height <= 180.0 and len(normalized) <= 520:
        right_column_cell = candidate_box[0] > seed_box[0] + 160.0
        if is_prose_row_text(normalized) and not right_column_cell:
            return False
        return True
    if not wide_row:
        if is_prose_row_text(normalized):
            return False
        return len(normalized) <= 220 and height <= 80.0
    return len(normalized) <= 220 and height <= 120.0


def is_table_caption_continuation(seed_box, candidate_box, text: str) -> bool:
    normalized = normalize_text(text)
    if not normalized or len(normalized) > 180:
        return False
    if is_table_region_terminator(seed_box, candidate_box, normalized):
        return False
    vertical_gap = candidate_box[1] - seed_box[3]
    if vertical_gap < -2.0 or vertical_gap > 18.0:
        return False
    overlap = horizontal_overlap(seed_box, candidate_box)
    min_width = min(seed_box[2] - seed_box[0], candidate_box[2] - candidate_box[0])
    if overlap < max(20.0, min_width * 0.45):
        return False
    if re.match(r"(?i)^(the|this|we|our|in|for|from)\b", normalized):
        return False
    return True


def is_table_region_terminator(seed_box, candidate_box, text: str) -> bool:
    normalized = normalize_text(text)
    if not normalized:
        return False
    if candidate_box[1] <= seed_box[3] + 12.0:
        return False
    left_aligned = candidate_box[0] <= seed_box[0] + 16.0
    if not left_aligned:
        return False
    if standalone_heading_number_text(normalized) or heuristic_heading_from_block({"text": normalized}):
        return True
    width = candidate_box[2] - candidate_box[0]
    height = candidate_box[3] - candidate_box[1]
    seed_width = max(1.0, seed_box[2] - seed_box[0])
    wide_row = width >= max(240.0, seed_width * 0.65)
    if not wide_row:
        return False
    sentence_count = len(re.findall(r"[.!?][\"')\]）】”’]*", normalized))
    return is_prose_row_text(normalized) and (height >= 30.0 or sentence_count >= 1 or len(normalized) >= 80)


def is_adjacent_visual_table_row_cell(seed_box, candidate_box, text: str, *, include_metric_columns=False) -> bool:
    normalized = normalize_text(text)
    if not normalized:
        return False
    min_height = max(1.0, min(seed_box[3] - seed_box[1], candidate_box[3] - candidate_box[1]))
    if vertical_overlap(seed_box, candidate_box) < min_height * 0.45:
        return False
    horizontal_gap = max(0.0, max(seed_box[0], candidate_box[0]) - min(seed_box[2], candidate_box[2]))
    if horizontal_gap > 130.0 or candidate_box[2] - candidate_box[0] > 360.0:
        return False
    # Once a visual table owns a row, single-column metrics can belong to it
    # even when a number alone resembles a heading or terminator.
    if include_metric_columns and (is_numeric_metric_cell(normalized)
                                   or is_multiline_numeric_table_column(normalized, metric_values=True)):
        return True
    if standalone_heading_number_text(normalized) or heuristic_heading_from_block({"text": normalized}):
        return False
    return (len(normalized) <= 520 and not is_prose_row_text(normalized)
            and not is_table_region_terminator(seed_box, candidate_box, normalized))


def has_intervening_wide_prose_block(seed_box, candidate_box, blocks, excluded_ids: set[str]) -> bool:
    if vertical_overlap(seed_box, candidate_box) > 0:
        return False
    top = min(seed_box[3], candidate_box[3])
    bottom = max(seed_box[1], candidate_box[1])
    if bottom <= top:
        return False
    for block in blocks:
        if block["id"] in excluded_ids:
            continue
        text = normalize_text(block.get("text", ""))
        if not text:
            continue
        box = block_bbox(block)
        wide_text = box[2] - box[0] >= 240.0 and len(text) >= 40
        if not (is_prose_row_text(text) or wide_text):
            continue
        center_y = (box[1] + box[3]) / 2.0
        if top <= center_y <= bottom and box[2] - box[0] >= 240.0:
            return True
    return False


def is_nearby_table_header_cell(region_box, candidate_box, text: str) -> bool:
    normalized = normalize_text(text)
    if not normalized or len(normalized) > 100 or is_prose_row_text(normalized):
        return False
    if candidate_box[3] < region_box[1] - 48.0 or candidate_box[3] > region_box[1] + 6.0:
        return False
    if candidate_box[3] - candidate_box[1] > 56.0:
        return False
    return horizontal_overlap(region_box, candidate_box) >= 8.0


def table_cells_above_caption(seed, blocks, consumed: set[str]) -> bool:
    seed_box = block_bbox(seed)
    for other in blocks:
        if other["id"] == seed["id"]:
            continue
        seen = other["id"] in consumed
        other_box = block_bbox(other)
        max_gap = 140.0 if seen else 180.0
        if not seed_box[1] - max_gap <= other_box[3] <= seed_box[1] + 8.0:
            continue
        if horizontal_overlap(seed_box, other_box) <= 0:
            continue
        text = normalize_text(other.get("text", ""))
        if is_table_body_candidate(seed_box, other_box, text) or is_numeric_metric_cell(text):
            return True
        if not seen and text and (is_multiline_numeric_table_column(text) or visual_label_like_text(other)):
            return True
    return False


def merge_adjacent_code_visual_regions(regions: list[dict]) -> list[dict]:
    if len(regions) < 2:
        return regions
    merged: list[dict] = []
    for region in sorted(regions, key=lambda item: (item["bbox"][1], item["bbox"][0])):
        if (
            merged
            and merged[-1].get("has_code_seed")
            and region.get("has_code_seed")
            and region["bbox"][1] <= merged[-1]["bbox"][3] + 4.0
            and horizontal_overlap(merged[-1]["bbox"], region["bbox"]) >= 20.0
        ):
            previous = merged[-1]
            seen = set(previous["source_ids"])
            previous["source_ids"].extend(source_id for source_id in region["source_ids"] if source_id not in seen)
            previous["bbox"] = bbox_union([previous["bbox"], region["bbox"]])
            previous["has_code_seed"] = True
            previous["has_code_comment_seed"] = (
                previous.get("has_code_comment_seed") or region.get("has_code_comment_seed")
            )
            continue
        merged.append(dict(region))
    return merged


def visual_label_like_text(block) -> bool:
    text = normalize_text(block.get("text", ""))
    if not text or contains_visual_caption(text):
        return False
    if is_first_page_translatable_title_area_block(block):
        return False
    box = block_bbox(block)
    width = box[2] - box[0]
    height = box[3] - box[1]
    if is_multiline_numeric_table_column(text):
        return True
    if is_running_header_fragment(block) or is_reference_heading(text) or standalone_heading_number_text(text):
        return False
    if is_heading_text(text) and not (height >= width * 1.6 or (len(text) <= 40 and width <= 180.0 and english_function_word_count(text) == 0)):
        return False
    if is_prose_row_text(text):
        return False
    if is_numeric_metric_cell(text) or is_fragmented_narrow_table_cell(block):
        return True
    compact = re.sub(r"\s+", "", text)
    if re.fullmatch(r"[\d,.]+", compact):
        return True
    if re.search(r"[.!?][\"')\]）】”’]*\s*$", text):
        return False
    if len(compact) <= 28 and re.fullmatch(r"[\w\[\]#,+\-_/().·•]+", compact):
        return True
    if "\n" in text and len(text) <= 180 and english_function_word_count(text) == 0:
        return True
    if is_non_prose_identifier_text(text):
        return True
    words = latin_words(text)
    return len(words) <= 8 and english_function_word_count(text) == 0 and len(text) <= 120


def is_multiline_numeric_table_column(text: str, *, metric_values=False) -> bool:
    lines = [line.strip() for line in normalize_text(text).split("\n") if line.strip()]
    pattern = (r"[-+]?(?:\d+(?:,\d{3})*|\d*\.\d+)(?:%|[KMBkmb])?" if metric_values else
               r"[+-]?\d+(?:\.\d+)?(?:\s+[+-]?\d+(?:\.\d+)?){0,4}")
    return len(lines) >= 2 and all(re.fullmatch(pattern, line) for line in lines)


def expand_visual_regions_with_upper_labels(blocks, regions: list[dict], *, max_gap: float = 100.0) -> list[dict]:
    if not regions:
        return regions
    sorted_blocks = sorted(blocks, key=lambda item: (item["yMin"], item["xMin"]))
    consumed = {source_id for region in regions for source_id in region["source_ids"]}
    changed = True
    while changed:
        changed = False
        for region in sorted(regions, key=lambda item: (item["bbox"][1], item["bbox"][0])):
            region_box = region["bbox"]
            group = []
            for block in sorted_blocks:
                if block["id"] in consumed or block["id"] in region["source_ids"]:
                    continue
                if is_standalone_heading_pair_member(block, sorted_blocks):
                    continue
                if not visual_label_like_text(block):
                    continue
                box = block_bbox(block)
                if box[3] > region_box[1] + 8.0:
                    continue
                if region_box[1] - box[3] > max_gap:
                    continue
                required_overlap = min(4.0, max(0.5, (box[2] - box[0]) * 0.5))
                if horizontal_overlap(region_box, box) < required_overlap:
                    continue
                group.append(block)
            if not group:
                continue
            group.sort(key=lambda item: (item["yMin"], item["xMin"]))
            region["source_ids"].extend(block["id"] for block in group)
            region["source_ids"] = list(dict.fromkeys(region["source_ids"]))
            region["bbox"] = bbox_union([region["bbox"], *(block_bbox(block) for block in group)])
            consumed.update(block["id"] for block in group)
            changed = True
    return regions


def diagram_label_candidate_above_caption(block, caption_box) -> bool:
    text = normalize_text(block.get("text", ""))
    if not text or is_page_number(text) or contains_visual_caption(text):
        return False
    if is_running_header_fragment(block):
        return False
    if re.search(r"(?i)\b(abstract|introduction|references)\b", text):
        return False
    box = block_bbox(block)
    if box[3] >= caption_box[1] - 2.0:
        return False
    width = box[2] - box[0]
    height = box[3] - box[1]
    if width > 180.0 or height > 92.0 or len(text) > 120:
        return False
    if is_formula_or_code_block(text) or is_formula_like(text):
        return True
    if any(0x1D400 <= ord(char) <= 0x1D7FF for char in text):
        return True
    words = latin_words(text)
    if len(words) <= 1 and re.fullmatch(r"[A-Za-z,.;:'\"!?()<>_\-/\s]{1,18}", text):
        return True
    if 1 <= len(words) <= 4 and width <= 120.0 and height <= 55.0:
        return True
    if 1 <= len(words) <= 4 and english_function_word_count(text) == 0:
        return True
    if re.fullmatch(r"[A-Za-z0-9 ._+:/%#?=&~×,;()[\]'\"!-]{1,40}", text):
        return True
    return text in {"…", "⊕"}


def nearest_caption_label_cluster(group: list[dict], caption_box) -> list[dict]:
    if not group:
        return []
    clusters = []
    current = []
    current_bottom = None
    for block in sorted(group, key=lambda item: (item["yMin"], item["xMin"])):
        box = block_bbox(block)
        if (
            current
            and current_bottom is not None
            and box[1] - current_bottom > DIAGRAM_LABEL_VERTICAL_CLUSTER_GAP_PT
        ):
            clusters.append(current)
            current = []
            current_bottom = None
        current.append(block)
        current_bottom = max(current_bottom if current_bottom is not None else box[3], box[3])
    if current:
        clusters.append(current)
    return max(clusters, key=lambda items: bbox_union([block_bbox(block) for block in items])[3])


def diagram_regions_above_visual_captions(blocks, existing_regions: list[dict]) -> list[dict]:
    existing_ids = {source_id for region in existing_regions for source_id in region["source_ids"]}
    sorted_blocks = sorted(blocks, key=lambda item: (item["yMin"], item["xMin"]))
    regions = []
    for caption in sorted_blocks:
        caption_text = normalize_text(caption.get("text", ""))
        if not contains_visual_caption(caption_text):
            continue
        caption_box = block_bbox(caption)
        top_limit = max(0.0, caption_box[1] - 520.0)
        search = (
            caption_box[0] - 60.0,
            top_limit,
            caption_box[2] + 60.0,
            caption_box[1] - 2.0,
        )
        group = []
        for block in sorted_blocks:
            if block["id"] in existing_ids or block["id"] == caption["id"]:
                continue
            box = block_bbox(block)
            center = bbox_center(box)
            if not (search[0] <= center[0] <= search[2] and search[1] <= center[1] <= search[3]):
                continue
            if diagram_label_candidate_above_caption(block, caption_box):
                group.append(block)
        group = nearest_caption_label_cluster(group, caption_box)
        if len(group) < 3:
            continue
        region_box = bbox_union([block_bbox(block) for block in group])
        region_width = region_box[2] - region_box[0]
        region_height = region_box[3] - region_box[1]
        gap_to_caption = caption_box[1] - region_box[3]
        if len(group) < 8:
            if region_width < 160.0 or gap_to_caption < 60.0 or region_height > 180.0:
                continue
        else:
            if region_width < 160.0 or region_height < 80.0:
                continue
            if region_box[1] > caption_box[1] - 260.0 and region_height < 180.0:
                continue
        source_ids = [block["id"] for block in group]
        existing_ids.update(source_ids)
        regions.append(
            {
                "source_ids": source_ids,
                "bbox": region_box,
                "has_code_seed": False,
                "has_caption_seed": False,
                "has_row_cell_seed": False,
                "has_diagram_seed": True,
            }
        )
    return regions


def build_visual_regions(blocks) -> list[dict]:
    regions = []
    consumed = set()
    references = reference_block_ids(blocks)
    sorted_blocks = sorted(blocks, key=lambda item: (item["yMin"], item["xMin"]))
    for block in sorted_blocks:
        if block["id"] in consumed or block["id"] in references:
            continue
        text = normalize_text(block.get("text", ""))
        if not text:
            continue
        short_source_fragment = source_is_short_continuation_fragment(block)
        appendix_heading_marker = has_appendix_heading_title_to_right(block, sorted_blocks)
        explicit_image = (
            (block.get("preserve_image") or should_preserve_as_image(block))
            and not is_standalone_equation_label(text)
        ) and not is_body_enumeration_line(text) and (not short_source_fragment or is_numeric_metric_cell(text))
        explicit_image = explicit_image and not appendix_heading_marker
        has_caption = contains_visual_caption(text)
        caption_seed = has_caption and not is_large_prose_block(block, text)
        row_cell_seed = is_numeric_metric_cell(text) or is_fragmented_narrow_table_cell(block)
        formula_like = is_formula_like(text)
        heading_like = is_heading_text(text)
        code_comment_seed = (
            is_code_comment_delimiter_text(text)
            or (
                is_code_comment_marker_text(text)
                and code_comment_has_delimiter_context(block, sorted_blocks)
            )
            or (
                is_inline_code_comment_prose_text(text)
                and code_comment_has_delimiter_context(block, sorted_blocks)
            )
        )
        code_seed = (
            is_code_listing_block(text)
            or (is_code_row_text(text) and not formula_like)
            or code_comment_seed
        ) and not is_body_enumeration_line(text) and not short_source_fragment and not appendix_heading_marker and not heading_like
        code_seed = code_seed and not is_first_page_translatable_title_area_block(block)
        formula_seed = (
            (is_formula_or_code_block(text) or is_code_row_text(text))
            and not is_standalone_equation_label(text)
            and not is_body_enumeration_line(text)
            and not short_source_fragment
            and not appendix_heading_marker
            and not heading_like
        )
        formula_seed = formula_seed and not is_first_page_translatable_title_area_block(block)
        is_visual_seed = explicit_image or caption_seed or formula_seed or code_comment_seed
        if not is_visual_seed:
            continue
        seed_box = block_bbox(block)
        table_seed = is_table_caption(text) and caption_seed
        if table_seed:
            has_table_cells_above = table_cells_above_caption(block, sorted_blocks, consumed)
            if has_table_cells_above:
                search = (seed_box[0] - 260.0, seed_box[1] - 140.0, seed_box[2] + 260.0, seed_box[3] + 28.0)
            else:
                search = (seed_box[0] - 260.0, seed_box[1] - 20.0, seed_box[2] + 260.0, seed_box[3] + 640.0)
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
        group = []
        group_has_code_comment_prose = False
        for other in sorted_blocks:
            other_text = normalize_text(other.get("text", ""))
            if not other_text or other["id"] in consumed:
                continue
            if other["id"] != block["id"] and other["id"] in references:
                continue
            if is_running_header_fragment(other):
                continue
            if other["id"] != block["id"] and contains_visual_caption(other_text):
                continue
            if other["id"] != block["id"] and is_first_page_translatable_title_area_block(other):
                continue
            other_box = block_bbox(other)
            in_region_search = bbox_intersects(search, other_box) and bbox_contains_point(search, bbox_center(other_box))
            code_comment_marker_search = expanded_bbox(
                search,
                pad_y=CODE_COMMENT_MARKER_CONTEXT_Y_PT,
            )
            code_comment_prose = (
                code_seed
                and is_code_comment_prose_block(other, sorted_blocks, code_comment_marker_search)
            )
            if in_region_search or code_comment_prose:
                if row_cell_seed and other["id"] != block["id"] and has_intervening_wide_prose_block(
                    seed_box,
                    other_box,
                    sorted_blocks,
                    {block["id"], other["id"]},
                ):
                    continue
                if row_cell_seed and is_adjacent_visual_table_row_cell(seed_box, other_box, other_text):
                    group.append(other)
                    continue
                if table_seed:
                    if other["id"] != block["id"]:
                        if is_standalone_heading_pair_member(other, sorted_blocks):
                            continue
                        if is_table_region_terminator(seed_box, other_box, other_text):
                            break
                        if is_table_caption_continuation(seed_box, other_box, other_text):
                            group.append(other)
                            continue
                        if has_table_cells_above and is_large_prose_block(other, other_text):
                            continue
                        if not is_table_body_candidate(seed_box, other_box, other_text):
                            continue
                    group.append(other)
                    continue
                short_fragment = len(other_text) <= 140
                visual_text = (
                    contains_visual_caption(other_text)
                    or (
                        is_formula_or_code_block(other_text)
                        and not is_standalone_equation_label(other_text)
                        and not source_is_short_continuation_fragment(other)
                    )
                    or (
                        is_code_row_text(other_text)
                        and not is_standalone_equation_label(other_text)
                        and not source_is_short_continuation_fragment(other)
                    )
                    or (
                        should_preserve_as_image(other)
                        and not is_body_enumeration_line(other_text)
                        and not source_is_short_continuation_fragment(other)
                    )
                    or (
                        formula_seed
                        and other["id"] != block["id"]
                        and is_formula_atom_fragment(other_text)
                    )
                )
                code_line_number = code_seed and is_code_line_number_block(other_text)
                if (
                    other["id"] != block["id"]
                    and (standalone_heading_number_text(other_text) or heuristic_heading_from_block({"text": other_text}))
                    and not code_line_number
                ):
                    continue
                if other["id"] != block["id"] and has_standalone_heading_number_to_left(other, sorted_blocks):
                    continue
                if visual_text or code_line_number or code_comment_prose or (short_fragment and (code_seed or not formula_seed)):
                    group.append(other)
                    group_has_code_comment_prose = group_has_code_comment_prose or code_comment_prose
        if not group:
            group = [block]
        if row_cell_seed:
            region_box = bbox_union([block_bbox(item) for item in group])
            group_ids = {item["id"] for item in group}
            for other in sorted_blocks:
                if other["id"] in consumed or other["id"] in group_ids:
                    continue
                other_text = normalize_text(other.get("text", ""))
                if not other_text:
                    continue
                other_box = block_bbox(other)
                if is_adjacent_visual_table_row_cell(region_box, other_box, other_text):
                    group.append(other)
                    group_ids.add(other["id"])
                    continue
                if is_nearby_table_header_cell(region_box, other_box, other_text):
                    group.append(other)
                    group_ids.add(other["id"])
            group.sort(key=lambda item: (item["yMin"], item["xMin"]))
        group_ids = {item["id"] for item in group}
        consumed.update(group_ids)
        region_box = bbox_union([block_bbox(item) for item in group])
        region_record = {
            "source_ids": [item["id"] for item in group],
            "bbox": region_box,
            "has_code_seed": code_seed,
            "has_caption_seed": caption_seed,
            "has_row_cell_seed": row_cell_seed,
        }
        if code_seed and group_has_code_comment_prose:
            region_record["has_code_comment_seed"] = True
        regions.append(region_record)
    regions = merge_adjacent_code_visual_regions(regions)
    regions.extend(diagram_regions_above_visual_captions(blocks, regions))
    regions = expand_visual_regions_with_upper_labels(blocks, regions)
    return regions
