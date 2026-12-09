import math
import re
from statistics import median

from classify import (
    NORMAL_TRANSLATED_CLASSES, contains_visual_caption, english_function_word_count,
    is_code_line_number_block, is_code_listing_block, is_formula_or_code_block,
    is_heading_text, is_non_prose_identifier_text, is_numeric_metric_cell, is_page_number,
    is_prose_row_text, is_reference_heading, is_running_header_fragment,
    is_standalone_equation_label, is_table_caption, is_title_block, latin_words,
    normalize_text, reference_block_ids, same_heading_line, should_preserve_as_image,
    source_requires_chinese_translation, standalone_heading_number_text,
)
from geometry import (
    bbox_area, bbox_center, bbox_contains_point, bbox_intersects, bbox_overlap_area,
    bbox_overlap_height as vertical_overlap, bbox_overlap_width as horizontal_overlap,
    bbox_union, block_bbox, clamp_bbox, expanded_bbox,
)

FULL_PAGE_IMAGE_AREA_FRACTION = 0.70
EDGE_ICON_MAX_SIZE_PT = 40.0
TEXT_PROTECTED_GAP_PT = 0.75
_SKIP_PROSE_CLASSES = {"page_number", "header_footer", "reference"}


def image_info_preserve_bbox(info, page_area: float):
    x0, y0, x1, y1 = (float(v) for v in info["bbox"])
    if not all(math.isfinite(v) for v in (x0, y0, x1, y1)) or x1 <= x0 or y1 <= y0:
        return None
    if ((x1 - x0) * (y1 - y0)) / page_area >= FULL_PAGE_IMAGE_AREA_FRACTION or (x0 <= 2 and (x1 - x0) <= EDGE_ICON_MAX_SIZE_PT and (y1 - y0) <= EDGE_ICON_MAX_SIZE_PT):
        return None
    return (x0, y0, x1, y1)


def _cluster_horizontal_rows(items, bbox_fn, tolerance: float) -> list[list]:
    rows: list[list] = []
    for item in sorted(items, key=lambda e: (bbox_center(bbox_fn(e))[1], bbox_fn(e)[0])):
        cy = bbox_center(bbox_fn(item))[1]
        if (target := next((r for r in rows if abs(cy - median(bbox_center(bbox_fn(x))[1] for x in r)) <= tolerance), None)) is None:
            rows.append([item])
        else:
            target.append(item)
    return [sorted(r, key=lambda e: bbox_fn(e)[0]) for r in rows]


def grouped_image_row_clips(image_entries, page_size) -> list[dict]:
    clips = []
    for entries in _cluster_horizontal_rows(image_entries, lambda it: it["bbox"], 18.0):
        if len(entries) >= 3 and (rb := bbox_union([e["bbox"] for e in entries]))[2] - rb[0] >= 180.0:
            clips.append({"bbox": clamp_bbox((rb[0] - 2.0, rb[1] - 22.0, rb[2] + 2.0, rb[3] + 6.0), page_size), "indices": {e["index"] for e in entries}})
    return clips


def merge_visual_regions(regions: list[dict]) -> list[dict]:
    """Merge horizontally overlapping and vertically adjacent visual regions."""
    merged: list[dict] = []
    for region in regions:
        cur = {**region, "source_ids": sorted({str(s) for s in region.get("source_ids", [])})}
        cbox = tuple(float(v) for v in (cur.get("source_bbox") or cur["bbox"]))
        cur["source_bbox"], cur["bbox"] = cbox, tuple(float(v) for v in cur["bbox"])
        target = next((
            ex for ex in merged
            if horizontal_overlap(ex["source_bbox"], cbox) >= max(1.0, min(ex["source_bbox"][2] - ex["source_bbox"][0], cbox[2] - cbox[0])) * 0.45
            and (vertical_overlap(ex["source_bbox"], cbox) > 0 or 0 <= max(cbox[1] - ex["source_bbox"][3], ex["source_bbox"][1] - cbox[3]) <= 10.0)
        ), None)
        if target is None:
            merged.append(cur)
        else:
            target["source_ids"] = sorted(set(target["source_ids"]) | set(cur["source_ids"]))
            target["source_bbox"], target["bbox"] = bbox_union([target["source_bbox"], cbox]), bbox_union([target["bbox"], cur["bbox"]])
            for flag in ("has_code_seed", "has_caption_seed", "has_row_cell_seed"):
                if cur.get(flag):
                    target[flag] = True
    return merged


def block_is_visually_covered_by_region(block, region_bbox) -> bool:
    box = block_bbox(block)
    return bbox_contains_point(region_bbox, bbox_center(box)) or (bbox_area(box) > 0 and bbox_overlap_area(box, region_bbox) >= bbox_area(box) * 0.35)


def is_large_prose_block(block, text: str) -> bool:
    if not source_requires_chinese_translation(text) or not is_prose_row_text(text):
        return False
    box = block_bbox(block)
    return bbox_area(box) >= 12000.0 or box[3] - box[1] >= 58.0 or len(normalize_text(text)) >= 220


def nontranslated_blocks_covered_by_visual_region(blocks, classes, region_bbox, visual_ids) -> set[str]:
    return {
        b["id"] for b in blocks
        if b["id"] not in visual_ids and (text := normalize_text(b.get("text", "")))
        and (cls := classes.get(b["id"], "unknown")) not in _SKIP_PROSE_CLASSES
        and not (cls in NORMAL_TRANSLATED_CLASSES and source_requires_chinese_translation(text))
        and not is_large_prose_block(b, text) and block_is_visually_covered_by_region(b, region_bbox)
    }


def cap_visual_bbox(region_bbox, visual_bbox, blocks, classes, visual_ids, page_size=None):
    """Trim a visual clip so it does not intrude into surrounding translated prose."""
    capped, rx = visual_bbox, bbox_center(region_bbox)[0]
    for b in blocks:
        if b["id"] in visual_ids or not (text := normalize_text(b.get("text", ""))) or (cls := classes.get(b["id"], "unknown")) not in NORMAL_TRANSLATED_CLASSES:
            continue
        box = block_bbox(b)
        min_w = min(capped[2] - capped[0], box[2] - box[0])
        if source_requires_chinese_translation(text) and region_bbox[1] + 1.0 < box[1] < capped[3] and horizontal_overlap(capped, box) >= min_w * 0.15:
            capped = (capped[0], capped[1], capped[2], max(capped[1], box[1] - 2.0))
        if page_size is None:
            continue
        if capped[1] < box[3] <= region_bbox[1] + 1.0 and horizontal_overlap(capped, box) >= min_w * 0.15:
            capped = (capped[0], min(capped[3], box[3]), capped[2], capped[3])
        if not (cls == "body" and is_non_prose_identifier_text(text)) and vertical_overlap(capped, box) > 6.0 and horizontal_overlap(capped, box) > 0.0:
            x0, y0, x1, y1 = capped
            cand = clamp_bbox((x0, y0, min(x1, box[0] - TEXT_PROTECTED_GAP_PT), y1) if bbox_center(box)[0] >= rx
                              else (max(x0, box[2] + TEXT_PROTECTED_GAP_PT), y0, x1, y1), page_size)
            if cand[2] - cand[0] >= 20.0 and cand[3] - cand[1] >= 8.0:
                capped = cand
    return capped


def _is_first_page_title_area(block, text: str) -> bool:
    return block.get("page") == 1 and bool(text) and (
        is_title_block(block) or is_heading_text(text) or source_requires_chinese_translation(text)
        or (90.0 <= block["yMin"] <= 340.0 and len(latin_words(text)) >= 4 and block["xMax"] - block["xMin"] >= 220.0 and not re.fullmatch(r"[A-Z][A-Z0-9 /&-]{3,80}", text))
    )


def _is_heading_pair_member(block, blocks) -> bool:
    return any(o["id"] != block["id"] and standalone_heading_number_text(o.get("text", "")) and same_heading_line(o, block) for o in blocks) or bool(
        standalone_heading_number_text(block.get("text", "")) and any(o["id"] != block["id"] and same_heading_line(block, o) and re.match(r"[A-Z]", normalize_text(o.get("text", ""))) for o in blocks)
    )


def _is_numeric_table_col(text: str) -> bool:
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    return len(lines) >= 2 and all(re.fullmatch(r"[-+]?(?:\d+(?:,\d{3})*|\d*\.\d+)(?:%|[KMBkmb])?(?:\s+[-+]?\d+(?:\.\d+)?){0,4}", ln) for ln in lines)


def _is_visual_label(block, text: str, *, caption_box=None) -> bool:
    if not text or contains_visual_caption(text) or is_running_header_fragment(block) or is_page_number(text):
        return False
    box = block_bbox(block)
    w, h = box[2] - box[0], box[3] - box[1]
    if caption_box is not None:
        if re.search(r"(?i)\b(?:abstract|introduction|references)\b", text) or box[3] >= caption_box[1] - 2.0 or w > 180.0 or h > 92.0 or len(text) > 120:
            return False
        if is_formula_or_code_block(text) or any(0x1D400 <= ord(c) <= 0x1D7FF for c in text) or text in {"…", "⊕"}:
            return True
        return (len(latin_words(text)) <= 4 and ((w <= 120.0 and h <= 55.0) or english_function_word_count(text) == 0)) or bool(re.fullmatch(r"[A-Za-z0-9 ._+:/%#?=&~×,;()[\]'\"!-]{1,40}", text))
    if _is_first_page_title_area(block, text) or is_reference_heading(text) or standalone_heading_number_text(text) or is_prose_row_text(text):
        return False
    if _is_numeric_table_col(text) or is_numeric_metric_cell(text) or re.fullmatch(r"[\d,.-]+", re.sub(r"\s+", "", text)):
        return True
    if (is_heading_text(text) and not (h >= w * 1.6 or (len(text) <= 40 and w <= 180.0 and english_function_word_count(text) == 0))) or re.search(r"[.!?][\"')\]）】”’]*\s*$", text):
        return False
    return is_non_prose_identifier_text(text) or (len(latin_words(text)) <= 8 and english_function_word_count(text) == 0 and len(text) <= 180)


def _is_table_member(seed_box, box, text: str) -> bool:
    if not text or is_heading_text(text) or standalone_heading_number_text(text):
        return False
    w, h = box[2] - box[0], box[3] - box[1]
    wide, indented = w >= max(240.0, max(1.0, seed_box[2] - seed_box[0]) * 0.65), box[0] > seed_box[0] + 40.0
    if wide and not indented and (h >= 30.0 or len(re.findall(r"[.!?][\"')\]）】”’]*", text)) >= 2 or (is_prose_row_text(text) and len(text) > 110)):
        return False
    if is_formula_or_code_block(text) or is_code_line_number_block(text) or should_preserve_as_image({"text": text}) or _is_numeric_table_col(text):
        return True
    if indented and w <= 260.0 and h <= 180.0 and len(text) <= 520:
        return not (is_prose_row_text(text) and box[0] <= seed_box[0] + 160.0)
    return not is_prose_row_text(text) and len(text) <= 220 and h <= 120.0


def _expand_diagram_regions(ordered, texts, regions: list[dict]) -> list[dict]:
    used = {sid for r in regions for sid in r["source_ids"]}
    for cap in ordered:
        if not contains_visual_caption(texts[cap["id"]]):
            continue
        cbox = block_bbox(cap)
        search = (cbox[0] - 60.0, max(0.0, cbox[1] - 520.0), cbox[2] + 60.0, cbox[1] - 2.0)
        group = [b for b in ordered if b["id"] not in used and b["id"] != cap["id"]
                 and bbox_contains_point(search, bbox_center(block_bbox(b))) and _is_visual_label(b, texts[b["id"]], caption_box=cbox)]
        if len(group) < 3:
            continue
        clusters, bottom = [], None
        for b in group:
            box = block_bbox(b)
            if clusters and bottom is not None and box[1] - bottom > 140.0:
                clusters.append([b])
                bottom = box[3]
            else:
                (clusters[-1] if clusters else clusters.append([]) or clusters[-1]).append(b)
                bottom = max(bottom or box[3], box[3])
        group = max(clusters, key=lambda items: bbox_union([block_bbox(b) for b in items])[3])
        rbox = bbox_union([block_bbox(b) for b in group])
        rw, rh, gap = rbox[2] - rbox[0], rbox[3] - rbox[1], cbox[1] - rbox[3]
        if len(group) >= 3 and rw >= 160.0 and not ((len(group) < 8 and (gap < 60.0 or rh > 180.0)) or (len(group) >= 8 and (rh < 80.0 or (rbox[1] > cbox[1] - 260.0 and rh < 180.0)))):
            sids = [b["id"] for b in group]
            used.update(sids)
            regions.append({"source_ids": sids, "bbox": rbox, "has_code_seed": False, "has_caption_seed": False, "has_row_cell_seed": False})
    changed = bool(regions)
    while changed:
        changed = False
        for r in sorted(regions, key=lambda it: (it["bbox"][1], it["bbox"][0])):
            rb = r["bbox"]
            above = [b for b in ordered if b["id"] not in used and not _is_heading_pair_member(b, ordered) and _is_visual_label(b, texts[b["id"]])
                     and (bx := block_bbox(b))[3] <= rb[1] + 8.0 and rb[1] - bx[3] <= 100.0 and horizontal_overlap(rb, bx) >= min(4.0, max(0.5, (bx[2] - bx[0]) * 0.5))]
            if above:
                r["source_ids"] = list(dict.fromkeys([*r["source_ids"], *(b["id"] for b in above)]))
                r["bbox"] = bbox_union([rb, *(block_bbox(b) for b in above)])
                used.update(b["id"] for b in above)
                changed = True
    return regions


def build_visual_regions(blocks) -> list[dict]:
    regions, consumed, references = [], set(), reference_block_ids(blocks)
    ordered = sorted(blocks, key=lambda b: (b["yMin"], b["xMin"]))
    texts = {b["id"]: normalize_text(b.get("text", "")) for b in ordered}
    for b in ordered:
        bid, text = b["id"], texts[b["id"]]
        if bid in consumed or bid in references or not text or is_standalone_equation_label(text):
            continue
        short_frag = "\n" not in text and len(text) <= 30 and 0 < len(latin_words(text)) <= 2 and not source_requires_chinese_translation(text)
        caption_seed = contains_visual_caption(text) and not is_large_prose_block(b, text)
        row_seed = is_numeric_metric_cell(text)
        non_prose = not (short_frag or is_heading_text(text) or _is_first_page_title_area(b, text))
        code_seed, formula_seed = non_prose and is_code_listing_block(text), non_prose and is_formula_or_code_block(text)
        if not ((should_preserve_as_image(b) and (not short_frag or row_seed)) or caption_seed or formula_seed):
            continue
        sbox, table_seed = block_bbox(b), is_table_caption(text) and caption_seed
        cells_above = table_seed and any(
            o["id"] != bid and sbox[1] - 180.0 <= block_bbox(o)[3] <= sbox[1] + 8.0 and horizontal_overlap(sbox, block_bbox(o)) > 0
            and (_is_table_member(sbox, block_bbox(o), texts[o["id"]]) or _is_visual_label(o, texts[o["id"]]))
            for o in ordered if o["id"] not in consumed
        )
        search = (
            (sbox[0] - 260.0, sbox[1] - (140.0 if cells_above else 20.0), sbox[2] + 260.0, sbox[3] + (28.0 if cells_above else 640.0)) if table_seed
            else (sbox[0] - 180.0, sbox[1] - 60.0, sbox[2] + 180.0, sbox[3] + 28.0) if caption_seed
            else expanded_bbox(sbox, *((520.0, 110.0) if row_seed else (130.0, 28.0) if code_seed else (35.0, 18.0)))
        )
        group = []
        for o in ordered:
            oid, otext = o["id"], texts[o["id"]]
            if not otext or oid in consumed or is_running_header_fragment(o) or (oid != bid and (oid in references or contains_visual_caption(otext) or _is_first_page_title_area(o, otext))):
                continue
            obox = block_bbox(o)
            if not (bbox_intersects(search, obox) and bbox_contains_point(search, bbox_center(obox))):
                continue
            if table_seed:
                if oid != bid:
                    if _is_heading_pair_member(o, ordered):
                        continue
                    if obox[1] > sbox[3] + 12.0 and obox[0] <= sbox[0] + 16.0 and (is_heading_text(otext) or (obox[2] - obox[0] >= 240.0 and is_prose_row_text(otext))):
                        break
                    if (cells_above and is_large_prose_block(o, otext)) or not _is_table_member(sbox, obox, otext):
                        continue
                group.append(o)
            elif oid == bid or (
                not _is_heading_pair_member(o, ordered) and not is_standalone_equation_label(otext)
                and not (is_heading_text(otext) and not (code_seed and is_code_line_number_block(otext)))
                and (is_formula_or_code_block(otext) or should_preserve_as_image(o) or (code_seed and is_code_line_number_block(otext))
                     or (formula_seed and len(re.sub(r"\s+", "", otext)) <= 4 and re.fullmatch(r"[A-Za-zα-ωΑ-Ω0-9∫∂√∑∏∞]+", re.sub(r"\s+", "", otext)))
                     or (len(otext) <= 140 and not is_prose_row_text(otext) and (code_seed or not formula_seed)))
            ):
                group.append(o)
        group = group or [b]
        consumed.update(it["id"] for it in group)
        regions.append({"source_ids": [it["id"] for it in group], "bbox": bbox_union([block_bbox(it) for it in group]),
                        "has_code_seed": code_seed, "has_caption_seed": caption_seed, "has_row_cell_seed": row_seed})
    return _expand_diagram_regions(ordered, texts, regions)
