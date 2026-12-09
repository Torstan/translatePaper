import math
import re

from classify import (
    NORMAL_TRANSLATED_CLASSES, contains_visual_caption, english_function_word_count,
    is_code_line_number_block, is_code_listing_block, is_formula_or_code_block,
    is_heading_text, is_non_prose_identifier_text, is_numeric_metric_cell, is_page_number,
    is_prose_row_text, is_reference_heading, is_running_header_fragment,
    is_standalone_equation_label, is_title_block, is_visual_caption, latin_words,
    normalize_text, reference_block_ids, same_heading_line, should_preserve_as_image,
    source_requires_chinese_translation, standalone_heading_number_text,
)
from render_plan import (
    TEXT_PROTECTED_GAP_PT, bbox_area, bbox_center, bbox_contains_point, bbox_intersection,
    bbox_overlap_area, bbox_overlap_height as vertical_overlap,
    bbox_overlap_width as horizontal_overlap, bbox_union, block_bbox, clamp_bbox,
)

FULL_PAGE_IMAGE_AREA_FRACTION = 0.70
EDGE_ICON_MAX_SIZE_PT = 40.0
VISUAL_CLIP_PAD_X_PT, VISUAL_CLIP_PAD_Y_PT = 8.0, 3.0
DRAWING_CLIP_PAD_X_PT, DRAWING_CLIP_PAD_Y_PT = 3.0, 3.0
FORMULA_CLIP_PAD_X_PT, FORMULA_CLIP_PAD_Y_PT = 1.0, 0.5
_SKIP_PROSE_CLASSES = {"page_number", "header_footer", "reference"}


def _boxes_near(a, b, pad_x: float = 16.0, pad_y: float = 16.0) -> bool:
    return (a[0] - pad_x) <= b[2] and (b[0] - pad_x) <= a[2] and (a[1] - pad_y) <= b[3] and (b[1] - pad_y) <= a[3]


def _cluster_boxes(boxes: list[tuple[float, float, float, float]], pad_x: float = 16.0, pad_y: float = 16.0) -> list[tuple[float, float, float, float]]:
    clusters = [tuple(float(v) for v in b) for b in boxes]
    changed = True
    while changed and len(clusters) > 1:
        changed = False
        merged: list[tuple[float, float, float, float]] = []
        for box in clusters:
            hit = next((i for i, cur in enumerate(merged) if _boxes_near(cur, box, pad_x, pad_y)), None)
            if hit is None:
                merged.append(box)
            else:
                merged[hit] = bbox_union([merged[hit], box])
                changed = True
        clusters = merged
    return clusters


def _cluster_table_hrules(hrules: list[dict]) -> tuple[list[tuple[float, float, float, float]], list[dict]]:
    """Group parallel horizontal rules into table frames and return remaining standalone rules."""
    if len(hrules) < 2:
        return [], list(hrules)
    ordered = sorted(hrules, key=lambda d: (d["bbox"][1], d["bbox"][0]))
    groups: list[list[dict]] = []
    for dr in ordered:
        b = dr["bbox"]
        bw = b[2] - b[0]
        hit = None
        for g in groups:
            last = g[-1]["bbox"]
            lw = last[2] - last[0]
            if horizontal_overlap(last, b) >= 0.50 * min(lw, bw) and 0.0 <= b[1] - last[3] <= 165.0:
                hit = g
                break
        if hit is None:
            groups.append([dr])
        else:
            hit.append(dr)
    frames, standalone = [], []
    for g in groups:
        box = bbox_union([d["bbox"] for d in g])
        if len(g) >= 2 and (box[3] - box[1]) >= 18.0 and (box[2] - box[0]) >= 80.0:
            frames.append(box)
        else:
            standalone.extend(g)
    return frames, standalone


def split_background_and_visual_drawings(blocks, drawings: list[dict] | None, image_boxes: list[tuple[float, float, float, float]] | None = None):
    """Separate decorative page cards/footnote rules from diagram shapes and table rule frames."""
    if not drawings and not image_boxes:
        return [], [], []
    texts = {b["id"]: normalize_text(b.get("text", "")) for b in blocks}
    caption_boxes = [block_bbox(b) for b in blocks if is_visual_caption(texts[b["id"]], block=b)]
    prose_blocks = [b for b in blocks if _is_large_prose(b, texts[b["id"]]) or is_title_block(b)]
    math_boxes = [
        block_bbox(b) for b in blocks
        if b.get("has_math_font") or is_formula_or_code_block(texts[b["id"]], block=b)
    ]

    shapes, hrules, vrules = [], [], []
    for d in drawings or ():
        b = tuple(float(v) for v in d["bbox"])
        w, h = b[2] - b[0], b[3] - b[1]
        kind = d.get("kind") or ("hrule" if h <= 2.5 and w >= 24.0 else "vrule" if w <= 2.5 and h >= 16.0 else "shape")
        # Ignore tiny inline shapes embedded directly inside a figure/table caption (e.g. circled markers).
        if kind == "shape" and w <= 16.0 and h <= 16.0 and any(bbox_contains_point(cb, bbox_center(b)) for cb in caption_boxes):
            continue
        # Ignore short horizontal math fraction bars sandwiched between numerator/denominator math blocks.
        if kind == "hrule" and w < 160.0:
            near_math = [mb for mb in math_boxes if horizontal_overlap(b, mb) > 0 and _boxes_near(b, mb, 4.0, 14.0)]
            if any(mb[1] < b[1] for mb in near_math) and any(mb[3] > b[3] for mb in near_math):
                continue
        item = {**d, "bbox": b, "kind": kind}
        if kind == "hrule":
            hrules.append(item)
        elif kind == "vrule":
            vrules.append(item)
        else:
            shapes.append(item)

    table_frames, standalone_hrules = _cluster_table_hrules(hrules)
    img_boxes = [tuple(float(v) for v in ib) for ib in (image_boxes or ())]
    bg_drawings: list[dict] = []
    visual_shapes: list[dict] = []
    for sh in shapes:
        b = sh["bbox"]
        w, h = b[2] - b[0], b[3] - b[1]
        is_card = (
            w >= 200.0 and h >= 120.0 and sh.get("fill") is not None
            and any(bbox_contains_point(b, bbox_center(block_bbox(pb))) for pb in prose_blocks)
            and sum(1 for o in shapes if o is not sh and bbox_contains_point(b, bbox_center(o["bbox"]))) < 3
            and sum(1 for ib in img_boxes if bbox_contains_point(b, bbox_center(ib))) == 0
        )
        if is_card:
            bg_drawings.append(sh)
        else:
            visual_shapes.append(sh)

    # Standalone hrules far from visual shapes/tables belong to background decorations (footnote/disclaimer rules).
    vis_boxes = [s["bbox"] for s in visual_shapes] + [v["bbox"] for v in vrules] + img_boxes
    kept_table_or_vis_hrules = []
    for hr in standalone_hrules:
        if any(_boxes_near(hr["bbox"], vb, 12.0, 14.0) for vb in vis_boxes):
            kept_table_or_vis_hrules.append(hr["bbox"])
        else:
            bg_drawings.append(hr)

    visual_primitives = vis_boxes + kept_table_or_vis_hrules
    graphic_clusters = _cluster_boxes(visual_primitives, pad_x=18.0, pad_y=16.0) if visual_primitives else []
    # Merge any table frames that touch/overlap graphic clusters (e.g. code+table figures), keep separate tables distinct.
    combined_clusters = list(graphic_clusters)
    final_tables = []
    for tf in table_frames:
        hit = next((i for i, gc in enumerate(combined_clusters) if _boxes_near(gc, tf, 16.0, 14.0)), None)
        if hit is not None:
            combined_clusters[hit] = bbox_union([combined_clusters[hit], tf])
        else:
            final_tables.append(tf)
    # Re-cluster after absorbing touching table frames.
    combined_clusters = _cluster_boxes(combined_clusters, pad_x=16.0, pad_y=14.0) if combined_clusters else []
    return bg_drawings, combined_clusters, final_tables


def image_info_preserve_bbox(info, page_area: float):
    x0, y0, x1, y1 = (float(v) for v in info["bbox"])
    if not all(math.isfinite(v) for v in (x0, y0, x1, y1)) or x1 <= x0 or y1 <= y0:
        return None
    if ((x1 - x0) * (y1 - y0)) / page_area >= FULL_PAGE_IMAGE_AREA_FRACTION or (x0 <= 2 and (x1 - x0) <= EDGE_ICON_MAX_SIZE_PT and (y1 - y0) <= EDGE_ICON_MAX_SIZE_PT):
        return None
    return (x0, y0, x1, y1)


def merge_visual_regions(regions: list[dict], *, prose_boxes: list[tuple[float, float, float, float]] = ()) -> list[dict]:
    """Merge horizontally overlapping and vertically adjacent visual regions without swallowing intervening prose."""
    merged: list[dict] = []
    for region in regions:
        cbox = tuple(float(v) for v in (region.get("source_bbox") or region["bbox"]))
        cur = {
            "source_ids": sorted({str(s) for s in region.get("source_ids", [])}),
            "source_bbox": cbox,
            "bbox": tuple(float(v) for v in region["bbox"]),
            "drawing_backed": bool(region.get("drawing_backed")),
        }
        def _swallows_prose(a, b) -> bool:
            if not prose_boxes:
                return False
            u = bbox_union([a, b])
            return any(
                bbox_contains_point(u, bbox_center(pb))
                and not bbox_contains_point(a, bbox_center(pb))
                and not bbox_contains_point(b, bbox_center(pb))
                for pb in prose_boxes
            )
        target = next((
            ex for ex in merged
            if not _swallows_prose(ex["source_bbox"], cbox) and (
                (ex["drawing_backed"] and cur["drawing_backed"] and bbox_overlap_area(ex["bbox"], cur["bbox"]) > 0)
                or (
                    horizontal_overlap(ex["source_bbox"], cbox) >= max(1.0, min(ex["source_bbox"][2] - ex["source_bbox"][0], cbox[2] - cbox[0])) * 0.45
                    and (vertical_overlap(ex["source_bbox"], cbox) > 0 or 0 <= max(cbox[1] - ex["source_bbox"][3], ex["source_bbox"][1] - cbox[3]) <= 10.0)
                )
            )
        ), None)
        if target is None:
            merged.append(cur)
        else:
            target["source_ids"] = sorted(set(target["source_ids"]) | set(cur["source_ids"]))
            target["source_bbox"], target["bbox"] = bbox_union([target["source_bbox"], cbox]), bbox_union([target["bbox"], cur["bbox"]])
            target["drawing_backed"] = target["drawing_backed"] or cur["drawing_backed"]
    return merged


def _is_large_prose(block, text: str) -> bool:
    box = block_bbox(block)
    return source_requires_chinese_translation(text) and is_prose_row_text(text) and (bbox_area(box) >= 12000.0 or box[3] - box[1] >= 58.0 or len(text) >= 220)


def _covered_nontranslated(blocks, classes, region_bbox, visual_ids) -> set[str]:
    return {
        b["id"] for b in blocks
        if b["id"] not in visual_ids and (text := normalize_text(b.get("text", "")))
        and (cls := classes.get(b["id"], "unknown")) not in _SKIP_PROSE_CLASSES
        and not (cls in NORMAL_TRANSLATED_CLASSES and source_requires_chinese_translation(text))
        and not _is_large_prose(b, text)
        and (bbox_contains_point(region_bbox, bbox_center(box := block_bbox(b)))
             or (bbox_area(box) > 0 and bbox_overlap_area(box, region_bbox) >= bbox_area(box) * 0.35))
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


def finalize_visual_regions(blocks, classes, raw_regions, page_size=None) -> list[dict]:
    """Merge adjacent clusters, pad, cap against translated prose, and absorb covered labels."""
    by_id = {b["id"]: b for b in blocks}
    prose_boxes = [
        block_bbox(b) for b in blocks
        if classes.get(b["id"]) in NORMAL_TRANSLATED_CLASSES
        and is_prose_row_text(normalize_text(b.get("text", "")))
    ]
    merged = merge_visual_regions(raw_regions, prose_boxes=prose_boxes)
    all_vids = {s for r in merged for s in r["source_ids"]}
    for r in merged:
        sids = set(r["source_ids"]) | _covered_nontranslated(blocks, classes, r["source_bbox"], all_vids)
        base_boxes = [block_bbox(by_id[s]) for s in sids if s in by_id]
        if r.get("drawing_backed"):
            base_boxes.append(r["source_bbox"])
        sbox = bbox_union(base_boxes or [r["source_bbox"]])
        if r.get("drawing_backed"):
            px, py = DRAWING_CLIP_PAD_X_PT, DRAWING_CLIP_PAD_Y_PT
        elif {classes.get(s, "figure_region") for s in sids} <= {"formula_region"}:
            px, py = FORMULA_CLIP_PAD_X_PT, FORMULA_CLIP_PAD_Y_PT
        else:
            px, py = VISUAL_CLIP_PAD_X_PT, VISUAL_CLIP_PAD_Y_PT
        expanded = clamp_bbox((sbox[0] - px, sbox[1] - py, sbox[2] + px, sbox[3] + py), page_size) if page_size else sbox
        rbox = cap_visual_bbox(sbox, expanded, blocks, classes, all_vids | sids, page_size) if page_size else sbox
        sids |= _covered_nontranslated(blocks, classes, rbox, all_vids | sids)
        all_vids |= sids
        r["source_ids"], r["source_bbox"], r["bbox"] = sorted(sids), sbox, rbox
    return merged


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
        return (is_formula_or_code_block(text) or any(0x1D400 <= ord(c) <= 0x1D7FF for c in text) or text in {"…", "⊕"}
                or (len(latin_words(text)) <= 4 and ((w <= 120.0 and h <= 55.0) or english_function_word_count(text) == 0))
                or bool(re.fullmatch(r"[A-Za-z0-9 ._+:/%#?=&~×,;()[\]'\"!-]{1,40}", text)))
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
    """Expand visual regions upward to include floating diagram and chart labels."""
    used = {sid for r in regions for sid in r["source_ids"]}
    for cap in ordered:
        if not contains_visual_caption(texts[cap["id"]]):
            continue
        cbox = block_bbox(cap)
        search = (cbox[0] - 60.0, max(0.0, cbox[1] - 260.0), cbox[2] + 60.0, cbox[1] - 2.0)
        group = [b for b in ordered if b["id"] not in used and b["id"] != cap["id"]
                 and bbox_contains_point(search, bbox_center(block_bbox(b)))
                 and not _is_heading_pair_member(b, ordered) and _is_visual_label(b, texts[b["id"]], caption_box=cbox)]
        if len(group) >= 3 and (rbox := bbox_union([block_bbox(b) for b in group]))[2] - rbox[0] >= 160.0:
            sids = [b["id"] for b in group]
            used.update(sids)
            regions.append({"source_ids": sids, "bbox": rbox})
    while regions:
        added = False
        for r in sorted(regions, key=lambda it: (it["bbox"][1], it["bbox"][0])):
            # Code blocks are not diagrams: distant labels above them can belong
            # to another column, and merging them can cut the code out of a clip.
            if any(is_code_listing_block(texts[sid]) for sid in r["source_ids"]):
                continue
            rb = r["bbox"]
            above = [b for b in ordered if b["id"] not in used and not _is_heading_pair_member(b, ordered) and _is_visual_label(b, texts[b["id"]])
                     and (bx := block_bbox(b))[3] <= rb[1] + 8.0 and rb[1] - bx[3] <= 100.0 and horizontal_overlap(rb, bx) >= min(4.0, max(0.5, (bx[2] - bx[0]) * 0.5))]
            if above:
                r["source_ids"] = list(dict.fromkeys([*r["source_ids"], *(b["id"] for b in above)]))
                r["bbox"] = bbox_union([rb, *(block_bbox(b) for b in above)])
                used.update(b["id"] for b in above)
                added = True
        if not added:
            break
    return regions


def _absorb_blocks_for_drawing_region(cluster_box, ordered, texts, consumed, references, *, is_table: bool = False):
    """Collect text blocks belonging to a drawing-backed diagram or rule-bounded table."""
    pad_x, pad_y = (6.0, 4.0) if is_table else (8.0, 6.0)
    expanded = (cluster_box[0] - pad_x, cluster_box[1] - pad_y, cluster_box[2] + pad_x, cluster_box[3] + pad_y)
    member_ids: list[str] = []
    member_boxes = [cluster_box]
    for b in ordered:
        bid, text = b["id"], texts[b["id"]]
        if bid in consumed or bid in references or not text or is_page_number(text) or is_running_header_fragment(b):
            continue
        if is_visual_caption(text, block=b) or is_title_block(b) or is_heading_text(text, block=b):
            continue
        box = block_bbox(b)
        inside = bbox_contains_point(expanded, bbox_center(box)) or (bbox_area(box) > 0 and bbox_overlap_area(box, expanded) >= bbox_area(box) * 0.35)
        if inside:
            if not is_table and _is_large_prose(b, text) and (box[2] - box[0]) >= 340.0 and box[1] > cluster_box[3] - 4.0:
                continue
            member_ids.append(bid)
            member_boxes.append(box)
    rbox = bbox_union(member_boxes)
    # Absorb short diagram/table labels immediately adjacent to the graphic/table frame (e.g., column headers or node labels).
    changed = True
    while changed:
        changed = False
        for b in ordered:
            bid, text = b["id"], texts[b["id"]]
            if bid in consumed or bid in member_ids or bid in references or not text or is_page_number(text) or is_running_header_fragment(b):
                continue
            if is_visual_caption(text, block=b) or is_title_block(b) or is_heading_text(text, block=b):
                continue
            if _is_large_prose(b, text) or is_prose_row_text(text):
                continue
            box = block_bbox(b)
            w, h = box[2] - box[0], box[3] - box[1]
            near_above = 0.0 <= rbox[1] - box[3] <= 18.0 and horizontal_overlap(rbox, box) >= min(w, rbox[2] - rbox[0]) * 0.35
            near_below = not is_table and 0.0 <= box[1] - rbox[3] <= 18.0 and horizontal_overlap(rbox, box) >= min(w, rbox[2] - rbox[0]) * 0.35
            near_side = not is_table and vertical_overlap(rbox, box) >= min(h, rbox[3] - rbox[1]) * 0.4 and (0.0 <= rbox[0] - box[2] <= 24.0 or 0.0 <= box[0] - rbox[2] <= 24.0)
            if (near_above or near_below or near_side) and len(text) <= 140:
                member_ids.append(bid)
                rbox = bbox_union([rbox, box])
                changed = True
    return member_ids, rbox


def build_visual_regions(blocks, *, drawings: list[dict] | None = None, image_boxes: list[tuple[float, float, float, float]] | None = None) -> list[dict]:
    regions, consumed, references = [], set(), reference_block_ids(blocks)
    ordered = sorted(blocks, key=lambda b: (b["yMin"], b["xMin"]))
    texts = {b["id"]: normalize_text(b.get("text", "")) for b in ordered}

    # 1. Preserve rotated margin text (e.g. vertical arXiv stamps) as intact clips.
    for b in ordered:
        if b.get("is_rotated") and texts[b["id"]]:
            bid = b["id"]
            consumed.add(bid)
            box = block_bbox(b)
            regions.append({"source_ids": [bid], "source_bbox": box, "bbox": box, "drawing_backed": True})

    # 2. Drawing- and image-backed composite figures and rule-bounded tables.
    has_drawing_regions = False
    if drawings or image_boxes:
        _, graphic_clusters, table_frames = split_background_and_visual_drawings(ordered, drawings or [], image_boxes or [])
        for box in graphic_clusters:
            sids, rbox = _absorb_blocks_for_drawing_region(box, ordered, texts, consumed, references, is_table=False)
            if sids or (box[2] - box[0] >= 40.0 and box[3] - box[1] >= 24.0):
                consumed.update(sids)
                regions.append({"source_ids": sids, "source_bbox": rbox, "bbox": rbox, "drawing_backed": True})
                has_drawing_regions = True
        for box in table_frames:
            sids, rbox = _absorb_blocks_for_drawing_region(box, ordered, texts, consumed, references, is_table=True)
            if sids:
                consumed.update(sids)
                regions.append({"source_ids": sids, "source_bbox": rbox, "bbox": rbox, "drawing_backed": True})
                has_drawing_regions = True

    caption_outside_drawing = set()
    if has_drawing_regions:
        for b in ordered:
            bid, text = b["id"], texts[b["id"]]
            if bid in consumed or not is_visual_caption(text, block=b):
                continue
            cbox = block_bbox(b)
            if any(
                horizontal_overlap(cbox, r["bbox"]) >= min(cbox[2] - cbox[0], r["bbox"][2] - r["bbox"][0]) * 0.30
                and (0.0 <= cbox[1] - r["bbox"][3] <= 42.0 or 0.0 <= r["bbox"][1] - cbox[3] <= 42.0)
                for r in regions if r.get("drawing_backed")
            ):
                caption_outside_drawing.add(bid)

    for b in ordered:
        bid, text = b["id"], texts[b["id"]]
        if bid in consumed or bid in references or bid in caption_outside_drawing or not text or is_standalone_equation_label(text):
            continue
        short_frag = "\n" not in text and len(text) <= 30 and 0 < len(latin_words(text)) <= 2 and not source_requires_chinese_translation(text) and not b.get("has_math_font")
        caption_seed = contains_visual_caption(text, block=b) and not _is_large_prose(b, text)
        row_seed = is_numeric_metric_cell(text)
        non_prose = not (short_frag or is_heading_text(text, block=b) or _is_first_page_title_area(b, text))
        code_seed, formula_seed = non_prose and is_code_listing_block(text), non_prose and is_formula_or_code_block(text, block=b)
        if not ((should_preserve_as_image(b) and (not short_frag or row_seed)) or caption_seed or formula_seed):
            continue
        sbox, table_seed = block_bbox(b), is_visual_caption(text, table_only=True, block=b) and caption_seed
        cells_above = table_seed and any(
            o["id"] != bid and sbox[1] - 180.0 <= block_bbox(o)[3] <= sbox[1] + 8.0 and horizontal_overlap(sbox, block_bbox(o)) > 0
            and (_is_table_member(sbox, block_bbox(o), texts[o["id"]]) or _is_visual_label(o, texts[o["id"]]))
            for o in ordered if o["id"] not in consumed
        )
        math_row_seed = formula_seed and bool(b.get("has_math_font"))
        px, py = (520.0, 110.0) if row_seed else (130.0, 28.0) if code_seed else (75.0, 10.0) if math_row_seed else (35.0, 18.0)
        prose_boxes_all = [
            block_bbox(p) for p in ordered
            if p["id"] not in consumed and not p.get("has_math_font")
            and (is_prose_row_text(texts[p["id"]]) or source_requires_chinese_translation(texts[p["id"]]))
        ]
        col_boxes_all = [
            block_bbox(p) for p in ordered
            if not p.get("has_math_font") and not is_running_header_fragment(p)
            and (block_bbox(p)[2] - block_bbox(p)[0]) >= 120.0
        ]

        def _blocked_by_prose_or_gutter(a, c, *, allow_eq_label: bool = False) -> bool:
            u = bbox_union([a, c])
            # Block vertical merge if a translatable prose line sits strictly between a and c.
            if any(
                min(a[3], c[3]) - 1.0 <= bbox_center(pb)[1] <= max(a[1], c[1]) + 1.0
                and horizontal_overlap(u, pb) > 0
                for pb in prose_boxes_all
            ):
                return True
            # Block horizontal merge across a two-column gutter (detected by left/right column text bands).
            gap_x = max(c[0] - a[2], a[0] - c[2])
            if gap_x > 16.0 and not allow_eq_label:
                lo_x, hi_x = min(a[2], c[2]), max(a[0], c[0])
                has_left_col = any(pb[2] <= hi_x + 4.0 for pb in col_boxes_all)
                has_right_col = any(pb[0] >= lo_x - 4.0 for pb in col_boxes_all)
                if has_left_col and has_right_col:
                    return True
            return False

        search = (
            (sbox[0] - 260.0, sbox[1] - (140.0 if cells_above else 20.0), sbox[2] + 260.0, sbox[3] + (28.0 if cells_above else 640.0)) if table_seed
            else (sbox[0] - 180.0, sbox[1] - 60.0, sbox[2] + 180.0, sbox[3] + 28.0) if caption_seed
            else (sbox[0] - px, sbox[1] - py, sbox[2] + px, sbox[3] + py)
        )
        group = []
        for o in ordered:
            oid, otext = o["id"], texts[o["id"]]
            if not otext or oid in consumed or oid in caption_outside_drawing or is_running_header_fragment(o) or (oid != bid and (oid in references or contains_visual_caption(otext, block=o) or _is_first_page_title_area(o, otext))):
                continue
            obox = block_bbox(o)
            if not (bbox_intersection(search, obox) is not None and bbox_contains_point(search, bbox_center(obox))):
                continue
            if table_seed:
                if oid != bid:
                    if _is_heading_pair_member(o, ordered):
                        continue
                    if obox[1] > sbox[3] + 12.0 and obox[0] <= sbox[0] + 16.0 and (is_heading_text(otext, block=o) or (obox[2] - obox[0] >= 240.0 and is_prose_row_text(otext))):
                        break
                    if (cells_above and _is_large_prose(o, otext)) or not _is_table_member(sbox, obox, otext):
                        continue
                group.append(o)
            elif oid == bid or (
                not _is_heading_pair_member(o, ordered)
                and not (is_standalone_equation_label(otext) and not (math_row_seed and o.get("has_math_font")))
                and not (is_heading_text(otext, block=o) and not (code_seed and is_code_line_number_block(otext)))
                and not (formula_seed and is_prose_row_text(otext))
                and not (math_row_seed and _blocked_by_prose_or_gutter(sbox, obox, allow_eq_label=is_standalone_equation_label(otext)))
                and (is_formula_or_code_block(otext, block=o) or should_preserve_as_image(o) or (code_seed and is_code_line_number_block(otext))
                     or (formula_seed and len(re.sub(r"\s+", "", otext)) <= 4 and re.fullmatch(r"[A-Za-zα-ωΑ-Ω0-9∫∂√∑∏∞]+", re.sub(r"\s+", "", otext)))
                     or (len(otext) <= 140 and not is_prose_row_text(otext) and (not code_seed or horizontal_overlap(sbox, obox) > 0)
                         and (code_seed or not formula_seed)))
            ):
                group.append(o)
        if math_row_seed and group:
            gbox = bbox_union([block_bbox(it) for it in group])
            gids = {it["id"] for it in group}
            changed = True
            while changed:
                changed = False
                for o in ordered:
                    oid, otext = o["id"], texts[o["id"]]
                    if (
                        oid in consumed or oid in gids or oid in references or oid in caption_outside_drawing
                        or not otext or not o.get("has_math_font") or is_running_header_fragment(o)
                        or _is_first_page_title_area(o, otext) or is_prose_row_text(otext)
                        or is_heading_text(otext, block=o) or is_visual_caption(otext, block=o)
                    ):
                        continue
                    obox = block_bbox(o)
                    is_eq_lbl = is_standalone_equation_label(otext)
                    same_band = vertical_overlap(gbox, obox) > 0 and (
                        max(obox[0] - gbox[2], gbox[0] - obox[2]) <= (160.0 if is_eq_lbl else 75.0)
                    )
                    vert_adj = horizontal_overlap(gbox, obox) > 0 and 0.0 <= max(obox[1] - gbox[3], gbox[1] - obox[3]) <= 8.0
                    if (same_band or vert_adj) and not _blocked_by_prose_or_gutter(gbox, obox, allow_eq_label=is_eq_lbl):
                        group.append(o)
                        gids.add(oid)
                        gbox = bbox_union([gbox, obox])
                        changed = True
        group = group or [b]
        consumed.update(it["id"] for it in group)
        regions.append({"source_ids": [it["id"] for it in group], "bbox": bbox_union([block_bbox(it) for it in group])})
    return regions if has_drawing_regions else _expand_diagram_regions(ordered, texts, regions)
