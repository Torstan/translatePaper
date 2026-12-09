from collections import defaultdict
from dataclasses import dataclass, field

from classify import NORMAL_TRANSLATED_CLASSES, is_trivial_keep, normalize_text
from geometry import bbox_area, bbox_contains, bbox_overlap_area, bbox_overlap_height, bbox_overlap_width, block_bbox
from geometry import bbox_union as bounding_box_union

COMPONENT_KIND_TRANSLATED_TEXT = "translated_text"
COMPONENT_KIND_VISUAL = "visual"
COMPONENT_KIND_REFERENCE = "reference"
COMPONENT_KIND_HEADER_FOOTER = "header_footer"
COMPONENT_KIND_PAGE_NUMBER = "page_number"
COMPONENT_KIND_UNKNOWN = "unknown"
COMPONENT_KIND_DUPLICATE = "duplicate"
COMPONENT_KIND_SKIP = "skip"
COMPONENT_KINDS = {
    COMPONENT_KIND_TRANSLATED_TEXT, COMPONENT_KIND_VISUAL, COMPONENT_KIND_REFERENCE,
    COMPONENT_KIND_HEADER_FOOTER, COMPONENT_KIND_PAGE_NUMBER, COMPONENT_KIND_UNKNOWN,
    COMPONENT_KIND_DUPLICATE, COMPONENT_KIND_SKIP,
}
NON_DUPLICATE_COMPONENT_KINDS = COMPONENT_KINDS - {COMPONENT_KIND_DUPLICATE, COMPONENT_KIND_SKIP}
CONFIDENCE_DETERMINISTIC = "deterministic"
CONFIDENCE_INFERRED = "inferred"
CONFIDENCE_CONSERVATIVE = "conservative"
CONFIDENCE_LEVELS = {CONFIDENCE_DETERMINISTIC, CONFIDENCE_INFERRED, CONFIDENCE_CONSERVATIVE}
VISUAL_CLASSES = {"figure_region", "table_region", "formula_region", "code_region"}
HEADER_FOOTER_CLASSES = {"header_footer", "journal_footer"}
TEXT_RENDER_KINDS = {"translated_text", "original_selectable_text"}
REASON_MIXED_VISUAL_BODY_SPLIT = "mixed_visual_body_split"
VISUAL_CONTAINMENT_TOLERANCE = 1.5
MIXED_SPLIT_SOURCE_BOUNDARY_TOLERANCE = 4.0
MIXED_SPLIT_TEXT_LAYOUT_TOLERANCE = 12.0


@dataclass(frozen=True)
class PageComponent:
    component_id: str
    component_kind: str
    source_ids: list[str]
    source_bbox: tuple[float, float, float, float]
    clip_bbox: tuple[float, float, float, float] | None
    confidence: str
    reason_codes: list[str] = field(default_factory=list)
    parent_component_id: str = ""


@dataclass(frozen=True)
class OwnershipIssue:
    issue_code: str
    severity: str
    page_num: int
    message: str
    source_ids: list[str] = field(default_factory=list)
    component_ids: list[str] = field(default_factory=list)
    bboxes: list[tuple[float, float, float, float]] = field(default_factory=list)


@dataclass(frozen=True)
class OwnershipValidationResult:
    issues: list[OwnershipIssue] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.issues


def _round_box(bbox) -> list[float]:
    return [round(float(v), 3) for v in bbox]


def _box_union(boxes) -> tuple[float, float, float, float]:
    pts = [tuple(float(v) for v in b) for b in boxes if b is not None]
    return bounding_box_union(pts) if pts else (0.0, 0.0, 0.0, 0.0)


def bboxes_are_same_visual_cluster(left, right) -> bool:
    min_w = max(1.0, min(float(left[2]) - float(left[0]), float(right[2]) - float(right[0])))
    return (
        bbox_overlap_width(left, right) >= min_w * 0.45
        and (bbox_overlap_height(left, right) > 0 or 0 <= max(float(right[1]) - float(left[3]), float(left[1]) - float(right[3])) <= 10.0)
    )


def page_component_to_json(c: PageComponent) -> dict:
    return {
        "clip_bbox": None if c.clip_bbox is None else _round_box(c.clip_bbox),
        "component_id": c.component_id, "component_kind": c.component_kind, "confidence": c.confidence,
        "parent_component_id": c.parent_component_id, "reason_codes": sorted(str(r) for r in c.reason_codes),
        "source_bbox": _round_box(c.source_bbox), "source_ids": sorted(str(s) for s in c.source_ids),
    }


def ownership_issue_to_json(issue: OwnershipIssue) -> dict:
    return {
        "bboxes": [_round_box(b) for b in issue.bboxes], "component_ids": sorted(str(c) for c in issue.component_ids),
        "issue_code": issue.issue_code, "message": issue.message, "page_num": int(issue.page_num),
        "severity": issue.severity, "source_ids": sorted(str(s) for s in issue.source_ids),
    }


def ownership_validation_to_json(result: OwnershipValidationResult) -> dict:
    return {"ok": not result.issues, "issues": [ownership_issue_to_json(i) for i in result.issues]}


def components_to_json(components: list[PageComponent]) -> list[dict]:
    return [page_component_to_json(c) for c in sorted(components, key=lambda item: item.component_id)]


def ownership_ledger_to_json(page_number: int, components: list[PageComponent]) -> list[dict]:
    return sorted([
        {"component_id": c.component_id, "component_kind": c.component_kind, "confidence": c.confidence,
         "page_number": int(page_number), "reason_codes": sorted(str(r) for r in c.reason_codes), "source_id": sid}
        for c in components for sid in set(c.source_ids)
    ], key=lambda e: (e["source_id"], e["component_id"]))


def components_by_source_id(components: list[PageComponent]) -> dict[str, list[PageComponent]]:
    result: dict[str, list[PageComponent]] = defaultdict(list)
    for c in components:
        for sid in c.source_ids:
            result[str(sid)].append(c)
    return dict(result)


def _allowed_visual_text_split(visual: PageComponent, text: PageComponent) -> bool:
    return (
        visual.component_kind == COMPONENT_KIND_VISUAL
        and text.component_kind == COMPONENT_KIND_TRANSLATED_TEXT
        and REASON_MIXED_VISUAL_BODY_SPLIT in visual.reason_codes
        and REASON_MIXED_VISUAL_BODY_SPLIT in text.reason_codes
        and text.parent_component_id == visual.component_id
    )


def _explicit_split_components(components: list[PageComponent]) -> tuple[PageComponent, PageComponent] | None:
    if len(components) != 2:
        return None
    visual, text = components if components[0].component_kind == COMPONENT_KIND_VISUAL else (components[1], components[0])
    if visual.parent_component_id or not _allowed_visual_text_split(visual, text):
        return None
    return (visual, text) if bbox_overlap_height(visual.source_bbox, text.source_bbox) <= MIXED_SPLIT_SOURCE_BOUNDARY_TOLERANCE else None


def _split_render_items_match_components(source_id: str, image_items, text_items, components: list[PageComponent]) -> bool:
    split = _explicit_split_components(components)
    if split is None:
        return False
    visual, text = split
    src_imgs = [i for i in image_items if source_id in i.source_ids]
    src_txts = [i for i in text_items if source_id in i.source_ids]
    if not src_imgs or not src_txts:
        return False
    vbox = visual.clip_bbox or visual.source_bbox
    return (
        all(i.component_id == visual.component_id and i.component_kind == COMPONENT_KIND_VISUAL and bbox_contains(i.bbox, vbox, tolerance=1.0) for i in src_imgs)
        and all(i.component_id == text.component_id and i.component_kind == COMPONENT_KIND_TRANSLATED_TEXT and bbox_contains(i.bbox, text.source_bbox, tolerance=MIXED_SPLIT_TEXT_LAYOUT_TOLERANCE) for i in src_txts)
    )


def validate_ownership(page_num: int, blocks, components: list[PageComponent]) -> OwnershipValidationResult:
    issues: list[OwnershipIssue] = []

    def add(code, severity, message, source_ids=(), component_ids=(), bboxes=()):
        issues.append(OwnershipIssue(code, severity, page_num, message, list(source_ids), list(component_ids), list(bboxes)))

    block_by_id = {str(b["id"]): b for b in blocks if not is_trivial_keep(normalize_text(b.get("text", "")))}
    non_dup_owners: dict[str, list[PageComponent]] = defaultdict(list)
    explicit_owners: dict[str, list[PageComponent]] = defaultdict(list)

    for c in components:
        if c.component_kind not in COMPONENT_KINDS:
            add("invalid_component_kind", "error", f"component {c.component_id} has invalid kind {c.component_kind}", component_ids=[c.component_id], bboxes=[c.source_bbox])
            continue
        if c.confidence not in CONFIDENCE_LEVELS:
            add("invalid_confidence", "error", f"component {c.component_id} has invalid confidence {c.confidence}", component_ids=[c.component_id], bboxes=[c.source_bbox])
        sorted_ids = sorted({str(s) for s in c.source_ids})
        for sid in sorted_ids:
            explicit_owners[sid].append(c)
            if c.component_kind in NON_DUPLICATE_COMPONENT_KINDS:
                non_dup_owners[sid].append(c)
        if c.component_kind == COMPONENT_KIND_VISUAL and c.clip_bbox is not None:
            if not bbox_contains(c.source_bbox, c.clip_bbox, tolerance=VISUAL_CONTAINMENT_TOLERANCE):
                add("visual_clip_undercaptures_source", "warning", f"visual component {c.component_id} clip does not cover its source bbox",
                    source_ids=sorted_ids, component_ids=[c.component_id], bboxes=[c.clip_bbox, c.source_bbox])
            if REASON_MIXED_VISUAL_BODY_SPLIT not in c.reason_codes:
                for sid in sorted_ids:
                    if (blk := block_by_id.get(sid)) is not None and not bbox_contains(box := block_bbox(blk), c.clip_bbox, tolerance=VISUAL_CONTAINMENT_TOLERANCE):
                        add("visual_clip_undercaptures_owned_block", "warning", f"visual component {c.component_id} clip does not cover owned block {sid}",
                            source_ids=[sid], component_ids=[c.component_id], bboxes=[c.clip_bbox, box])

    for sid, blk in sorted(block_by_id.items()):
        if not explicit_owners.get(sid):
            add("missing_owner", "error", f"source block {sid} has no component owner", source_ids=[sid], bboxes=[block_bbox(blk)])
        elif len(owners := non_dup_owners.get(sid, [])) > 1 and _explicit_split_components(owners) is None:
            add("duplicate_owner", "error", f"source block {sid} has multiple non-duplicate owners",
                source_ids=[sid], component_ids=sorted(c.component_id for c in owners), bboxes=[block_bbox(blk)])
    return OwnershipValidationResult(issues=issues)


def _make_component(page_num: int, index: int, kind: str, source_ids, block_by_id, *, source_bbox=None, clip_bbox=None, confidence=CONFIDENCE_INFERRED, reason_codes=(), parent_component_id="") -> PageComponent:
    unique_ids = sorted({str(s) for s in source_ids if str(s) in block_by_id})
    sbox = _box_union(block_bbox(block_by_id[s]) for s in unique_ids) if source_bbox is None else tuple(float(v) for v in source_bbox)
    return PageComponent(
        f"p{int(page_num):03d}c{int(index):04d}", kind, unique_ids, sbox,
        None if clip_bbox is None else tuple(float(v) for v in clip_bbox),
        confidence, sorted(str(c) for c in reason_codes), parent_component_id,
    )


def merge_visual_regions(regions: list[dict]) -> list[dict]:
    merged: list[dict] = []
    for region in regions:
        cur = dict(region)
        cur["source_ids"] = sorted({str(s) for s in cur.get("source_ids", [])})
        if (sbox := cur.get("source_bbox") or cur.get("bbox")) is not None:
            cur["source_bbox"] = tuple(float(v) for v in sbox)
        for key in ("bbox", "mixed_body_bbox"):
            if cur.get(key) is not None:
                cur[key] = tuple(float(v) for v in cur[key])
        if cur.get("mixed_body_source_ids") is not None:
            cur["mixed_body_source_ids"] = sorted({str(s) for s in cur["mixed_body_source_ids"]})
        target = next((
            ex for ex in merged
            if (ex_box := ex.get("source_bbox") or ex.get("bbox")) is not None
            and (c_box := cur.get("source_bbox") or cur.get("bbox")) is not None
            and bboxes_are_same_visual_cluster(ex_box, c_box)
        ), None)
        if target is None:
            merged.append(cur)
            continue
        target["source_ids"] = sorted(set(target.get("source_ids", [])) | set(cur["source_ids"]))
        if target.get("mixed_body_source_ids") is not None or cur.get("mixed_body_source_ids") is not None:
            target["mixed_body_source_ids"] = sorted(set(target.get("mixed_body_source_ids", [])) | set(cur.get("mixed_body_source_ids", [])))
        target["source_bbox"] = _box_union([target.get("source_bbox") or target.get("bbox"), cur.get("source_bbox") or cur.get("bbox")])
        if target.get("bbox") is not None or cur.get("bbox") is not None:
            target["bbox"] = _box_union([target.get("bbox") or target["source_bbox"], cur.get("bbox") or cur["source_bbox"]])
        if target.get("mixed_body_bbox") is not None or cur.get("mixed_body_bbox") is not None:
            target["mixed_body_bbox"] = _box_union([target.get("mixed_body_bbox"), cur.get("mixed_body_bbox")])
        for flag in ("has_code_seed", "has_code_comment_seed", "has_caption_seed", "has_row_cell_seed"):
            if cur.get(flag):
                target[flag] = True
    return merged


def build_page_components(page_num: int, blocks, classes: dict[str, str], *, visual_regions: list[dict], duplicate_ids: set[str] | None = None, skip_ids: set[str] | None = None) -> list[PageComponent]:
    duplicate_ids, skip_ids = set(duplicate_ids or ()), set(skip_ids or ())
    block_by_id = {str(b["id"]): b for b in blocks}
    assigned: set[str] = set()
    components: list[PageComponent] = []
    idx = 1
    for region in merge_visual_regions(visual_regions):
        sids = sorted({str(s) for s in region.get("source_ids", []) if str(s) in block_by_id} - duplicate_ids)
        if not sids:
            continue
        mixed_ids = sorted({str(s) for s in region.get("mixed_body_source_ids", []) if str(s) in block_by_id})
        default_box = _box_union(block_bbox(block_by_id[s]) for s in sids)
        reasons = [str(region.get("kind") or "visual_region"), "visual_region"] + ([REASON_MIXED_VISUAL_BODY_SPLIT] if mixed_ids else [])
        visual = _make_component(
            page_num, idx, COMPONENT_KIND_VISUAL, sids, block_by_id,
            source_bbox=tuple(region["source_bbox"]) if region.get("source_bbox") else default_box,
            clip_bbox=tuple(region["bbox"]) if region.get("bbox") else default_box,
            confidence=CONFIDENCE_CONSERVATIVE, reason_codes=reasons,
        )
        components.append(visual)
        idx += 1
        if mixed_ids:
            body_box = tuple(region["mixed_body_bbox"]) if region.get("mixed_body_bbox") else _box_union(block_bbox(block_by_id[s]) for s in mixed_ids)
            components.append(_make_component(
                page_num, idx, COMPONENT_KIND_TRANSLATED_TEXT, mixed_ids, block_by_id,
                source_bbox=body_box, confidence=CONFIDENCE_INFERRED,
                reason_codes=["body", REASON_MIXED_VISUAL_BODY_SPLIT], parent_component_id=visual.component_id,
            ))
            idx += 1
        assigned.update(sids)

    for block in blocks:
        sid = str(block["id"])
        if sid in assigned:
            continue
        cls = classes.get(sid, "unknown")
        if sid in duplicate_ids:
            spec = (COMPONENT_KIND_DUPLICATE, CONFIDENCE_DETERMINISTIC, ["duplicated_extraction"])
        elif sid in skip_ids:
            spec = (COMPONENT_KIND_SKIP, CONFIDENCE_DETERMINISTIC, ["skip_explicitly"])
        elif cls == "page_number":
            spec = (COMPONENT_KIND_PAGE_NUMBER, CONFIDENCE_DETERMINISTIC, ["page_number"])
        elif cls in HEADER_FOOTER_CLASSES:
            spec = (COMPONENT_KIND_HEADER_FOOTER, CONFIDENCE_DETERMINISTIC, [cls])
        elif cls == "reference":
            spec = (COMPONENT_KIND_REFERENCE, CONFIDENCE_INFERRED, ["reference"])
        elif cls in NORMAL_TRANSLATED_CLASSES:
            spec = (COMPONENT_KIND_TRANSLATED_TEXT, CONFIDENCE_INFERRED, [cls])
        elif cls in VISUAL_CLASSES:
            spec = (COMPONENT_KIND_VISUAL, CONFIDENCE_CONSERVATIVE, [cls, "visual_classification"])
        elif is_trivial_keep(normalize_text(block.get("text", ""))):
            spec = (COMPONENT_KIND_SKIP, CONFIDENCE_DETERMINISTIC, ["trivial_block"])
        else:
            spec = (COMPONENT_KIND_UNKNOWN, CONFIDENCE_CONSERVATIVE, [cls, "unknown_preserve"])
        components.append(_make_component(page_num, idx, spec[0], [sid], block_by_id, confidence=spec[1], reason_codes=spec[2]))
        idx += 1
        assigned.add(sid)
    return components


def validate_render_layer_exclusivity(plan, components: list[PageComponent]) -> OwnershipValidationResult:
    from render_plan import bbox_significantly_overlaps_protected

    issues: list[OwnershipIssue] = []

    def add(code, message, source_ids=(), component_ids=(), bboxes=()):
        issues.append(OwnershipIssue(code, "error", plan.page_num, message, list(source_ids), list(component_ids), list(bboxes)))

    image_items = [i for i in plan.items if i.kind == "original_image_clip"]
    text_items = [i for i in plan.items if i.kind in TEXT_RENDER_KINDS]
    image_ids = {s for i in image_items for s in i.source_ids}
    text_ids = {s for i in text_items for s in i.source_ids}
    owners_by_source = components_by_source_id(components)

    for sid in sorted(image_ids & text_ids):
        if not _split_render_items_match_components(sid, image_items, text_items, owners_by_source.get(sid, [])):
            add("source_rendered_as_image_and_text", f"source block {sid} is rendered by both image and text layers", source_ids=[sid])

    visual_comps = [c for c in components if c.component_kind == COMPONENT_KIND_VISUAL]
    translated_comps = [c for c in components if c.component_kind == COMPONENT_KIND_TRANSLATED_TEXT]
    comp_by_id = {c.component_id: c for c in components}
    visual_boxes_by_cid: dict[str, list[tuple[float, float, float, float]]] = defaultdict(list)
    for img in image_items:
        if img.component_id:
            visual_boxes_by_cid[img.component_id].append(img.bbox)
        img_comp = comp_by_id.get(img.component_id)
        if img_comp is None or img_comp.component_kind != COMPONENT_KIND_VISUAL:
            continue
        for tcomp in translated_comps:
            if not (set(tcomp.source_ids) & text_ids) or _allowed_visual_text_split(img_comp, tcomp):
                continue
            captured = max(0.0, bbox_overlap_area(img.bbox, tcomp.source_bbox) - bbox_overlap_area(img_comp.source_bbox, tcomp.source_bbox))
            if captured > bbox_area(tcomp.source_bbox) * 0.02:
                add("visual_clip_overcaptures_translated_component",
                    f"visual component {img.component_id} captures translated component {tcomp.component_id}",
                    source_ids=tcomp.source_ids, component_ids=[img.component_id, tcomp.component_id], bboxes=[img.bbox, tcomp.source_bbox])

    for titem in text_items:
        for vcomp in visual_comps:
            if vcomp.component_id == titem.component_id:
                continue
            for vbox in visual_boxes_by_cid.get(vcomp.component_id) or [vcomp.clip_bbox or vcomp.source_bbox]:
                if bbox_significantly_overlaps_protected(titem.bbox, vbox):
                    add("text_over_visual_component", f"text item overlaps unrelated visual component {vcomp.component_id}",
                        source_ids=titem.source_ids, component_ids=[titem.component_id, vcomp.component_id], bboxes=[titem.bbox, vbox])
                    break
    return OwnershipValidationResult(issues=issues)
