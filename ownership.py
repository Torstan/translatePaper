from collections import defaultdict
from dataclasses import dataclass, field

from classify import NORMAL_TRANSLATED_CLASSES, is_trivial_keep, normalize_text
from geometry import bbox_area, bbox_contains, bbox_overlap_area, bbox_overlap_height, bbox_overlap_width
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
    COMPONENT_KIND_TRANSLATED_TEXT,
    COMPONENT_KIND_VISUAL,
    COMPONENT_KIND_REFERENCE,
    COMPONENT_KIND_HEADER_FOOTER,
    COMPONENT_KIND_PAGE_NUMBER,
    COMPONENT_KIND_UNKNOWN,
    COMPONENT_KIND_DUPLICATE,
    COMPONENT_KIND_SKIP,
}
NON_DUPLICATE_COMPONENT_KINDS = COMPONENT_KINDS - {COMPONENT_KIND_DUPLICATE, COMPONENT_KIND_SKIP}

CONFIDENCE_DETERMINISTIC = "deterministic"
CONFIDENCE_INFERRED = "inferred"
CONFIDENCE_CONSERVATIVE = "conservative"
CONFIDENCE_LEVELS = {CONFIDENCE_DETERMINISTIC, CONFIDENCE_INFERRED, CONFIDENCE_CONSERVATIVE}

VISUAL_CLASSES = {"figure_region", "table_region", "formula_region", "code_region"}
HEADER_FOOTER_CLASSES = {"header_footer", "journal_footer"}
TEXT_RENDER_KINDS = {"translated_text", "original_selectable_text"}
IMAGE_RENDER_KINDS = {"original_image_clip"}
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


def bbox_to_json(bbox) -> list[float]:
    return [round(float(value), 3) for value in bbox]


def block_bbox(block) -> tuple[float, float, float, float]:
    return (
        float(block.get("xMin", 0.0)),
        float(block.get("yMin", 0.0)),
        float(block.get("xMax", 0.0)),
        float(block.get("yMax", 0.0)),
    )


def bbox_union(boxes) -> tuple[float, float, float, float]:
    normalized = [tuple(float(value) for value in box) for box in boxes if box is not None]
    return bounding_box_union(normalized) if normalized else (0.0, 0.0, 0.0, 0.0)


def bboxes_are_same_visual_cluster(left, right) -> bool:
    horizontal = bbox_overlap_width(left, right)
    if horizontal <= 0:
        return False
    min_width = max(1.0, min(float(left[2]) - float(left[0]), float(right[2]) - float(right[0])))
    if horizontal < min_width * 0.45:
        return False
    if bbox_overlap_height(left, right) > 0:
        return True
    vertical_gap = max(float(right[1]) - float(left[3]), float(left[1]) - float(right[3]))
    return 0 <= vertical_gap <= 10.0


def page_component_to_json(component: PageComponent) -> dict:
    return {
        "clip_bbox": None if component.clip_bbox is None else bbox_to_json(component.clip_bbox),
        "component_id": component.component_id,
        "component_kind": component.component_kind,
        "confidence": component.confidence,
        "parent_component_id": component.parent_component_id,
        "reason_codes": sorted(str(code) for code in component.reason_codes),
        "source_bbox": bbox_to_json(component.source_bbox),
        "source_ids": sorted(str(source_id) for source_id in component.source_ids),
    }


def ownership_issue_to_json(issue: OwnershipIssue) -> dict:
    return {
        "bboxes": [bbox_to_json(box) for box in issue.bboxes],
        "component_ids": sorted(str(component_id) for component_id in issue.component_ids),
        "issue_code": issue.issue_code,
        "message": issue.message,
        "page_num": int(issue.page_num),
        "severity": issue.severity,
        "source_ids": sorted(str(source_id) for source_id in issue.source_ids),
    }


def ownership_validation_to_json(result: OwnershipValidationResult | list[OwnershipIssue]) -> dict:
    issues = result.issues if isinstance(result, OwnershipValidationResult) else list(result)
    return {"ok": not issues, "issues": [ownership_issue_to_json(issue) for issue in issues]}


def components_to_json(components: list[PageComponent]) -> list[dict]:
    return [page_component_to_json(component) for component in sorted(components, key=lambda item: item.component_id)]


def ownership_ledger_to_json(page_number: int, components: list[PageComponent]) -> list[dict]:
    """Derive the export from current components so ownership cannot become stale."""
    entries = [
        {
            "component_id": component.component_id,
            "component_kind": component.component_kind,
            "confidence": component.confidence,
            "page_number": int(page_number),
            "reason_codes": sorted(str(code) for code in component.reason_codes),
            "source_id": source_id,
        }
        for component in components
        for source_id in set(component.source_ids)
    ]
    return sorted(entries, key=lambda entry: (entry["source_id"], entry["component_id"]))


def component_by_source_id(components: list[PageComponent]) -> dict[str, PageComponent]:
    result = {}
    for component in components:
        for source_id in component.source_ids:
            result[str(source_id)] = component
    return result


def components_by_source_id(components: list[PageComponent]) -> dict[str, list[PageComponent]]:
    result: dict[str, list[PageComponent]] = defaultdict(list)
    for component in components:
        for source_id in component.source_ids:
            result[str(source_id)].append(component)
    return dict(result)


def validate_ownership(page_num: int, blocks, components: list[PageComponent]) -> OwnershipValidationResult:
    issues: list[OwnershipIssue] = []
    block_by_id = {str(block["id"]): block for block in blocks if not is_trivial_keep(normalize_text(block.get("text", "")))}
    non_duplicate_owners: dict[str, list[PageComponent]] = defaultdict(list)
    explicit_owners: dict[str, list[PageComponent]] = defaultdict(list)

    for component in components:
        if component.component_kind not in COMPONENT_KINDS:
            issues.append(
                OwnershipIssue(
                    issue_code="invalid_component_kind",
                    severity="error",
                    page_num=page_num,
                    message=f"component {component.component_id} has invalid kind {component.component_kind}",
                    component_ids=[component.component_id],
                    bboxes=[component.source_bbox],
                )
            )
            continue
        if component.confidence not in CONFIDENCE_LEVELS:
            issues.append(
                OwnershipIssue(
                    issue_code="invalid_confidence",
                    severity="error",
                    page_num=page_num,
                    message=f"component {component.component_id} has invalid confidence {component.confidence}",
                    component_ids=[component.component_id],
                    bboxes=[component.source_bbox],
                )
            )
        for source_id in sorted(set(str(source_id) for source_id in component.source_ids)):
            explicit_owners[source_id].append(component)
            if component.component_kind in NON_DUPLICATE_COMPONENT_KINDS:
                non_duplicate_owners[source_id].append(component)
        if component.component_kind == COMPONENT_KIND_VISUAL and component.clip_bbox is not None:
            if not bbox_contains(component.source_bbox, component.clip_bbox, tolerance=VISUAL_CONTAINMENT_TOLERANCE):
                issues.append(
                    OwnershipIssue(
                        issue_code="visual_clip_undercaptures_source",
                        severity="warning",
                        page_num=page_num,
                        message=f"visual component {component.component_id} clip does not cover its source bbox",
                        source_ids=sorted(str(source_id) for source_id in component.source_ids),
                        component_ids=[component.component_id],
                        bboxes=[component.clip_bbox, component.source_bbox],
                    )
                )
            if REASON_MIXED_VISUAL_BODY_SPLIT not in component.reason_codes:
                for source_id in sorted(set(str(source_id) for source_id in component.source_ids)):
                    block = block_by_id.get(source_id)
                    if block is None:
                        continue
                    owned_block_bbox = block_bbox(block)
                    if bbox_contains(owned_block_bbox, component.clip_bbox, tolerance=VISUAL_CONTAINMENT_TOLERANCE):
                        continue
                    issues.append(
                        OwnershipIssue(
                            issue_code="visual_clip_undercaptures_owned_block",
                            severity="warning",
                            page_num=page_num,
                            message=f"visual component {component.component_id} clip does not cover owned block {source_id}",
                            source_ids=[source_id],
                            component_ids=[component.component_id],
                            bboxes=[component.clip_bbox, owned_block_bbox],
                        )
                    )

    for source_id, block in sorted(block_by_id.items()):
        if not explicit_owners.get(source_id):
            issues.append(
                OwnershipIssue(
                    issue_code="missing_owner",
                    severity="error",
                    page_num=page_num,
                    message=f"source block {source_id} has no component owner",
                    source_ids=[source_id],
                    bboxes=[block_bbox(block)],
                )
            )
            continue
        owner_components = non_duplicate_owners.get(source_id, [])
        if len(owner_components) > 1 and _explicit_split_components(owner_components) is None:
            issues.append(
                OwnershipIssue(
                    issue_code="duplicate_owner",
                    severity="error",
                    page_num=page_num,
                    message=f"source block {source_id} has multiple non-duplicate owners",
                    source_ids=[source_id],
                    component_ids=sorted(component.component_id for component in owner_components),
                    bboxes=[block_bbox(block)],
                )
            )

    return OwnershipValidationResult(issues=issues)


def _next_component_id(page_num: int, index: int) -> str:
    return f"p{int(page_num):03d}c{int(index):04d}"


def _make_component(
    page_num: int,
    index: int,
    component_kind: str,
    source_ids: list[str],
    block_by_id: dict[str, dict],
    *,
    source_bbox=None,
    clip_bbox=None,
    confidence=CONFIDENCE_INFERRED,
    reason_codes=None,
    parent_component_id="",
) -> PageComponent:
    unique_ids = sorted({str(source_id) for source_id in source_ids if str(source_id) in block_by_id})
    owned_source_bbox = (
        bbox_union(block_bbox(block_by_id[source_id]) for source_id in unique_ids)
        if source_bbox is None
        else tuple(float(value) for value in source_bbox)
    )
    return PageComponent(
        component_id=_next_component_id(page_num, index),
        component_kind=component_kind,
        source_ids=unique_ids,
        source_bbox=owned_source_bbox,
        clip_bbox=None if clip_bbox is None else tuple(float(value) for value in clip_bbox),
        confidence=confidence,
        reason_codes=sorted(str(code) for code in (reason_codes or [])),
        parent_component_id=parent_component_id,
    )


def _explicit_split_components(components: list[PageComponent]) -> tuple[PageComponent, PageComponent] | None:
    if len(components) != 2:
        return None
    visual, text = components
    if text.component_kind == COMPONENT_KIND_VISUAL:
        visual, text = text, visual
    if visual.parent_component_id or not _allowed_visual_text_split(visual, text):
        return None
    if bbox_overlap_height(visual.source_bbox, text.source_bbox) > MIXED_SPLIT_SOURCE_BOUNDARY_TOLERANCE:
        return None
    return visual, text


def _split_render_items_match_components(source_id: str, image_items, text_items, components: list[PageComponent]) -> bool:
    split = _explicit_split_components(components)
    if split is None:
        return False
    visual_component, text_component = split
    source_image_items = [item for item in image_items if source_id in item.source_ids]
    source_text_items = [item for item in text_items if source_id in item.source_ids]
    if not source_image_items or not source_text_items:
        return False
    visual_box = visual_component.clip_bbox or visual_component.source_bbox
    for item in source_image_items:
        if item.component_id != visual_component.component_id:
            return False
        if item.component_kind != COMPONENT_KIND_VISUAL:
            return False
        if not bbox_contains(item.bbox, visual_box, tolerance=1.0):
            return False
    for item in source_text_items:
        if item.component_id != text_component.component_id:
            return False
        if item.component_kind != COMPONENT_KIND_TRANSLATED_TEXT:
            return False
        if not bbox_contains(item.bbox, text_component.source_bbox, tolerance=MIXED_SPLIT_TEXT_LAYOUT_TOLERANCE):
            return False
    return True


def _allowed_visual_text_split(visual_component: PageComponent, text_component: PageComponent) -> bool:
    if visual_component.component_kind != COMPONENT_KIND_VISUAL:
        return False
    if text_component.component_kind != COMPONENT_KIND_TRANSLATED_TEXT:
        return False
    if REASON_MIXED_VISUAL_BODY_SPLIT not in visual_component.reason_codes:
        return False
    if REASON_MIXED_VISUAL_BODY_SPLIT not in text_component.reason_codes:
        return False
    return text_component.parent_component_id == visual_component.component_id


def merge_visual_regions(regions: list[dict]) -> list[dict]:
    merged: list[dict] = []
    for region in regions:
        current = dict(region)
        current["source_ids"] = sorted({str(source_id) for source_id in current.get("source_ids", [])})
        current_bbox = current.get("source_bbox") or current.get("bbox")
        if current_bbox is not None:
            current["source_bbox"] = tuple(float(value) for value in current_bbox)
        if current.get("bbox") is not None:
            current["bbox"] = tuple(float(value) for value in current["bbox"])
        if current.get("mixed_body_bbox") is not None:
            current["mixed_body_bbox"] = tuple(float(value) for value in current["mixed_body_bbox"])
        if current.get("mixed_body_source_ids") is not None:
            current["mixed_body_source_ids"] = sorted(
                {str(source_id) for source_id in current.get("mixed_body_source_ids", [])}
            )

        merged_into_existing = False
        for existing in merged:
            existing_bbox = existing.get("source_bbox") or existing.get("bbox")
            candidate_bbox = current.get("source_bbox") or current.get("bbox")
            if existing_bbox is None or candidate_bbox is None:
                continue
            if not bboxes_are_same_visual_cluster(existing_bbox, candidate_bbox):
                continue
            existing["source_ids"] = sorted(set(existing.get("source_ids", [])) | set(current.get("source_ids", [])))
            if existing.get("mixed_body_source_ids") is not None or current.get("mixed_body_source_ids") is not None:
                existing["mixed_body_source_ids"] = sorted(
                    set(existing.get("mixed_body_source_ids", [])) | set(current.get("mixed_body_source_ids", []))
                )
            existing["source_bbox"] = bbox_union([existing_bbox, candidate_bbox])
            if existing.get("bbox") is not None or current.get("bbox") is not None:
                existing["bbox"] = bbox_union(
                    [
                        existing.get("bbox") or existing["source_bbox"],
                        current.get("bbox") or current["source_bbox"],
                    ]
                )
            if existing.get("mixed_body_bbox") is not None or current.get("mixed_body_bbox") is not None:
                body_boxes = [
                    box
                    for box in (existing.get("mixed_body_bbox"), current.get("mixed_body_bbox"))
                    if box is not None
                ]
                existing["mixed_body_bbox"] = bbox_union(body_boxes)
            merged_into_existing = True
            break
        if not merged_into_existing:
            merged.append(current)
    return merged


def build_page_components(
    page_num: int,
    blocks,
    classes: dict[str, str],
    *,
    visual_regions: list[dict],
    duplicate_ids: set[str] | None = None,
    skip_ids: set[str] | None = None,
) -> list[PageComponent]:
    visual_regions = merge_visual_regions(visual_regions)
    duplicate_ids = set(duplicate_ids or ())
    skip_ids = set(skip_ids or ())

    block_by_id = {str(block["id"]): block for block in blocks}
    assigned: set[str] = set()
    components: list[PageComponent] = []
    component_index = 1

    for region in visual_regions:
        source_ids = {str(source_id) for source_id in region.get("source_ids", []) if str(source_id) in block_by_id}
        mixed_body_source_ids = {
            str(source_id)
            for source_id in region.get("mixed_body_source_ids", [])
            if str(source_id) in block_by_id
        }
        source_ids = sorted(source_ids - duplicate_ids)
        if not source_ids:
            continue
        clip_bbox = tuple(region.get("bbox")) if region.get("bbox") else bbox_union(block_bbox(block_by_id[source_id]) for source_id in source_ids)
        source_bbox = tuple(region.get("source_bbox")) if region.get("source_bbox") else bbox_union(
            block_bbox(block_by_id[source_id]) for source_id in source_ids
        )
        visual_reason_codes = [str(region.get("kind") or "visual_region"), "visual_region"]
        if mixed_body_source_ids:
            visual_reason_codes.append(REASON_MIXED_VISUAL_BODY_SPLIT)
        visual_component = _make_component(
            page_num,
            component_index,
            COMPONENT_KIND_VISUAL,
            source_ids,
            block_by_id,
            source_bbox=source_bbox,
            clip_bbox=clip_bbox,
            confidence=CONFIDENCE_CONSERVATIVE,
            reason_codes=visual_reason_codes,
        )
        components.append(visual_component)
        component_index += 1
        if mixed_body_source_ids:
            body_bbox = tuple(region.get("mixed_body_bbox")) if region.get("mixed_body_bbox") else bbox_union(
                block_bbox(block_by_id[source_id]) for source_id in mixed_body_source_ids
            )
            components.append(
                _make_component(
                    page_num,
                    component_index,
                    COMPONENT_KIND_TRANSLATED_TEXT,
                    sorted(mixed_body_source_ids),
                    block_by_id,
                    source_bbox=body_bbox,
                    clip_bbox=None,
                    confidence=CONFIDENCE_INFERRED,
                    reason_codes=["body", REASON_MIXED_VISUAL_BODY_SPLIT],
                    parent_component_id=visual_component.component_id,
                )
            )
            component_index += 1
        assigned.update(source_ids)

    for block in blocks:
        source_id = str(block["id"])
        if source_id in assigned:
            continue
        classification = classes.get(source_id, "unknown")
        if source_id in duplicate_ids:
            component_kind = COMPONENT_KIND_DUPLICATE
            confidence = CONFIDENCE_DETERMINISTIC
            reason_codes = ["duplicated_extraction"]
        elif source_id in skip_ids:
            component_kind = COMPONENT_KIND_SKIP
            confidence = CONFIDENCE_DETERMINISTIC
            reason_codes = ["skip_explicitly"]
        elif classification == "page_number":
            component_kind = COMPONENT_KIND_PAGE_NUMBER
            confidence = CONFIDENCE_DETERMINISTIC
            reason_codes = ["page_number"]
        elif classification in HEADER_FOOTER_CLASSES:
            component_kind = COMPONENT_KIND_HEADER_FOOTER
            confidence = CONFIDENCE_DETERMINISTIC
            reason_codes = [classification]
        elif classification == "reference":
            component_kind = COMPONENT_KIND_REFERENCE
            confidence = CONFIDENCE_INFERRED
            reason_codes = ["reference"]
        elif classification in NORMAL_TRANSLATED_CLASSES:
            component_kind = COMPONENT_KIND_TRANSLATED_TEXT
            confidence = CONFIDENCE_INFERRED
            reason_codes = [classification]
        elif classification in VISUAL_CLASSES:
            component_kind = COMPONENT_KIND_VISUAL
            confidence = CONFIDENCE_CONSERVATIVE
            reason_codes = [classification, "visual_classification"]
        elif is_trivial_keep(normalize_text(block.get("text", ""))):
            component_kind = COMPONENT_KIND_SKIP
            confidence = CONFIDENCE_DETERMINISTIC
            reason_codes = ["trivial_block"]
        else:
            component_kind = COMPONENT_KIND_UNKNOWN
            confidence = CONFIDENCE_CONSERVATIVE
            reason_codes = [classification, "unknown_preserve"]

        components.append(
            _make_component(
                page_num,
                component_index,
                component_kind,
                [source_id],
                block_by_id,
                clip_bbox=None,
                confidence=confidence,
                reason_codes=reason_codes,
            )
        )
        component_index += 1
        assigned.add(source_id)

    return components


def validate_render_layer_exclusivity(
    plan,
    components: list[PageComponent],
) -> OwnershipValidationResult:
    from render_plan import bbox_significantly_overlaps_protected

    page_num = plan.page_num
    issues: list[OwnershipIssue] = []
    items = plan.items
    image_items = [item for item in items if item.kind in IMAGE_RENDER_KINDS]
    text_items = [item for item in items if item.kind in TEXT_RENDER_KINDS]
    image_ids = {source_id for item in image_items for source_id in item.source_ids}
    text_ids = {source_id for item in text_items for source_id in item.source_ids}
    owners_by_source = components_by_source_id(components)

    for source_id in sorted(image_ids & text_ids):
        if _split_render_items_match_components(
            source_id,
            image_items,
            text_items,
            owners_by_source.get(source_id, []),
        ):
            continue
        issues.append(
            OwnershipIssue(
                issue_code="source_rendered_as_image_and_text",
                severity="error",
                page_num=page_num,
                message=f"source block {source_id} is rendered by both image and text layers",
                source_ids=[source_id],
            )
        )

    visual_components = [component for component in components if component.component_kind == COMPONENT_KIND_VISUAL]
    translated_components = [component for component in components if component.component_kind == COMPONENT_KIND_TRANSLATED_TEXT]
    component_by_id = {component.component_id: component for component in components}
    visual_render_boxes_by_component_id: dict[str, list[tuple[float, float, float, float]]] = defaultdict(list)
    for image_item in image_items:
        image_component_id = image_item.component_id
        if image_component_id:
            visual_render_boxes_by_component_id[image_component_id].append(image_item.bbox)

    for image_item in image_items:
        image_component_id = image_item.component_id
        image_component = component_by_id.get(image_component_id)
        if image_component is None or image_component.component_kind != COMPONENT_KIND_VISUAL:
            continue
        image_box = image_item.bbox
        for translated_component in translated_components:
            if translated_component.component_id == image_component_id:
                continue
            if not (set(translated_component.source_ids) & text_ids):
                continue
            if _allowed_visual_text_split(image_component, translated_component):
                continue
            overlap = bbox_overlap_area(image_box, translated_component.source_bbox)
            source_overlap = bbox_overlap_area(image_component.source_bbox, translated_component.source_bbox)
            captured_beyond_visual_source = max(0.0, overlap - source_overlap)
            if captured_beyond_visual_source > bbox_area(translated_component.source_bbox) * 0.02:
                issues.append(
                    OwnershipIssue(
                        issue_code="visual_clip_overcaptures_translated_component",
                        severity="error",
                        page_num=page_num,
                        message=f"visual component {image_component_id} captures translated component {translated_component.component_id}",
                        source_ids=translated_component.source_ids,
                        component_ids=[image_component_id, translated_component.component_id],
                        bboxes=[image_box, translated_component.source_bbox],
                    )
                )

    for text_item in text_items:
        text_box = text_item.bbox
        text_component_id = text_item.component_id
        for visual_component in visual_components:
            if visual_component.component_id == text_component_id:
                continue
            visual_boxes = visual_render_boxes_by_component_id.get(visual_component.component_id) or [
                visual_component.clip_bbox or visual_component.source_bbox
            ]
            for visual_box in visual_boxes:
                if bbox_significantly_overlaps_protected(text_box, visual_box):
                    issues.append(
                        OwnershipIssue(
                            issue_code="text_over_visual_component",
                            severity="error",
                            page_num=page_num,
                            message=f"text item overlaps unrelated visual component {visual_component.component_id}",
                            source_ids=list(text_item.source_ids),
                            component_ids=[text_component_id, visual_component.component_id],
                            bboxes=[text_box, visual_box],
                        )
                    )
                    break

    return OwnershipValidationResult(issues=issues)
