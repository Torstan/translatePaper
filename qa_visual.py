import json
import sys
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

from PIL import Image

from classify import NORMAL_TRANSLATED_CLASSES, source_requires_chinese_translation
from geometry import (
    bbox_area, bbox_contains, bbox_overlap_area, bbox_overlap_height, bbox_overlap_width,
    bbox_union, block_bbox, clamped_expanded_bbox, page_to_pixel_crop_box, subtract_bbox,
)
from layout import BODY_FLOW_VISIBLE_GAP_WARN_PT, document_style_hierarchy_errors, text_item_style_issues
from regions import dark_pixel_bbox
from render_plan import (
    TEXT_RENDER_KINDS, PageRenderPlan, ledger_classifications, load_render_plan_artifact,
    overlapping_protected_items, text_boxes_significantly_overlap,
)


TOOL_ROOT = Path(__file__).resolve().parent
VENDOR_ROOT = TOOL_ROOT / "vendor"

SEVERITY_ORDER = {
    "info": 0,
    "warning": 1,
    "error": 2,
}

BODY_FLOW_TEXT_BARRIER_STYLES = {"title", "heading", "subheading"}
MIN_BODY_FLOW_BARRIER_HEIGHT = 6.0


@dataclass(frozen=True)
class DarkPixelAnalysis:
    image_path: str
    bbox: tuple[float, float, float, float]
    crop_box: tuple[int, int, int, int]
    dark_pixel_count: int
    total_pixel_count: int

    @property
    def is_blank(self) -> bool:
        return self.dark_pixel_count <= 0


@dataclass(frozen=True)
class VisualQaIssue:
    category: str
    severity: str
    page_num: int
    message: str
    source_ids: list[str] = field(default_factory=list)
    bbox: tuple[float, float, float, float] | None = None
    render_kind: str = ""
    artifact_paths: Mapping[str, str] = field(default_factory=dict)


OWNERSHIP_ISSUE_CATEGORY_BY_CODE = {
    "duplicate_owner": "duplicate_ownership",
    "source_rendered_as_image_and_text": "duplicate_ownership",
    "text_over_visual": "text_over_visual",
    "text_over_visual_component": "text_over_visual",
    "visual_overcapture": "visual_overcapture",
    "visual_clip_overcaptures_translated_component": "visual_overcapture",
    "visual_clip_undercaptures_source": "visual_undercapture",
    "visual_clip_undercaptures_owned_block": "visual_undercapture",
    "missing_owner": "missing_ownership",
    "invalid_owner": "invalid_ownership",
    "invalid_component_kind": "invalid_ownership",
    "invalid_confidence": "invalid_ownership",
    "ownership_violation": "ownership_violation",
}


@dataclass(frozen=True)
class VisualQaReport:
    json_path: Path
    markdown_path: Path
    issue_count: int
    error_count: int
    warning_count: int


def load_fitz():
    if str(VENDOR_ROOT) not in sys.path:
        sys.path.insert(0, str(VENDOR_ROOT))
    try:
        import fitz
    except ImportError as exc:
        raise SystemExit(
            "PyMuPDF is required for visual QA. Install with: python3 -m pip install --target vendor pymupdf"
        ) from exc
    return fitz


def load_page_image(path: str | Path, mode: str = "RGB") -> Image.Image:
    """Read the page into an independent image owned by the caller."""
    with Image.open(path) as image:
        return image.convert(mode)


def _grayscale_source(path, grayscale):
    """Borrow a caller's decoded page or open a grayscale image for this check."""
    return nullcontext(grayscale) if grayscale is not None else load_page_image(path, mode="L")


def analyze_dark_pixels(
    image_path: str | Path,
    bbox,
    page_size,
    *,
    darkness_threshold: int = 245,
    grayscale: Image.Image | None = None,
) -> DarkPixelAnalysis:
    """Count dark pixels in a page-coordinate crop. An optional decoded L image is borrowed."""
    with _grayscale_source(image_path, grayscale) as image:
        crop_box = page_to_pixel_crop_box(image.size, bbox, page_size)
        total = dark = 0
        if crop_box[2] > crop_box[0] and crop_box[3] > crop_box[1]:
            crop = image.crop(crop_box)
            total = crop.width * crop.height
            dark = sum(count for value, count in enumerate(crop.histogram()) if value < darkness_threshold)
    return DarkPixelAnalysis(str(image_path), _bbox_tuple(bbox), crop_box, dark, total)


def _bbox_tuple(bbox) -> tuple[float, float, float, float]:
    return tuple(float(value) for value in bbox)


def _ledger_by_block_id(plan) -> dict[str, object]:
    return {str(entry.block_id): entry for entry in plan.ledger}


def _has_component_ownership_metadata(plan) -> bool:
    return any(
        str(entry.component_kind or "")
        for entry in plan.coverage
    )


def _classification_for_item(item, classifications_by_id: Mapping[str, str]) -> str:
    for source_id in item.source_ids:
        classification = classifications_by_id.get(source_id)
        if classification:
            return classification
    return ""


def _block_bbox(block) -> tuple[float, float, float, float]:
    if "bbox" in block:
        return _bbox_tuple(block["bbox"])
    return _bbox_tuple(block_bbox(block))


def _body_source_block_overcaptured(block_bbox, clip_bbox) -> bool:
    area = bbox_area(block_bbox)
    return area > 0 and bbox_overlap_area(block_bbox, clip_bbox) >= area * 0.35


def _visual_source_block_undercaptured(block_bbox, clip_bbox) -> bool:
    area = bbox_area(block_bbox)
    if area <= 0 or bbox_contains(block_bbox, clip_bbox, tolerance=1.5):
        return False
    return bbox_overlap_area(block_bbox, clip_bbox) < area * 0.98


def _clip_union_for_source_ids(items) -> dict[str, tuple[float, float, float, float]]:
    boxes_by_id: dict[str, list[tuple[float, float, float, float]]] = {}
    for item in items:
        if item.kind != "original_image_clip":
            continue
        bbox = _bbox_tuple(item.bbox)
        for source_id in item.source_ids:
            boxes_by_id.setdefault(source_id, []).append(bbox)
    return {source_id: bbox_union(boxes) for source_id, boxes in boxes_by_id.items()}


def _translated_block_explains_dark_excess(dark_bbox, clip_bbox, blocks_by_id, ledger_by_id, source_ids) -> bool:
    excess_boxes = _dark_excess_boxes(dark_bbox, clip_bbox)
    if not excess_boxes:
        return False
    for excess in excess_boxes:
        for block_id, block in blocks_by_id.items():
            if block_id in source_ids:
                continue
            entry = ledger_by_id.get(block_id)
            if entry is None or entry.classification not in NORMAL_TRANSLATED_CLASSES:
                continue
            if not source_requires_chinese_translation(str(block.get("text", ""))):
                continue
            block_box = _block_bbox(block)
            if bbox_overlap_area(excess, block_box) > 0:
                break
        else:
            return False
    return True


def _dedupe_protected_regions(regions: list[dict]) -> list[dict]:
    by_bbox = {}
    for region in regions:
        key = tuple(round(value, 3) for value in region["bbox"])
        if key not in by_bbox:
            by_bbox[key] = {
                "bbox": region["bbox"],
                "source_ids": list(region["source_ids"]),
            }
            continue
        source_ids = set(by_bbox[key]["source_ids"])
        source_ids.update(region["source_ids"])
        by_bbox[key]["source_ids"] = sorted(source_ids)
    return list(by_bbox.values())


def _ownership_issue_to_visual_issue(plan, issue) -> VisualQaIssue:
    issue_code = str(issue.issue_code)
    category = OWNERSHIP_ISSUE_CATEGORY_BY_CODE.get(issue_code, issue_code or "ownership_violation")
    source_ids = [str(source_id) for source_id in issue.source_ids]
    bboxes = issue.bboxes or []
    bbox = None
    if bboxes:
        bbox = _bbox_tuple(bboxes[0])
    component_ids = [str(component_id) for component_id in issue.component_ids]
    artifact_paths = {}
    if component_ids:
        artifact_paths["component_ids"] = ",".join(sorted(component_ids))
    severity = str(issue.severity)
    message = str(issue.message)
    if issue_code and issue_code not in message:
        message = f"{issue_code}: {message}"
    return VisualQaIssue(
        category=category,
        severity=severity,
        page_num=plan.page_num,
        message=message,
        source_ids=source_ids,
        bbox=bbox,
        render_kind="ownership",
        artifact_paths=artifact_paths,
    )


def detect_ownership_issues(plan: PageRenderPlan) -> list[VisualQaIssue]:
    return [_ownership_issue_to_visual_issue(plan, issue) for issue in plan.ownership_validation.issues]


def detect_blank_image_clips(
    plan: PageRenderPlan,
    source_image_path: str | Path,
    page_size,
    *,
    darkness_threshold: int = 245,
    grayscale: Image.Image | None = None,
) -> list[VisualQaIssue]:
    """Report empty source crops. An optional decoded L image is borrowed for all clips."""
    if not plan.protected_boxes:
        return []
    page_num = plan.page_num
    issues = []
    with _grayscale_source(source_image_path, grayscale) as grayscale:
        for item in plan.items:
            if item.kind != "original_image_clip":
                continue
            bbox = tuple(float(value) for value in item.bbox)
            analysis = analyze_dark_pixels(
                source_image_path,
                bbox,
                page_size,
                darkness_threshold=darkness_threshold,
                grayscale=grayscale,
            )
            if not analysis.is_blank:
                continue
            source_ids = [str(source_id) for source_id in item.source_ids]
            issues.append(
                VisualQaIssue(
                    category="blank_clip",
                    severity="error",
                    page_num=page_num,
                    message="blank source image clip",
                    source_ids=source_ids,
                    bbox=bbox,
                    render_kind="original_image_clip",
                    artifact_paths={"source_png": str(source_image_path)},
                )
            )
    return issues


def _dark_bbox_exceeds_clip_edge(dark_bbox, clip_bbox, tolerance: float) -> bool:
    return (
        dark_bbox[0] <= clip_bbox[0] - tolerance
        or dark_bbox[1] <= clip_bbox[1] - tolerance
        or dark_bbox[2] >= clip_bbox[2] + tolerance
        or dark_bbox[3] >= clip_bbox[3] + tolerance
    )


def _dark_excess_boxes(dark_bbox, clip_bbox) -> list[tuple[float, float, float, float]]:
    excess_boxes = []
    if dark_bbox[0] < clip_bbox[0]:
        excess_boxes.append((dark_bbox[0], dark_bbox[1], min(clip_bbox[0], dark_bbox[2]), dark_bbox[3]))
    if dark_bbox[1] < clip_bbox[1]:
        excess_boxes.append((dark_bbox[0], dark_bbox[1], dark_bbox[2], min(clip_bbox[1], dark_bbox[3])))
    if dark_bbox[2] > clip_bbox[2]:
        excess_boxes.append((max(clip_bbox[2], dark_bbox[0]), dark_bbox[1], dark_bbox[2], dark_bbox[3]))
    if dark_bbox[3] > clip_bbox[3]:
        excess_boxes.append((dark_bbox[0], max(clip_bbox[3], dark_bbox[1]), dark_bbox[2], dark_bbox[3]))
    return [box for box in excess_boxes if bbox_area(box) > 0]


COMPONENT_CLIP_MINOR_EDGE_BLEED_PT = 2.5


def _excess_box_max_outside_clip(excess_box, clip_bbox) -> float:
    return max(
        max(0.0, clip_bbox[0] - excess_box[0]),
        max(0.0, excess_box[2] - clip_bbox[2]),
        max(0.0, clip_bbox[1] - excess_box[1]),
        max(0.0, excess_box[3] - clip_bbox[3]),
    )


def _excess_box_falls_between_sibling_gap(excess_box, clip_bbox, siblings) -> bool:
    for sibling in siblings:
        if sibling[0] >= clip_bbox[2] and excess_box[2] > clip_bbox[2] and excess_box[0] < sibling[0]:
            gap = sibling[0] - clip_bbox[2]
            if gap > COMPONENT_CLIP_MINOR_EDGE_BLEED_PT and bbox_overlap_height(excess_box, sibling) > 0:
                return True
        if sibling[2] <= clip_bbox[0] and excess_box[0] < clip_bbox[0] and excess_box[2] > sibling[2]:
            gap = clip_bbox[0] - sibling[2]
            if gap > COMPONENT_CLIP_MINOR_EDGE_BLEED_PT and bbox_overlap_height(excess_box, sibling) > 0:
                return True
        if sibling[1] >= clip_bbox[3] and excess_box[3] > clip_bbox[3] and excess_box[1] < sibling[1]:
            gap = sibling[1] - clip_bbox[3]
            if gap > COMPONENT_CLIP_MINOR_EDGE_BLEED_PT and bbox_overlap_width(excess_box, sibling) > 0:
                return True
        if sibling[3] <= clip_bbox[1] and excess_box[1] < clip_bbox[1] and excess_box[3] > sibling[3]:
            gap = clip_bbox[1] - sibling[3]
            if gap > COMPONENT_CLIP_MINOR_EDGE_BLEED_PT and bbox_overlap_width(excess_box, sibling) > 0:
                return True
    return False


def _split_regions_explain_dark_excess(
    dark_bbox,
    clip_bbox,
    item,
    item_index: int,
    items,
    blocks_by_id,
    ledger_by_id,
    source_ids,
) -> bool:
    if not str(item.component_id or ""):
        return False
    excess_boxes = _dark_excess_boxes(dark_bbox, clip_bbox)
    if not excess_boxes:
        return False
    sibling_boxes = [
        _bbox_tuple(candidate.bbox)
        for index, candidate in enumerate(items)
        if index != item_index
        and candidate.kind == "original_image_clip"
        and _image_clip_items_are_siblings(item, candidate)
    ]
    explanation_boxes = list(sibling_boxes)
    for block_id, block in blocks_by_id.items():
        if block_id in source_ids:
            continue
        entry = ledger_by_id.get(block_id)
        if entry is None or entry.classification not in NORMAL_TRANSLATED_CLASSES:
            continue
        if not source_requires_chinese_translation(str(block.get("text", ""))):
            continue
        explanation_boxes.append(_block_bbox(block))
    if not explanation_boxes:
        return False
    for box in excess_boxes:
        area = bbox_area(box)
        covered_area = sum(bbox_overlap_area(box, explanation) for explanation in explanation_boxes)
        if covered_area >= area * 0.85:
            continue
        if (
            _excess_box_max_outside_clip(box, clip_bbox) <= COMPONENT_CLIP_MINOR_EDGE_BLEED_PT
            and not _excess_box_falls_between_sibling_gap(box, clip_bbox, sibling_boxes)
        ):
            continue
        return False
    return True


def _image_clip_items_are_siblings(left, right) -> bool:
    left_component_id = str(left.component_id or "")
    right_component_id = str(right.component_id or "")
    if left_component_id and left_component_id == right_component_id:
        return True

    left_source_ids = set(left.source_ids)
    right_source_ids = set(right.source_ids)
    if not left_source_ids or not right_source_ids:
        return False
    if left_source_ids == right_source_ids:
        return True
    overlap = len(left_source_ids & right_source_ids)
    return overlap > 0 and overlap / min(len(left_source_ids), len(right_source_ids)) >= 0.5


def _planned_image_clips_explain_dark_excess(
    dark_bbox, clip_bbox, item_index: int, items, *, grayscale, page_size, darkness_threshold,
) -> bool:
    excess_boxes = _dark_excess_boxes(dark_bbox, clip_bbox)
    if not excess_boxes:
        return False

    other_clip_boxes = [
        _bbox_tuple(item.bbox)
        for index, item in enumerate(items)
        if index != item_index
        and item.kind == "original_image_clip"
    ]
    if not other_clip_boxes:
        return False
    # Subtract actual planned image coverage, not its enclosing rectangle. A bounding
    # dark box can contain white corners; only actual dark pixels in gaps fail.
    remaining = excess_boxes
    for other_clip in other_clip_boxes:
        remaining = [piece for box in remaining for piece in subtract_bbox(box, other_clip)]
    return all(dark_pixel_bbox(grayscale, box, page_size,
                               darkness_threshold=darkness_threshold) is None for box in remaining)


def detect_image_clip_boundary_issues(
    plan: PageRenderPlan,
    source_image_path: str | Path,
    page_size,
    *,
    source_blocks=None,
    search_margin: float = 2.0,
    edge_tolerance: float = 1.0,
    darkness_threshold: int = 245,
    grayscale: Image.Image | None = None,
) -> list[VisualQaIssue]:
    """Check clip boundaries and ownership using one decoded L image for the page."""
    if not plan.protected_boxes:
        return []
    page_num = plan.page_num
    issues = []
    items = plan.items
    ledger_by_id = _ledger_by_block_id(plan)
    blocks_by_id = {str(block["id"]): block for block in (source_blocks or [])}
    ownership_aware = _has_component_ownership_metadata(plan)

    def body_source_requires_translation(block_id: str) -> bool:
        block = blocks_by_id.get(block_id)
        if block is None:
            return True
        return source_requires_chinese_translation(str(block.get("text", "")))

    body_block_ids = {
        block_id
        for block_id, entry in ledger_by_id.items()
        if entry.classification == "body"
        and body_source_requires_translation(block_id)
        and (
            str(entry.component_kind or "") == "translated_text"
            if ownership_aware
            else True
        )
    }
    visual_ledger_ids = {
        block_id
        for block_id, entry in ledger_by_id.items()
        if str(entry.component_kind or "") == "visual"
        and str(entry.render_kind or "") == "original_image_clip"
    }
    clip_union_by_source_id = _clip_union_for_source_ids(items)
    with _grayscale_source(source_image_path, grayscale) as grayscale:
        for item_index, item in enumerate(items):
            if item.kind != "original_image_clip":
                continue
            clip_bbox = _bbox_tuple(item.bbox)
            search_bbox = clamped_expanded_bbox(clip_bbox, page_size, search_margin, search_margin)
            dark_bbox = dark_pixel_bbox(
                grayscale,
                search_bbox,
                page_size,
                darkness_threshold=darkness_threshold,
            )
            source_ids = item.source_ids
            if dark_bbox is not None and _dark_bbox_exceeds_clip_edge(dark_bbox, clip_bbox, edge_tolerance):
                if not _planned_image_clips_explain_dark_excess(
                    dark_bbox,
                    clip_bbox,
                    item_index,
                    items,
                    grayscale=grayscale,
                    page_size=page_size,
                    darkness_threshold=darkness_threshold,
                ) and not _split_regions_explain_dark_excess(
                    dark_bbox,
                    clip_bbox,
                    item,
                    item_index,
                    items,
                    blocks_by_id,
                    ledger_by_id,
                    set(source_ids),
                ) and not _translated_block_explains_dark_excess(
                    dark_bbox,
                    clip_bbox,
                    blocks_by_id,
                    ledger_by_id,
                    set(source_ids),
                ):
                    issues.append(
                        VisualQaIssue(
                            category="clipped_content",
                            severity="error",
                            page_num=page_num,
                            message="dark source content touches image clip boundary",
                            source_ids=source_ids,
                            bbox=clip_bbox,
                            render_kind="original_image_clip",
                            artifact_paths={"source_png": str(source_image_path)},
                        )
                    )

            for source_id in sorted(set(source_ids) & visual_ledger_ids):
                block = blocks_by_id.get(source_id)
                if block is None:
                    continue
                undercapture_bbox = _block_bbox(block)
                source_clip_bbox = clip_union_by_source_id.get(source_id, clip_bbox)
                if not _visual_source_block_undercaptured(undercapture_bbox, source_clip_bbox):
                    continue
                issues.append(
                    VisualQaIssue(
                        category="visual_undercapture",
                        severity="error",
                        page_num=page_num,
                        message="image clip does not cover visual-owned source block",
                        source_ids=[source_id],
                        bbox=undercapture_bbox,
                        render_kind="original_image_clip",
                        artifact_paths={"source_png": str(source_image_path)},
                    )
                )

            for source_id in sorted(body_block_ids):
                block = blocks_by_id.get(source_id)
                if block is None:
                    if source_id not in source_ids:
                        continue
                    overcapture_bbox = clip_bbox
                else:
                    overcapture_bbox = _block_bbox(block)
                    if not _body_source_block_overcaptured(overcapture_bbox, clip_bbox):
                        continue
                issues.append(
                    VisualQaIssue(
                        category="region_overcapture",
                        severity="error",
                        page_num=page_num,
                        message="image clip captures translated-body source block",
                        source_ids=[source_id],
                        bbox=overcapture_bbox,
                        render_kind="original_image_clip",
                        artifact_paths={"source_png": str(source_image_path)},
                    )
                )
    return issues


def detect_geometry_issues(
    plan: PageRenderPlan,
    page_size,
    *,
    page_tolerance: float = 6.0,
) -> list[VisualQaIssue]:
    page_num = plan.page_num
    width, height = page_size
    issues = []
    items = plan.items
    protected_items = [
        item
        for item in items
        if item.kind == "original_image_clip"
    ]
    text_items = [
        item
        for item in items
        if item.kind in TEXT_RENDER_KINDS
        and bbox_area(_bbox_tuple(item.bbox)) > 0
    ]

    for item in items:
        bbox = _bbox_tuple(item.bbox)
        if (
            bbox[0] < -page_tolerance
            or bbox[1] < -page_tolerance
            or bbox[2] > width + page_tolerance
            or bbox[3] > height + page_tolerance
        ):
            issues.append(
                VisualQaIssue(
                    category="page_bounds",
                    severity="error",
                    page_num=page_num,
                    message="render item outside page bounds",
                    source_ids=item.source_ids,
                    bbox=bbox,
                    render_kind=str(item.kind),
                )
            )

    for item in text_items:
        item_bbox = _bbox_tuple(item.bbox)
        regions = [{"bbox": image.bbox, "source_ids": image.source_ids}
                   for image in overlapping_protected_items(item, protected_items, plan.components)]
        for protected_region in _dedupe_protected_regions(regions):
            protected_source_ids = protected_region["source_ids"]
            issues.append(
                VisualQaIssue(
                    category="text_protected_overlap",
                    severity="error",
                    page_num=page_num,
                    message="text overlaps protected region",
                    source_ids=item.source_ids,
                    bbox=item_bbox,
                    render_kind=str(item.kind),
                    artifact_paths={
                        "protected_source_ids": ",".join(protected_source_ids)
                    },
                )
            )

    for left_idx, left in enumerate(text_items):
        left_bbox = _bbox_tuple(left.bbox)
        for right in text_items[left_idx + 1 :]:
            left_ids = left.source_ids
            right_ids = right.source_ids
            right_bbox = _bbox_tuple(right.bbox)
            if not text_boxes_significantly_overlap(left_bbox, right_bbox):
                continue
            issues.append(
                VisualQaIssue(
                    category="text_overlap",
                    severity="error",
                    page_num=page_num,
                    message="text overlaps unrelated text",
                    source_ids=left_ids + right_ids,
                    bbox=bbox_union((left_bbox, right_bbox)),
                    render_kind="text",
                )
            )
    return issues


def detect_style_issues(plan: PageRenderPlan, *, font_tolerance: float = 0.01) -> list[VisualQaIssue]:
    page_num = plan.page_num
    issues = [
        VisualQaIssue(category="style_hierarchy", severity="error", page_num=page_num, message=message)
        for message in document_style_hierarchy_errors()
    ]
    classifications_by_id = ledger_classifications(plan)
    for item in plan.items:
        classifications = {
            classifications_by_id[source_id] for source_id in item.source_ids
            if source_id in classifications_by_id
        }
        for category, message in text_item_style_issues(item, classifications, font_tolerance=font_tolerance):
            issues.append(VisualQaIssue(
                category=category, severity="error", page_num=page_num,
                message=message, source_ids=item.source_ids, bbox=tuple(item.bbox), render_kind=item.kind,
            ))
    return issues


def _is_body_flow_text_item(item, classifications_by_id: Mapping[str, str]) -> bool:
    return (
        item.kind in TEXT_RENDER_KINDS
        and _classification_for_item(item, classifications_by_id) == "body"
        and str(item.style_name or "") == "body"
    )


def _same_body_flow_column(left_bbox, right_bbox) -> bool:
    overlap = bbox_overlap_width(left_bbox, right_bbox)
    min_width = min(max(0.0, left_bbox[2] - left_bbox[0]), max(0.0, right_bbox[2] - right_bbox[0]))
    return min_width > 0 and overlap >= min_width * 0.55


def _body_flow_lanes(body_items) -> list[list]:
    lanes: list[list] = []
    lane_boxes: list[tuple[float, float, float, float]] = []
    for item in sorted(
        body_items,
        key=lambda candidate: (
            _bbox_tuple(candidate.bbox)[0],
            _bbox_tuple(candidate.bbox)[1],
        ),
    ):
        item_bbox = _bbox_tuple(item.bbox)
        target_idx = None
        for lane_idx, lane_bbox in enumerate(lane_boxes):
            if _same_body_flow_column(lane_bbox, item_bbox):
                target_idx = lane_idx
                break
        if target_idx is None:
            lanes.append([item])
            lane_boxes.append(item_bbox)
            continue
        lanes[target_idx].append(item)
        lane_boxes[target_idx] = bbox_union([lane_boxes[target_idx], item_bbox])
    return [
        sorted(lane, key=lambda candidate: _bbox_tuple(candidate.bbox)[1])
        for lane in lanes
    ]


def _bbox_blocks_body_flow_gap(candidate_bbox, gap_bbox) -> bool:
    vertical_overlap = bbox_overlap_height(candidate_bbox, gap_bbox)
    return (
        vertical_overlap >= MIN_BODY_FLOW_BARRIER_HEIGHT
        and _same_body_flow_column(gap_bbox, candidate_bbox)
    )


def _item_blocks_body_flow_gap(item, left, right, gap_bbox, classifications_by_id) -> bool:
    if item is left or item is right:
        return False
    candidate_bbox = _bbox_tuple(item.bbox)
    if bbox_area(candidate_bbox) <= 0 or not _bbox_blocks_body_flow_gap(candidate_bbox, gap_bbox):
        return False
    kind = item.kind
    if kind == "original_image_clip":
        return True
    if kind in TEXT_RENDER_KINDS:
        style_name = str(item.style_name or "")
        classification = _classification_for_item(item, classifications_by_id)
        return (
            style_name in BODY_FLOW_TEXT_BARRIER_STYLES
            or classification in BODY_FLOW_TEXT_BARRIER_STYLES
        )
    return False


def _body_flow_gap_has_barrier(plan, left, right, gap_bbox, classifications_by_id) -> bool:
    return any(
        _item_blocks_body_flow_gap(item, left, right, gap_bbox, classifications_by_id)
        for item in plan.items
    )


def detect_body_flow_whitespace_issues(
    plan: PageRenderPlan,
    *,
    strict: bool = False,
    visible_gap_threshold: float = BODY_FLOW_VISIBLE_GAP_WARN_PT,
) -> list[VisualQaIssue]:
    page_num = plan.page_num
    severity = "error" if strict else "warning"
    issues = []
    classifications_by_id = ledger_classifications(plan)
    body_items = [
        item
        for item in plan.items
        if _is_body_flow_text_item(item, classifications_by_id)
    ]
    for lane in _body_flow_lanes(body_items):
        for left, right in zip(lane, lane[1:]):
            left_bbox = _bbox_tuple(left.bbox)
            right_bbox = _bbox_tuple(right.bbox)
            visible_gap = right_bbox[1] - left_bbox[3]
            if visible_gap <= visible_gap_threshold:
                continue
            gap_bbox = (
                min(left_bbox[0], right_bbox[0]),
                left_bbox[3],
                max(left_bbox[2], right_bbox[2]),
                right_bbox[1],
            )
            if _body_flow_gap_has_barrier(plan, left, right, gap_bbox, classifications_by_id):
                continue
            issues.append(
                VisualQaIssue(
                    category="body_flow_whitespace",
                    severity=severity,
                    page_num=page_num,
                    message=f"body flow gap is {visible_gap:.1f}pt",
                    source_ids=left.source_ids + right.source_ids,
                    bbox=gap_bbox,
                    render_kind="text",
                )
            )
    return issues


def render_pdf_pages_to_png(
    pdf_path: str | Path,
    output_dir: str | Path,
    page_numbers: Mapping[int, int],
    *,
    dpi: int = 150,
) -> list[Path]:
    fitz = load_fitz()
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    requested_pages = sorted(page_numbers.items())

    rendered_paths = []
    doc = fitz.open(pdf_path)
    try:
        matrix = fitz.Matrix(dpi / 72.0, dpi / 72.0)
        for page_num, output_page_num in requested_pages:
            if output_page_num < 1 or output_page_num > doc.page_count:
                raise ValueError(f"source page {page_num} maps to missing output page {output_page_num}")
            page = doc.load_page(output_page_num - 1)
            pix = page.get_pixmap(matrix=matrix, alpha=False)
            image_path = output_path / f"page-{page_num:03d}.png"
            pix.save(image_path)
            rendered_paths.append(image_path)
    finally:
        doc.close()
    return rendered_paths


def _severity_rank(severity: str) -> int:
    return SEVERITY_ORDER.get(severity, -1)


def _highest_severity(issues: list[VisualQaIssue]) -> str:
    if not issues:
        return "none"
    return max((issue.severity for issue in issues), key=_severity_rank)


def _issue_to_json(issue: VisualQaIssue) -> dict:
    return {
        "category": issue.category,
        "severity": issue.severity,
        "page_num": int(issue.page_num),
        "message": issue.message,
        "source_ids": sorted(str(source_id) for source_id in issue.source_ids),
        "bbox": None if issue.bbox is None else [float(value) for value in issue.bbox],
        "render_kind": issue.render_kind,
        "artifact_paths": {
            str(key): str(issue.artifact_paths[key])
            for key in sorted(issue.artifact_paths, key=str)
        },
    }


def _sorted_issues(issues: list[VisualQaIssue]) -> list[VisualQaIssue]:
    return sorted(
        issues,
        key=lambda issue: (
            int(issue.page_num),
            -_severity_rank(issue.severity),
            issue.category,
            issue.message,
            tuple(issue.source_ids),
        ),
    )


def visual_qa_report_payload(
    issues: list[VisualQaIssue],
    *,
    checked_pages=None,
    png_paths: Mapping[int | str, str | Path] | None = None,
    plan_artifact_paths=None,
) -> dict:
    sorted_issues = _sorted_issues(list(issues))
    normalized_pages = sorted({int(page_num) for page_num in (checked_pages or [])})
    normalized_png_paths = {
        str(int(page_num)): str(path)
        for page_num, path in sorted((png_paths or {}).items(), key=lambda item: int(item[0]))
    }
    normalized_plan_paths = sorted(str(path) for path in (plan_artifact_paths or []))
    return {
        "checked_pages": normalized_pages,
        "error_count": sum(1 for issue in sorted_issues if issue.severity == "error"),
        "highest_severity": _highest_severity(sorted_issues),
        "issue_count": len(sorted_issues),
        "issues": [_issue_to_json(issue) for issue in sorted_issues],
        "plan_artifact_paths": normalized_plan_paths,
        "rendered_png_paths": normalized_png_paths,
        "warning_count": sum(1 for issue in sorted_issues if issue.severity == "warning"),
    }


def _visual_qa_report_markdown(payload: dict) -> str:
    lines = [
        "# Visual QA Report",
        "",
        f"- issue_count: {payload['issue_count']}",
        f"- error_count: {payload['error_count']}",
        f"- warning_count: {payload['warning_count']}",
        f"- highest_severity: {payload['highest_severity']}",
        "",
    ]
    if payload["checked_pages"]:
        pages = ", ".join(str(page_num) for page_num in payload["checked_pages"])
        lines.extend(["## Checked Pages", "", pages, ""])
    if payload["rendered_png_paths"]:
        lines.extend(["## Rendered PNGs", ""])
        for page_num, path in payload["rendered_png_paths"].items():
            lines.append(f"- page {int(page_num):03d}: {path}")
        lines.append("")
    if payload["plan_artifact_paths"]:
        lines.extend(["## Plan Artifacts", ""])
        for path in payload["plan_artifact_paths"]:
            lines.append(f"- {path}")
        lines.append("")
    if payload["issues"]:
        lines.extend(["## Issues", ""])
        for issue in payload["issues"]:
            source_ids = ", ".join(issue["source_ids"]) if issue["source_ids"] else "-"
            lines.append(
                f"- page {issue['page_num']:03d} [{issue['severity']}]"
                f" {issue['category']}: {issue['message']} source_ids={source_ids}"
            )
    return "\n".join(lines).rstrip() + "\n"


def write_visual_qa_report(
    issues: list[VisualQaIssue],
    output_dir: str | Path,
    *,
    checked_pages=None,
    png_paths: Mapping[int | str, str | Path] | None = None,
    plan_artifact_paths=None,
) -> VisualQaReport:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    payload = visual_qa_report_payload(
        issues,
        checked_pages=checked_pages,
        png_paths=png_paths,
        plan_artifact_paths=plan_artifact_paths,
    )
    json_path = output_path / "visual_qa_report.json"
    markdown_path = output_path / "visual_qa_report.md"
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    markdown_path.write_text(_visual_qa_report_markdown(payload), encoding="utf-8")
    return VisualQaReport(
        json_path=json_path,
        markdown_path=markdown_path,
        issue_count=payload["issue_count"],
        error_count=payload["error_count"],
        warning_count=payload["warning_count"],
    )


def generate_visual_qa_report(
    plan_artifact_paths,
    *,
    output_dir: str | Path,
    plans: list[PageRenderPlan] | None = None,
    translated_pdf_path: str | Path | None = None,
    source_png_paths: Mapping[int | str, str | Path] | None = None,
    source_blocks_by_page: Mapping[int | str, list[dict]] | None = None,
    page_size=None,
    strict_body_flow: bool = False,
    dpi: int = 150,
) -> VisualQaReport:
    normalized_plan_paths = sorted(Path(path) for path in plan_artifact_paths)
    loaded_plans = (
        [load_render_plan_artifact(path) for path in normalized_plan_paths]
        if plans is None else list(plans)
    )
    for plan in loaded_plans:
        if plan.items and plan.page_size is None and page_size is None:
            raise ValueError(f"visual QA page {plan.page_num} requires page_size for render_items")
    checked_pages = sorted({plan.page_num for plan in loaded_plans})
    png_paths = {}
    if translated_pdf_path is not None:
        rendered_paths = render_pdf_pages_to_png(
            translated_pdf_path,
            Path(output_dir) / "rendered_png",
            {plan.page_num: int(plan.output_page_num or plan.page_num)
             for plan in loaded_plans},
            dpi=dpi,
        )
        for path in rendered_paths:
            page_num = int(path.stem.split("-")[-1])
            png_paths[page_num] = path

    report_issues = []
    normalized_source_png_paths = {
        int(page_num): Path(path)
        for page_num, path in (source_png_paths or {}).items()
    }
    normalized_source_blocks = {
        int(page_num): list(blocks)
        for page_num, blocks in (source_blocks_by_page or {}).items()
    }
    for plan in loaded_plans:
        page_num = plan.page_num
        report_issues.extend(detect_ownership_issues(plan))
        plan_page_size = plan.page_size or page_size
        if plan_page_size is None:
            continue
        report_issues.extend(detect_geometry_issues(plan, plan_page_size))
        report_issues.extend(detect_style_issues(plan))
        report_issues.extend(
            detect_body_flow_whitespace_issues(plan, strict=strict_body_flow)
        )
        source_png = normalized_source_png_paths.get(page_num)
        if source_png is None or not plan.protected_boxes:
            continue
        with load_page_image(source_png, mode="L") as grayscale:
            report_issues.extend(detect_blank_image_clips(plan, source_png, plan_page_size, grayscale=grayscale))
            report_issues.extend(detect_image_clip_boundary_issues(
                plan, source_png, plan_page_size, grayscale=grayscale,
                source_blocks=normalized_source_blocks.get(page_num, []),
            ))

    return write_visual_qa_report(
        report_issues,
        output_dir,
        checked_pages=checked_pages,
        png_paths=png_paths,
        plan_artifact_paths=normalized_plan_paths,
    )
