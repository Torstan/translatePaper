import json
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

from PIL import Image

from classify import NORMAL_TRANSLATED_CLASSES, source_requires_chinese_translation
from geometry import (
    bbox_area, bbox_overlap_area, bbox_overlap_height, bbox_overlap_width, bbox_union, block_bbox,
    clamped_expanded_bbox, subtract_bbox,
)
from layout import (
    BODY_FLOW_VISIBLE_GAP_WARN_PT, boxes_share_column, cluster_vertical_lanes,
    load_fitz, text_item_style_issues,
)
from regions import dark_pixel_bbox
from render_plan import (
    TEXT_RENDER_KINDS, PageRenderPlan, ledger_classifications, load_render_plan_artifact,
    plan_bounds_violations, plan_protected_overlap_violations, plan_text_overlap_violations,
)


SEVERITY_ORDER = {"info": 0, "warning": 1, "error": 2}
BODY_FLOW_TEXT_BARRIER_STYLES = {"title", "heading", "subheading"}
MIN_BODY_FLOW_BARRIER_HEIGHT = 6.0
COMPONENT_CLIP_MINOR_EDGE_BLEED_PT = 2.5
OWNERSHIP_ISSUE_CATEGORY_BY_CODE = {
    "duplicate_owner": "duplicate_ownership",
    "source_rendered_as_image_and_text": "duplicate_ownership",
    "text_over_visual_component": "text_over_visual",
    "visual_clip_overcaptures_translated_component": "visual_overcapture",
    "visual_clip_undercaptures_source": "visual_undercapture",
    "visual_clip_undercaptures_owned_block": "visual_undercapture",
    "missing_owner": "missing_ownership",
    "invalid_owner": "invalid_ownership",
    "invalid_component_kind": "invalid_ownership",
    "invalid_confidence": "invalid_ownership",
}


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


@dataclass(frozen=True)
class VisualQaReport:
    json_path: Path
    markdown_path: Path
    issue_count: int
    error_count: int
    warning_count: int
    payload: dict | None = None


def _open_grayscale(path: str | Path, grayscale: Image.Image | None):
    if grayscale is not None:
        return nullcontext(grayscale)
    with Image.open(path) as image:
        return image.convert("L")


def detect_ownership_issues(plan: PageRenderPlan) -> list[VisualQaIssue]:
    return [
        VisualQaIssue(
            category=OWNERSHIP_ISSUE_CATEGORY_BY_CODE.get(str(i.issue_code), str(i.issue_code) or "ownership_violation"),
            severity=str(i.severity), page_num=plan.page_num,
            message=f"{i.issue_code}: {i.message}" if i.issue_code and str(i.issue_code) not in str(i.message) else str(i.message),
            source_ids=[str(s) for s in i.source_ids],
            bbox=tuple(float(v) for v in i.bboxes[0]) if i.bboxes else None,
            render_kind="ownership",
            artifact_paths={"component_ids": ",".join(sorted(str(c) for c in i.component_ids))} if i.component_ids else {},
        )
        for i in plan.ownership_validation.issues
    ]


def detect_blank_image_clips(
    plan: PageRenderPlan, source_image_path: str | Path, page_size, *, darkness_threshold: int = 245, grayscale: Image.Image | None = None,
) -> list[VisualQaIssue]:
    if not plan.protected_boxes:
        return []
    with _open_grayscale(source_image_path, grayscale) as img:
        return [
            VisualQaIssue("blank_clip", "error", plan.page_num, "blank source image clip",
                          [str(s) for s in item.source_ids], tuple(float(v) for v in item.bbox),
                          "original_image_clip", {"source_png": str(source_image_path)})
            for item in plan.items
            if item.kind == "original_image_clip"
            and dark_pixel_bbox(img, item.bbox, page_size, darkness_threshold=darkness_threshold) is None
        ]


def _dark_excess_is_explained(excess_boxes, clip_bbox, item, item_idx, items, translated_boxes, *, grayscale, page_size, darkness_threshold) -> bool:
    if not excess_boxes:
        return False
    other_clips = [tuple(float(v) for v in c.bbox) for idx, c in enumerate(items) if idx != item_idx and c.kind == "original_image_clip"]
    remaining = excess_boxes
    for other in other_clips:
        remaining = [piece for box in remaining for piece in subtract_bbox(box, other)]
    if other_clips and all(dark_pixel_bbox(grayscale, box, page_size, darkness_threshold=darkness_threshold) is None for box in remaining):
        return True
    source_set = set(item.source_ids)
    non_self_translated = [box for bid, box in translated_boxes if bid not in source_set]
    if item.component_id:
        siblings = [
            tuple(float(v) for v in c.bbox) for idx, c in enumerate(items)
            if idx != item_idx and c.kind == "original_image_clip" and (
                c.component_id == item.component_id
                or (source_set and set(c.source_ids) and len(source_set & set(c.source_ids)) / min(len(source_set), len(set(c.source_ids))) >= 0.5)
            )
        ]
        explanations = siblings + non_self_translated
        if explanations and all(
            sum(bbox_overlap_area(box, ex) for ex in explanations) >= bbox_area(box) * 0.85
            or (
                max(clip_bbox[0] - box[0], box[2] - clip_bbox[2], clip_bbox[1] - box[1], box[3] - clip_bbox[3], 0.0) <= COMPONENT_CLIP_MINOR_EDGE_BLEED_PT
                and not any(
                    ((sib[lo] >= clip_bbox[hi] and box[hi] > clip_bbox[hi] and box[lo] < sib[lo] and sib[lo] - clip_bbox[hi] > COMPONENT_CLIP_MINOR_EDGE_BLEED_PT)
                     or (sib[hi] <= clip_bbox[lo] and box[lo] < clip_bbox[lo] and box[hi] > sib[hi] and clip_bbox[lo] - sib[hi] > COMPONENT_CLIP_MINOR_EDGE_BLEED_PT))
                    and cross_fn(box, sib) > 0
                    for sib in siblings for lo, hi, cross_fn in ((0, 2, bbox_overlap_height), (1, 3, bbox_overlap_width))
                )
            )
            for box in excess_boxes
        ):
            return True
    return all(any(bbox_overlap_area(box, tbox) > 0 for tbox in non_self_translated) for box in excess_boxes)


def detect_image_clip_boundary_issues(
    plan: PageRenderPlan, source_image_path: str | Path, page_size, *,
    source_blocks=None, search_margin: float = 2.0, edge_tolerance: float = 1.0,
    darkness_threshold: int = 245, grayscale: Image.Image | None = None,
) -> list[VisualQaIssue]:
    """Check pixel clip boundaries using one decoded grayscale image for the page."""
    if not plan.protected_boxes:
        return []
    ledger_by_id: dict[str, list] = {}
    for entry in plan.ledger:
        ledger_by_id.setdefault(str(entry.block_id), []).append(entry)
    translated_boxes = [
        (str(blk["id"]), block_bbox(blk)) for blk in (source_blocks or [])
        if any(e.classification in NORMAL_TRANSLATED_CLASSES for e in ledger_by_id.get(str(blk["id"]), ()))
        and source_requires_chinese_translation(str(blk.get("text", "")))
    ]
    issues, src_artifact = [], {"source_png": str(source_image_path)}
    with _open_grayscale(source_image_path, grayscale) as img:
        for idx, item in enumerate(plan.items):
            if item.kind != "original_image_clip":
                continue
            clip_bbox = tuple(float(v) for v in item.bbox)
            dark_bbox = dark_pixel_bbox(
                img, clamped_expanded_bbox(clip_bbox, page_size, search_margin, search_margin),
                page_size, darkness_threshold=darkness_threshold,
            )
            if dark_bbox is not None and (
                dark_bbox[0] <= clip_bbox[0] - edge_tolerance or dark_bbox[1] <= clip_bbox[1] - edge_tolerance
                or dark_bbox[2] >= clip_bbox[2] + edge_tolerance or dark_bbox[3] >= clip_bbox[3] + edge_tolerance
            ):
                if not _dark_excess_is_explained(
                    subtract_bbox(dark_bbox, clip_bbox), clip_bbox, item, idx, plan.items, translated_boxes,
                    grayscale=img, page_size=page_size, darkness_threshold=darkness_threshold,
                ):
                    issues.append(VisualQaIssue(
                        "clipped_content", "error", plan.page_num, "dark source content touches image clip boundary",
                        item.source_ids, clip_bbox, "original_image_clip", src_artifact,
                    ))
    return issues


def detect_geometry_issues(plan: PageRenderPlan, page_size, *, page_tolerance: float = 6.0) -> list[VisualQaIssue]:
    issues = [
        VisualQaIssue("page_bounds", "error", plan.page_num, "render item outside page bounds",
                      item.source_ids, tuple(float(v) for v in item.bbox), str(item.kind))
        for item in plan_bounds_violations(plan, page_size, page_tolerance=page_tolerance)
    ]
    overlaps_by_text: dict[int, tuple[object, dict[tuple, set[str]]]] = {}
    for item, protected_item in plan_protected_overlap_violations(plan):
        if bbox_area(item.bbox) > 0:
            key = tuple(round(v, 3) for v in protected_item.bbox)
            overlaps_by_text.setdefault(id(item), (item, {}))[1].setdefault(key, set()).update(protected_item.source_ids)
    for item, by_bbox in overlaps_by_text.values():
        for sids in by_bbox.values():
            issues.append(VisualQaIssue(
                "text_protected_overlap", "error", plan.page_num, "text overlaps protected region",
                item.source_ids, tuple(float(v) for v in item.bbox), str(item.kind),
                {"protected_source_ids": ",".join(sorted(sids))},
            ))
    issues.extend(
        VisualQaIssue("text_overlap", "error", plan.page_num, "text overlaps unrelated text",
                      left.source_ids + right.source_ids, bbox_union((left.bbox, right.bbox)), "text")
        for left, right in plan_text_overlap_violations(plan)
    )
    return issues


def detect_style_issues(plan: PageRenderPlan, *, font_tolerance: float = 0.01) -> list[VisualQaIssue]:
    classes = ledger_classifications(plan)
    return [
        VisualQaIssue(category, "error", plan.page_num, msg, item.source_ids, tuple(item.bbox), item.kind)
        for item in plan.items
        for category, msg in text_item_style_issues(item, {classes[sid] for sid in item.source_ids if sid in classes}, font_tolerance=font_tolerance)
    ]


def detect_body_flow_whitespace_issues(
    plan: PageRenderPlan, *, strict: bool = False, visible_gap_threshold: float = BODY_FLOW_VISIBLE_GAP_WARN_PT,
) -> list[VisualQaIssue]:
    severity, classes = ("error" if strict else "warning"), ledger_classifications(plan)
    item_cls = lambda it: next((classes[s] for s in it.source_ids if classes.get(s)), "")
    body_items = [i for i in plan.items if i.kind in TEXT_RENDER_KINDS and item_cls(i) == "body" and (i.style_name or "") == "body"]
    issues = []
    for lane in cluster_vertical_lanes(body_items, lambda i: i.bbox, overlap_ratio=0.55):
        for left, right in zip(lane, lane[1:]):
            gap = right.bbox[1] - left.bbox[3]
            if gap <= visible_gap_threshold:
                continue
            gap_bbox = (min(left.bbox[0], right.bbox[0]), left.bbox[3], max(left.bbox[2], right.bbox[2]), right.bbox[1])
            if not any(
                item is not left and item is not right and bbox_area(item.bbox) > 0
                and bbox_overlap_height(item.bbox, gap_bbox) >= MIN_BODY_FLOW_BARRIER_HEIGHT
                and boxes_share_column(gap_bbox, item.bbox, overlap_ratio=0.55)
                and (item.kind == "original_image_clip" or (item.kind in TEXT_RENDER_KINDS and ((item.style_name or "") in BODY_FLOW_TEXT_BARRIER_STYLES or item_cls(item) in BODY_FLOW_TEXT_BARRIER_STYLES)))
                for item in plan.items
            ):
                issues.append(VisualQaIssue("body_flow_whitespace", severity, plan.page_num, f"body flow gap is {gap:.1f}pt", left.source_ids + right.source_ids, gap_bbox, "text"))
    return issues


def visual_qa_report_payload(issues: list[VisualQaIssue], *, checked_pages=None, plan_artifact_paths=None) -> dict:
    sorted_issues = sorted(issues, key=lambda i: (int(i.page_num), -SEVERITY_ORDER.get(i.severity, -1), i.category, i.message, tuple(i.source_ids)))
    return {
        "checked_pages": sorted({int(p) for p in (checked_pages or [])}),
        "error_count": sum(i.severity == "error" for i in sorted_issues),
        "highest_severity": max((i.severity for i in sorted_issues), key=lambda s: SEVERITY_ORDER.get(s, -1)) if sorted_issues else "none",
        "issue_count": len(sorted_issues),
        "issues": [
            {
                "category": i.category, "severity": i.severity, "page_num": int(i.page_num), "message": i.message,
                "source_ids": sorted(str(s) for s in i.source_ids),
                "bbox": None if i.bbox is None else [float(v) for v in i.bbox],
                "render_kind": i.render_kind,
                "artifact_paths": {str(k): str(i.artifact_paths[k]) for k in sorted(i.artifact_paths, key=str)},
            }
            for i in sorted_issues
        ],
        "plan_artifact_paths": sorted(str(p) for p in (plan_artifact_paths or [])),
        "warning_count": sum(i.severity == "warning" for i in sorted_issues),
    }


def _visual_qa_report_markdown(payload: dict) -> str:
    lines = ["# Visual QA Report", "", *(f"- {k}: {payload[k]}" for k in ("issue_count", "error_count", "warning_count", "highest_severity")), ""]
    if payload["checked_pages"]:
        lines.extend(["## Checked Pages", "", ", ".join(str(p) for p in payload["checked_pages"]), ""])
    if payload["plan_artifact_paths"]:
        lines.extend(["## Plan Artifacts", "", *(f"- {path}" for path in payload["plan_artifact_paths"]), ""])
    if payload["issues"]:
        lines.extend([
            "## Issues", "",
            *(f"- page {i['page_num']:03d} [{i['severity']}] {i['category']}: {i['message']} source_ids={', '.join(i['source_ids']) or '-'}" for i in payload["issues"]),
        ])
    return "\n".join(lines).rstrip() + "\n"


def write_visual_qa_report(issues: list[VisualQaIssue], output_dir: str | Path, *, checked_pages=None, plan_artifact_paths=None) -> VisualQaReport:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    payload = visual_qa_report_payload(issues, checked_pages=checked_pages, plan_artifact_paths=plan_artifact_paths)
    json_path, md_path = out / "visual_qa_report.json", out / "visual_qa_report.md"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(_visual_qa_report_markdown(payload), encoding="utf-8")
    return VisualQaReport(json_path, md_path, payload["issue_count"], payload["error_count"], payload["warning_count"], payload=payload)


def generate_visual_qa_report(
    plan_artifact_paths, *, output_dir: str | Path, plans: list[PageRenderPlan] | None = None,
    translated_pdf_path: str | Path | None = None, source_png_paths: Mapping[int | str, str | Path] | None = None,
    source_blocks_by_page: Mapping[int | str, list[dict]] | None = None, page_size=None,
) -> VisualQaReport:
    normalized_plan_paths = sorted(Path(p) for p in plan_artifact_paths)
    loaded_plans = [load_render_plan_artifact(p) for p in normalized_plan_paths] if plans is None else list(plans)
    for plan in loaded_plans:
        if plan.items and plan.page_size is None and page_size is None:
            raise ValueError(f"visual QA page {plan.page_num} requires page_size for render_items")
    if translated_pdf_path is not None:
        with load_fitz().open(translated_pdf_path) as doc:
            for plan in loaded_plans:
                out_page = int(plan.output_page_num or plan.page_num)
                if not 1 <= out_page <= doc.page_count:
                    raise ValueError(f"source page {plan.page_num} maps to missing output page {out_page}")

    src_pngs = {int(p): Path(path) for p, path in (source_png_paths or {}).items()}
    src_blocks = {int(p): list(blocks) for p, blocks in (source_blocks_by_page or {}).items()}
    report_issues = []
    for plan in loaded_plans:
        report_issues.extend(detect_ownership_issues(plan))
        plan_page_size = plan.page_size or page_size
        if plan_page_size is None:
            continue
        report_issues.extend(detect_geometry_issues(plan, plan_page_size))
        report_issues.extend(detect_style_issues(plan))
        report_issues.extend(detect_body_flow_whitespace_issues(plan))
        source_png = src_pngs.get(plan.page_num)
        if source_png is not None and plan.protected_boxes:
            with _open_grayscale(source_png, None) as grayscale:
                report_issues.extend(detect_blank_image_clips(plan, source_png, plan_page_size, grayscale=grayscale))
                report_issues.extend(detect_image_clip_boundary_issues(
                    plan, source_png, plan_page_size, grayscale=grayscale, source_blocks=src_blocks.get(plan.page_num, []),
                ))
    return write_visual_qa_report(
        report_issues, output_dir, checked_pages=sorted({p.page_num for p in loaded_plans}),
        plan_artifact_paths=normalized_plan_paths,
    )
