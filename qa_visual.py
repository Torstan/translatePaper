import json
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
from layout import (
    BODY_FLOW_VISIBLE_GAP_WARN_PT, boxes_share_column, cluster_vertical_lanes,
    document_style_hierarchy_errors, load_fitz, text_item_style_issues,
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


@dataclass(frozen=True)
class VisualQaReport:
    json_path: Path
    markdown_path: Path
    issue_count: int
    error_count: int
    warning_count: int
    payload: dict | None = None


def load_page_image(path: str | Path, mode: str = "RGB") -> Image.Image:
    with Image.open(path) as image:
        return image.convert(mode)


def _grayscale_source(path, grayscale):
    return nullcontext(grayscale) if grayscale is not None else load_page_image(path, mode="L")


def analyze_dark_pixels(
    image_path: str | Path, bbox, page_size, *, darkness_threshold: int = 245, grayscale: Image.Image | None = None,
) -> DarkPixelAnalysis:
    with _grayscale_source(image_path, grayscale) as image:
        crop_box = page_to_pixel_crop_box(image.size, bbox, page_size)
        total = dark = 0
        if crop_box[2] > crop_box[0] and crop_box[3] > crop_box[1]:
            crop = image.crop(crop_box)
            total = crop.width * crop.height
            dark = sum(count for value, count in enumerate(crop.histogram()) if value < darkness_threshold)
    return DarkPixelAnalysis(str(image_path), tuple(float(v) for v in bbox), crop_box, dark, total)


def detect_ownership_issues(plan: PageRenderPlan) -> list[VisualQaIssue]:
    issues = []
    for issue in plan.ownership_validation.issues:
        code = str(issue.issue_code)
        msg = str(issue.message)
        issues.append(VisualQaIssue(
            category=OWNERSHIP_ISSUE_CATEGORY_BY_CODE.get(code, code or "ownership_violation"),
            severity=str(issue.severity),
            page_num=plan.page_num,
            message=f"{code}: {msg}" if code and code not in msg else msg,
            source_ids=[str(s) for s in issue.source_ids],
            bbox=tuple(float(v) for v in issue.bboxes[0]) if issue.bboxes else None,
            render_kind="ownership",
            artifact_paths={"component_ids": ",".join(sorted(str(c) for c in issue.component_ids))} if issue.component_ids else {},
        ))
    return issues


def detect_blank_image_clips(
    plan: PageRenderPlan, source_image_path: str | Path, page_size, *, darkness_threshold: int = 245, grayscale: Image.Image | None = None,
) -> list[VisualQaIssue]:
    if not plan.protected_boxes:
        return []
    issues = []
    with _grayscale_source(source_image_path, grayscale) as grayscale:
        for item in plan.items:
            if item.kind != "original_image_clip":
                continue
            bbox = tuple(float(v) for v in item.bbox)
            if analyze_dark_pixels(source_image_path, bbox, page_size, darkness_threshold=darkness_threshold, grayscale=grayscale).is_blank:
                issues.append(VisualQaIssue(
                    "blank_clip", "error", plan.page_num, "blank source image clip",
                    [str(s) for s in item.source_ids], bbox, "original_image_clip", {"source_png": str(source_image_path)},
                ))
    return issues


def _excess_box_in_sibling_gap(excess, clip, siblings) -> bool:
    for sib in siblings:
        for lo, hi, cross_fn in ((0, 2, bbox_overlap_height), (1, 3, bbox_overlap_width)):
            if ((sib[lo] >= clip[hi] and excess[hi] > clip[hi] and excess[lo] < sib[lo] and sib[lo] - clip[hi] > COMPONENT_CLIP_MINOR_EDGE_BLEED_PT)
                    or (sib[hi] <= clip[lo] and excess[lo] < clip[lo] and excess[hi] > sib[hi] and clip[lo] - sib[hi] > COMPONENT_CLIP_MINOR_EDGE_BLEED_PT)):
                if cross_fn(excess, sib) > 0:
                    return True
    return False


def _clips_are_siblings(left, right) -> bool:
    if left.component_id and left.component_id == right.component_id:
        return True
    ls, rs = set(left.source_ids), set(right.source_ids)
    return bool(ls and rs and (ls == rs or len(ls & rs) / min(len(ls), len(rs)) >= 0.5))


def _dark_excess_is_explained(excess_boxes, clip_bbox, item, item_idx, items, translated_boxes, *, grayscale, page_size, darkness_threshold) -> bool:
    if not excess_boxes:
        return False
    other_clips = [tuple(float(v) for v in c.bbox) for idx, c in enumerate(items) if idx != item_idx and c.kind == "original_image_clip"]
    if other_clips:
        remaining = excess_boxes
        for other in other_clips:
            remaining = [piece for box in remaining for piece in subtract_bbox(box, other)]
        if all(dark_pixel_bbox(grayscale, box, page_size, darkness_threshold=darkness_threshold) is None for box in remaining):
            return True

    source_set = set(item.source_ids)
    if item.component_id:
        siblings = [tuple(float(v) for v in c.bbox) for idx, c in enumerate(items)
                    if idx != item_idx and c.kind == "original_image_clip" and _clips_are_siblings(item, c)]
        explanations = siblings + [box for bid, box in translated_boxes if bid not in source_set]
        if explanations and all(
            sum(bbox_overlap_area(box, ex) for ex in explanations) >= bbox_area(box) * 0.85
            or (max(clip_bbox[0] - box[0], box[2] - clip_bbox[2], clip_bbox[1] - box[1], box[3] - clip_bbox[3], 0.0) <= COMPONENT_CLIP_MINOR_EDGE_BLEED_PT
                and not _excess_box_in_sibling_gap(box, clip_bbox, siblings))
            for box in excess_boxes
        ):
            return True

    return all(any(bid not in source_set and bbox_overlap_area(box, tbox) > 0 for bid, tbox in translated_boxes) for box in excess_boxes)


def detect_image_clip_boundary_issues(
    plan: PageRenderPlan, source_image_path: str | Path, page_size, *,
    source_blocks=None, search_margin: float = 2.0, edge_tolerance: float = 1.0,
    darkness_threshold: int = 245, grayscale: Image.Image | None = None,
) -> list[VisualQaIssue]:
    """Check clip boundaries and ownership using one decoded L image for the page."""
    if not plan.protected_boxes:
        return []
    issues, items = [], plan.items
    ledger_by_id: dict[str, list] = {}
    for entry in plan.ledger:
        ledger_by_id.setdefault(str(entry.block_id), []).append(entry)
    blocks_by_id = {str(b["id"]): b for b in (source_blocks or [])}
    comp_by_id = {str(c.component_id): c for c in plan.components}
    ownership_aware = any(entry.component_kind for entry in plan.coverage)
    src_artifact = {"source_png": str(source_image_path)}

    visual_entries_by_id: dict[str, list] = {}
    body_entries_by_id: dict[str, list] = {}
    for bid, entries in ledger_by_id.items():
        if vis := [e for e in entries if e.component_kind == "visual" and e.render_kind == "original_image_clip"]:
            visual_entries_by_id[bid] = vis
        blk = blocks_by_id.get(bid)
        needs_zh = True if blk is None else source_requires_chinese_translation(str(blk.get("text", "")))
        if body := [e for e in entries if e.classification == "body" and needs_zh and (e.component_kind == "translated_text" if ownership_aware else True)]:
            body_entries_by_id[bid] = body

    translated_boxes = [
        (bid, block_bbox(blk)) for bid, blk in blocks_by_id.items()
        if any(e.classification in NORMAL_TRANSLATED_CLASSES for e in ledger_by_id.get(bid, ()))
        and source_requires_chinese_translation(str(blk.get("text", "")))
    ]
    clip_boxes_by_sid: dict[str, list] = {}
    for it in items:
        if it.kind == "original_image_clip":
            for sid in it.source_ids:
                clip_boxes_by_sid.setdefault(sid, []).append(tuple(float(v) for v in it.bbox))
    clip_union_by_sid = {sid: bbox_union(boxes) for sid, boxes in clip_boxes_by_sid.items()}

    with _grayscale_source(source_image_path, grayscale) as grayscale:
        for idx, item in enumerate(items):
            if item.kind != "original_image_clip":
                continue
            clip_bbox = tuple(float(v) for v in item.bbox)
            dark_bbox = dark_pixel_bbox(
                grayscale, clamped_expanded_bbox(clip_bbox, page_size, search_margin, search_margin),
                page_size, darkness_threshold=darkness_threshold,
            )
            if dark_bbox is not None and (
                dark_bbox[0] <= clip_bbox[0] - edge_tolerance or dark_bbox[1] <= clip_bbox[1] - edge_tolerance
                or dark_bbox[2] >= clip_bbox[2] + edge_tolerance or dark_bbox[3] >= clip_bbox[3] + edge_tolerance
            ):
                excess_boxes = subtract_bbox(dark_bbox, clip_bbox)
                if not _dark_excess_is_explained(
                    excess_boxes, clip_bbox, item, idx, items, translated_boxes,
                    grayscale=grayscale, page_size=page_size, darkness_threshold=darkness_threshold,
                ):
                    issues.append(VisualQaIssue(
                        "clipped_content", "error", plan.page_num, "dark source content touches image clip boundary",
                        item.source_ids, clip_bbox, "original_image_clip", src_artifact,
                    ))

            for sid in sorted(set(item.source_ids) & visual_entries_by_id.keys()):
                if (blk := blocks_by_id.get(sid)) is None:
                    continue
                if sid in body_entries_by_id:
                    comp = comp_by_id.get(str(visual_entries_by_id[sid][0].component_id or ""))
                    if comp is None:
                        continue
                    ubox = tuple(float(v) for v in comp.source_bbox)
                else:
                    ubox = block_bbox(blk)
                clip_ref = clip_union_by_sid.get(sid, clip_bbox)
                area = bbox_area(ubox)
                if area > 0 and not bbox_contains(ubox, clip_ref, tolerance=1.5) and bbox_overlap_area(ubox, clip_ref) < area * 0.98:
                    issues.append(VisualQaIssue(
                        "visual_undercapture", "error", plan.page_num, "image clip does not cover visual-owned source block",
                        [sid], ubox, "original_image_clip", src_artifact,
                    ))

            for sid in sorted(body_entries_by_id):
                blk = blocks_by_id.get(sid)
                if sid in visual_entries_by_id:
                    comp = comp_by_id.get(str(body_entries_by_id[sid][0].component_id or ""))
                    if comp is None:
                        continue
                    obox = tuple(float(v) for v in comp.source_bbox)
                    if not (bbox_area(obox) > 0 and bbox_overlap_area(obox, clip_bbox) >= bbox_area(obox) * 0.35):
                        continue
                elif blk is None:
                    if sid not in item.source_ids:
                        continue
                    obox = clip_bbox
                else:
                    obox = block_bbox(blk)
                    if not (bbox_area(obox) > 0 and bbox_overlap_area(obox, clip_bbox) >= bbox_area(obox) * 0.35):
                        continue
                issues.append(VisualQaIssue(
                    "region_overcapture", "error", plan.page_num, "image clip captures translated-body source block",
                    [sid], obox, "original_image_clip", src_artifact,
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
        if bbox_area(item.bbox) <= 0:
            continue
        key = tuple(round(v, 3) for v in protected_item.bbox)
        overlaps_by_text.setdefault(id(item), (item, {}))[1].setdefault(key, set()).update(protected_item.source_ids)
    for item, by_bbox in overlaps_by_text.values():
        ibox = tuple(float(v) for v in item.bbox)
        for sids in by_bbox.values():
            issues.append(VisualQaIssue(
                "text_protected_overlap", "error", plan.page_num, "text overlaps protected region",
                item.source_ids, ibox, str(item.kind), {"protected_source_ids": ",".join(sorted(sids))},
            ))
    for left, right in plan_text_overlap_violations(plan):
        issues.append(VisualQaIssue(
            "text_overlap", "error", plan.page_num, "text overlaps unrelated text",
            left.source_ids + right.source_ids, bbox_union((left.bbox, right.bbox)), "text",
        ))
    return issues


def detect_style_issues(plan: PageRenderPlan, *, font_tolerance: float = 0.01) -> list[VisualQaIssue]:
    issues = [VisualQaIssue("style_hierarchy", "error", plan.page_num, msg) for msg in document_style_hierarchy_errors()]
    classes = ledger_classifications(plan)
    for item in plan.items:
        item_classes = {classes[sid] for sid in item.source_ids if sid in classes}
        for category, msg in text_item_style_issues(item, item_classes, font_tolerance=font_tolerance):
            issues.append(VisualQaIssue(category, "error", plan.page_num, msg, item.source_ids, tuple(item.bbox), item.kind))
    return issues


def detect_body_flow_whitespace_issues(
    plan: PageRenderPlan, *, strict: bool = False, visible_gap_threshold: float = BODY_FLOW_VISIBLE_GAP_WARN_PT,
) -> list[VisualQaIssue]:
    severity = "error" if strict else "warning"
    classes = ledger_classifications(plan)

    def item_cls(item) -> str:
        return next((classes[s] for s in item.source_ids if classes.get(s)), "")

    body_items = [i for i in plan.items if i.kind in TEXT_RENDER_KINDS and item_cls(i) == "body" and (i.style_name or "") == "body"]
    issues = []
    for lane in cluster_vertical_lanes(body_items, lambda i: i.bbox, overlap_ratio=0.55):
        for left, right in zip(lane, lane[1:]):
            gap = right.bbox[1] - left.bbox[3]
            if gap <= visible_gap_threshold:
                continue
            gap_bbox = (min(left.bbox[0], right.bbox[0]), left.bbox[3], max(left.bbox[2], right.bbox[2]), right.bbox[1])
            has_barrier = any(
                item is not left and item is not right
                and bbox_area(item.bbox) > 0
                and bbox_overlap_height(item.bbox, gap_bbox) >= MIN_BODY_FLOW_BARRIER_HEIGHT
                and boxes_share_column(gap_bbox, item.bbox, overlap_ratio=0.55)
                and (item.kind == "original_image_clip" or (item.kind in TEXT_RENDER_KINDS and ((item.style_name or "") in BODY_FLOW_TEXT_BARRIER_STYLES or item_cls(item) in BODY_FLOW_TEXT_BARRIER_STYLES)))
                for item in plan.items
            )
            if not has_barrier:
                issues.append(VisualQaIssue(
                    "body_flow_whitespace", severity, plan.page_num, f"body flow gap is {gap:.1f}pt",
                    left.source_ids + right.source_ids, gap_bbox, "text",
                ))
    return issues


def visual_qa_report_payload(
    issues: list[VisualQaIssue], *, checked_pages=None, png_paths: Mapping[int | str, str | Path] | None = None, plan_artifact_paths=None,
) -> dict:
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
        "rendered_png_paths": {str(int(p)): str(path) for p, path in sorted((png_paths or {}).items(), key=lambda x: int(x[0]))},
        "warning_count": sum(i.severity == "warning" for i in sorted_issues),
    }


def _visual_qa_report_markdown(payload: dict) -> str:
    lines = [
        "# Visual QA Report", "",
        *(f"- {key}: {payload[key]}" for key in ("issue_count", "error_count", "warning_count", "highest_severity")), "",
    ]
    if payload["checked_pages"]:
        lines.extend(["## Checked Pages", "", ", ".join(str(p) for p in payload["checked_pages"]), ""])
    if payload["rendered_png_paths"]:
        lines.extend(["## Rendered PNGs", "", *(f"- page {int(p):03d}: {path}" for p, path in payload["rendered_png_paths"].items()), ""])
    if payload["plan_artifact_paths"]:
        lines.extend(["## Plan Artifacts", "", *(f"- {path}" for path in payload["plan_artifact_paths"]), ""])
    if payload["issues"]:
        lines.extend([
            "## Issues", "",
            *(f"- page {i['page_num']:03d} [{i['severity']}] {i['category']}: {i['message']} source_ids={', '.join(i['source_ids']) or '-'}" for i in payload["issues"]),
        ])
    return "\n".join(lines).rstrip() + "\n"


def write_visual_qa_report(
    issues: list[VisualQaIssue], output_dir: str | Path, *, checked_pages=None,
    png_paths: Mapping[int | str, str | Path] | None = None, plan_artifact_paths=None,
) -> VisualQaReport:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    payload = visual_qa_report_payload(issues, checked_pages=checked_pages, png_paths=png_paths, plan_artifact_paths=plan_artifact_paths)
    json_path, md_path = out / "visual_qa_report.json", out / "visual_qa_report.md"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(_visual_qa_report_markdown(payload), encoding="utf-8")
    return VisualQaReport(json_path, md_path, payload["issue_count"], payload["error_count"], payload["warning_count"], payload=payload)


def generate_visual_qa_report(
    plan_artifact_paths, *, output_dir: str | Path, plans: list[PageRenderPlan] | None = None,
    translated_pdf_path: str | Path | None = None, source_png_paths: Mapping[int | str, str | Path] | None = None,
    source_blocks_by_page: Mapping[int | str, list[dict]] | None = None,
    page_size=None, strict_body_flow: bool = False, dpi: int = 150,
) -> VisualQaReport:
    del dpi
    normalized_plan_paths = sorted(Path(p) for p in plan_artifact_paths)
    loaded_plans = [load_render_plan_artifact(p) for p in normalized_plan_paths] if plans is None else list(plans)
    for plan in loaded_plans:
        if plan.items and plan.page_size is None and page_size is None:
            raise ValueError(f"visual QA page {plan.page_num} requires page_size for render_items")
    if translated_pdf_path is not None:
        with load_fitz().open(translated_pdf_path) as doc:
            for plan in loaded_plans:
                out_page = int(plan.output_page_num or plan.page_num)
                if out_page < 1 or out_page > doc.page_count:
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
        report_issues.extend(detect_body_flow_whitespace_issues(plan, strict=strict_body_flow))
        source_png = src_pngs.get(plan.page_num)
        if source_png is not None and plan.protected_boxes:
            with load_page_image(source_png, mode="L") as grayscale:
                report_issues.extend(detect_blank_image_clips(plan, source_png, plan_page_size, grayscale=grayscale))
                report_issues.extend(detect_image_clip_boundary_issues(
                    plan, source_png, plan_page_size, grayscale=grayscale, source_blocks=src_blocks.get(plan.page_num, []),
                ))
    return write_visual_qa_report(
        report_issues, output_dir, checked_pages=sorted({p.page_num for p in loaded_plans}),
        plan_artifact_paths=normalized_plan_paths,
    )
