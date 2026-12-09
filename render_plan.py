import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

from classify import is_trivial_keep, normalize_text
from geometry import (
    bbox_area, bbox_contains, bbox_intersection, bbox_overlap_area,
    bbox_overlap_height, bbox_union, block_bbox, subtract_bbox,
)

TEXT_RENDER_KINDS = {"translated_text", "original_selectable_text"}
VECTOR_BODY_COLOR = (0, 0, 0)
ALLOWED_SKIP_CLASSES = {"page_number", "header_footer", "nested_duplicate"}
VISUAL_CLASSES = {"figure_region", "table_region", "formula_region", "code_region"}


def text_content(text: str) -> str:
    """Ignore layout whitespace only; punctuation and letter case carry meaning."""
    return "".join(text.split())


@dataclass
class RenderItem:
    kind: str
    source_ids: list[str]
    bbox: tuple[float, float, float, float]
    text: str = ""
    font_size: float | None = None
    style_name: str = ""
    color: tuple[float, float, float] = VECTOR_BODY_COLOR
    fallback_reason: str = ""
    source_image_xref: int | None = None


@dataclass(frozen=True)
class CoverageEntry:
    block_id: str
    classification: str
    render_kind: str
    rendered: bool
    fallback_reason: str = ""


@dataclass
class CoverageSource:
    block_id: str
    classification: str
    skipped: bool = False


@dataclass
class PageRenderPlan:
    page_num: int
    items: list[RenderItem] = field(default_factory=list)
    coverage: list[CoverageSource] = field(default_factory=list)
    page_size: tuple[float, float] | None = None
    output_page_num: int | None = None

    @property
    def protected_boxes(self) -> list[tuple[float, float, float, float]]:
        return [item.bbox for item in self.items if item.kind == "original_image_clip"]

    @property
    def ledger(self) -> list[CoverageEntry]:
        by_src: dict[str, list[RenderItem]] = {}
        for item in self.items:
            for sid in item.source_ids:
                by_src.setdefault(sid, []).append(item)
        result = []
        for src in self.coverage:
            if src.skipped:
                result.append(CoverageEntry(src.block_id, src.classification, "skip_explicitly", True))
                continue
            outcomes: dict[str, list[str]] = {}
            for item in by_src.get(src.block_id, ()):
                outcomes.setdefault(item.kind, []).append(item.fallback_reason)
            for kind, reasons in (outcomes or {"unrendered": [""]}).items():
                result.append(CoverageEntry(src.block_id, src.classification, kind, kind != "unrendered", "; ".join(dict.fromkeys(r for r in reasons if r))))
        return result


@dataclass
class DocumentRenderResult:
    plans: list[PageRenderPlan]
    translations: dict[str, str]


def render_plan_to_json(plan: PageRenderPlan, validation_results: dict | list | None = None) -> dict:
    return {
        "page_num": int(plan.page_num),
        "page_size": None if plan.page_size is None else [float(v) for v in plan.page_size],
        "output_page_num": plan.output_page_num,
        "render_items": [
            {
                "kind": i.kind, "source_ids": list(i.source_ids), "bbox": [float(v) for v in i.bbox],
                "text": i.text, "font_size": None if i.font_size is None else float(i.font_size),
                "style_name": i.style_name, "color": [float(v) for v in i.color], "fallback_reason": i.fallback_reason,
                **({"source_image_xref": i.source_image_xref} if i.source_image_xref is not None else {}),
            }
            for i in plan.items
        ],
        "coverage_ledger": [
            {"block_id": e.block_id, "classification": e.classification, "render_kind": e.render_kind,
             "rendered": bool(e.rendered), "fallback_reason": e.fallback_reason}
            for e in plan.ledger
        ],
        "protected_regions": [{"bbox": [float(v) for v in box]} for box in plan.protected_boxes],
        "validation_results": [] if validation_results is None else validation_results,
    }


def render_plan_json_dumps(plan: PageRenderPlan, validation_results: dict | list | None = None) -> str:
    return json.dumps(render_plan_to_json(plan, validation_results), ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def render_plan_artifact_path(job_paths, page_num: int) -> Path | None:
    if not job_paths:
        return None
    base = Path(job_paths["plans_dir"]) if job_paths.get("plans_dir") else (Path(job_paths["job_dir"]) / "plans" if job_paths.get("job_dir") else None)
    return None if base is None else base / f"page-{page_num:03d}.render-plan.json"


def write_render_plan_artifact(plan: PageRenderPlan, validation_results: dict, job_paths, *, ignore_errors: bool = False) -> Path | None:
    if (path := render_plan_artifact_path(job_paths, plan.page_num)) is None:
        return None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(render_plan_json_dumps(plan, validation_results=validation_results), encoding="utf-8")
        return path
    except Exception as exc:  # noqa: BLE001
        if not ignore_errors:
            raise
        print(f"warning: failed to write render plan artifact for page {plan.page_num}: {exc}", file=sys.stderr)
        return None


def validate_plan_coverage(page_num: int, blocks, plan: PageRenderPlan) -> list[str]:
    errors, ledger_by_id, items_by_id = [], {}, {}
    for item in plan.items:
        for sid in item.source_ids:
            items_by_id.setdefault(sid, []).append(item)
    for entry in plan.ledger:
        ledger_by_id.setdefault(entry.block_id, []).append(entry)
        if entry.classification in VISUAL_CLASSES and entry.render_kind != "original_image_clip":
            errors.append(f"page {page_num} block {entry.block_id} visual block is not an image clip")
    for block in blocks:
        if is_trivial_keep(normalize_text(block.get("text", ""))):
            continue
        bid, entries = block["id"], ledger_by_id.get(block["id"], [])
        if not entries:
            errors.append(f"page {page_num} block {bid} has no coverage entry")
            continue
        sbox = block_bbox(block) if all(k in block for k in ("xMin", "yMin", "xMax", "yMax")) else None
        for entry in entries:
            if entry.classification in VISUAL_CLASSES and entry.render_kind != "original_image_clip":
                continue
            if not entry.rendered:
                errors.append(f"page {page_num} block {bid} is marked unrendered")
            elif entry.render_kind == "skip_explicitly":
                if entry.classification not in ALLOWED_SKIP_CLASSES:
                    errors.append(f"page {page_num} block {bid} has illegal skip class {entry.classification}")
            elif not any(it.kind == entry.render_kind for it in items_by_id.get(bid, ())):
                errors.append(f"page {page_num} block {bid} has no matching {entry.render_kind} render item")
            elif entry.render_kind == "original_image_clip" and sbox and bbox_area(sbox) > 0:
                if not any(bbox_overlap_area(sbox, i.bbox) > 0.5 for i in items_by_id.get(bid, ()) if i.kind == "original_image_clip"):
                    errors.append(f"page {page_num} block {bid} is outside its image clip")
    return errors


def validate_source_image_coverage(plan: PageRenderPlan, source_images: list[RenderItem]) -> list[str]:
    if not source_images:
        return []
    ledger, errors = plan.ledger, []
    for source in source_images:
        for sid in source.source_ids:
            entries = [e for e in ledger if e.block_id == sid]
            rem = [source.bbox]
            for it in plan.items:
                if it.kind == "original_image_clip" and sid in it.source_ids:
                    rem = [p for b in rem for p in subtract_bbox(b, it.bbox)]
            if not entries or any(not e.rendered or e.render_kind != "original_image_clip" for e in entries) or sum(bbox_area(b) for b in rem) > 0.01:
                errors.append(f"page {plan.page_num} source image {sid} is not fully covered")
    return errors


def bbox_significantly_overlaps_protected(box, protected_box) -> bool:
    return bbox_overlap_height(box, protected_box) > 6.0 and bbox_overlap_area(box, protected_box) > min(bbox_area(box), bbox_area(protected_box)) * 0.05


def text_boxes_significantly_overlap(left, right) -> bool:
    return bbox_overlap_height(left, right) > 3.0 and bbox_overlap_area(left, right) > min(bbox_area(left), bbox_area(right)) * 0.12


def _source_box_for_ids(source_ids, block_by_id):
    boxes = [block_bbox(block_by_id[s]) for s in source_ids if s in block_by_id and all(k in block_by_id[s] for k in ("xMin", "yMin", "xMax", "yMax"))]
    return bbox_union(boxes) if boxes else None


def validate_plan_exclusivity(plan: PageRenderPlan, blocks=()) -> list[str]:
    """Ensure no block renders in both layers and visual clips do not overcapture text sources."""
    img_items = [i for i in plan.items if i.kind == "original_image_clip"]
    txt_items = [i for i in plan.items if i.kind in TEXT_RENDER_KINDS]
    img_ids, txt_ids = {s for i in img_items for s in i.source_ids}, {s for i in txt_items for s in i.source_ids}
    errors = [f"page {plan.page_num} block {sid} is rendered by both image and text layers" for sid in sorted(img_ids & txt_ids)]
    by_id = {b["id"]: b for b in blocks}
    text_sources = [(sid, block_bbox(by_id[sid])) for sid in sorted(txt_ids - img_ids) if sid in by_id and all(k in by_id[sid] for k in ("xMin", "yMin", "xMax", "yMax"))]
    for img in img_items:
        if img.source_image_xref is None and img.source_ids and (img_sbox := _source_box_for_ids(img.source_ids, by_id)) is not None:
            for sid, tbox in text_sources:
                if max(0.0, bbox_overlap_area(img.bbox, tbox) - bbox_overlap_area(img_sbox, tbox)) > bbox_area(tbox) * 0.02:
                    errors.append(f"page {plan.page_num} visual clip {img.source_ids} overcaptures translated block {sid}")
    return errors


def validate_plan_layout(plan: PageRenderPlan, page_size, blocks=(), *, page_tolerance: float = 6.0) -> list[str]:
    w, h = page_size
    errors = [f"page {plan.page_num} item {i.source_ids} outside page bounds" for i in plan.items
              if i.bbox[0] < -page_tolerance or i.bbox[1] < -page_tolerance or i.bbox[2] > w + page_tolerance or i.bbox[3] > h + page_tolerance]
    by_id, protected = {b["id"]: b for b in blocks}, [i for i in plan.items if i.kind == "original_image_clip"]
    for item in plan.items:
        if item.kind not in TEXT_RENDER_KINDS:
            continue
        for p in protected:
            if not bbox_significantly_overlaps_protected(item.bbox, p.bbox):
                continue
            if item.kind == "original_selectable_text" and p.source_image_xref is not None:
                overlap, sbox = bbox_intersection(item.bbox, p.bbox), _source_box_for_ids(item.source_ids, by_id)
                if overlap is not None and sbox is not None and bbox_contains(overlap, sbox, tolerance=0.0):
                    continue
            errors.append(f"page {plan.page_num} text {item.source_ids} overlaps protected {p.source_ids}")
    return errors + validate_plan_exclusivity(plan, blocks)


def validate_plan_text_overlaps(plan: PageRenderPlan) -> list[str]:
    items = [i for i in plan.items if i.kind in TEXT_RENDER_KINDS and bbox_area(i.bbox) > 0]
    return [f"page {plan.page_num} text {l.source_ids or l.fallback_reason} overlaps text {r.source_ids or r.fallback_reason}"
            for i, l in enumerate(items) for r in items[i + 1 :] if text_boxes_significantly_overlap(l.bbox, r.bbox)]


def ledger_classifications(plan: PageRenderPlan) -> dict[str, str]:
    return {entry.block_id: entry.classification for entry in plan.coverage}
