import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

from classify import is_trivial_keep, normalize_text

TEXT_RENDER_KINDS = {"translated_text", "original_selectable_text"}
ALLOWED_SKIP_CLASSES = {"page_number", "header_footer", "nested_duplicate"}
VISUAL_CLASSES = {"figure_region", "formula_region"}
TEXT_PROTECTED_GAP_PT = 0.75


def block_bbox(block) -> tuple[float, float, float, float]:
    return block["xMin"], block["yMin"], block["xMax"], block["yMax"]


def bbox_area(box) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def bbox_union(boxes) -> tuple[float, float, float, float]:
    boxes = list(boxes)
    return min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)


def bbox_center(box) -> tuple[float, float]:
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def bbox_contains_point(box, point) -> bool:
    return box[0] <= point[0] <= box[2] and box[1] <= point[1] <= box[3]


def bbox_overlap_width(left, right) -> float:
    return max(0.0, min(left[2], right[2]) - max(left[0], right[0]))


def bbox_overlap_height(left, right) -> float:
    return max(0.0, min(left[3], right[3]) - max(left[1], right[1]))


def bbox_overlap_area(left, right) -> float:
    return bbox_overlap_width(left, right) * bbox_overlap_height(left, right)


def clamp_bbox(box, page_size) -> tuple[float, float, float, float]:
    return max(0.0, box[0]), max(0.0, box[1]), min(page_size[0], box[2]), min(page_size[1], box[3])


def bbox_intersection(left, right) -> tuple[float, float, float, float] | None:
    x0, y0, x1, y1 = max(float(left[0]), float(right[0])), max(float(left[1]), float(right[1])), min(float(left[2]), float(right[2])), min(float(left[3]), float(right[3]))
    return (x0, y0, x1, y1) if x1 > x0 and y1 > y0 else None


def subtract_bbox(rect, exclusion) -> list[tuple[float, float, float, float]]:
    if (ov := bbox_intersection(rect, exclusion)) is None:
        return [tuple(rect)]
    x0, y0, x1, y1 = rect
    ix0, iy0, ix1, iy1 = ov
    return [b for b in ((x0, y0, x1, iy0), (x0, iy1, x1, y1), (x0, iy0, ix0, iy1), (ix1, iy0, x1, iy1)) if b[2] > b[0] and b[3] > b[1]]


def text_content(text: str) -> str:
    return "".join(text.split())


@dataclass
class RenderItem:
    kind: str
    source_ids: list[str]
    bbox: tuple[float, float, float, float]
    text: str = ""
    font_size: float | None = None
    style_name: str = ""
    fallback_reason: str = ""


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
    background_drawings: list[dict] = field(default_factory=list)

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
    payload = {
        "page_num": int(plan.page_num),
        "page_size": None if plan.page_size is None else [float(v) for v in plan.page_size],
        "output_page_num": plan.output_page_num,
        "render_items": [{**asdict(i), "bbox": [float(v) for v in i.bbox], "font_size": None if i.font_size is None else float(i.font_size)} for i in plan.items],
        "coverage_ledger": [asdict(e) for e in plan.ledger],
        "protected_regions": [{"bbox": [float(v) for v in box]} for box in plan.protected_boxes],
        "validation_results": [] if validation_results is None else validation_results,
    }
    if plan.background_drawings:
        payload["background_drawings"] = list(plan.background_drawings)
    return payload


def render_plan_json_dumps(plan: PageRenderPlan, validation_results: dict | list | None = None) -> str:
    return json.dumps(render_plan_to_json(plan, validation_results), ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def write_render_plan_artifact(plan: PageRenderPlan, validation_results: dict, job_paths, *, ignore_errors: bool = False) -> Path | None:
    if not job_paths:
        return None
    base = Path(job_paths["plans_dir"]) if job_paths.get("plans_dir") else (Path(job_paths["job_dir"]) / "plans" if job_paths.get("job_dir") else None)
    if base is None:
        return None
    path = base / f"page-{plan.page_num:03d}.render-plan.json"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(render_plan_json_dumps(plan, validation_results=validation_results), encoding="utf-8")
        return path
    except Exception as exc:  # noqa: BLE001
        if not ignore_errors:
            raise
        print(f"warning: failed to write render plan artifact for page {plan.page_num}: {exc}", file=sys.stderr)
        return None


def validate_plan_coverage(page_num: int, blocks, plan: PageRenderPlan, source_images: list[RenderItem] = ()) -> list[str]:
    errors, ledger_by_id, img_by_id = [], {}, {}
    for item in plan.items:
        if item.kind == "original_image_clip":
            for sid in item.source_ids:
                img_by_id.setdefault(sid, []).append(item)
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
            if not entry.rendered:
                errors.append(f"page {page_num} block {bid} is marked unrendered")
            elif entry.render_kind == "skip_explicitly" and entry.classification not in ALLOWED_SKIP_CLASSES:
                errors.append(f"page {page_num} block {bid} has illegal skip class {entry.classification}")
            elif entry.render_kind == "original_image_clip" and sbox and bbox_area(sbox) > 0:
                if not any(bbox_overlap_area(sbox, i.bbox) > 0.5 for i in img_by_id.get(bid, ())):
                    errors.append(f"page {page_num} block {bid} is outside its image clip")
    for source in source_images:
        for sid in source.source_ids:
            entries = ledger_by_id.get(sid, [])
            rem = [source.bbox]
            for it in img_by_id.get(sid, ()):
                rem = [p for b in rem for p in subtract_bbox(b, it.bbox)]
            if not entries or any(not e.rendered or e.render_kind != "original_image_clip" for e in entries) or sum(bbox_area(b) for b in rem) > 0.01:
                errors.append(f"page {plan.page_num} source image {sid} is not fully covered")
    return errors


def bbox_significantly_overlaps_protected(box, protected_box) -> bool:
    return bbox_overlap_height(box, protected_box) > 6.0 and bbox_overlap_area(box, protected_box) > min(bbox_area(box), bbox_area(protected_box)) * 0.05


def text_boxes_significantly_overlap(left, right) -> bool:
    return bbox_overlap_height(left, right) > 3.0 and bbox_overlap_area(left, right) > min(bbox_area(left), bbox_area(right)) * 0.12


def _source_box_for_ids(source_ids, by_id):
    boxes = [block_bbox(by_id[s]) for s in source_ids if s in by_id and all(k in by_id[s] for k in ("xMin", "yMin", "xMax", "yMax"))]
    return bbox_union(boxes) if boxes else None


def validate_plan_layout(plan: PageRenderPlan, page_size, blocks=(), *, page_tolerance: float = 6.0) -> list[str]:
    """Validate bounds, protected overlaps, layer exclusivity, and visual clip overcapture."""
    w, h = page_size
    errors = [f"page {plan.page_num} item {i.source_ids} outside page bounds" for i in plan.items
              if i.bbox[0] < -page_tolerance or i.bbox[1] < -page_tolerance or i.bbox[2] > w + page_tolerance or i.bbox[3] > h + page_tolerance]
    by_id = {b["id"]: b for b in blocks}
    img_items = [i for i in plan.items if i.kind == "original_image_clip"]
    txt_items = [i for i in plan.items if i.kind in TEXT_RENDER_KINDS]
    for item in txt_items:
        for p in img_items:
            if not bbox_significantly_overlaps_protected(item.bbox, p.bbox):
                continue
            if item.kind == "original_selectable_text" and p.fallback_reason == "native_source_image":
                ov, sbox = bbox_intersection(item.bbox, p.bbox), _source_box_for_ids(item.source_ids, by_id)
                if ov is not None and sbox is not None and ov[0] >= sbox[0] and ov[1] >= sbox[1] and ov[2] <= sbox[2] and ov[3] <= sbox[3]:
                    continue
            errors.append(f"page {plan.page_num} text {item.source_ids} overlaps protected {p.source_ids}")
    img_ids, txt_ids = {s for i in img_items for s in i.source_ids}, {s for i in txt_items for s in i.source_ids}
    errors.extend(f"page {plan.page_num} block {sid} is rendered by both image and text layers" for sid in sorted(img_ids & txt_ids))
    text_sources = [(sid, block_bbox(by_id[sid])) for sid in sorted(txt_ids - img_ids) if sid in by_id and all(k in by_id[sid] for k in ("xMin", "yMin", "xMax", "yMax"))]
    for img in img_items:
        if img.fallback_reason != "native_source_image" and img.source_ids and (img_sbox := _source_box_for_ids(img.source_ids, by_id)) is not None:
            for sid, tbox in text_sources:
                if max(0.0, bbox_overlap_area(img.bbox, tbox) - bbox_overlap_area(img_sbox, tbox)) > bbox_area(tbox) * 0.02:
                    errors.append(f"page {plan.page_num} visual clip {img.source_ids} overcaptures translated block {sid}")
    return errors


def validate_plan_text_overlaps(plan: PageRenderPlan) -> list[str]:
    items = [i for i in plan.items if i.kind in TEXT_RENDER_KINDS and bbox_area(i.bbox) > 0]
    return [f"page {plan.page_num} text {l.source_ids or l.fallback_reason} overlaps text {r.source_ids or r.fallback_reason}"
            for i, l in enumerate(items) for r in items[i + 1 :] if text_boxes_significantly_overlap(l.bbox, r.bbox)]
