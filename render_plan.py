import json
import math
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import ownership
from ownership import TEXT_RENDER_KINDS
from classify import is_trivial_keep, normalize_text
from geometry import bbox_area, bbox_contains, bbox_intersection, bbox_overlap_area, bbox_overlap_height, subtract_bbox


VECTOR_BODY_COLOR = (0, 0, 0)
ALLOWED_SKIP_CLASSES = {"page_number", "header_footer", "nested_duplicate"}


@dataclass(frozen=True)
class TextSpan:
    """Half-open range in whitespace-free final text, retaining component identity."""
    source_id: str
    start: int
    end: int
    component_id: str = ""


def text_content(text: str) -> str:
    """Ignore layout whitespace only; punctuation and letter case carry meaning."""
    return "".join(text.split())


def slice_text_spans(spans: list[TextSpan], start: int, end: int) -> list[TextSpan]:
    result, offset = [], 0
    for span in spans:
        size = span.end - span.start
        left, right = max(start, offset), min(end, offset + size)
        if left < right:
            result.append(TextSpan(span.source_id, span.start + left - offset, span.start + right - offset, span.component_id))
        offset += size
    return result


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
    component_id: str = ""
    component_kind: str = ""
    layout_role: Literal["normal", "body_flow", "callout", "mixed_visual_body",
                         "embedded_heading", "journal_footer"] = "normal"
    font_policy: Literal["document", "source_adapted", "compact_body_flow", "dense_visual_row"] = "document"
    source_image_xref: int | None = None
    text_spans: list[TextSpan] = field(default_factory=list)


@dataclass(frozen=True)
class CoverageEntry:
    block_id: str
    classification: str
    render_kind: str
    rendered: bool
    fallback_reason: str = ""
    component_id: str = ""
    component_kind: str = ""


@dataclass
class CoverageSource:
    """Source obligation; drawing outcomes belong exclusively to RenderItem."""
    block_id: str
    classification: str
    skipped: bool = False
    component_id: str = ""
    component_kind: str = ""


@dataclass
class PageRenderPlan:
    page_num: int
    items: list[RenderItem] = field(default_factory=list)
    coverage: list[CoverageSource] = field(default_factory=list)
    components: list[ownership.PageComponent] = field(default_factory=list)
    ownership_validation: ownership.OwnershipValidationResult = field(default_factory=ownership.OwnershipValidationResult)
    page_size: tuple[float, float] | None = None
    output_page_num: int | None = None

    @property
    def protected_boxes(self) -> list[tuple[float, float, float, float]]:
        return [item.bbox for item in self.items if item.kind == "original_image_clip"]

    @property
    def ledger(self) -> list[CoverageEntry]:
        items_by_source: dict[str, list[RenderItem]] = {}
        for item in self.items:
            for sid in item.source_ids:
                items_by_source.setdefault(sid, []).append(item)
        components_by_source: dict[str, dict[str, str]] = {}
        for source in self.coverage:
            if source.component_id:
                components_by_source.setdefault(source.block_id, {})[source.component_id] = source.component_kind
        result = []
        for source in self.coverage:
            outcomes: dict[str, list[str]] = {}
            for item in items_by_source.get(source.block_id, []):
                span_comps = {s.component_id for s in item.text_spans if s.source_id == source.block_id and s.component_id}
                if source.component_id and span_comps:
                    if source.component_id not in span_comps:
                        continue
                elif source.component_id and item.component_id and source.component_id != item.component_id:
                    continue
                elif source.component_id and not item.component_id and len(components_by_source.get(source.block_id, {})) > 1:
                    if [k for k, v in components_by_source[source.block_id].items() if v and v == item.component_kind] != [source.component_id]:
                        continue
                outcomes.setdefault(item.kind, []).append(item.fallback_reason)
            if source.skipped:
                outcomes = {"skip_explicitly": [""]}
            for kind, reasons in (outcomes or {"unrendered": [""]}).items():
                result.append(CoverageEntry(
                    source.block_id, source.classification, kind, kind != "unrendered",
                    "; ".join(dict.fromkeys(r for r in reasons if r)), source.component_id, source.component_kind,
                ))
        return result


@dataclass
class DocumentRenderResult:
    plans: list[PageRenderPlan]
    translations: dict[str, str]


def bbox_to_json(box) -> list[float]:
    return [float(value) for value in box]


def render_item_to_json(item: RenderItem) -> dict:
    data = {
        "kind": item.kind, "source_ids": list(item.source_ids), "bbox": bbox_to_json(item.bbox),
        "text": item.text, "font_size": None if item.font_size is None else float(item.font_size),
        "style_name": item.style_name, "color": [float(v) for v in item.color],
        "fallback_reason": item.fallback_reason, "component_id": item.component_id,
        "component_kind": item.component_kind, "layout_role": item.layout_role, "font_policy": item.font_policy,
    }
    if item.text_spans:
        data["text_spans"] = [{"source_id": s.source_id, "start": s.start, "end": s.end, "component_id": s.component_id} for s in item.text_spans]
    if item.source_image_xref is not None:
        data["source_image_xref"] = item.source_image_xref
    return data


def coverage_entry_to_json(entry: CoverageEntry) -> dict:
    return {
        "block_id": entry.block_id, "classification": entry.classification, "render_kind": entry.render_kind,
        "rendered": bool(entry.rendered), "fallback_reason": entry.fallback_reason,
        "component_id": entry.component_id, "component_kind": entry.component_kind,
    }


def _stable_json_value(value):
    if isinstance(value, Mapping):
        return {str(k): _stable_json_value(value[k]) for k in sorted(value, key=str)}
    if isinstance(value, (list, tuple)):
        return [_stable_json_value(item) for item in value]
    return value


def render_plan_to_json(plan: PageRenderPlan, validation_results: dict | list | None = None) -> dict:
    return {
        "page_num": int(plan.page_num),
        "page_size": None if plan.page_size is None else [float(v) for v in plan.page_size],
        "output_page_num": plan.output_page_num,
        "render_items": [render_item_to_json(item) for item in plan.items],
        "coverage_ledger": [coverage_entry_to_json(entry) for entry in plan.ledger],
        "components": ownership.components_to_json(plan.components),
        "ownership_ledger": ownership.ownership_ledger_to_json(plan.page_num, plan.components),
        "ownership_validation": ownership.ownership_validation_to_json(plan.ownership_validation),
        "protected_regions": [{"bbox": bbox_to_json(box)} for box in plan.protected_boxes],
        "validation_results": _stable_json_value(validation_results) if validation_results is not None else [],
    }


def render_plan_json_dumps(plan: PageRenderPlan, validation_results: dict | list | None = None) -> str:
    return json.dumps(render_plan_to_json(plan, validation_results), ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def load_render_plan_artifact(path: str | Path) -> PageRenderPlan:
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ValueError(f"invalid render plan {path}: {exc}") from exc
    return render_plan_from_json(data, source=str(path))


def render_plan_from_json(plan: dict, *, source: str = "<memory>") -> PageRenderPlan:
    """Validate and construct a PageRenderPlan from JSON in a single pass."""
    def req(cond, field_name):
        if not cond:
            raise ValueError(f"invalid render plan {source}: {field_name}")

    def nums(val, length):
        return isinstance(val, list) and len(val) == length and all(type(v) in (int, float) and math.isfinite(v) for v in val)

    def parse_box(val, field_name):
        req(nums(val, 4) and val[0] <= val[2] and val[1] <= val[3], field_name)
        return tuple(val)

    req(isinstance(plan, dict), "expected object")
    req(type(plan.get("page_num")) is int and plan["page_num"] > 0, "page_num")
    req(isinstance(plan.get("render_items"), list), "render_items")

    items: list[RenderItem] = []
    for idx, item in enumerate(plan["render_items"]):
        f = f"render_items[{idx}]"
        req(isinstance(item, dict), f)
        req(item.get("kind") in (TEXT_RENDER_KINDS | {"original_image_clip"}), f + ".kind")
        req(isinstance(item.get("source_ids"), list) and all(isinstance(v, str) for v in item["source_ids"]), f + ".source_ids")
        bbox = parse_box(item.get("bbox"), f + ".bbox")
        if item["kind"] != "original_image_clip":
            req(isinstance(item.get("text"), str), f + ".text")
        for name in ("text", "style_name", "fallback_reason", "component_id", "component_kind", "layout_role", "font_policy"):
            req(isinstance(item.get(name, ""), str), f + "." + name)
        raw_spans = item.get("text_spans", [])
        req(isinstance(raw_spans, list), f + ".text_spans")
        spans = []
        for s in raw_spans:
            req(isinstance(s, dict) and isinstance(s.get("source_id"), str) and s["source_id"] in item["source_ids"]
                and type(s.get("start")) is int and type(s.get("end")) is int and 0 <= s["start"] < s["end"]
                and isinstance(s.get("component_id", ""), str), f + ".text_spans")
            spans.append(TextSpan(**s))
        size = item.get("font_size")
        req(size is None or (type(size) in (int, float) and math.isfinite(size) and size > 0), f + ".font_size")
        xref = item.get("source_image_xref")
        req(xref is None or (type(xref) is int and xref >= 0 and item["kind"] == "original_image_clip"), f + ".source_image_xref")
        color = item.get("color", [0, 0, 0])
        req(nums(color, 3), f + ".color")
        fields = {k: item[k] for k in RenderItem.__dataclass_fields__ if k in item}
        fields.update(bbox=bbox, color=tuple(color), text_spans=spans)
        items.append(RenderItem(**fields))

    for name in ("coverage_ledger", "protected_regions", "components"):
        recs = plan.get(name, [])
        req(isinstance(recs, list) and all(isinstance(v, dict) for v in recs), name)
    for region in plan.get("protected_regions", []):
        parse_box(region.get("bbox"), "protected_regions.bbox")

    coverage: list[CoverageSource] = []
    for entry in plan.get("coverage_ledger", []):
        for name in ("block_id", "classification", "render_kind"):
            req(isinstance(entry.get(name), str) and bool(entry[name]), "coverage_ledger." + name)
        req(type(entry.get("rendered")) is bool, "coverage_ledger.rendered")
        for name in ("component_id", "component_kind"):
            req(isinstance(entry.get(name, ""), str), "coverage_ledger." + name)
        if entry["rendered"] and entry["render_kind"] != "skip_explicitly":
            req(any(i.kind == entry["render_kind"] and entry["block_id"] in i.source_ids for i in items),
                "coverage_ledger has rendered entry without matching render item")
        obligation = CoverageSource(entry["block_id"], entry["classification"], entry["render_kind"] == "skip_explicitly",
                                    entry.get("component_id", ""), entry.get("component_kind", ""))
        if obligation not in coverage:
            coverage.append(obligation)

    components = []
    for c in plan.get("components", []):
        req(isinstance(c.get("component_id"), str), "components.component_id")
        req(c.get("component_kind") in ownership.COMPONENT_KINDS, "components.component_kind")
        req(isinstance(c.get("source_ids"), list) and all(isinstance(v, str) for v in c["source_ids"]), "components.source_ids")
        sbox = parse_box(c.get("source_bbox"), "components.source_bbox")
        cbox = parse_box(c["clip_bbox"], "components.clip_bbox") if c.get("clip_bbox") is not None else None
        req(isinstance(c.get("reason_codes", []), list) and all(isinstance(v, str) for v in c.get("reason_codes", [])), "components.reason_codes")
        components.append(ownership.PageComponent(
            c["component_id"], c["component_kind"], list(c["source_ids"]), sbox, cbox,
            c.get("confidence", ownership.CONFIDENCE_CONSERVATIVE), list(c.get("reason_codes", [])), c.get("parent_component_id", ""),
        ))

    if plan.get("page_size") is not None:
        req(nums(plan["page_size"], 2) and min(plan["page_size"]) > 0, "page_size")
    if plan.get("output_page_num") is not None:
        req(type(plan["output_page_num"]) is int and plan["output_page_num"] > 0, "output_page_num")

    validation = plan.get("ownership_validation", {})
    req(isinstance(validation, dict) and isinstance(validation.get("issues", []), list), "ownership_validation")
    own_issues = []
    for issue in validation.get("issues", []):
        req(isinstance(issue, dict) and issue.get("severity") in {"error", "warning"}, "ownership issue severity")
        req(isinstance(issue.get("issue_code"), str) and isinstance(issue.get("message"), str), "ownership issue identity")
        req(isinstance(issue.get("bboxes", []), list), "ownership issue bboxes")
        bboxes = [parse_box(v, "ownership issue bbox") for v in issue.get("bboxes", [])]
        own_issues.append(ownership.OwnershipIssue(
            issue["issue_code"], issue["severity"], issue.get("page_num", plan["page_num"]), issue["message"],
            list(issue.get("source_ids", [])), list(issue.get("component_ids", [])), bboxes,
        ))
    return PageRenderPlan(
        page_num=plan["page_num"], items=items, coverage=coverage, components=components,
        ownership_validation=ownership.OwnershipValidationResult(own_issues),
        page_size=tuple(plan["page_size"]) if plan.get("page_size") else None,
        output_page_num=plan.get("output_page_num"),
    )


def render_plan_artifact_path(job_paths, page_num: int) -> Path | None:
    if not job_paths:
        return None
    if job_paths.get("plans_dir"):
        return Path(job_paths["plans_dir"]) / f"page-{page_num:03d}.render-plan.json"
    if job_paths.get("job_dir"):
        return Path(job_paths["job_dir"]) / "plans" / f"page-{page_num:03d}.render-plan.json"
    return None


def write_render_plan_artifact(plan: PageRenderPlan, validation_results: dict, job_paths) -> Path | None:
    path = render_plan_artifact_path(job_paths, plan.page_num)
    if path is None:
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_plan_json_dumps(plan, validation_results=validation_results), encoding="utf-8")
    return path


def try_write_render_plan_artifact(plan: PageRenderPlan, validation_results: dict, job_paths) -> Path | None:
    try:
        return write_render_plan_artifact(plan, validation_results, job_paths)
    except Exception as exc:  # noqa: BLE001
        print(f"warning: failed to write render plan artifact for page {plan.page_num}: {exc}", file=sys.stderr)
        return None


def validate_plan_coverage(page_num: int, blocks, plan: PageRenderPlan) -> list[str]:
    errors, ledger_by_id, items_by_id = [], {}, {}
    for item in plan.items:
        for sid in item.source_ids:
            items_by_id.setdefault(sid, []).append(item)
    for entry in plan.ledger:
        ledger_by_id.setdefault(entry.block_id, []).append(entry)
        if entry.component_kind == ownership.COMPONENT_KIND_VISUAL and entry.render_kind != "original_image_clip":
            errors.append(f"page {page_num} block {entry.block_id} visual component is not an image clip")
    for block in blocks:
        if is_trivial_keep(normalize_text(block.get("text", ""))):
            continue
        bid = block["id"]
        entries = ledger_by_id.get(bid, [])
        if not entries:
            errors.append(f"page {page_num} block {bid} has no coverage entry")
            continue
        source_box = tuple(float(block[k]) for k in ("xMin", "yMin", "xMax", "yMax")) if all(k in block for k in ("xMin", "yMin", "xMax", "yMax")) else None
        for entry in entries:
            if entry.component_kind == ownership.COMPONENT_KIND_VISUAL and entry.render_kind != "original_image_clip":
                continue
            if not entry.rendered:
                errors.append(f"page {page_num} block {bid} is marked unrendered")
            elif entry.render_kind == "skip_explicitly":
                if entry.classification not in ALLOWED_SKIP_CLASSES:
                    errors.append(f"page {page_num} block {bid} has illegal skip class {entry.classification}")
            elif not any(item.kind == entry.render_kind for item in items_by_id.get(bid, [])):
                errors.append(f"page {page_num} block {bid} has no matching {entry.render_kind} render item")
            elif entry.render_kind == "original_image_clip" and source_box and bbox_area(source_box) > 0:
                if not any(bbox_overlap_area(source_box, i.bbox) > 0.5 for i in items_by_id.get(bid, []) if i.kind == "original_image_clip"):
                    errors.append(f"page {page_num} block {bid} is outside its image clip")
    return errors


def validate_source_image_coverage(plan: PageRenderPlan, source_images: list[RenderItem]) -> list[str]:
    if not source_images:
        return []
    ledger, errors = plan.ledger, []
    for source in source_images:
        for sid in source.source_ids:
            entries = [e for e in ledger if e.block_id == sid]
            remaining = [source.bbox]
            for item in plan.items:
                if item.kind == "original_image_clip" and sid in item.source_ids:
                    remaining = [piece for box in remaining for piece in subtract_bbox(box, item.bbox)]
            if not entries or any(not e.rendered or e.render_kind != "original_image_clip" for e in entries) or sum(bbox_area(b) for b in remaining) > 0.01:
                errors.append(f"page {plan.page_num} source image {sid} is not fully covered")
    return errors


def bbox_significantly_overlaps_protected(box, protected_box) -> bool:
    return bbox_overlap_height(box, protected_box) > 6.0 and bbox_overlap_area(box, protected_box) > min(bbox_area(box), bbox_area(protected_box)) * 0.05


def overlapping_protected_items(text, protected_items, components):
    for image in protected_items:
        if not bbox_significantly_overlaps_protected(text.bbox, image.bbox):
            continue
        if text.kind == "original_selectable_text" and image.source_image_xref is not None:
            overlap = bbox_intersection(text.bbox, image.bbox)
            if any(c.component_id == text.component_id and set(text.source_ids).issubset(c.source_ids)
                   and bbox_contains(overlap, c.source_bbox, tolerance=0.0) for c in components):
                continue
        yield image


def validate_plan_ownership(plan: PageRenderPlan, blocks) -> ownership.OwnershipValidationResult:
    return ownership.OwnershipValidationResult(
        ownership.validate_ownership(plan.page_num, blocks, plan.components).issues
        + ownership.validate_render_layer_exclusivity(plan, plan.components).issues
    )


def plan_bounds_violations(plan: PageRenderPlan, page_size, *, page_tolerance: float = 6.0):
    w, h = page_size
    for item in plan.items:
        x0, y0, x1, y1 = item.bbox
        if x0 < -page_tolerance or y0 < -page_tolerance or x1 > w + page_tolerance or y1 > h + page_tolerance:
            yield item


def plan_protected_overlap_violations(plan: PageRenderPlan):
    protected = [item for item in plan.items if item.kind == "original_image_clip"]
    for item in plan.items:
        if item.kind in TEXT_RENDER_KINDS:
            for protected_item in overlapping_protected_items(item, protected, plan.components):
                yield item, protected_item


def plan_text_overlap_violations(plan: PageRenderPlan):
    text_items = [item for item in plan.items if item.kind in TEXT_RENDER_KINDS and bbox_area(item.bbox) > 0]
    for idx, left in enumerate(text_items):
        for right in text_items[idx + 1 :]:
            if text_boxes_significantly_overlap(left.bbox, right.bbox):
                yield left, right


def validate_plan_layout(plan: PageRenderPlan, page_size) -> list[str]:
    return [f"page {plan.page_num} item {i.source_ids} outside page bounds" for i in plan_bounds_violations(plan, page_size)] + [
        f"page {plan.page_num} text {i.source_ids} overlaps protected {p.source_ids}" for i, p in plan_protected_overlap_violations(plan)
    ]


def validate_plan_text_overlaps(plan: PageRenderPlan) -> list[str]:
    return [
        f"page {plan.page_num} text {l.source_ids or l.fallback_reason} overlaps text {r.source_ids or r.fallback_reason}"
        for l, r in plan_text_overlap_violations(plan)
    ]


def text_boxes_significantly_overlap(left, right) -> bool:
    return bbox_overlap_height(left, right) > 3.0 and bbox_overlap_area(left, right) > min(bbox_area(left), bbox_area(right)) * 0.12


def ledger_classifications(plan: PageRenderPlan) -> dict[str, str]:
    return {entry.block_id: entry.classification for entry in plan.coverage}
