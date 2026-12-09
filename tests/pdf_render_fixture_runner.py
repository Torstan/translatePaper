from dataclasses import dataclass
import json
from pathlib import Path

import classify
from geometry import bbox_area, bbox_overlap_area
import pipeline as pdf
import render_plan


@dataclass(frozen=True)
class RenderPlanFixture:
    page_num: int
    blocks: list[dict]
    translations: dict[str, str]
    expected_plan: dict
    plan: render_plan.PageRenderPlan


def iter_render_plan_fixtures(fixture_root: Path, document_slug: str, *, page_size=(623, 801)):
    load = lambda p: json.loads(p.read_text(encoding="utf-8"))
    source_dir = fixture_root / "source_pages" / document_slug
    sources = [(p, load(p)) for p in sorted(source_dir.glob("page-*.json"))]
    marked = dict(classify.mark_running_headers([(int(s["page"]), s["blocks"]) for _, s in sources]))
    for source_path, source in sources:
        page_num = int(source["page"])
        translations = load(fixture_root / "translations" / document_slug / f"page-{page_num:03d}.json")
        expected_plan = load(fixture_root / "expected_plans" / document_slug / f"page-{page_num:03d}.json")
        for name, comp in (("translations", translations), ("expected_plans", expected_plan)):
            if comp.get("document") != source.get("document") or int(comp.get("page", -1)) != page_num:
                raise AssertionError(f"{name} fixture does not match {source_path.name}")
        blocks = marked[page_num]
        final = pdf.finalize_translations([(page_num, blocks)], translations["translations"])
        plan = pdf.build_page_render_plan(page_num, blocks, final, page_size=page_size)
        yield RenderPlanFixture(page_num, blocks, final, expected_plan, plan)


def _fail(f: RenderPlanFixture, a: dict, msg: str) -> None:
    summary = f" ({a['summary']})" if a.get("summary") else ""
    raise AssertionError(f"page {f.page_num} assertion {a.get('expect')!r}{summary}: {msg}")


def _sids(a: dict) -> list[str]:
    if "source_ids" in a:
        return list(a["source_ids"])
    if "source_id" in a:
        return [a["source_id"]]
    raise AssertionError(f"assertion has no source_id/source_ids: {a}")


def _strs(val) -> list[str]:
    return [] if val is None else ([val] if isinstance(val, str) else list(val))


def _contains(text: str, expected: str, *, ref: bool = False) -> bool:
    if expected in text or " ".join(text.split()) and " ".join(expected.split()) in " ".join(text.split()):
        return True
    if not ref:
        return False
    ct = "".join(c.lower() for c in text if c.isalnum())
    ce = "".join(c.lower() for c in expected if c.isalnum())
    return bool(ce and ce in ct)


def _items_for(pj: dict, sid: str, kind: str | None = None) -> list[dict]:
    return [i for i in pj["render_items"] if sid in i.get("source_ids", []) and (kind is None or i["kind"] == kind)]


def _joined(items: list[dict]) -> str:
    return "\n".join(i.get("text", "") for i in items if i.get("text"))


def _valid_split_ledger(pj: dict, sid: str) -> bool:
    comps = [c for c in pj.get("components", []) if sid in c.get("source_ids", []) and "mixed_visual_body_split" in c.get("reason_codes", [])]
    vis = [c for c in comps if c.get("component_kind") == "visual"]
    txt = [c for c in comps if c.get("component_kind") == "translated_text"]
    if len(vis) != 1 or len(txt) != 1 or txt[0].get("parent_component_id") != vis[0].get("component_id"):
        return False
    entries = [e for e in pj["coverage_ledger"] if e["block_id"] == sid]
    return len(entries) == 2 and {(e.get("render_kind"), e.get("component_id"), e.get("component_kind")) for e in entries} == {
        ("original_image_clip", vis[0]["component_id"], "visual"),
        ("translated_text", txt[0]["component_id"], "translated_text"),
    }


def _assert_coverage_ledger_complete(f: RenderPlanFixture, pj: dict) -> None:
    expected = {b["id"] for b in f.blocks if classify.normalize_text(b.get("text", ""))}
    ledger_ids = [e["block_id"] for e in pj["coverage_ledger"]]
    actual = {s for s in ledger_ids if s}
    dups = sorted(s for s in actual if ledger_ids.count(s) > 1 and not _valid_split_ledger(pj, s))
    missing, extra = sorted(expected - actual), sorted(actual - expected)
    errs = render_plan.validate_plan_coverage(f.page_num, f.blocks, f.plan)
    if dups or missing or extra or errs:
        raise AssertionError(f"page {f.page_num} coverage ledger mismatch: missing={missing}, extra={extra}, duplicates={dups}, validation_errors={errs}")


def _assert_ledger_entry(f: RenderPlanFixture, pj: dict, a: dict) -> None:
    sid = a["source_id"]
    entries = [e for e in pj["coverage_ledger"] if e["block_id"] == sid]
    if not entries:
        _fail(f, a, f"missing coverage ledger entry for {sid}")
    if len(entries) > 1 and not _valid_split_ledger(pj, sid):
        _fail(f, a, f"{sid} has invalid duplicate coverage entries: {entries}")
    checks = [(field, a[field]) for field in ("classification", "render_kind", "fallback_reason") if field in a]
    if checks and not any(all(e.get(field) == val for field, val in checks) for e in entries):
        _fail(f, a, f"{sid} has no ledger entry matching {dict(checks)}; entries were {entries}")


def _assert_translated_text(f: RenderPlanFixture, pj: dict, a: dict) -> None:
    sid, style = a["source_id"], a.get("style_name")
    items = _items_for(pj, sid, "translated_text")
    if not items:
        _fail(f, a, f"{sid} is not rendered as translated_text")
    styled = [i for i in items if style is None or i.get("style_name") == style]
    if not styled:
        _fail(f, a, f"{sid} styles are {sorted({i.get('style_name', '') for i in items})}, expected {style!r}")
    text = _joined(styled)
    for exp in _strs(a.get("text_contains")):
        if not _contains(text, exp):
            _fail(f, a, f"text does not contain {exp!r}; rendered text was {text!r}")


def _assert_original_image_clip(f: RenderPlanFixture, pj: dict, a: dict) -> None:
    sids = _sids(a)
    if missing := [s for s in sids if not _items_for(pj, s, "original_image_clip")]:
        _fail(f, a, f"source IDs are not in original_image_clip items: {missing}")
    if not (cons := a.get("bbox_constraints")):
        return
    matches = [i for i in pj["render_items"] if i["kind"] == "original_image_clip" and set(sids) <= set(i.get("source_ids", []))]
    if not matches:
        _fail(f, a, f"no single original_image_clip contains all source IDs {sids}")
    ok = lambda box: (
        (cons.get("min") is None or all(v >= lo for v, lo in zip(box, cons["min"])))
        and (cons.get("max") is None or all(v <= hi for v, hi in zip(box, cons["max"])))
        and any(all(abs(x - y) <= 0.01 for x, y in zip(r["bbox"], box)) for r in pj["protected_regions"])
    )
    if not any(ok(i["bbox"]) for i in matches):
        _fail(f, a, f"no protected image clip bbox satisfies {cons}; matching bboxes were {[i['bbox'] for i in matches]}")


def _assert_not_in_source_ids(f: RenderPlanFixture, pj: dict, a: dict) -> None:
    tid = a["target_source_id"]
    items = _items_for(pj, tid, "original_image_clip")
    if not items:
        _fail(f, a, f"{tid} is not in an original_image_clip item")
    forbidden = set(_sids(a))
    for item in items:
        if bad := sorted(forbidden & set(item.get("source_ids", []))):
            _fail(f, a, f"{tid} clip unexpectedly includes source IDs {bad}")


def _assert_reference_original_text(f: RenderPlanFixture, pj: dict, a: dict) -> None:
    items = [i for i in pj["render_items"] if i["kind"] == "original_selectable_text" and (i.get("style_name") == "reference" or i.get("fallback_reason", "").startswith("reference_original"))]
    if not items:
        _fail(f, a, "no original selectable reference text items were rendered")
    text = _joined(items)
    for exp in _strs(a.get("text_contains")):
        if not _contains(text, exp, ref=True):
            _fail(f, a, f"reference text does not contain {exp!r}")


def _assert_translated_text_excludes(f: RenderPlanFixture, pj: dict, a: dict) -> None:
    sid = a["source_id"]
    items = _items_for(pj, sid, "translated_text")
    if not items:
        if not a.get("allow_missing_translated_text"):
            _fail(f, a, f"{sid} is not rendered as translated_text")
        return
    text = _joined(items)
    for excl in _strs(a.get("text_excludes")):
        if _contains(text, excl):
            _fail(f, a, f"translated text for {sid} contains excluded text {excl!r}")


def _assert_max_visible_gap(f: RenderPlanFixture, pj: dict, a: dict) -> None:
    sids = set(_sids(a))
    if missing := sorted(s for s in sids if not _items_for(pj, s)):
        _fail(f, a, f"source IDs have no render items for gap check: {missing}")
    selected = sorted([i for i in pj["render_items"] if sids & set(i.get("source_ids", []))], key=lambda i: (i["bbox"][1], i["bbox"][0]))
    if len(selected) >= 2:
        gap = max((max(0.0, nxt["bbox"][1] - cur["bbox"][3]) for cur, nxt in zip(selected, selected[1:])), default=0.0)
        if gap > float(a["max_points"]):
            _fail(f, a, f"visible gap is {gap:.2f}pt, expected at most {float(a['max_points']):.2f}pt")


def _assert_ownership_validation_ok(f: RenderPlanFixture, pj: dict, a: dict) -> None:
    if issues := (pj.get("ownership_validation") or {}).get("issues", []):
        _fail(f, a, f"ownership validation has errors: {issues}")


def _assert_component_contains(f: RenderPlanFixture, pj: dict, a: dict) -> None:
    sids, kind = set(_sids(a)), a.get("component_kind")
    if not any(sids <= set(c.get("source_ids", [])) and (kind is None or c.get("component_kind") == kind) for c in pj["components"]):
        _fail(f, a, f"no {kind!r} component contains {sorted(sids)}")


def _assert_component_kind_for_source(f: RenderPlanFixture, pj: dict, a: dict) -> None:
    sid, expected = a["source_id"], a["component_kind"]
    actual = [c.get("component_kind") for c in pj["components"] if sid in c.get("source_ids", [])]
    if actual != [expected]:
        _fail(f, a, f"{sid} component kinds are {actual}, expected exactly {[expected]}")


def _assert_source_not_rendered_as(f: RenderPlanFixture, pj: dict, a: dict) -> None:
    if _items_for(pj, a["source_id"], a["render_kind"]):
        _fail(f, a, f"{a['source_id']} is unexpectedly rendered as {a['render_kind']}")


def _assert_no_text_over_component(f: RenderPlanFixture, pj: dict, a: dict) -> None:
    sids = set(_sids(a))
    comps = [c for c in pj["components"] if sids <= set(c.get("source_ids", []))]
    if not comps or not (cbox := comps[0].get("clip_bbox") or comps[0].get("source_bbox")):
        _fail(f, a, f"no component with bbox contains {sorted(sids)}")
    offenders = [
        i.get("source_ids", []) for i in pj["render_items"]
        if i.get("kind") in {"translated_text", "original_selectable_text"} and not (sids & set(i.get("source_ids", [])))
        and bbox_overlap_area(i["bbox"], cbox) > min(bbox_area(i["bbox"]), bbox_area(cbox)) * 0.05
    ]
    if offenders:
        _fail(f, a, f"text items overlap component {sorted(sids)}: {offenders}")


_HANDLERS = {
    "coverage_ledger_complete": lambda f, pj, a: None,
    "ledger_entry": _assert_ledger_entry,
    "ledger_entries": lambda f, pj, a: [_assert_ledger_entry(f, pj, {**a, "source_id": s}) for s in _sids(a)],
    "translated_text_style": _assert_translated_text,
    "translated_text": _assert_translated_text,
    "original_image_clip": _assert_original_image_clip,
    "not_in_source_ids": _assert_not_in_source_ids,
    "reference_original_text": _assert_reference_original_text,
    "translated_text_excludes": _assert_translated_text_excludes,
    "max_visible_gap": _assert_max_visible_gap,
    "ownership_validation_ok": _assert_ownership_validation_ok,
    "component_contains": _assert_component_contains,
    "component_kind_for_source": _assert_component_kind_for_source,
    "source_not_rendered_as": _assert_source_not_rendered_as,
    "no_text_over_component": _assert_no_text_over_component,
}


def assert_render_plan_fixture(fixture: RenderPlanFixture) -> None:
    plan_json = render_plan.render_plan_to_json(fixture.plan)
    _assert_coverage_ledger_complete(fixture, plan_json)
    assertions = fixture.expected_plan.get("assertions") or []
    if not assertions:
        raise AssertionError(f"page {fixture.page_num} has no expected plan assertions")
    for assertion in assertions:
        handler = _HANDLERS.get(assertion.get("expect"))
        if handler is None:
            _fail(fixture, assertion, f"unsupported expected plan assertion: {assertion.get('expect')!r}")
        handler(fixture, plan_json, assertion)
