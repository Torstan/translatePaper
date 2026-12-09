import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image, ImageDraw

import layout
import ownership
import qa_visual
import render_plan
from render_plan import CoverageSource, PageRenderPlan, RenderItem


def save_source_image(path, *dark_rectangles):
    with Image.new("RGB", (100, 100), "white") as image:
        draw = ImageDraw.Draw(image)
        for rect in dark_rectangles:
            draw.rectangle(rect, fill="black")
        image.save(path)


def body_flow_plan(second_top=90):
    items = [
        RenderItem("translated_text", ["p018b0001"], (10, 10, 80, 30), text="正文一", style_name="body", font_size=9.2),
        RenderItem("translated_text", ["p018b0002"], (10, second_top, 80, second_top + 20), text="正文二", style_name="body", font_size=9.2),
    ]
    return PageRenderPlan(18, items=items, page_size=(100, 140), coverage=[
        CoverageSource("p018b0001", "body"), CoverageSource("p018b0002", "body"),
    ])


def _run_clip_boundary_check(plan, dark_rects, *, source_blocks=None, search_margin=2.0):
    with tempfile.TemporaryDirectory() as tmp_dir:
        source_png = Path(tmp_dir) / f"page-{plan.page_num:03d}.png"
        save_source_image(source_png, *dark_rects)
        return source_png, qa_visual.detect_image_clip_boundary_issues(
            plan, source_png, page_size=(100, 100), source_blocks=source_blocks, search_margin=search_margin,
        )


class VisualQaChecksTests(unittest.TestCase):
    def test_loaded_plan_retains_drawing_contract_and_warning_severity(self):
        plan = PageRenderPlan(
            7, page_size=(100, 200), output_page_num=1,
            items=[RenderItem(
                "translated_text", ["b"], (10, 20, 80, 60), text="正文",
                font_size=12, style_name="body", color=(1, 1, 1),
                layout_role="visual_adjacent", font_policy="source_adapted",
            )],
            ownership_validation=ownership.OwnershipValidationResult([
                ownership.OwnershipIssue("missing_owner", "warning", 7, "missing source", ["b"]),
            ]),
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "plan.json"
            path.write_text(render_plan.render_plan_json_dumps(plan))
            loaded = render_plan.load_render_plan_artifact(path)
        self.assertEqual(loaded, plan)
        self.assertEqual(qa_visual.detect_ownership_issues(loaded)[0].severity, "warning")

    def test_plan_file_rejects_missing_or_malformed_drawing_data(self):
        valid_item = {"kind": "translated_text", "source_ids": ["b"], "bbox": [10, 10, 80, 40], "text": "正文"}
        bad_cov = {"block_id": "b", "classification": "body", "render_kind": "unrendered", "rendered": False, "component_id": ["bad"]}
        bad_comp = {"component_id": "c", "component_kind": "visual", "source_ids": ["b"], "source_bbox": [0, 0, 10, 10], "reason_codes": None}
        malformed = [
            ({"page_num": 1}, "broken-plan.json"),
            ({"page_num": True, "render_items": []}, "broken-plan.json"),
            ({"page_num": 1, "render_items": None}, "broken-plan.json"),
            ({"page_num": 1, "render_items": [{**valid_item, "kind": "invented"}]}, "broken-plan.json"),
            ({"page_num": 1, "render_items": [{**valid_item, "source_ids": "b"}]}, "broken-plan.json"),
            ({"page_num": 1, "render_items": [{**valid_item, "bbox": [10, 10, float("nan"), 40]}]}, "broken-plan.json"),
            ({"page_num": 1, "render_items": [{**valid_item, "bbox": [80, 10, 10, 40]}]}, "broken-plan.json"),
            ({"page_num": 1, "render_items": [{**valid_item, "text": None}]}, "broken-plan.json"),
            ({"page_num": 1, "render_items": [{k: v for k, v in valid_item.items() if k != "text"}]}, "broken-plan.json"),
            ({"page_num": 1, "render_items": [{**valid_item, "source_image_xref": 10}]}, "broken-plan.json"),
            ({"page_num": 1, "render_items": [], "coverage_ledger": {}}, "broken-plan.json"),
            ({"page_num": 1, "render_items": [], "coverage_ledger": [{}]}, "broken-plan.json"),
            ({"page_num": 1, "render_items": [], "coverage_ledger": [bad_cov]}, "coverage_ledger.component_id"),
            ({"page_num": 1, "render_items": [], "components": [{"source_bbox": [0, 0, float("inf"), 50]}]}, "broken-plan.json"),
            ({"page_num": 1, "render_items": [], "components": [bad_comp]}, "components.reason_codes"),
            ({"page_num": 1, "render_items": [], "page_size": [100, 0]}, "broken-plan.json"),
            ({"page_num": 1, "render_items": [], "ownership_validation": {"issues": None}}, "broken-plan.json"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "broken-plan.json"
            for payload, pattern in malformed:
                with self.subTest(payload=payload):
                    path.write_text(json.dumps(payload))
                    with self.assertRaisesRegex(ValueError, pattern):
                        qa_visual.generate_visual_qa_report([path], output_dir=root / "qa")
                    self.assertFalse((root / "qa/visual_qa_report.json").exists())

    def test_plan_file_requires_page_size_and_matching_rendered_ledger(self):
        item = {"kind": "translated_text", "source_ids": ["b"], "bbox": [10, 10, 80, 40], "text": "正文", "style_name": "body", "font_size": 1}
        entry = {"block_id": "b", "classification": "body", "render_kind": "translated_text", "rendered": True}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "plan.json"
            path.write_text(json.dumps({"page_num": 1, "render_items": [item]}))
            with self.assertRaisesRegex(ValueError, "page_size"):
                qa_visual.generate_visual_qa_report([path], output_dir=root / "qa")
            self.assertFalse((root / "qa/visual_qa_report.json").exists())
            report = qa_visual.generate_visual_qa_report([path], output_dir=root / "qa", page_size=(100, 100))
            self.assertIn("body_font_consistency", {i["category"] for i in json.loads(report.json_path.read_text())["issues"]})

            path.write_text(json.dumps({"page_num": 1, "page_size": [100, 100], "render_items": [], "coverage_ledger": [entry]}))
            with self.assertRaisesRegex(ValueError, "coverage_ledger"):
                qa_visual.generate_visual_qa_report([path], output_dir=root / "qa2")
            self.assertFalse((root / "qa2/visual_qa_report.json").exists())

            path.write_text(json.dumps({"page_num": 1, "page_size": [100, 100], "render_items": [], "coverage_ledger": [{**entry, "render_kind": "skip_explicitly"}]}))
            self.assertEqual(qa_visual.generate_visual_qa_report([path], output_dir=root / "qa3").error_count, 0)

    def test_blank_image_clip_detection(self):
        plan = PageRenderPlan(5, items=[RenderItem("original_image_clip", ["p005b0004"], (10, 10, 30, 30), fallback_reason="visual_region")])
        with tempfile.TemporaryDirectory() as tmp_dir:
            source_png = Path(tmp_dir) / "page-005.png"
            save_source_image(source_png)
            issues = qa_visual.detect_blank_image_clips(plan, source_png, page_size=(100, 100))
            self.assertEqual(len(issues), 1)
            self.assertEqual((issues[0].category, issues[0].severity, issues[0].page_num, issues[0].source_ids, issues[0].bbox, issues[0].render_kind),
                             ("blank_clip", "error", 5, ["p005b0004"], (10.0, 10.0, 30.0, 30.0), "original_image_clip"))
            self.assertEqual(issues[0].artifact_paths["source_png"], str(source_png))

            save_source_image(source_png, (12, 12, 16, 16))
            self.assertEqual(qa_visual.detect_blank_image_clips(plan, source_png, page_size=(100, 100)), [])

    def test_geometry_checks_bounds_protected_and_text_overlaps(self):
        cases = [
            ("text_protected_overlap", PageRenderPlan(9, items=[
                RenderItem("translated_text", ["p009b0001"], (10, 10, 80, 50), text="正文"),
                RenderItem("original_image_clip", ["p009b0002"], (20, 18, 90, 55)),
            ]), ["p009b0001"], (10, 60, 80, 80), 0),
            ("text_protected_overlap", PageRenderPlan(9, items=[
                RenderItem("translated_text", ["p009b0001"], (10, 10, 80, 50), text="正文"),
                RenderItem("original_image_clip", [], (20, 18, 90, 55)),
            ]), ["p009b0001"], (10, 60, 80, 80), 0),
            ("text_overlap", PageRenderPlan(10, items=[
                RenderItem("translated_text", ["p010b0001"], (10, 10, 70, 50), text="第一段"),
                RenderItem("original_selectable_text", ["p010b0002"], (20, 16, 80, 55), text="第二段"),
            ]), ["p010b0001", "p010b0002"], (10, 60, 70, 80), 1),
            ("text_overlap", PageRenderPlan(10, items=[
                RenderItem("translated_text", ["p010b0001"], (10, 10, 70, 50), text="第一段"),
                RenderItem("translated_text", ["p010b0001"], (20, 16, 80, 55), text="同源拆分"),
            ]), ["p010b0001", "p010b0001"], (10, 60, 70, 80), 1),
            ("page_bounds", PageRenderPlan(11, items=[
                RenderItem("translated_text", ["p011b0001"], (-12, 10, 40, 30), text="越界"),
            ]), ["p011b0001"], (10, 10, 40, 30), 0),
        ]
        for category, plan, expected_sources, clean_bbox, fix_idx in cases:
            with self.subTest(category=category, sources=expected_sources):
                issues = qa_visual.detect_geometry_issues(plan, page_size=(100, 100))
                self.assertEqual([(i.category, i.severity, i.source_ids) for i in issues], [(category, "error", expected_sources)])
                plan.items[fix_idx].bbox = clean_bbox
                self.assertEqual(qa_visual.detect_geometry_issues(plan, (100, 100)), [])

    def test_image_clip_boundary_checks_pixel_clipping_and_explanations(self):
        clipped_plan = PageRenderPlan(12, items=[RenderItem("original_image_clip", ["p012b0003"], (20, 20, 50, 50))])
        source_png, issues = _run_clip_boundary_check(clipped_plan, [(19, 30, 20, 40)])
        self.assertEqual(len(issues), 1)
        self.assertEqual((issues[0].category, issues[0].source_ids, issues[0].render_kind, issues[0].artifact_paths["source_png"]),
                         ("clipped_content", ["p012b0003"], "original_image_clip", str(source_png)))

        split_plan = PageRenderPlan(12, items=[
            RenderItem("original_image_clip", ["p012b0001"], (20, 20, 50, 50), component_id="p012c0001"),
            RenderItem("original_image_clip", ["p012b0002"], (20, 50, 30, 70), component_id="p012c0001"),
            RenderItem("original_image_clip", ["p012b0003"], (40, 50, 50, 70), component_id="p012c0001"),
        ], coverage=[CoverageSource("p012b0004", "body")])
        split_blocks = [{"id": "p012b0004", "text": "This translated body cell fills the split gap.", "xMin": 30, "yMin": 50, "xMax": 40, "yMax": 70}]

        cases = [
            ("sibling_covered", PageRenderPlan(12, items=[
                RenderItem("original_image_clip", ["p012b0003"], (20, 20, 50, 50), component_id="p012c0001"),
                RenderItem("original_image_clip", ["p012b0003"], (18, 20, 50, 50), component_id="p012c0001"),
            ]), [(19, 30, 20, 40)], None, 2.0, False),
            ("sibling_gap", PageRenderPlan(12, items=[
                RenderItem("original_image_clip", ["p012b0003"], (20, 20, 50, 50), component_id="p012c0001"),
                RenderItem("original_image_clip", ["p012b0003"], (54, 20, 80, 50), component_id="p012c0001"),
            ]), [(51, 30, 52, 40)], None, 2.0, True),
            ("split_edge_with_translated", split_plan, [(20, 50, 49, 52)], split_blocks, 4.0, False),
            ("tiny_edge_bleed", PageRenderPlan(12, items=[
                RenderItem("original_image_clip", ["p012b0003"], (20, 20, 50, 50), component_id="p012c0001"),
                RenderItem("original_image_clip", ["p012b0004"], (52, 20, 80, 50), component_id="p012c0001"),
            ]), [(51, 30, 51, 40)], None, 2.0, False),
            ("large_unexplained_bleed", PageRenderPlan(12, items=[
                RenderItem("original_image_clip", ["p012b0003"], (20, 20, 50, 50), component_id="p012c0001"),
                RenderItem("original_image_clip", ["p012b0004"], (56, 20, 80, 50), component_id="p012c0001"),
            ]), [(51, 30, 56, 40)], None, 2.0, True),
            ("away_from_edges", clipped_plan, [(30, 30, 40, 40)], None, 2.0, False),
            ("two_pt_padding", PageRenderPlan(24, items=[RenderItem("original_image_clip", ["p024b0001"], (18, 20, 50, 50))]),
             [(20, 30, 21, 40)], None, 2.0, False),
            ("inside_clip_edge", PageRenderPlan(24, items=[RenderItem("original_image_clip", ["p024b0001"], (20, 20, 50, 50))]),
             [(20, 30, 21, 40)], None, 2.0, False),
        ]
        for label, plan, dark_rects, blocks, margin, expect_clipped in cases:
            with self.subTest(case=label):
                _, found = _run_clip_boundary_check(plan, dark_rects, source_blocks=blocks, search_margin=margin)
                self.assertEqual("clipped_content" in {i.category for i in found}, expect_clipped)

    def test_style_checks_hierarchy_and_body_font_policy(self):
        missing_size = render_plan.render_plan_from_json({
            "page_num": 1,
            "render_items": [{"kind": "translated_text", "source_ids": ["b"], "bbox": [0, 0, 100, 50], "text": "正文", "style_name": "body"}],
        })
        self.assertEqual([i.category for i in qa_visual.detect_style_issues(missing_size)], ["body_font_consistency"])

        cases = [
            ("heading_mismatch", PageRenderPlan(15, items=[
                RenderItem("translated_text", ["p015b0001"], (10, 10, 80, 30), text="标题", style_name="body", font_size=9.2),
            ], coverage=[CoverageSource("p015b0001", "heading")]), [("style_hierarchy", ["p015b0001"])]),
            ("heading_as_subheading_ok", PageRenderPlan(15, items=[
                RenderItem("translated_text", ["p015b0001"], (10, 10, 80, 30), text="3.1 子标题", style_name="subheading", font_size=10.2),
            ], coverage=[CoverageSource("p015b0001", "heading")]), []),
            ("body_font_drift", PageRenderPlan(16, items=[
                RenderItem("translated_text", ["p016b0001"], (10, 10, 80, 30), text="正文一", style_name="body", font_size=9.2),
                RenderItem("translated_text", ["p016b0002"], (10, 40, 80, 60), text="正文二", style_name="body", font_size=8.0),
            ], coverage=[CoverageSource("p016b0001", "body"), CoverageSource("p016b0002", "body")]),
             [("body_font_consistency", ["p016b0002"])]),
            ("compact_policy_ok", PageRenderPlan(16, items=[
                RenderItem("translated_text", ["p016b0001"], (10, 10, 80, 30), text="压缩正文", style_name="body",
                           font_size=8.0, fallback_reason="body_flow_compact", layout_role="body_flow", font_policy="compact_body_flow"),
                RenderItem("translated_text", ["p016b0002"], (10, 40, 80, 60), text="正常正文", style_name="body", font_size=9.2),
            ], coverage=[CoverageSource("p016b0001", "body"), CoverageSource("p016b0002", "body")]), []),
        ]
        for label, plan, expected in cases:
            with self.subTest(case=label):
                self.assertEqual([(i.category, i.source_ids) for i in qa_visual.detect_style_issues(plan)], expected)

    def test_body_flow_whitespace_severity_and_barriers(self):
        self.assertEqual(qa_visual.detect_body_flow_whitespace_issues(body_flow_plan(second_top=38)), [])
        for options, severity in (({}, "warning"), ({"strict": True}, "error")):
            with self.subTest(severity=severity):
                issues = qa_visual.detect_body_flow_whitespace_issues(body_flow_plan(), **options)
                self.assertEqual([(i.category, i.severity, i.source_ids) for i in issues],
                                 [("body_flow_whitespace", severity, ["p018b0001", "p018b0002"])])

        barriers = [
            ("figure", RenderItem("original_image_clip", ["fig"], (10, 40, 80, 80)), "figure_region", False),
            ("source-less clip", RenderItem("original_image_clip", [], (10, 42, 80, 76)), "", False),
            ("thin sliver", RenderItem("original_image_clip", ["fig"], (10, 40, 80, 41)), "figure_region", True),
            ("reference", RenderItem("original_selectable_text", ["ref"], (15, 45, 70, 55), text="anchor", style_name="reference", font_size=7), "reference", True),
            ("subheading", RenderItem("translated_text", ["head"], (10, 50, 80, 66), text="2.1 小节", style_name="subheading", font_size=10.2), "subheading", False),
            ("other column", RenderItem("translated_text", ["right"], (120, 45, 190, 65), text="右栏正文", style_name="body", font_size=9.2), "body", True),
        ]
        for label, item, classification, reports_gap in barriers:
            with self.subTest(barrier=label):
                plan = body_flow_plan()
                plan.items.insert(1, item)
                for sid in item.source_ids:
                    plan.coverage.append(CoverageSource(sid, classification))
                issues = qa_visual.detect_body_flow_whitespace_issues(plan)
                expected = [("body_flow_whitespace", ["p018b0001", "p018b0002"])] if reports_gap else []
                self.assertEqual([(i.category, i.source_ids) for i in issues], expected)


class VisualQaReportTests(unittest.TestCase):
    def test_report_agrees_for_live_plan_and_saved_artifact(self):
        plan = PageRenderPlan(
            page_num=31, page_size=(100, 100),
            items=[
                RenderItem("translated_text", ["body"], (10, 10, 80, 50), text="正文内容。", font_size=1, style_name="body"),
                RenderItem("original_image_clip", ["visual"], (50, 20, 90, 60)),
            ],
            coverage=[CoverageSource("body", "body"), CoverageSource("visual", "figure_region")],
            ownership_validation=ownership.OwnershipValidationResult([
                ownership.OwnershipIssue("missing_owner", "warning", 31, "source block has no owner", source_ids=["body"]),
            ]),
        )
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            artifact = root / "page-031.render-plan.json"
            artifact.write_text(render_plan.render_plan_json_dumps(plan), encoding="utf-8")
            live = qa_visual.generate_visual_qa_report([artifact], plans=[plan], output_dir=root / "live")
            saved = qa_visual.generate_visual_qa_report([artifact], output_dir=root / "saved")
            live_payload = json.loads(live.json_path.read_text(encoding="utf-8"))
            saved_payload = json.loads(saved.json_path.read_text(encoding="utf-8"))
            saved_md = saved.markdown_path.read_text(encoding="utf-8")
        self.assertEqual(live_payload, saved_payload)
        self.assertEqual((saved_payload["checked_pages"], saved_payload["warning_count"]), ([31], 1))
        self.assertEqual({i["category"] for i in live_payload["issues"]}, {"missing_ownership", "text_protected_overlap", "body_font_consistency"})
        self.assertIn("missing_ownership", saved_md)

    def test_detect_ownership_issues_maps_validation_codes(self):
        plan = PageRenderPlan(21, ownership_validation=ownership.OwnershipValidationResult([
            ownership.OwnershipIssue("duplicate_owner", "error", 21, "dup", source_ids=["p021b0001"], component_ids=["p021c0001", "p021c0002"], bboxes=[(10, 20, 30, 40)]),
            ownership.OwnershipIssue("text_over_visual_component", "warning", 21, "overlap", source_ids=["p021b0002"], component_ids=["p021c0003", "p021c0002"], bboxes=[(11, 21, 31, 41)]),
            ownership.OwnershipIssue("visual_clip_overcaptures_translated_component", "error", 21, "overcap", source_ids=["p021b0003"], component_ids=["p021c0004"], bboxes=[(12, 22, 32, 42)]),
            ownership.OwnershipIssue("missing_owner", "error", 21, "missing", source_ids=["p021b0004"]),
            ownership.OwnershipIssue("invalid_owner", "warning", 21, "invalid", source_ids=["p021b0005"]),
            ownership.OwnershipIssue("ownership_violation", "error", 21, "violation", source_ids=["p021b0006"]),
        ]))
        issues = qa_visual.detect_ownership_issues(plan)
        self.assertEqual([i.category for i in issues],
                         ["duplicate_ownership", "text_over_visual", "visual_overcapture", "missing_ownership", "invalid_ownership", "ownership_violation"])
        self.assertEqual([i.render_kind for i in issues], ["ownership"] * 6)
        self.assertEqual((issues[0].bbox, issues[1].severity, issues[1].artifact_paths, issues[3].artifact_paths),
                         ((10.0, 20.0, 30.0, 40.0), "warning", {"component_ids": "p021c0002,p021c0003"}, {}))

    def test_write_visual_qa_report_is_deterministic(self):
        issues = [
            qa_visual.VisualQaIssue("blank_clip", "error", 2, "blank image clip", ["p002b0003"], (1, 2, 3, 4),
                                    "original_image_clip", {"source_png": "/tmp/source/page-002.png"}),
            qa_visual.VisualQaIssue("style", "warning", 1, "heading style mismatch"),
        ]
        with tempfile.TemporaryDirectory() as tmp_dir:
            out = Path(tmp_dir)
            first = qa_visual.write_visual_qa_report(issues, out, checked_pages=[2, 1])
            first_json, first_md = first.json_path.read_bytes(), first.markdown_path.read_bytes()
            repeated = qa_visual.write_visual_qa_report(issues, out, checked_pages=[2, 1])
            self.assertEqual(first_json, repeated.json_path.read_bytes())
            self.assertEqual(first_md, repeated.markdown_path.read_bytes())
            payload = json.loads(first_json.decode("utf-8"))
            report_md = first_md.decode("utf-8")
        self.assertEqual((first.issue_count, first.error_count, first.warning_count), (2, 1, 1))
        self.assertEqual((payload["checked_pages"], payload["highest_severity"]), ([1, 2], "error"))
        self.assertEqual([i["category"] for i in payload["issues"]], ["style", "blank_clip"])
        self.assertIn("# Visual QA Report", report_md)
        self.assertIn("blank_clip", report_md)

    def test_report_collects_geometry_style_and_source_image_findings_with_single_open(self):
        plan = PageRenderPlan(14, page_size=(100, 100), items=[
            RenderItem("original_image_clip", ["blank"], (10, 10, 30, 30)),
            RenderItem("original_image_clip", ["figure"], (60, 60, 90, 90)),
            RenderItem("translated_text", ["heading"], (-12, 40, 40, 55), text="标题", style_name="body", font_size=layout.BODY_FONT_SIZE),
        ], coverage=[
            CoverageSource("blank", "figure_region"), CoverageSource("figure", "figure_region"), CoverageSource("heading", "heading"),
        ])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            artifact = root / "page-014.render-plan.json"
            artifact.write_text(render_plan.render_plan_json_dumps(plan))
            source_png = root / "page-014.png"
            save_source_image(source_png, (59, 75, 60, 79))
            with patch.object(Image, "open", wraps=Image.open) as open_image:
                report = qa_visual.generate_visual_qa_report([artifact], output_dir=root, source_png_paths={14: source_png})
            open_image.assert_called_once_with(source_png)
            payload = json.loads(report.json_path.read_text())
        self.assertEqual(payload["issue_count"], 4)
        issues = {i["category"]: i for i in payload["issues"]}
        self.assertEqual(set(issues), {"blank_clip", "clipped_content", "page_bounds", "style_hierarchy"})
        self.assertEqual(issues["blank_clip"]["artifact_paths"]["source_png"], str(source_png))
        self.assertEqual(issues["page_bounds"]["bbox"], [-12, 40, 40, 55])

    def test_report_records_body_flow_whitespace_as_warning(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            artifact = root / "page-018.render-plan.json"
            artifact.write_text(render_plan.render_plan_json_dumps(body_flow_plan()))
            report = qa_visual.generate_visual_qa_report([artifact], output_dir=root)
            payload = json.loads(report.json_path.read_text())
        self.assertEqual((payload["issue_count"], payload["warning_count"], payload["error_count"]), (1, 1, 0))
        self.assertEqual([(i["category"], i["severity"]) for i in payload["issues"]], [("body_flow_whitespace", "warning")])


if __name__ == "__main__":
    unittest.main()
