import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image, ImageDraw

import qa_visual
import layout
import ownership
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
        RenderItem("translated_text", ["p018b0001"], (10, 10, 80, 30),
                   text="正文一", style_name="body", font_size=9.2),
        RenderItem("translated_text", ["p018b0002"], (10, second_top, 80, second_top + 20),
                   text="正文二", style_name="body", font_size=9.2),
    ]
    return PageRenderPlan(18, items=items, page_size=(100, 140), coverage=[
        CoverageSource("p018b0001", "body"), CoverageSource("p018b0002", "body"),
    ])


class VisualQaImageTests(unittest.TestCase):
    def test_loaded_plan_retains_drawing_contract_and_warning_severity(self):
        plan = render_plan.PageRenderPlan(
            7, page_size=(100, 200), output_page_num=1, coordinate_space="pixels",
            raster_size=(200, 400), items=[render_plan.RenderItem(
                "translated_text", ["b"], (10, 20, 80, 60), text="正文",
                font_size=12, style_name="body", color=(1, 1, 1),
                raster_lines=["正文"], raster_source_bbox=(8, 18, 82, 62),
                layout_role="callout", font_policy="source_adapted")],
            ownership_validation=ownership.OwnershipValidationResult([
                ownership.OwnershipIssue("missing_owner", "warning", 7, "missing source", ["b"])]),
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "plan.json"
            path.write_text(render_plan.render_plan_json_dumps(plan))
            loaded = render_plan.load_render_plan_artifact(path)
        self.assertIsInstance(loaded, render_plan.PageRenderPlan)
        self.assertEqual(loaded, plan)
        self.assertEqual(qa_visual.detect_ownership_issues(loaded)[0].severity, "warning")

    def test_loaded_plan_rejects_invalid_coordinate_space_and_raster_lines(self):
        valid = {"page_num": 1, "render_items": [{"kind": "translated_text", "source_ids": ["b"],
                  "bbox": [10, 20, 80, 60], "text": "正文"}]}
        invalid = [{**valid, "coordinate_space": "unknown"},
                   {**valid, "render_items": [{**valid["render_items"][0], "raster_lines": "正文"}]}]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "plan.json"
            for payload in invalid:
                with self.subTest(payload=payload):
                    path.write_text(json.dumps(payload))
                    with self.assertRaisesRegex(ValueError, "plan.json"):
                        render_plan.load_render_plan_artifact(path)

    def test_loaded_plan_rejects_malformed_optional_fields_at_boundary(self):
        minimal = {"page_num": 1, "render_items": []}
        coverage = {"block_id": "b", "classification": "body", "render_kind": "unrendered",
                    "rendered": False, "component_id": ["bad"]}
        component = {"component_id": "c", "component_kind": "visual", "source_ids": ["b"],
                     "source_bbox": [0, 0, 10, 10], "reason_codes": None}
        invalid = [
            ({**minimal, "coordinate_space": []}, "coordinate_space"),
            ({**minimal, "coverage_ledger": [coverage]}, "coverage_ledger.component_id"),
            ({**minimal, "components": [component]}, "components.reason_codes"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "plan.json"
            for payload, field in invalid:
                with self.subTest(field=field):
                    path.write_text(json.dumps(payload))
                    with self.assertRaisesRegex(ValueError, field):
                        render_plan.load_render_plan_artifact(path)

    def test_missing_font_size_is_reported_as_style_issue(self):
        plan = render_plan.render_plan_from_json({
            "page_num": 1, "render_items": [{"kind": "translated_text", "source_ids": ["b"],
            "bbox": [0, 0, 100, 50], "text": "正文", "style_name": "body"}],
        })
        issues = qa_visual.detect_style_issues(plan)
        self.assertEqual([issue.category for issue in issues], ["body_font_consistency"])

    def test_load_fitz_uses_repo_vendor_path(self):
        vendor_path = str(Path(qa_visual.__file__).resolve().parent / "vendor")
        original_path = list(sys.path)
        try:
            sys.path = [path for path in sys.path if path != vendor_path]
            try:
                qa_visual.load_fitz()
            except SystemExit:
                pass
            self.assertIn(vendor_path, sys.path)
        finally:
            sys.path = original_path

    def test_load_page_image_returns_rgb_image(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            image_path = Path(tmp_dir) / "page-001.png"
            Image.new("RGBA", (12, 10), (255, 255, 255, 128)).save(image_path)

            image = qa_visual.load_page_image(image_path)

        self.assertEqual(image.mode, "RGB")
        self.assertEqual(image.size, (12, 10))

    def test_dark_pixel_analysis_counts_pixels_inside_pdf_bbox(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            image_path = Path(tmp_dir) / "page-001.png"
            save_source_image(image_path, (10, 10, 19, 19))

            analysis = qa_visual.analyze_dark_pixels(
                image_path,
                bbox=(10, 10, 20, 20),
                page_size=(100, 100),
            )

        self.assertEqual(analysis.dark_pixel_count, 100)
        self.assertEqual(analysis.crop_box, (10, 10, 20, 20))
        self.assertFalse(analysis.is_blank)

    def test_dark_pixel_analysis_reports_blank_empty_bbox(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            image_path = Path(tmp_dir) / "page-001.png"
            save_source_image(image_path)

            analysis = qa_visual.analyze_dark_pixels(
                image_path,
                bbox=(0, 0, 20, 20),
                page_size=(100, 100),
            )

        self.assertEqual(analysis.dark_pixel_count, 0)
        self.assertTrue(analysis.is_blank)

    def test_blank_image_clip_detection_reports_empty_source_clip_bbox(self):
        plan = PageRenderPlan(5, items=[
            RenderItem("original_image_clip", ["p005b0004"], (10, 10, 30, 30),
                       fallback_reason="visual_region"),
        ])
        with tempfile.TemporaryDirectory() as tmp_dir:
            source_png = Path(tmp_dir) / "page-005.png"
            save_source_image(source_png)

            issues = qa_visual.detect_blank_image_clips(
                plan,
                source_png,
                page_size=(100, 100),
            )

        self.assertEqual(len(issues), 1)
        self.assertEqual(issues[0].category, "blank_clip")
        self.assertEqual(issues[0].severity, "error")
        self.assertEqual(issues[0].page_num, 5)
        self.assertEqual(issues[0].source_ids, ["p005b0004"])
        self.assertEqual(issues[0].bbox, (10.0, 10.0, 30.0, 30.0))
        self.assertEqual(issues[0].render_kind, "original_image_clip")
        self.assertEqual(issues[0].artifact_paths["source_png"], str(source_png))
        self.assertIn("blank source image clip", issues[0].message)

    def test_blank_image_clip_detection_allows_non_empty_source_clip_bbox(self):
        plan = PageRenderPlan(5, items=[
            RenderItem("original_image_clip", ["p005b0004"], (10, 10, 30, 30),
                       fallback_reason="visual_region"),
        ])
        with tempfile.TemporaryDirectory() as tmp_dir:
            source_png = Path(tmp_dir) / "page-005.png"
            save_source_image(source_png, (12, 12, 16, 16))

            issues = qa_visual.detect_blank_image_clips(
                plan,
                source_png,
                page_size=(100, 100),
            )

        self.assertEqual(issues, [])

    def test_geometry_checks_report_text_over_protected_region(self):
        plan = PageRenderPlan(9, items=[
            RenderItem("translated_text", ["p009b0001"], (10, 10, 80, 50), text="正文"),
            RenderItem("original_image_clip", ["p009b0002"], (20, 18, 90, 55)),
        ])

        issues = qa_visual.detect_geometry_issues(plan, page_size=(100, 100))

        self.assertEqual(len(issues), 1)
        self.assertEqual(issues[0].category, "text_protected_overlap")
        self.assertEqual(issues[0].severity, "error")
        self.assertEqual(issues[0].page_num, 9)
        self.assertEqual(issues[0].source_ids, ["p009b0001"])
        self.assertEqual(issues[0].render_kind, "translated_text")

        plan.items[0].bbox = (10, 60, 80, 80)
        self.assertEqual(qa_visual.detect_geometry_issues(plan, (100, 100)), [])

    def test_geometry_checks_protect_clip_without_source_id(self):
        plan = PageRenderPlan(9, items=[
            RenderItem("translated_text", ["p009b0001"], (10, 10, 80, 50), text="正文"),
            RenderItem("original_image_clip", [], (20, 18, 90, 55)),
        ])

        issues = qa_visual.detect_geometry_issues(plan, page_size=(100, 100))

        self.assertEqual(len(issues), 1)
        self.assertEqual(issues[0].category, "text_protected_overlap")

    def test_geometry_checks_report_text_text_overlap(self):
        plan = PageRenderPlan(10, items=[
            RenderItem("translated_text", ["p010b0001"], (10, 10, 70, 50), text="第一段"),
            RenderItem("original_selectable_text", ["p010b0002"], (20, 16, 80, 55), text="第二段"),
        ])

        issues = qa_visual.detect_geometry_issues(plan, page_size=(100, 100))

        self.assertEqual(len(issues), 1)
        self.assertEqual(issues[0].category, "text_overlap")
        self.assertEqual(issues[0].source_ids, ["p010b0001", "p010b0002"])
        self.assertEqual(issues[0].render_kind, "text")

        plan.items[1].bbox = (10, 60, 70, 80)
        self.assertEqual(qa_visual.detect_geometry_issues(plan, (100, 100)), [])

    def test_geometry_checks_reject_overlap_for_same_source_text_fragments(self):
        plan = PageRenderPlan(10, items=[
            RenderItem("translated_text", ["p010b0001"], (10, 10, 70, 50), text="第一段"),
            RenderItem("translated_text", ["p010b0001"], (20, 16, 80, 55), text="同源拆分"),
        ])

        issues = qa_visual.detect_geometry_issues(plan, page_size=(100, 100))

        self.assertEqual([issue.category for issue in issues], ["text_overlap"])

    def test_plan_file_rejects_missing_or_malformed_drawing_data(self):
        valid_item = {"kind": "translated_text", "source_ids": ["b"],
                      "bbox": [10, 10, 80, 40], "text": "正文"}
        malformed = [
            {"page_num": 1},
            {"page_num": True, "render_items": []},
            {"page_num": 1, "render_items": None},
            {"page_num": 1, "render_items": [{**valid_item, "kind": "invented"}]},
            {"page_num": 1, "render_items": [{**valid_item, "source_ids": "b"}]},
            {"page_num": 1, "render_items": [{**valid_item, "bbox": [10, 10, float("nan"), 40]}]},
            {"page_num": 1, "render_items": [{**valid_item, "bbox": [80, 10, 10, 40]}]},
            {"page_num": 1, "render_items": [{**valid_item, "text": None}]},
            {"page_num": 1, "render_items": [{key: value for key, value in valid_item.items() if key != "text"}]},
            {"page_num": 1, "render_items": [{**valid_item, "source_image_xref": 10}]},
            {"page_num": 1, "render_items": [], "coverage_ledger": {}},
            {"page_num": 1, "render_items": [], "coverage_ledger": [{}]},
            {"page_num": 1, "render_items": [], "components": [{"source_bbox": [0, 0, float("inf"), 50]}]},
            {"page_num": 1, "render_items": [], "page_size": [100, 0]},
            {"page_num": 1, "render_items": [], "ownership_validation": {"issues": None}},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "broken-plan.json"
            for payload in malformed:
                with self.subTest(payload=payload):
                    path.write_text(json.dumps(payload))
                    with self.assertRaisesRegex(ValueError, "broken-plan.json"):
                        qa_visual.generate_visual_qa_report([path], output_dir=root / "qa")
                    self.assertFalse((root / "qa/visual_qa_report.json").exists())

    def test_plan_file_requires_page_size_to_check_nonempty_plan(self):
        item = {"kind": "translated_text", "source_ids": ["b"],
                "bbox": [10, 10, 80, 40], "text": "正文",
                "style_name": "body", "font_size": 1}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "plan.json"
            path.write_text(json.dumps({"page_num": 1, "render_items": [item]}))
            with self.assertRaisesRegex(ValueError, "page_size"):
                qa_visual.generate_visual_qa_report([path], output_dir=root / "qa")
            self.assertFalse((root / "qa/visual_qa_report.json").exists())

            report = qa_visual.generate_visual_qa_report(
                [path], output_dir=root / "qa", page_size=(100, 100))
            categories = {issue["category"] for issue in json.loads(report.json_path.read_text())["issues"]}
            self.assertIn("body_font_consistency", categories)

    def test_plan_file_rejects_rendered_ledger_without_matching_item(self):
        entry = {"block_id": "b", "classification": "body",
                 "render_kind": "translated_text", "rendered": True}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "plan.json"
            path.write_text(json.dumps({"page_num": 1, "page_size": [100, 100],
                                        "render_items": [], "coverage_ledger": [entry]}))
            with self.assertRaisesRegex(ValueError, "coverage_ledger"):
                qa_visual.generate_visual_qa_report([path], output_dir=root / "qa")
            self.assertFalse((root / "qa/visual_qa_report.json").exists())

            path.write_text(json.dumps({"page_num": 1, "page_size": [100, 100],
                                        "render_items": [], "coverage_ledger": [
                                            {**entry, "render_kind": "skip_explicitly"}]}))
            report = qa_visual.generate_visual_qa_report([path], output_dir=root / "qa")
            self.assertEqual(report.error_count, 0)

    def test_geometry_checks_report_item_outside_page_bounds(self):
        plan = PageRenderPlan(11, items=[
            RenderItem("translated_text", ["p011b0001"], (-12, 10, 40, 30), text="越界"),
        ])

        issues = qa_visual.detect_geometry_issues(plan, page_size=(100, 100))

        self.assertEqual(len(issues), 1)
        self.assertEqual(issues[0].category, "page_bounds")
        self.assertEqual(issues[0].source_ids, ["p011b0001"])
        self.assertEqual(issues[0].bbox, (-12.0, 10.0, 40.0, 30.0))

        plan.items[0].bbox = (10, 10, 40, 30)
        self.assertEqual(qa_visual.detect_geometry_issues(plan, (100, 100)), [])

    def test_image_clip_boundary_checks_report_likely_clipped_content(self):
        plan = PageRenderPlan(12, items=[
            RenderItem("original_image_clip", ["p012b0003"], (20, 20, 50, 50)),
        ])
        with tempfile.TemporaryDirectory() as tmp_dir:
            source_png = Path(tmp_dir) / "page-012.png"
            save_source_image(source_png, (19, 30, 20, 40))

            issues = qa_visual.detect_image_clip_boundary_issues(
                plan,
                source_png,
                page_size=(100, 100),
            )

        self.assertEqual(len(issues), 1)
        self.assertEqual(issues[0].category, "clipped_content")
        self.assertEqual(issues[0].source_ids, ["p012b0003"])
        self.assertEqual(issues[0].render_kind, "original_image_clip")
        self.assertEqual(issues[0].artifact_paths["source_png"], str(source_png))

    def test_image_clip_boundary_checks_allow_dark_excess_covered_by_sibling_clip(self):
        plan = PageRenderPlan(12, items=[
            RenderItem("original_image_clip", ["p012b0003"], (20, 20, 50, 50), component_id="p012c0001"),
            RenderItem("original_image_clip", ["p012b0003"], (18, 20, 50, 50), component_id="p012c0001"),
        ])
        with tempfile.TemporaryDirectory() as tmp_dir:
            source_png = Path(tmp_dir) / "page-012.png"
            save_source_image(source_png, (19, 30, 20, 40))

            issues = qa_visual.detect_image_clip_boundary_issues(
                plan,
                source_png,
                page_size=(100, 100),
            )

        self.assertNotIn("clipped_content", {issue.category for issue in issues})

    def test_image_clip_boundary_checks_report_dark_excess_in_sibling_gap(self):
        plan = PageRenderPlan(12, items=[
            RenderItem("original_image_clip", ["p012b0003"], (20, 20, 50, 50), component_id="p012c0001"),
            RenderItem("original_image_clip", ["p012b0003"], (54, 20, 80, 50), component_id="p012c0001"),
        ])
        with tempfile.TemporaryDirectory() as tmp_dir:
            source_png = Path(tmp_dir) / "page-012.png"
            save_source_image(source_png, (51, 30, 52, 40))

            issues = qa_visual.detect_image_clip_boundary_issues(
                plan,
                source_png,
                page_size=(100, 100),
            )

        self.assertIn("clipped_content", {issue.category for issue in issues})

    def test_image_clip_boundary_checks_allow_split_edge_covered_by_sibling_and_translated_blocks(self):
        plan = PageRenderPlan(12, items=[
            RenderItem("original_image_clip", ["p012b0001"], (20, 20, 50, 50), component_id="p012c0001"),
            RenderItem("original_image_clip", ["p012b0002"], (20, 50, 30, 70), component_id="p012c0001"),
            RenderItem("original_image_clip", ["p012b0003"], (40, 50, 50, 70), component_id="p012c0001"),
        ], coverage=[
            CoverageSource("p012b0004", "body"),
        ])
        source_blocks = [
            {
                "id": "p012b0004",
                "text": "This translated body cell fills the split gap.",
                "xMin": 30,
                "yMin": 50,
                "xMax": 40,
                "yMax": 70,
            }
        ]
        with tempfile.TemporaryDirectory() as tmp_dir:
            source_png = Path(tmp_dir) / "page-012.png"
            save_source_image(source_png, (20, 50, 49, 52))

            issues = qa_visual.detect_image_clip_boundary_issues(
                plan,
                source_png,
                page_size=(100, 100),
                source_blocks=source_blocks,
                search_margin=4.0,
            )

        self.assertNotIn("clipped_content", {issue.category for issue in issues})

    def test_image_clip_boundary_checks_allow_tiny_edge_bleed_explained_by_sibling_clip(self):
        plan = PageRenderPlan(12, items=[
            RenderItem("original_image_clip", ["p012b0003"], (20, 20, 50, 50), component_id="p012c0001"),
            RenderItem("original_image_clip", ["p012b0004"], (52, 20, 80, 50), component_id="p012c0001"),
        ])
        with tempfile.TemporaryDirectory() as tmp_dir:
            source_png = Path(tmp_dir) / "page-012.png"
            save_source_image(source_png, (51, 30, 51, 40))

            issues = qa_visual.detect_image_clip_boundary_issues(
                plan,
                source_png,
                page_size=(100, 100),
            )

        self.assertNotIn("clipped_content", {issue.category for issue in issues})

    def test_image_clip_boundary_checks_report_large_unexplained_edge_bleed(self):
        plan = PageRenderPlan(12, items=[
            RenderItem("original_image_clip", ["p012b0003"], (20, 20, 50, 50), component_id="p012c0001"),
            RenderItem("original_image_clip", ["p012b0004"], (56, 20, 80, 50), component_id="p012c0001"),
        ])
        with tempfile.TemporaryDirectory() as tmp_dir:
            source_png = Path(tmp_dir) / "page-012.png"
            save_source_image(source_png, (51, 30, 56, 40))

            issues = qa_visual.detect_image_clip_boundary_issues(
                plan,
                source_png,
                page_size=(100, 100),
            )

        self.assertIn("clipped_content", {issue.category for issue in issues})

    def test_image_clip_boundary_checks_allow_content_away_from_clip_edges(self):
        plan = PageRenderPlan(12, items=[
            RenderItem("original_image_clip", ["p012b0003"], (20, 20, 50, 50)),
        ])
        with tempfile.TemporaryDirectory() as tmp_dir:
            source_png = Path(tmp_dir) / "page-012.png"
            save_source_image(source_png, (30, 30, 40, 40))

            issues = qa_visual.detect_image_clip_boundary_issues(
                plan,
                source_png,
                page_size=(100, 100),
            )

        self.assertEqual(issues, [])

    def test_image_clip_boundary_checks_report_body_region_overcapture(self):
        plan = PageRenderPlan(13, items=[
            RenderItem("original_image_clip", ["p013b0003", "p013b0004"], (20, 20, 80, 80)),
        ], coverage=[
            CoverageSource("p013b0003", "figure_region"),
            CoverageSource("p013b0004", "body"),
        ])
        blocks = [
            {
                "id": "p013b0004",
                "text": "This is body prose that should be translated.",
                "xMin": 30,
                "yMin": 30,
                "xMax": 70,
                "yMax": 60,
            }
        ]
        with tempfile.TemporaryDirectory() as tmp_dir:
            source_png = Path(tmp_dir) / "page-013.png"
            save_source_image(source_png)

            issues = qa_visual.detect_image_clip_boundary_issues(
                plan,
                source_png,
                page_size=(100, 100),
                source_blocks=blocks,
            )

        self.assertEqual(len(issues), 1)
        self.assertEqual(issues[0].category, "region_overcapture")
        self.assertEqual(issues[0].source_ids, ["p013b0004"])
        self.assertEqual(issues[0].bbox, (30.0, 30.0, 70.0, 60.0))

    def test_image_clip_boundary_checks_report_overcaptured_body_not_in_clip_source_ids(self):
        plan = PageRenderPlan(13, items=[
            RenderItem("original_image_clip", ["p013b0003"], (20, 20, 80, 80)),
            RenderItem("translated_text", ["p013b0004"], (30, 30, 70, 60), text="正文"),
        ], coverage=[
            CoverageSource("p013b0003", "figure_region"),
            CoverageSource("p013b0004", "body"),
        ])
        blocks = [
            {
                "id": "p013b0004",
                "text": "This body prose is geometrically inside the clip.",
                "xMin": 30,
                "yMin": 30,
                "xMax": 70,
                "yMax": 60,
            }
        ]
        with tempfile.TemporaryDirectory() as tmp_dir:
            source_png = Path(tmp_dir) / "page-013.png"
            save_source_image(source_png)

            issues = qa_visual.detect_image_clip_boundary_issues(
                plan,
                source_png,
                page_size=(100, 100),
                source_blocks=blocks,
            )

        self.assertEqual(len(issues), 1)
        self.assertEqual(issues[0].category, "region_overcapture")
        self.assertEqual(issues[0].source_ids, ["p013b0004"])

    def test_image_clip_boundary_checks_report_visual_owned_source_block_outside_clip(self):
        plan = PageRenderPlan(13, items=[
            RenderItem("original_image_clip", ["p013b0003", "p013b0004"], (40, 20, 80, 80),
                       component_id="p013c0001", component_kind="visual"),
        ], coverage=[
            CoverageSource("p013b0003", "figure_region", component_kind="visual", component_id="p013c0001"),
            CoverageSource("p013b0004", "figure_region", component_kind="visual", component_id="p013c0001"),
        ])
        blocks = [
            {
                "id": "p013b0004",
                "text": "A visual label outside the clip.",
                "xMin": 10,
                "yMin": 30,
                "xMax": 30,
                "yMax": 60,
            }
        ]
        with tempfile.TemporaryDirectory() as tmp_dir:
            source_png = Path(tmp_dir) / "page-013.png"
            save_source_image(source_png, (12, 32, 28, 58))

            issues = qa_visual.detect_image_clip_boundary_issues(
                plan,
                source_png,
                page_size=(100, 100),
                source_blocks=blocks,
            )

        self.assertEqual(len(issues), 1)
        self.assertEqual(issues[0].category, "visual_undercapture")
        self.assertEqual(issues[0].source_ids, ["p013b0004"])

    def test_image_clip_boundary_checks_allow_body_block_outside_clip_bbox(self):
        plan = PageRenderPlan(13, items=[
            RenderItem("original_image_clip", ["p013b0003"], (20, 20, 50, 50)),
            RenderItem("translated_text", ["p013b0004"], (60, 60, 80, 80), text="正文"),
        ], coverage=[
            CoverageSource("p013b0004", "body"),
        ])
        blocks = [
            {
                "id": "p013b0004",
                "text": "This body prose is outside the clip.",
                "xMin": 60,
                "yMin": 60,
                "xMax": 80,
                "yMax": 80,
            }
        ]
        with tempfile.TemporaryDirectory() as tmp_dir:
            source_png = Path(tmp_dir) / "page-013.png"
            save_source_image(source_png)

            issues = qa_visual.detect_image_clip_boundary_issues(
                plan,
                source_png,
                page_size=(100, 100),
                source_blocks=blocks,
            )

        self.assertEqual(issues, [])

    def test_style_checks_report_heading_style_mismatch(self):
        plan = PageRenderPlan(15, items=[
            RenderItem("translated_text", ["p015b0001"], (10, 10, 80, 30), text="标题", style_name="body",
                       font_size=9.2),
        ], coverage=[
            CoverageSource("p015b0001", "heading"),
        ])

        issues = qa_visual.detect_style_issues(plan)

        self.assertEqual(len(issues), 1)
        self.assertEqual(issues[0].category, "style_hierarchy")
        self.assertEqual(issues[0].source_ids, ["p015b0001"])
        self.assertEqual(issues[0].render_kind, "translated_text")

        plan.items[0].style_name = "heading"
        plan.items[0].font_size = layout.text_style("heading").font_size
        self.assertEqual(qa_visual.detect_style_issues(plan), [])

    def test_style_checks_allow_heading_classification_with_subheading_style(self):
        plan = PageRenderPlan(15, items=[
            RenderItem("translated_text", ["p015b0001"], (10, 10, 80, 30), text="3.1 子标题",
                       style_name="subheading", font_size=10.2),
        ], coverage=[
            CoverageSource("p015b0001", "heading"),
        ])

        issues = qa_visual.detect_style_issues(plan)

        self.assertEqual(issues, [])

    def test_style_checks_report_body_font_inconsistency(self):
        plan = PageRenderPlan(16, items=[
            RenderItem("translated_text", ["p016b0001"], (10, 10, 80, 30), text="正文一", style_name="body",
                       font_size=9.2),
            RenderItem("translated_text", ["p016b0002"], (10, 40, 80, 60), text="正文二", style_name="body",
                       font_size=8.0),
        ], coverage=[
            CoverageSource("p016b0001", "body"),
            CoverageSource("p016b0002", "body"),
        ])

        issues = qa_visual.detect_style_issues(plan)

        self.assertEqual(len(issues), 1)
        self.assertEqual(issues[0].category, "body_font_consistency")
        self.assertEqual(issues[0].source_ids, ["p016b0002"])
        self.assertEqual(issues[0].bbox, (10.0, 40.0, 80.0, 60.0))

        plan.items[1].font_size = plan.items[0].font_size
        self.assertEqual(qa_visual.detect_style_issues(plan), [])

    def test_style_checks_allow_body_font_difference_with_explicit_policy(self):
        plan = PageRenderPlan(16, items=[
            RenderItem("translated_text", ["p016b0001"], (10, 10, 80, 30), text="正文一", style_name="body",
                       font_size=9.2),
            RenderItem("translated_text", ["p016b0002"], (10, 40, 80, 60), text="正文二", style_name="body",
                       font_size=8.0, fallback_reason="body_flow_compact", layout_role="body_flow",
                       font_policy="compact_body_flow"),
        ], coverage=[
            CoverageSource("p016b0001", "body"),
            CoverageSource("p016b0002", "body"),
        ])

        issues = qa_visual.detect_style_issues(plan)

        self.assertEqual(issues, [])

    def test_style_checks_do_not_use_fallback_body_item_as_baseline(self):
        plan = PageRenderPlan(16, items=[
            RenderItem("translated_text", ["p016b0001"], (10, 10, 80, 30), text="压缩正文", style_name="body",
                       font_size=8.0, fallback_reason="body_flow_compact", layout_role="body_flow",
                       font_policy="compact_body_flow"),
            RenderItem("translated_text", ["p016b0002"], (10, 40, 80, 60), text="正常正文一", style_name="body",
                       font_size=9.2),
            RenderItem("translated_text", ["p016b0003"], (10, 70, 80, 90), text="正常正文二", style_name="body",
                       font_size=9.2),
        ], coverage=[
            CoverageSource("p016b0001", "body"),
            CoverageSource("p016b0002", "body"),
            CoverageSource("p016b0003", "body"),
        ])

        issues = qa_visual.detect_style_issues(plan)

        self.assertEqual(issues, [])

    def test_body_flow_whitespace_severity(self):
        plan = body_flow_plan()
        for options, severity in (({}, "warning"), ({"strict": True}, "error")):
            with self.subTest(severity=severity):
                issues = qa_visual.detect_body_flow_whitespace_issues(plan, **options)
                self.assertEqual([(issue.category, issue.severity, issue.source_ids) for issue in issues],
                                 [("body_flow_whitespace", severity, ["p018b0001", "p018b0002"])])

    def test_body_flow_whitespace_allows_reasonable_gap(self):
        self.assertEqual(qa_visual.detect_body_flow_whitespace_issues(body_flow_plan(second_top=38)), [])

    def test_body_flow_whitespace_respects_column_and_barrier_geometry(self):
        cases = [
            ("figure", RenderItem("original_image_clip", ["fig"], (10, 40, 80, 80)), "figure_region", False),
            ("source-less clip", RenderItem("original_image_clip", [], (10, 42, 80, 76)), "", False),
            ("thin sliver", RenderItem("original_image_clip", ["fig"], (10, 40, 80, 41)), "figure_region", True),
            ("reference", RenderItem("original_selectable_text", ["ref"], (15, 45, 70, 55),
                                     text="anchor", style_name="reference", font_size=7), "reference", True),
            ("subheading", RenderItem("translated_text", ["head"], (10, 50, 80, 66),
                                      text="2.1 小节", style_name="subheading", font_size=10.2), "subheading", False),
            ("other column", RenderItem("translated_text", ["right"], (120, 45, 190, 65),
                                        text="右栏正文", style_name="body", font_size=9.2), "body", True),
        ]
        for label, item, classification, reports_gap in cases:
            with self.subTest(barrier=label):
                plan = body_flow_plan()
                plan.items.insert(1, item)
                for source_id in item.source_ids:
                    plan.coverage.append(CoverageSource(source_id, classification))
                issues = qa_visual.detect_body_flow_whitespace_issues(plan)
                expected = [("body_flow_whitespace", ["p018b0001", "p018b0002"])] if reports_gap else []
                self.assertEqual([(issue.category, issue.source_ids) for issue in issues], expected)

    def test_clipped_content_rule_passes_with_two_point_visual_padding(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            source_png = Path(tmp_dir) / "page-024.png"
            save_source_image(source_png, (20, 30, 21, 40))
            plan = PageRenderPlan(24, items=[
                RenderItem("original_image_clip", ["p024b0001"], (18, 20, 50, 50)),
            ])

            issues = qa_visual.detect_image_clip_boundary_issues(
                plan,
                source_png,
                page_size=(100, 100),
            )

        self.assertNotIn("clipped_content", {issue.category for issue in issues})

    def test_clipped_content_rule_allows_minor_component_edge_bleed(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            source_png = Path(tmp_dir) / "page-024.png"
            save_source_image(source_png, (51, 30, 51, 40))
            plan = PageRenderPlan(24, items=[
                RenderItem("original_image_clip", ["p024b0001"], (20, 20, 50, 50), component_id="p024c0001"),
                RenderItem("original_image_clip", ["p024b0002"], (52, 20, 80, 50), component_id="p024c0001"),
            ])

            issues = qa_visual.detect_image_clip_boundary_issues(
                plan,
                source_png,
                page_size=(100, 100),
            )

        self.assertNotIn("clipped_content", {issue.category for issue in issues})

    def test_clipped_content_rule_allows_dark_content_on_inside_clip_edge(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            source_png = Path(tmp_dir) / "page-024.png"
            save_source_image(source_png, (20, 30, 21, 40))
            plan = PageRenderPlan(24, items=[
                RenderItem("original_image_clip", ["p024b0001"], (20, 20, 50, 50)),
            ])

            issues = qa_visual.detect_image_clip_boundary_issues(
                plan,
                source_png,
                page_size=(100, 100),
            )

        self.assertNotIn("clipped_content", {issue.category for issue in issues})

    def test_region_overcapture_rule_ignores_nonprose_table_cells_but_reports_prose(self):
        plan = PageRenderPlan(25, items=[
            RenderItem("original_image_clip", ["p025b0001"], (20, 20, 90, 90)),
        ], coverage=[
            CoverageSource("p025b0002", "body", component_kind="translated_text"),
            CoverageSource("p025b0003", "body", component_kind="translated_text"),
        ])
        blocks = [
            {
                "id": "p025b0002",
                "text": "17.8\n19.2\n22.1\n33.8",
                "xMin": 30,
                "yMin": 30,
                "xMax": 45,
                "yMax": 60,
            },
            {
                "id": "p025b0003",
                "text": "This prose row should still be translated into Chinese.",
                "xMin": 50,
                "yMin": 30,
                "xMax": 85,
                "yMax": 60,
            },
        ]
        with tempfile.TemporaryDirectory() as tmp_dir:
            source_png = Path(tmp_dir) / "page-025.png"
            save_source_image(source_png)

            issues = qa_visual.detect_image_clip_boundary_issues(
                plan,
                source_png,
                page_size=(100, 100),
                source_blocks=blocks,
            )

        region_issues = [issue for issue in issues if issue.category == "region_overcapture"]
        self.assertEqual([issue.source_ids for issue in region_issues], [["p025b0003"]])

    def test_region_overcapture_rule_uses_component_ownership_before_body_classification(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            source_png = Path(tmp_dir) / "page-025.png"
            save_source_image(source_png)
            plan = PageRenderPlan(25, items=[
                RenderItem("original_image_clip", ["p025b0001", "p025b0002"], (20, 20, 80, 80),
                           component_id="p025c0001", component_kind="visual"),
            ], coverage=[
                CoverageSource("p025b0002", "body", component_kind="visual", component_id="p025c0001"),
            ])
            blocks = [
                {
                    "id": "p025b0002",
                    "text": "A diagram label classified as body by extraction.",
                    "xMin": 30,
                    "yMin": 30,
                    "xMax": 70,
                    "yMax": 60,
                }
            ]

            issues = qa_visual.detect_image_clip_boundary_issues(
                plan,
                source_png,
                page_size=(100, 100),
                source_blocks=blocks,
            )

        self.assertNotIn("region_overcapture", {issue.category for issue in issues})

    def test_style_hierarchy_allows_explicit_callout_heading_role_split(self):
        plan = PageRenderPlan(134, items=[
            RenderItem("translated_text", ["p134b0002"], (148.0, 328.0, 500.0, 348.0), text="危险信号：实现文档",
                       style_name="heading", font_size=13.2, layout_role="callout",
                       font_policy="source_adapted", fallback_reason="callout_heading"),
        ], coverage=[
            CoverageSource("p134b0002", "body"),
        ])

        issues = qa_visual.detect_style_issues(plan)

        self.assertNotIn("style_hierarchy", {issue.category for issue in issues})


class VisualQaRenderTests(unittest.TestCase):
    def test_render_pdf_pages_to_png_uses_fitz_and_reports_paths(self):
        class FakePixmap:
            def save(self, path):
                Path(path).write_bytes(b"png")

        class FakePage:
            def get_pixmap(self, matrix, alpha):
                self.matrix = matrix
                self.alpha = alpha
                return FakePixmap()

        class FakeDoc:
            page_count = 2

            def __init__(self):
                self.loaded_pages = []
                self.closed = False

            def load_page(self, index):
                self.loaded_pages.append(index)
                return FakePage()

            def close(self):
                self.closed = True

        class FakeFitz:
            def __init__(self):
                self.doc = FakeDoc()

            def Matrix(self, x_scale, y_scale):
                return (x_scale, y_scale)

            def open(self, pdf_path):
                self.pdf_path = pdf_path
                return self.doc

        with tempfile.TemporaryDirectory() as tmp_dir:
            pdf_path = Path(tmp_dir) / "source.pdf"
            output_dir = Path(tmp_dir) / "rendered"
            fake_fitz = FakeFitz()

            with patch.object(qa_visual, "load_fitz", return_value=fake_fitz):
                paths = qa_visual.render_pdf_pages_to_png(
                    pdf_path,
                    output_dir,
                    page_numbers={2: 2, 1: 1},
                    dpi=72,
                )

            self.assertEqual([path.name for path in paths], ["page-001.png", "page-002.png"])
            self.assertTrue(all(path.exists() for path in paths))
            self.assertEqual(fake_fitz.doc.loaded_pages, [0, 1])
            self.assertTrue(fake_fitz.doc.closed)


class VisualQaReportTests(unittest.TestCase):
    def test_report_agrees_for_live_plan_and_saved_artifact(self):
        plan = render_plan.PageRenderPlan(
            page_num=31, page_size=(100, 100),
            items=[
                render_plan.RenderItem("translated_text", ["body"], (10, 10, 80, 50),
                                       text="正文内容。", font_size=1, style_name="body"),
                render_plan.RenderItem("original_image_clip", ["visual"], (50, 20, 90, 60)),
            ],
            coverage=[
                render_plan.CoverageSource("body", "body"),
                render_plan.CoverageSource("visual", "figure_region"),
            ],
            ownership_validation=ownership.OwnershipValidationResult([
                ownership.OwnershipIssue("missing_owner", "warning", 31,
                                         "source block has no owner", source_ids=["body"]),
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
        self.assertEqual(live_payload, saved_payload)
        self.assertGreater(live_payload["issue_count"], 0)
        self.assertEqual({issue["category"] for issue in live_payload["issues"]},
                         {"missing_ownership", "text_protected_overlap", "body_font_consistency"})

    def test_detect_ownership_issues_maps_validation_codes(self):
        plan = PageRenderPlan(21, ownership_validation=ownership.OwnershipValidationResult([
            ownership.OwnershipIssue("duplicate_owner", "error", 21,
                                     "source block p021b0001 has multiple owners", source_ids=["p021b0001"],
                                     component_ids=["p021c0001", "p021c0002"], bboxes=[(10, 20, 30, 40)]),
            ownership.OwnershipIssue("text_over_visual_component", "warning", 21,
                                     "text overlaps visual component", source_ids=["p021b0002"],
                                     component_ids=["p021c0003", "p021c0002"], bboxes=[(11, 21, 31, 41)]),
            ownership.OwnershipIssue("visual_overcapture", "error", 21,
                                     "visual clip captures unrelated text", source_ids=["p021b0003"],
                                     component_ids=["p021c0004"], bboxes=[(12, 22, 32, 42)]),
            ownership.OwnershipIssue("missing_owner", "error", 21, "source block p021b0004 has no owner",
                                     source_ids=["p021b0004"]),
            ownership.OwnershipIssue("invalid_owner", "warning", 21,
                                     "source block p021b0005 has invalid owner", source_ids=["p021b0005"]),
            ownership.OwnershipIssue("ownership_violation", "error", 21, "ownership validation failed",
                                     source_ids=["p021b0006"]),
        ]))

        issues = qa_visual.detect_ownership_issues(plan)

        self.assertEqual(
            [issue.category for issue in issues],
            [
                "duplicate_ownership",
                "text_over_visual",
                "visual_overcapture",
                "missing_ownership",
                "invalid_ownership",
                "ownership_violation",
            ],
        )
        self.assertEqual([issue.render_kind for issue in issues], ["ownership"] * 6)
        self.assertEqual(issues[0].source_ids, ["p021b0001"])
        self.assertEqual(issues[0].bbox, (10.0, 20.0, 30.0, 40.0))
        self.assertEqual(issues[1].severity, "warning")
        self.assertEqual(issues[1].artifact_paths, {"component_ids": "p021c0002,p021c0003"})
        self.assertEqual(issues[3].artifact_paths, {})

    def test_generate_visual_qa_report_includes_ownership_issues_when_plan_loaded(self):
        plan = {
            "page_num": 22,
            "render_items": [],
            "coverage_ledger": [],
            "protected_regions": [],
            "validation_results": [],
            "ownership_validation": {
                "ok": False,
                "issues": [
                    {
                        "issue_code": "duplicate_owner",
                        "severity": "error",
                        "message": "source block p022b0001 has multiple owners",
                        "source_ids": ["p022b0001"],
                        "component_ids": ["p022c0001", "p022c0002"],
                        "bboxes": [[10, 20, 30, 40]],
                    }
                ],
            },
        }
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            plan_path = tmp_path / "page-022.render-plan.json"
            plan_path.write_text(json.dumps(plan), encoding="utf-8")

            report = qa_visual.generate_visual_qa_report(
                [plan_path],
                output_dir=tmp_path,
            )
            report_json = json.loads(report.json_path.read_text(encoding="utf-8"))

        self.assertEqual(report_json["issue_count"], 1)
        self.assertEqual(report_json["issues"][0]["category"], "duplicate_ownership")
        self.assertEqual(report_json["issues"][0]["render_kind"], "ownership")

    def test_generate_visual_qa_report_preserves_ownership_warning_severity(self):
        plan = {
            "page_num": 135,
            "render_items": [],
            "coverage_ledger": [],
            "protected_regions": [],
            "validation_results": [],
            "ownership_validation": {
                "ok": False,
                "issues": [
                    {
                        "issue_code": "visual_clip_undercaptures_source",
                        "severity": "warning",
                        "message": "visual component clip does not cover its source bbox",
                        "source_ids": ["p135b0027"],
                        "component_ids": ["p135c0003"],
                        "bboxes": [[72.33, 714.57, 507.99, 720.75]],
                    }
                ],
            },
        }
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            plan_path = tmp_path / "page-135.render-plan.json"
            plan_path.write_text(json.dumps(plan), encoding="utf-8")

            report = qa_visual.generate_visual_qa_report(
                [plan_path],
                output_dir=tmp_path,
            )
            report_json = json.loads(report.json_path.read_text(encoding="utf-8"))
            report_md = report.markdown_path.read_text(encoding="utf-8")

        self.assertEqual(report_json["error_count"], 0)
        self.assertEqual(report_json["warning_count"], 1)
        self.assertEqual(report_json["highest_severity"], "warning")
        self.assertEqual(report_json["issues"][0]["severity"], "warning")
        self.assertIn("visual_clip_undercaptures_source", report_md)

    def test_generate_visual_qa_report_writes_deterministic_json_and_markdown(self):
        issues = [
            qa_visual.VisualQaIssue(
                category="blank_clip",
                severity="error",
                page_num=2,
                message="blank image clip",
                source_ids=["p002b0003"],
                bbox=(1, 2, 3, 4),
                render_kind="original_image_clip",
                artifact_paths={"source_png": "/tmp/source/page-002.png"},
            ),
            qa_visual.VisualQaIssue(
                category="style",
                severity="warning",
                page_num=1,
                message="heading style mismatch",
            ),
        ]
        with tempfile.TemporaryDirectory() as tmp_dir:
            output_dir = Path(tmp_dir)

            report = qa_visual.write_visual_qa_report(
                issues,
                output_dir,
                checked_pages=[2, 1],
                png_paths={2: "/tmp/rendered/page-002.png", 1: "/tmp/rendered/page-001.png"},
            )

            report_json = json.loads(report.json_path.read_text(encoding="utf-8"))
            report_md = report.markdown_path.read_text(encoding="utf-8")

        self.assertEqual(report.issue_count, 2)
        self.assertEqual(report.error_count, 1)
        self.assertEqual(report.warning_count, 1)
        self.assertEqual(report_json["checked_pages"], [1, 2])
        self.assertEqual(report_json["highest_severity"], "error")
        self.assertEqual(report_json["issue_count"], 2)
        self.assertEqual(report_json["issues"][0]["category"], "style")
        self.assertEqual(report_json["issues"][1]["source_ids"], ["p002b0003"])
        self.assertIn("# Visual QA Report", report_md)
        self.assertIn("blank_clip", report_md)

    def test_generate_visual_qa_report_is_stable_for_same_inputs(self):
        issues = [
            qa_visual.VisualQaIssue(
                category="bounds",
                severity="error",
                page_num=3,
                message="outside page bounds",
                bbox=(3, 2, 1, 0),
            )
        ]
        with tempfile.TemporaryDirectory() as tmp_dir:
            output_dir = Path(tmp_dir)

            first = qa_visual.write_visual_qa_report(
                issues,
                output_dir,
                checked_pages=[3],
                png_paths={3: output_dir / "page-003.png"},
            )
            first_json = first.json_path.read_bytes()
            first_markdown = first.markdown_path.read_bytes()
            second = qa_visual.write_visual_qa_report(
                issues,
                output_dir,
                checked_pages=[3],
                png_paths={3: output_dir / "page-003.png"},
            )

            self.assertEqual(first_json, second.json_path.read_bytes())
            self.assertEqual(first_markdown, second.markdown_path.read_bytes())

    def test_generate_visual_qa_report_loads_plan_artifact_pages(self):
        plan = {
            "page_num": 7,
            "render_items": [],
            "coverage_ledger": [],
            "protected_regions": [],
            "validation_results": [],
        }
        with tempfile.TemporaryDirectory() as tmp_dir:
            plan_path = Path(tmp_dir) / "page-007.render-plan.json"
            plan_path.write_text(json.dumps(plan), encoding="utf-8")

            report = qa_visual.generate_visual_qa_report(
                [plan_path],
                output_dir=Path(tmp_dir),
            )

            report_json = json.loads(report.json_path.read_text(encoding="utf-8"))

        self.assertEqual(report_json["checked_pages"], [7])
        self.assertEqual(report_json["plan_artifact_paths"], [str(plan_path)])

    def test_generate_visual_qa_report_invokes_png_rendering_when_pdf_given(self):
        plan = {
            "page_num": 4,
            "render_items": [],
            "coverage_ledger": [],
            "protected_regions": [],
            "validation_results": [],
        }
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            plan_path = tmp_path / "page-004.render-plan.json"
            plan_path.write_text(json.dumps(plan), encoding="utf-8")
            pdf_path = tmp_path / "translated.pdf"
            pdf_path.write_bytes(b"%PDF-1.4\n")

            with patch.object(
                qa_visual,
                "render_pdf_pages_to_png",
                return_value=[tmp_path / "rendered" / "page-004.png"],
            ) as render_mock:
                report = qa_visual.generate_visual_qa_report(
                    [plan_path],
                    output_dir=tmp_path,
                    translated_pdf_path=pdf_path,
                )
                report_json = json.loads(report.json_path.read_text(encoding="utf-8"))

        render_mock.assert_called_once()
        self.assertEqual(report_json["rendered_png_paths"]["4"], str(tmp_path / "rendered" / "page-004.png"))

    def test_report_collects_geometry_style_and_source_image_findings(self):
        plan = PageRenderPlan(14, page_size=(100, 100), items=[
            RenderItem("original_image_clip", ["blank"], (10, 10, 30, 30)),
            RenderItem("original_image_clip", ["figure", "captured"], (60, 60, 90, 90)),
            RenderItem("translated_text", ["heading"], (-12, 40, 40, 55), text="标题",
                       style_name="body", font_size=layout.BODY_FONT_SIZE),
        ], coverage=[
            CoverageSource("blank", "figure_region"), CoverageSource("figure", "figure_region"),
            CoverageSource("captured", "body"), CoverageSource("heading", "heading"),
        ])
        blocks = [{"id": "captured", "text": "This prose should be translated into Chinese.",
                   "xMin": 65, "yMin": 63, "xMax": 80, "yMax": 74}]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            artifact = root / "page-014.render-plan.json"
            artifact.write_text(render_plan.render_plan_json_dumps(plan))
            source_png = root / "page-014.png"
            save_source_image(source_png, (59, 75, 60, 79))
            with patch.object(Image, "open", wraps=Image.open) as open_image:
                report = qa_visual.generate_visual_qa_report(
                    [artifact], output_dir=root, source_png_paths={14: source_png},
                    source_blocks_by_page={14: blocks},
                )
            open_image.assert_called_once_with(source_png)
            payload = json.loads(report.json_path.read_text())

        self.assertEqual(payload["issue_count"], 5)
        issues = {issue["category"]: issue for issue in payload["issues"]}
        self.assertEqual(set(issues), {"blank_clip", "clipped_content", "region_overcapture",
                                       "page_bounds", "style_hierarchy"})
        self.assertEqual(issues["blank_clip"]["source_ids"], ["blank"])
        self.assertEqual(issues["blank_clip"]["bbox"], [10, 10, 30, 30])
        self.assertEqual(issues["blank_clip"]["render_kind"], "original_image_clip")
        self.assertEqual(issues["blank_clip"]["artifact_paths"]["source_png"], str(source_png))
        self.assertEqual(issues["page_bounds"]["bbox"], [-12, 40, 40, 55])
        self.assertEqual(issues["region_overcapture"]["source_ids"], ["captured"])

    def test_report_body_flow_warning_and_strict_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            artifact = root / "page-018.render-plan.json"
            artifact.write_text(render_plan.render_plan_json_dumps(body_flow_plan()))
            for options, severity in (({}, "warning"), ({"strict_body_flow": True}, "error")):
                with self.subTest(severity=severity):
                    report = qa_visual.generate_visual_qa_report([artifact], output_dir=root, **options)
                    payload = json.loads(report.json_path.read_text())
                    self.assertEqual(payload["issue_count"], 1)
                    self.assertEqual(payload[f"{severity}_count"], 1)
                    self.assertEqual([(issue["category"], issue["severity"]) for issue in payload["issues"]],
                                     [("body_flow_whitespace", severity)])


if __name__ == "__main__":
    unittest.main()
