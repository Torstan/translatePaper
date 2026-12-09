import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pipeline
import render_pdf
import render_plan
import translation_batch


class FinalRenderPlanTests(unittest.TestCase):
    def make_page(self, root):
        source = root / "source.pdf"
        with pipeline.load_fitz().open() as doc:
            page = doc.new_page(width=200, height=220)
            page.draw_rect((20, 120, 180, 160), fill=(0, 0, 0))
            doc.save(source)
        block = {"id": "p001b0001", "page": 1, "block_index": 1, "text": "A complete source paragraph for validation.",
                 "xMin": 20, "yMin": 30, "xMax": 180, "yMax": 80}
        translations = {block["id"]: "完整的正文。"}
        return source, block, translations, pipeline.build_page_render_plan(1, [block], translations, (200, 220))

    def test_translation_exit_finalizes_text_without_mutating_cache(self):
        block = {"id": "b", "page": 2, "block_index": 1, "text": "Concurrent Data Structures\nThe algorithm protects every operation.",
                 "running_header": "Concurrent Data Structures", "xMin": 20, "yMin": 50, "xMax": 180, "yMax": 110}
        raw = {"b": "Concurrent Data Structures\n算法保护每一个操作，\n并保证所有线程都能够继续运行。"}
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(translation_batch, "run_batches", return_value=raw):
                final, _ = pipeline.translate_pages([(2, [block])], (200, 220), {"job_dir": Path(tmp)}, pipeline.DocumentOptions())
            self.assertEqual(final, {"b": "算法保护每一个操作，并保证所有线程都能够继续运行。"})
            self.assertIn("Concurrent Data Structures", raw["b"])
            plan = pipeline.build_final_page_plan(2, [block], final, (200, 220))
            self.assertEqual([i.text for i in plan.items if i.kind == "translated_text"], list(final.values()))

    def test_final_validation_rejects_overlap_drop_reorder_and_case_change(self):
        blocks = [{"id": k, "text": "A complete source paragraph.", "xMin": 20, "yMin": 20 + i * 50, "xMax": 180, "yMax": 60 + i * 50}
                  for i, k in enumerate(("a", "b"))]
        translations = {"a": "首先读取 A。", "b": "然后处理 b。"}
        item_a = render_plan.RenderItem("translated_text", ["a"], (20, 20, 180, 60), text=translations["a"], font_size=9.2, style_name="body")
        dup_plan = render_plan.PageRenderPlan(1, items=[item_a, replace(item_a)], page_size=(200, 220), coverage=[render_plan.CoverageSource("a", "body")])
        checks, errors = pipeline.validate_final_page_plan(dup_plan, [blocks[0]], pipeline.load_fitz(), {"a": translations["a"]})
        self.assertTrue(checks["text_overlap_errors"] and checks["text_content_errors"] and errors)
        split_plan = render_plan.PageRenderPlan(1, page_size=(200, 220), coverage=[render_plan.CoverageSource("a", "body")], items=[
            replace(item_a, bbox=(20, 20, 180, 40), text="首先读取"),
            replace(item_a, bbox=(20, 45, 180, 65), text="A。"),
        ])
        self.assertEqual(pipeline.validate_final_page_plan(split_plan, [blocks[0]], pipeline.load_fitz(), {"a": translations["a"]})[1], [])
        for bad_items in (
            [replace(item_a, source_ids=["a", "b"], text=translations["b"] + translations["a"])],
            [replace(item_a, source_ids=["a", "a"], text=translations["a"] + translations["a"])],
            [replace(item_a, bbox=(20, 20, 180, 40)), replace(item_a, source_ids=["a", "b"], bbox=(20, 50, 180, 90), text=translations["a"] + translations["b"])],
            [replace(item_a, text="首先读取")],
            [replace(item_a, text="首先读取 a。")],
            [replace(item_a, text="首先读取 A？")],
        ):
            p = render_plan.PageRenderPlan(1, page_size=(200, 220), items=bad_items, coverage=[render_plan.CoverageSource("a", "body")])
            self.assertTrue(pipeline.validate_plan_text_content(1, blocks, translations, p))

    def test_identical_sources_preserved_without_false_duplicate_flag(self):
        a = {"id": "a", "page": 2, "text": "First paragraph.", "xMin": 20, "yMin": 20, "xMax": 180, "yMax": 60}
        b = {"id": "b", "page": 2, "text": "Second paragraph.", "xMin": 20, "yMin": 70, "xMax": 180, "yMax": 110}
        same_plan = pipeline.build_final_page_plan(2, [a, b], {"a": "相同的正文。", "b": "相同的正文。"}, (200, 240))
        self.assertEqual("".join(i.text for i in same_plan.items if i.kind == "translated_text").count("相同的正文。"), 2)

    def test_layer_exclusivity_visual_overcapture_and_visual_coverage_contracts(self):
        blocks = [
            {"id": "v", "text": "Figure 1. Diagram.", "xMin": 20, "yMin": 20, "xMax": 100, "yMax": 80},
            {"id": "t", "text": "Body prose beside figure.", "xMin": 110, "yMin": 20, "xMax": 190, "yMax": 80},
        ]
        dual = render_plan.PageRenderPlan(1, page_size=(200, 200), items=[
            render_plan.RenderItem("original_image_clip", ["v"], (20, 20, 100, 80)),
            render_plan.RenderItem("translated_text", ["v"], (20, 100, 100, 130), text="图1", font_size=9.2, style_name="body"),
        ])
        self.assertTrue(any("both image and text layers" in e for e in render_plan.validate_plan_layout(dual, (200, 200), blocks)))
        overcap = render_plan.PageRenderPlan(1, page_size=(200, 200), items=[
            render_plan.RenderItem("original_image_clip", ["v"], (20, 20, 150, 80)),
            render_plan.RenderItem("translated_text", ["t"], (110, 100, 190, 140), text="正文。", font_size=9.2, style_name="body"),
        ])
        self.assertTrue(any("overcaptures translated block t" in e for e in render_plan.validate_plan_layout(overcap, (200, 200), blocks)))
        bad_vis = render_plan.PageRenderPlan(1, page_size=(200, 200), coverage=[render_plan.CoverageSource("v", "figure_region")], items=[
            render_plan.RenderItem("translated_text", ["v"], (20, 20, 100, 80), text="一", font_size=9.2, style_name="body"),
        ])
        self.assertTrue(any("image clip" in e for e in render_plan.validate_plan_coverage(1, [{"id": "v", "text": "1"}], bad_vis)))
        off_clip = render_plan.PageRenderPlan(1, page_size=(200, 200), coverage=[render_plan.CoverageSource("v", "figure_region")], items=[
            render_plan.RenderItem("original_image_clip", ["v"], (120, 120, 170, 170)),
        ])
        self.assertTrue(any("outside" in e for e in render_plan.validate_plan_coverage(1, [blocks[0]], off_clip)))

    def test_failed_validation_blocks_drawing_closes_pdfs_and_preserves_existing_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, block, translations, plan = self.make_page(root)
            second = dict(block, id="p001b0002", text="Another complete source paragraph.")
            plan.items.append(replace(plan.items[0], source_ids=[second["id"]], text="另一段正文。"))
            plan.coverage.append(render_plan.CoverageSource(second["id"], "body"))
            output = root / "output.pdf"
            previous = source.read_bytes()
            output.write_bytes(previous)
            fitz = pipeline.load_fitz()
            opened, real_open = [], fitz.open
            with (patch.object(pipeline, "build_page_render_plan", return_value=plan),
                  patch.object(pipeline, "render_plan_item") as draw,
                  patch.object(fitz, "open", side_effect=lambda *a, **kw: (opened.append(d := real_open(*a, **kw)), d)[1])):
                with self.assertRaisesRegex(RuntimeError, "overlaps text"):
                    pipeline.write_vector_pdf(source, output, [(1, [block, second])], translations, 72, {"plans_dir": root / "plans"})
            draw.assert_not_called()
            self.assertTrue(opened and all(doc.is_closed for doc in opened))
            self.assertEqual(output.read_bytes(), previous)
            self.assertTrue(json.loads((root / "plans/page-001.render-plan.json").read_text())["validation_results"]["text_overlap_errors"])

    def test_subset_render_uses_each_pages_actual_dimensions_and_output_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, output = root / "source.pdf", root / "output.pdf"
            with render_pdf.load_fitz().open() as doc:
                for w in (200, 420, 300):
                    doc.new_page(width=w, height=300)
                doc.save(source)
            block = {"id": "p002b0001", "page": 2, "block_index": 1, "text": "This paragraph verifies the actual width of the translated page.",
                     "xMin": 240, "yMin": 70, "xMax": 390, "yMax": 150}
            selected, translations, job = [(2, [block]), (3, [])], {block["id"]: "这一段正文用于验证译文页面的实际宽度。"}, {"job_dir": root, "plans_dir": root / "plans"}
            result = pipeline.write_vector_pdf(source, output, selected, translations, 72, job)
            self.assertEqual([p.page_size for p in result.plans], [(420, 300), (300, 300)])
            self.assertEqual([p.output_page_num for p in result.plans], [1, 2])

    def test_document_constraints_reject_cross_page_font_drift_and_drawn_overlaps(self):
        p1 = render_plan.PageRenderPlan(1, page_size=(612, 792), items=[
            render_plan.RenderItem("translated_text", ["a"], (70, 100, 500, 130), text="第一页正文。", font_size=10.0, style_name="body"),
        ], coverage=[render_plan.CoverageSource("a", "body")])
        p2 = render_plan.PageRenderPlan(2, page_size=(612, 792), items=[
            render_plan.RenderItem("translated_text", ["b"], (70, 100, 500, 130), text="第二页正文。", font_size=8.4, style_name="body"),
        ], coverage=[render_plan.CoverageSource("b", "body")])
        self.assertTrue(pipeline.validate_document_constraints([p1, p2]))
        p2_ok = render_plan.PageRenderPlan(2, page_size=(612, 792), items=[
            render_plan.RenderItem("translated_text", ["b"], (70, 100, 500, 130), text="第二页正文。", font_size=10.0, style_name="body"),
        ], coverage=[render_plan.CoverageSource("b", "body")])
        self.assertEqual(pipeline.validate_document_constraints([p1, p2_ok]), [])


if __name__ == "__main__":
    unittest.main()
