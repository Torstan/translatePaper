import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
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
        # Duplicate overlapping item rejected
        dup_plan = render_plan.PageRenderPlan(1, items=[item_a, replace(item_a)], page_size=(200, 220), coverage=[render_plan.CoverageSource("a", "body")])
        checks, errors = pipeline.validate_final_page_plan(dup_plan, [blocks[0]], pipeline.load_fitz(), {"a": translations["a"]})
        self.assertTrue(checks["text_overlap_errors"] and checks["text_content_errors"] and errors)
        # Disjoint fragments accepted
        split_plan = render_plan.PageRenderPlan(1, page_size=(200, 220), coverage=[render_plan.CoverageSource("a", "body")], items=[
            replace(item_a, bbox=(20, 20, 180, 40), text="首先读取"),
            replace(item_a, bbox=(20, 45, 180, 65), text="A。"),
        ])
        self.assertEqual(pipeline.validate_final_page_plan(split_plan, [blocks[0]], pipeline.load_fitz(), {"a": translations["a"]})[1], [])
        # Reordering, truncation, punctuation/case mutation rejected
        for bad_items in (
            [replace(item_a, source_ids=["a", "b"], text=translations["b"] + translations["a"])],
            [replace(item_a, text="首先读取")],
            [replace(item_a, text="首先读取 a。")],
            [replace(item_a, text="首先读取 A？")],
        ):
            p = render_plan.PageRenderPlan(1, page_size=(200, 220), items=bad_items, coverage=[render_plan.CoverageSource("a", "body")])
            self.assertTrue(pipeline.validate_plan_text_content(1, blocks, translations, p))

    def test_partial_source_remerged_below_visual_barrier_and_identical_sources_preserved(self):
        translations = {"a": "首先读取文件。随后校验输入。", "b": "最后处理数据。"}
        plan = render_plan.PageRenderPlan(2, items=[
            render_plan.RenderItem("translated_text", ["a"], (20, 20, 180, 40), text="首先读取文件。", style_name="body", font_size=9.2),
            render_plan.RenderItem("original_image_clip", [], (20, 45, 180, 75)),
            render_plan.RenderItem("translated_text", ["a"], (20, 80, 180, 100), text="随后校验输入。", style_name="body", font_size=9.2),
            render_plan.RenderItem("translated_text", ["b"], (20, 105, 180, 130), text="最后处理数据。", style_name="body", font_size=9.2),
        ], coverage=[render_plan.CoverageSource(k, "body") for k in translations])
        blocks = [{"id": k} for k in translations]
        pipeline.merge_adjacent_body_text_flows(plan)
        self.assertEqual(pipeline.validate_plan_text_content(2, blocks, translations, plan), [])
        plan.items[0].text = "读取文件。"
        self.assertTrue(pipeline.validate_plan_text_content(2, blocks, translations, plan))

        # Identical text from two distinct sources is not flagged as duplicate
        a = {"id": "a", "page": 2, "text": "First paragraph.", "xMin": 20, "yMin": 20, "xMax": 180, "yMax": 60}
        b = {"id": "b", "page": 2, "text": "Second paragraph.", "xMin": 20, "yMin": 70, "xMax": 180, "yMax": 110}
        same_plan = pipeline.build_final_page_plan(2, [a, b], {"a": "相同的正文。", "b": "相同的正文。"}, (200, 240))
        self.assertEqual("".join(i.text for i in same_plan.items if i.kind == "translated_text").count("相同的正文。"), 2)

    def test_layer_exclusivity_visual_overcapture_and_visual_coverage_contracts(self):
        blocks = [
            {"id": "v", "text": "Figure 1. Diagram.", "xMin": 20, "yMin": 20, "xMax": 100, "yMax": 80},
            {"id": "t", "text": "Body prose beside figure.", "xMin": 110, "yMin": 20, "xMax": 190, "yMax": 80},
        ]
        # Dual rendering of same source rejected
        dual = render_plan.PageRenderPlan(1, page_size=(200, 200), items=[
            render_plan.RenderItem("original_image_clip", ["v"], (20, 20, 100, 80)),
            render_plan.RenderItem("translated_text", ["v"], (20, 100, 100, 130), text="图1", font_size=9.2, style_name="body"),
        ])
        self.assertTrue(any("both image and text layers" in e for e in render_plan.validate_plan_layout(dual, (200, 200), blocks)))
        # Visual clip expanding over translated block's source_bbox rejected
        overcap = render_plan.PageRenderPlan(1, page_size=(200, 200), items=[
            render_plan.RenderItem("original_image_clip", ["v"], (20, 20, 150, 80)),
            render_plan.RenderItem("translated_text", ["t"], (110, 100, 190, 140), text="正文。", font_size=9.2, style_name="body"),
        ])
        self.assertTrue(any("overcaptures translated block t" in e for e in render_plan.validate_plan_layout(overcap, (200, 200), blocks)))
        # Visual block rendered as text fails coverage even when OCR text is trivial
        bad_vis = render_plan.PageRenderPlan(1, page_size=(200, 200), coverage=[render_plan.CoverageSource("v", "figure_region")], items=[
            render_plan.RenderItem("translated_text", ["v"], (20, 20, 100, 80), text="一", font_size=9.2, style_name="body"),
        ])
        self.assertTrue(any("image clip" in e for e in render_plan.validate_plan_coverage(1, [{"id": "v", "text": "1"}], bad_vis)))
        # Clip outside source block fails coverage
        off_clip = render_plan.PageRenderPlan(1, page_size=(200, 200), coverage=[render_plan.CoverageSource("v", "figure_region")], items=[
            render_plan.RenderItem("original_image_clip", ["v"], (120, 120, 170, 170)),
        ])
        self.assertTrue(any("outside" in e for e in render_plan.validate_plan_coverage(1, [blocks[0]], off_clip)))

    def test_blank_image_clip_and_missing_output_page_detected_by_qa(self):
        fitz = render_pdf.load_fitz()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, output = root / "src.pdf", root / "out.pdf"
            with fitz.open() as doc:
                page = doc.new_page(width=100, height=100)
                page.draw_rect((60, 60, 90, 90), fill=(0, 0, 0))
                doc.save(source)
                doc.save(output)
            plan = render_plan.PageRenderPlan(1, page_size=(100, 100), output_page_num=1, items=[
                render_plan.RenderItem("original_image_clip", ["blank"], (10, 10, 30, 30)),
                render_plan.RenderItem("original_image_clip", ["dark"], (60, 60, 90, 90)),
            ])
            with fitz.open(source) as doc:
                blank_errs = pipeline.detect_blank_image_clips(doc[0], plan, fitz)
            self.assertEqual(len(blank_errs), 1)
            self.assertIn("blank", blank_errs[0])
            bad_page_plan = render_plan.PageRenderPlan(5, page_size=(100, 100), output_page_num=2)
            with self.assertRaisesRegex(ValueError, "output page"):
                pipeline.validate_document_quality([(5, [])], {}, [bad_page_plan], output_pdf_path=output)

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

    def test_translation_entry_repairs_cached_response_once_and_rendering_keeps_final_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source.pdf"
            with pipeline.load_fitz().open() as doc:
                doc.new_page(width=623, height=801)
                doc.new_page(width=623, height=801)
                doc.save(source)
            selected = [(p, [{"id": f"p{p:03d}b0001", "page": p, "block_index": 1, "text": t, "xMin": 130, "yMin": y, "xMax": 486, "yMax": y + 40}])
                        for p, t, y in [(1, "The history appears sequential to each process, and", 590),
                                        (2, "of operations. Equivalently, each operation appears instantaneously.", 50)]]
            job = {"job_dir": root, "plans_dir": root / "plans", "boundary_repairs_path": root / "repairs.json",
                   "translations_path": root / "translations.json", "schema_path": root / "schema.json"}
            translations = {"p001b0001": "未完成，并且", "p002b0001": "的操作。的操作。后续句子。"}
            candidates = pipeline.detect_cross_page_sentence_splits(selected, bbox_lines_by_page={})
            schema = translation_batch.items_object_schema(["key", "translation", "next_prefix_translation"])
            req_key = translation_batch.json_request_key(pipeline._boundary_repair_prompt(candidates, translations), schema, "test", "low")
            job["boundary_repairs_path"].write_text(json.dumps({"request_key": req_key, "repairs": {"p001b0001->p002b0001": {"translation": "完整句子。", "next_prefix_translation": "的操作。"}}}))
            job["translations_path"].write_text(json.dumps(translations))
            batches = pipeline.build_translation_batches(selected, 10000, page_size=(623, 801))
            job["translations_path"].with_name("translations.cache.json").write_text(json.dumps({
                translation_batch.translation_request_key(b, "test", "low"): {i["id"]: translations[i["id"]] for i in b.items} for b in batches
            }))
            with patch("subprocess.run", side_effect=AssertionError("cached repair must not invoke Codex")):
                final, count = pipeline.translate_pages(selected, (623, 801), job, pipeline.DocumentOptions(model="test"))
                result = pipeline.write_vector_pdf(source, root / "output.pdf", selected, final, 72, job)
                repeated = pipeline.write_vector_pdf(source, root / "repeated.pdf", selected, final, 72, job)
            self.assertEqual((count, result.translations["p002b0001"], repeated.translations["p002b0001"]), (2, "的操作。后续句子。", "的操作。后续句子。"))
            self.assertEqual(json.loads(job["translations_path"].read_text()), translations)

    def test_subset_qa_checks_drawn_plan_with_each_pages_actual_dimensions(self):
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
            before = [render_plan.render_plan_json_dumps(p) for p in result.plans]
            args = SimpleNamespace(strict_qa=True, qa_mode="sample", qa_sample_size=0, qa_batch_chars=7000, model="test", reasoning_effort="low", retries=1)
            with patch.object(pipeline.qa, "choose_items_for_qa", return_value=[]):
                report = pipeline.run_qa_for_job(selected, job, args, output_pdf_path=output, render_result=result, source_pdf_path=source)
            self.assertEqual([render_plan.render_plan_json_dumps(p) for p in result.plans], before)
            self.assertEqual((report["checked_pages"], report["deterministic_issue_count"]), ([2, 3], 0))


if __name__ == "__main__":
    unittest.main()
