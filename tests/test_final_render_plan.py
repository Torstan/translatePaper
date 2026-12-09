import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import classify
import ownership
import pipeline
import qa_visual
import regions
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
        block = {"id": "p001b0001", "page": 1, "block_index": 1,
                 "text": "A complete source paragraph for validation.",
                 "xMin": 20, "yMin": 30, "xMax": 180, "yMax": 80}
        translations = {block["id"]: "完整的正文。"}
        return source, block, translations, pipeline.build_page_render_plan(1, [block], translations, (200, 220))

    def test_translation_exit_finalizes_text_and_rendering_consumes_it_without_cleanup(self):
        block = {"id": "b", "page": 2, "block_index": 1,
                 "text": "Concurrent Data Structures\nThe algorithm protects every operation.",
                 "running_header": "Concurrent Data Structures", "xMin": 20, "yMin": 50, "xMax": 180, "yMax": 110}
        raw = {"b": "Concurrent Data Structures\n算法保护每一个操作，\n并保证所有线程都能够继续运行。"}
        expected = {"b": "算法保护每一个操作，并保证所有线程都能够继续运行。"}
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(translation_batch, "run_batches", return_value=raw):
                final, _ = pipeline.translate_pages([(2, [block])], (200, 220), {"job_dir": Path(tmp)}, pipeline.DocumentOptions())
            self.assertEqual(final, expected)
            self.assertIn("Concurrent Data Structures", raw["b"])
            with (patch.object(pipeline, "clean_render_text", side_effect=AssertionError("render cleaned translation")),
                  patch.object(pipeline, "prepare_render_translation", side_effect=AssertionError("render normalized translation"))):
                plan = pipeline.build_final_page_plan(2, [block], final, (200, 220))
            self.assertEqual([i.text for i in plan.items if i.kind == "translated_text"], list(expected.values()))

    def test_final_validation_rejects_same_source_duplicate_but_allows_disjoint_fragments(self):
        block = {"id": "body", "text": "A complete source paragraph about the design.", "xMin": 20, "yMin": 20, "xMax": 180, "yMax": 80}
        text = "首先读取文件。然后处理数据。"
        item = render_plan.RenderItem("translated_text", ["body"], (20, 20, 180, 60), text=text, font_size=9.2, style_name="body")
        plan = render_plan.PageRenderPlan(
            1, items=[item, replace(item)], page_size=(200, 220),
            coverage=[render_plan.CoverageSource("body", "body")],
            components=ownership.build_page_components(1, [block], {"body": "body"}, visual_regions=[]),
        )
        checks, errors = pipeline.validate_final_page_plan(plan, [block], pipeline.load_fitz(), {"body": text})
        self.assertTrue(checks["text_overlap_errors"], errors)
        plan.items = [replace(item, bbox=(20, 20, 180, 40), text="首先读取文件。"), replace(item, bbox=(20, 45, 180, 65), text="然后处理数据。")]
        _, errors = pipeline.validate_final_page_plan(plan, [block], pipeline.load_fitz(), {"body": text})
        self.assertEqual(errors, [])
        self.assertEqual(qa_visual.detect_geometry_issues(plan, plan.page_size), [])

    def test_body_flow_and_single_source_content_order_and_completeness(self):
        blocks = [{"id": k, "text": "A complete source paragraph."} for k in ("a", "b")]
        translations = {"a": "首先读取文件。", "b": "然后处理数据。"}
        item = render_plan.RenderItem("translated_text", ["a", "b"], (20, 20, 180, 80), text="然后处理数据。首先读取文件。", layout_role="body_flow")
        plan = render_plan.PageRenderPlan(1, items=[item], coverage=[render_plan.CoverageSource(k, "body") for k in translations])
        self.assertTrue(pipeline.validate_plan_text_content(1, blocks, translations, plan))
        plan.items = [replace(item, bbox=(20, 20, 180, 40), text="首先读取文件。"), replace(item, bbox=(20, 50, 180, 70), text="然后处理数据。")]
        self.assertEqual(pipeline.validate_plan_text_content(1, blocks, translations, plan), [])
        translations["b"] = translations["a"]
        plan.items[1].text = translations["b"]
        self.assertEqual(pipeline.validate_plan_text_content(1, blocks, translations, plan), [])
        plan.items.pop()
        self.assertTrue(pipeline.validate_plan_text_content(1, blocks, translations, plan))
        # Single-source missing tail & reordered fragments
        full = "这是完整译文的前半部分以及必须保留的后半部分。"
        for frags in ([full[:12]], [full[12:], full[:12]]):
            p = render_plan.PageRenderPlan(
                1, coverage=[render_plan.CoverageSource("a", "body")],
                items=[render_plan.RenderItem("translated_text", ["a"], (0, i * 20, 100, (i + 1) * 20), text=t) for i, t in enumerate(frags)],
            )
            self.assertTrue(any("content" in e for e in pipeline.validate_plan_translation_quality(1, [blocks[0]], {"a": full}, p)))

    def test_source_ownership_is_independent_of_translation_state(self):
        blocks = [
            {"id": "p001b0001", "page": 1, "block_index": 1, "text": "Table 1: Results", "xMin": 10, "yMin": 10, "xMax": 100, "yMax": 90},
            {"id": "p001b0002", "page": 1, "block_index": 2, "text": "The experiment compares the two methods in detail.", "xMin": 20, "yMin": 40, "xMax": 90, "yMax": 60},
        ]
        vregs = [{"source_ids": ["p001b0001"], "bbox": (10, 10, 100, 90)}]
        classes = {"p001b0001": "figure_region", "p001b0002": "body"}
        with patch.object(regions, "build_visual_regions", return_value=vregs), patch.object(classify, "classify_blocks", return_value=classes):
            missing = pipeline.build_page_render_plan(1, blocks, {}, (200, 220))
            translated = pipeline.build_page_render_plan(1, blocks, {"p001b0002": "实验详细比较了这两种方法。"}, (200, 220))
        self.assertEqual(ownership.components_to_json(missing.components), ownership.components_to_json(translated.components))

    def test_adjacent_body_merge_keeps_each_source_once_in_final_flow(self):
        blocks = [
            dict(id="a", page=2, text="(1) First read the", xMin=20, yMin=20, xMax=180, yMax=60),
            dict(id="b", page=2, text="complete files.\n(2) Then process the data.", xMin=20, yMin=65, xMax=180, yMax=115),
        ]
        plan = pipeline.build_final_page_plan(2, blocks, {"a": "(1) 首先读取", "b": "全部文件。\n(2) 然后处理数据。"}, (200, 240))
        flows = [i for i in plan.items if i.kind == "translated_text"]
        self.assertEqual(len(flows), 1)
        self.assertEqual(flows[0].source_ids, ["a", "b"])
        self.assertEqual("".join(flows[0].text.split()), "(1)首先读取全部文件。(2)然后处理数据。")

    def test_partial_source_remerged_below_visual_barrier_does_not_require_prefix_twice(self):
        translations = {"a": "首先读取文件。随后校验输入。", "b": "最后处理数据。"}
        plan = render_plan.PageRenderPlan(2, items=[
            render_plan.RenderItem("translated_text", ["a"], (20, 20, 180, 40), text="首先读取文件。", style_name="body", font_size=9.2),
            render_plan.RenderItem("original_image_clip", [], (20, 45, 180, 75)),
            render_plan.RenderItem("translated_text", ["a"], (20, 80, 180, 100), text="随后校验输入。", style_name="body", font_size=9.2),
            render_plan.RenderItem("translated_text", ["b"], (20, 105, 180, 130), text="最后处理数据。", style_name="body", font_size=9.2),
        ], coverage=[render_plan.CoverageSource(k, "body") for k in translations])
        blocks = [{"id": k} for k in translations]
        pipeline.merge_adjacent_body_text_flows(plan)
        self.assertEqual(plan.items[-1].source_ids, ["a", "b"])
        self.assertEqual(pipeline.validate_plan_text_content(2, blocks, translations, plan), [])
        plan.items[0].text = "读取文件。"
        self.assertTrue(pipeline.validate_plan_text_content(2, blocks, translations, plan))

    def test_batching_and_rendering_consume_the_same_source_analysis(self):
        blocks = [{"id": "p001b0001", "page": 1, "block_index": 1, "text": "The experiment compares the two methods in detail.", "xMin": 20, "yMin": 40, "xMax": 180, "yMax": 60}]
        analysis = pipeline.build_translation_page_components(1, blocks, page_size=(200, 220))
        with patch.object(pipeline, "build_translation_page_components", side_effect=AssertionError("source analysis must be reused")):
            batches = pipeline.build_translation_batches([(1, blocks)], 7000, page_size=(200, 220), source_analysis_by_page={1: analysis})
            plan = pipeline.build_page_render_plan(1, blocks, {"p001b0001": "实验详细比较了这两种方法。"}, (200, 220), source_analysis=analysis)
        self.assertEqual([i["id"] for b in batches for i in b.items], ["p001b0001"])
        self.assertEqual(ownership.components_to_json(plan.components), ownership.components_to_json(analysis.components))

    def test_source_analysis_uses_each_selected_pages_dimensions(self):
        sizes = []
        orig = pipeline.build_translation_page_components
        with patch.object(pipeline, "build_translation_page_components", side_effect=lambda p, b, **kw: (sizes.append((p, kw["page_size"])), orig(p, b, **kw))[1]):
            pipeline.analyze_selected_pages([(2, []), (3, [])], (200, 300), page_sizes_by_page={2: (420, 300), 3: (300, 400)})
        self.assertEqual(sizes, [(2, (420, 300)), (3, (300, 400))])

    def test_visual_coverage_contracts(self):
        comp = ownership.PageComponent("visual", ownership.COMPONENT_KIND_VISUAL, ["figure"], (20, 20, 180, 80), (20, 20, 180, 80), ownership.CONFIDENCE_CONSERVATIVE)
        cases = [
            ("missing_clip_fragment", [{"id": "a", "text": "Fig 1."}, {"id": "b", "text": "Fig 2."}],
             render_plan.PageRenderPlan(1, items=[render_plan.RenderItem("original_image_clip", ["a"], (0, 0, 100, 100))],
                                        coverage=[render_plan.CoverageSource("a", "figure_region"), render_plan.CoverageSource("b", "figure_region")]), "b"),
            ("visual_as_text_trivial_ocr", [{"id": "figure", "text": "1"}],
             render_plan.PageRenderPlan(1, coverage=[render_plan.CoverageSource("figure", "figure_region", component_id="visual", component_kind="visual")],
                                        items=[render_plan.RenderItem("translated_text", ["figure"], (20, 20, 180, 80), text="一", component_id="visual", component_kind="visual")]), "image clip"),
            ("clip_outside_source", [{"id": "a", "text": "Figure content.", "xMin": 50, "yMin": 50, "xMax": 100, "yMax": 100}],
             render_plan.PageRenderPlan(1, page_size=(200, 200), items=[render_plan.RenderItem("original_image_clip", ["a"], (120, 120, 170, 170))],
                                        coverage=[render_plan.CoverageSource("a", "figure_region")]), "outside"),
        ]
        for name, blocks, plan, expected in cases:
            with self.subTest(name=name):
                self.assertIn(expected, "\n".join(render_plan.validate_plan_coverage(1, blocks, plan)))
        # Switching visual component from clip to text fails final validation
        blk = {"id": "figure", "text": "Figure 1. Measurements and results.", "xMin": 20, "yMin": 20, "xMax": 180, "yMax": 80}
        plan = render_plan.PageRenderPlan(
            1, page_size=(200, 200), components=[comp],
            coverage=[render_plan.CoverageSource("figure", "figure_region", component_id="visual", component_kind="visual")],
            items=[render_plan.RenderItem("original_image_clip", ["figure"], (20, 20, 180, 80), component_id="visual", component_kind="visual")],
        )
        self.assertEqual(pipeline.validate_final_page_plan(plan, [blk], pipeline.load_fitz(), {})[1], [])
        plan.items[0] = replace(plan.items[0], kind="translated_text", text="图示结果", font_size=9.2, style_name="body")
        checks, errors = pipeline.validate_final_page_plan(plan, [blk], pipeline.load_fitz(), {})
        self.assertTrue(checks["coverage_errors"] and errors)

    def test_final_plan_blocks_dropped_translation_content_before_drawing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, block, _, plan = self.make_page(root)
            full_text = "这是完整译文的前半部分以及必须保留的后半部分。"
            plan.items[0].text = full_text[:12]
            with patch.object(pipeline, "_arranged_page_plan", return_value=plan), patch.object(pipeline, "normalize_vector_text_layout"):
                with self.assertRaisesRegex(RuntimeError, "translated content"):
                    pipeline.build_final_page_plan(1, [block], {block["id"]: full_text}, (200, 220), job_paths={"plans_dir": root / "plans"})
            self.assertTrue(json.loads((root / "plans/page-001.render-plan.json").read_text())["validation_results"]["text_content_errors"])

    def test_final_plan_entry_adapts_text_and_saves_checked_page_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, block, _, _ = self.make_page(root)
            block["yMax"] = 38
            translations = {block["id"]: "这段正文需要扩展文本框才能保持统一字号。" * 4}
            with patch("subprocess.run", side_effect=AssertionError("planning must not invoke a model")):
                plan = pipeline.build_final_page_plan(1, [block], translations, (200, 220), output_page_num=3, job_paths={"plans_dir": root / "plans"})
            self.assertGreater(plan.items[0].bbox[3], 38)
            self.assertEqual(plan.items[0].font_size, 9.2)
            self.assertEqual(pipeline.validate_plan_text_fit(plan, pipeline.load_fitz()), [])
            artifact = json.loads((root / "plans/page-001.render-plan.json").read_text())
            self.assertEqual((artifact["page_num"], artifact["output_page_num"], artifact["page_size"]), (1, 3, [200.0, 220.0]))
            self.assertEqual(artifact["render_items"], render_plan.render_plan_to_json(plan)["render_items"])
            self.assertEqual(artifact["validation_results"], {
                "ownership": {"ok": True, "issues": []}, "coverage_errors": [], "text_content_errors": [],
                "layout_errors": [], "text_overlap_errors": [], "style_policy_errors": [], "text_fit_errors": [],
            })

    def test_invalid_ownership_blocks_drawing_without_optional_qa(self):
        for defect in ("missing_owner", "duplicate_owner"):
            with self.subTest(defect=defect), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                source, block, translations, plan = self.make_page(root)
                if defect == "missing_owner":
                    plan.components.clear()
                else:
                    plan.components.append(replace(plan.components[0], component_id="duplicate"))
                output = root / "output.pdf"
                previous = source.read_bytes()
                output.write_bytes(previous)
                fitz = pipeline.load_fitz()
                opened, real_open = [], fitz.open
                with (patch.object(pipeline, "_arranged_page_plan", return_value=plan),
                      patch.object(pipeline, "render_plan_item") as draw,
                      patch.object(fitz, "open", side_effect=lambda *a, **kw: (opened.append(d := real_open(*a, **kw)), d)[1])):
                    with self.assertRaisesRegex(RuntimeError, "owner"):
                        pipeline.write_vector_pdf(source, output, [(1, [block])], translations, 72, {"plans_dir": root / "plans"})
                draw.assert_not_called()
                self.assertTrue(opened and all(doc.is_closed for doc in opened))
                self.assertEqual(output.read_bytes(), previous)
                artifact = json.loads((root / "plans/page-001.render-plan.json").read_text())
                self.assertEqual([i["issue_code"] for i in artifact["ownership_validation"]["issues"]], [defect])
                self.assertEqual(artifact["ownership_validation"], artifact["validation_results"]["ownership"])

    def test_final_layout_replaces_stale_layer_diagnostics(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, block, translations, plan = self.make_page(root)
            visual = ownership.PageComponent("figure", "visual", [], (20, 120, 180, 160), (20, 120, 180, 160), "deterministic")
            plan.components.append(visual)
            clip = render_plan.RenderItem("original_image_clip", [], (20, 30, 180, 160), component_id="figure", component_kind="visual")
            plan.items.append(clip)
            plan.ownership_validation = ownership.validate_render_layer_exclusivity(plan, plan.components)
            self.assertTrue(plan.ownership_validation.issues)
            with (patch.object(pipeline, "_arranged_page_plan", return_value=plan),
                  patch.object(pipeline, "normalize_vector_text_layout", side_effect=lambda *a, **kw: setattr(clip, "bbox", visual.clip_bbox))):
                result = pipeline.write_vector_pdf(source, root / "output.pdf", [(1, [block])], translations, 72, {"plans_dir": root / "plans"})
            self.assertEqual(result.plans[0].ownership_validation.issues, [])
            artifact = json.loads((root / "plans/page-001.render-plan.json").read_text())
            self.assertEqual(artifact["ownership_validation"], {"ok": True, "issues": []})
            self.assertEqual(qa_visual.detect_ownership_issues(render_plan.render_plan_from_json(artifact)), [])
            self.assertEqual(pipeline.validate_document_quality([(1, [block])], translations, result.plans), [])

    def test_final_text_overlap_is_rejected_before_drawing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, block, translations, plan = self.make_page(root)
            second = dict(block, id="p001b0002", text="Another complete source paragraph.")
            plan.components.append(replace(plan.components[0], component_id="second", source_ids=[second["id"]]))
            plan.items.append(replace(plan.items[0], source_ids=[second["id"]], text="另一段正文。"))
            plan.coverage.append(replace(plan.coverage[0], block_id=second["id"]))
            with (patch.object(pipeline, "_arranged_page_plan", return_value=plan),
                  patch.object(pipeline, "normalize_vector_text_layout"),
                  patch.object(pipeline, "render_plan_item") as draw):
                with self.assertRaisesRegex(RuntimeError, "overlaps text"):
                    pipeline.write_vector_pdf(source, root / "output.pdf", [(1, [block, second])], translations, 72, {"plans_dir": root / "plans"})
            draw.assert_not_called()
            self.assertTrue(json.loads((root / "plans/page-001.render-plan.json").read_text())["validation_results"]["text_overlap_errors"])

    def test_ownership_warning_is_preserved_without_blocking_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, block, translations, plan = self.make_page(root)
            visual = ownership.PageComponent("figure", "visual", [], (20, 120, 180, 160), (20, 125, 180, 160), "conservative")
            plan.components.append(visual)
            plan.items.append(render_plan.RenderItem("original_image_clip", [], visual.clip_bbox, component_id="figure", component_kind="visual"))
            with patch.object(pipeline, "_arranged_page_plan", return_value=plan):
                result = pipeline.write_vector_pdf(source, root / "output.pdf", [(1, [block])], translations, 72, {"plans_dir": root / "plans"})
            self.assertTrue((root / "output.pdf").exists())
            self.assertEqual([(i.issue_code, i.severity) for i in result.plans[0].ownership_validation.issues], [("visual_clip_undercaptures_source", "warning")])
            artifact = json.loads((root / "plans/page-001.render-plan.json").read_text())
            for rep in (result.plans[0], render_plan.render_plan_from_json(artifact)):
                self.assertEqual([i.severity for i in qa_visual.detect_ownership_issues(rep)], ["warning"])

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
                result = pipeline.render_translated_pdf(source, root / "output.pdf", selected, final, 72, job)
                repeated = pipeline.render_translated_pdf(source, root / "repeated.pdf", selected, final, 72, job)
            self.assertEqual(count, 2)
            self.assertEqual(json.loads(job["translations_path"].read_text()), translations)
            self.assertEqual(result.translations["p002b0001"], "的操作。后续句子。")
            self.assertEqual(repeated.translations["p002b0001"], "的操作。后续句子。")
            self.assertTrue(any("的操作。后续句子。" in i.text for i in result.plans[1].items))
            self.assertEqual(translations["p002b0001"], "的操作。的操作。后续句子。")

    def test_subset_qa_checks_the_drawn_plan_with_each_pages_actual_dimensions(self):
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
            with (patch.object(pipeline, "_arranged_page_plan", side_effect=AssertionError("QA rebuilt a plan")),
                  patch.object(pipeline, "normalize_vector_text_layout", side_effect=AssertionError("QA rewrote a plan")),
                  patch.object(qa_visual, "load_render_plan_artifact", side_effect=AssertionError("QA reloaded a plan")),
                  patch.object(pipeline.qa, "choose_items_for_qa", return_value=[])):
                report = pipeline.run_qa_for_job(selected, job, (200, 300), args, output_pdf_path=output, render_result=result)
            self.assertEqual([render_plan.render_plan_json_dumps(p) for p in result.plans], before)
            payload = json.loads(Path(report["visual_report_json"]).read_text())
            self.assertEqual((payload["checked_pages"], payload["error_count"], report["deterministic_issue_count"]), ([2, 3], 0, 0))

    def test_merged_body_does_not_cover_missing_visual_component_of_same_source(self):
        blocks = [
            {"id": "p001b0001", "page": 1, "block_index": 1, "text": "first := input\nPROOF. A complete explanation of the result.", "xMin": 20, "yMin": 20, "xMax": 180, "yMax": 150},
            {"id": "p001b0002", "page": 1, "block_index": 2, "text": "The following paragraph must remain translated.", "xMin": 20, "yMin": 154, "xMax": 180, "yMax": 194},
        ]
        vregs = [{"source_ids": ["p001b0001"], "bbox": (20, 20, 180, 70), "source_bbox": (20, 20, 180, 70),
                  "mixed_body_source_ids": ["p001b0001"], "mixed_body_bbox": (20, 100, 180, 150)}]
        components = ownership.build_page_components(1, blocks, {"p001b0001": "code_region", "p001b0002": "body"}, visual_regions=vregs)
        translations = {"p001b0001": "first := input\n证明：这是完整正文。", "p001b0002": "后面的正文仍然正常翻译。"}
        plan = render_plan.PageRenderPlan(1, page_size=(200, 280), components=components)
        for c in components:
            vis = c.component_kind == "visual"
            plan.coverage.extend(render_plan.CoverageSource(s, "code_region" if vis else "body", component_id=c.component_id, component_kind=c.component_kind) for s in c.source_ids)
            plan.items.append(render_plan.RenderItem(
                "original_image_clip" if vis else "translated_text", c.source_ids, c.clip_bbox if vis else c.source_bbox,
                text="" if vis else ("证明：这是完整正文。" if c.parent_component_id else translations[c.source_ids[0]]),
                font_size=None if vis else 9.2, style_name="" if vis else "body",
                layout_role="mixed_visual_body" if c.parent_component_id else "normal", component_id=c.component_id, component_kind=c.component_kind,
            ))
        pipeline.merge_adjacent_body_text_flows(plan)
        pipeline.annotate_plan_with_component_metadata(plan, ownership.components_by_source_id(components))
        self.assertTrue(all(e.rendered for e in plan.ledger))
        plan.items = [i for i in plan.items if i.kind != "original_image_clip"]
        self.assertEqual(plan.items[0].source_ids, [b["id"] for b in blocks])
        for cand in (plan, render_plan.render_plan_from_json(render_plan.render_plan_to_json(plan))):
            checks, errors = pipeline.validate_final_page_plan(cand, blocks, pipeline.load_fitz(), translations)
            self.assertTrue(checks["coverage_errors"] and errors)
            self.assertTrue(all(e.rendered for e in cand.ledger if e.component_kind == "translated_text"))
            self.assertFalse(next(e.rendered for e in cand.ledger if e.component_kind == "visual"))

    def test_visual_qa_does_not_silently_skip_missing_output_page(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / "one.pdf"
            with render_pdf.load_fitz().open() as doc:
                doc.new_page()
                doc.save(output)
            plan = root / "page-005.render-plan.json"
            plan.write_text(json.dumps({"page_num": 5, "output_page_num": 2, "render_items": []}))
            with self.assertRaisesRegex(ValueError, "output page"):
                qa_visual.generate_visual_qa_report([plan], output_dir=root / "qa", translated_pdf_path=output)


if __name__ == "__main__":
    unittest.main()
