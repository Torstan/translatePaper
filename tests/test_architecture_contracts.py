import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import classify
import pipeline
import render_plan


def body(source_id="p002b0001", text="This paragraph explains the algorithm."):
    return dict(id=source_id, page=2, block_index=1, text=text, xMin=100, yMin=100, xMax=400, yMax=150)


class SourceAndHeaderContractTests(unittest.TestCase):
    def test_numbered_heading_preserves_source_punctuation_without_translation_task(self):
        blocks = [dict(body("number", "2.1."), xMin=100, xMax=122, yMin=120, yMax=136),
                  dict(body("title", "System Design"), xMin=132, xMax=280, yMin=120, yMax=136)]
        analysis = pipeline.analyze_page_source(2, blocks, page_size=(623, 801))
        self.assertEqual((analysis.translatable_ids, analysis.classes), (["title"], {"number": "heading", "title": "heading"}))
        plan = pipeline.build_final_page_plan(2, blocks, {"title": "系统设计"}, (623, 801), source_analysis=analysis)
        heading = next(i for i in plan.items if i.fallback_reason == "standalone_heading_pair")
        self.assertEqual(heading.text, "2.1. 系统设计")

    def test_running_header_requires_source_evidence_and_preserves_body_mentions(self):
        for title in ("Wait-Free Synchronization", "Concurrent Data Structures"):
            with self.subTest(title=title):
                blk = {"id": "b", "page": 2, "text": title + "\nof operations. The next sentence.", "xMin": 20, "xMax": 300, "yMin": 46, "yMax": 90}
                marked = classify.mark_running_headers([(2, [blk]), (3, [{**blk, "id": "other", "page": 3}])])[0][1][0]
                self.assertEqual(pipeline.finalize_translations([(2, [marked])], {"b": title + "\n操作。下一句。"})["b"], "操作。下一句。")
                # Unmatched translation line preserved even when source has confirmed header
                unmatched = pipeline.finalize_translations([(2, [marked])], {"b": "算法保护每一个操作，\n并保证继续运行。"})["b"]
                self.assertEqual(unmatched, "算法保护每一个操作，并保证继续运行。")
                # Without repetition or geometry gap, margin subject is not treated as running header
                unconfirmed = classify.mark_running_headers([(2, [blk])], {2: [
                    {"bbox": (20, 46, 200, 56), "text": title}, {"bbox": (20, 58, 280, 68), "text": "of operations. The next sentence."},
                ]})[0][1][0]
                self.assertNotIn("running_header", unconfirmed)

    def test_header_diagnostic_requires_evidence_from_the_items_source(self):
        name = "Maurice Herlihy"
        marked = dict(body("a", name + "\nAn algorithm."), running_header=name)
        ordinary = body("b", name + " proposed an algorithm.")
        item = render_plan.RenderItem("translated_text", ["b"], (10, 20, 110, 40), text=ordinary["text"], style_name="body")
        plan = render_plan.PageRenderPlan(2, items=[item])
        errs = lambda: [e for e in pipeline.validate_plan_translation_quality(2, [marked, ordinary], {}, plan) if "running header" in e]
        self.assertEqual(errs(), [])
        item.source_ids, item.text = ["a"], name + "\n算法说明。"
        self.assertTrue(errs())

    def test_missing_translation_is_preserved_and_reported_not_invented(self):
        source = body(text="(2) In(A) is a set of input events,")
        plan = pipeline.build_page_render_plan(2, [source], {}, (623, 801))
        self.assertEqual([(i.kind, i.text, i.fallback_reason) for i in plan.items], [("original_selectable_text", source["text"], "missing_translation")])
        self.assertTrue(pipeline.validate_plan_translation_quality(2, [source], {}, plan))


class QaContractTests(unittest.TestCase):
    def test_strict_quality_failure_and_backtranslation_failure_write_independent_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = body()
            plan = pipeline.build_final_page_plan(2, [source], {}, (623, 801), output_page_num=1)
            output = root / "output.pdf"
            with pipeline.load_fitz().open() as doc:
                doc.new_page(width=623, height=801)
                doc.save(output)
            job = {"job_dir": root, "plans_dir": root / "plans"}
            with self.assertRaisesRegex(RuntimeError, "deterministic QA"):
                pipeline.run_qa_for_job([(2, [source])], job, pipeline.DocumentOptions(qa=True, strict_qa=True), output,
                                        render_result=render_plan.DocumentRenderResult([plan], {}))
            summary = json.loads((root / "qa_summary.json").read_text())
            self.assertGreater(summary["deterministic_issue_count"], 0)
            self.assertEqual(summary["semantic_status"], "completed")

            translations = {source["id"]: "这段正文解释算法。"}
            plan_ok = pipeline.build_final_page_plan(2, [source], translations, (623, 801), output_page_num=1)
            with patch.object(pipeline.qa, "run_backtranslation", side_effect=RuntimeError("model unavailable")):
                with self.assertRaisesRegex(RuntimeError, "model unavailable"):
                    pipeline.run_qa_for_job([(2, [source])], job, pipeline.DocumentOptions(qa=True), output,
                                            render_result=render_plan.DocumentRenderResult([plan_ok], translations))
            self.assertTrue((root / "deterministic_quality_report.json").exists())
            summary2 = json.loads((root / "qa_summary.json").read_text())
            self.assertEqual(summary2["semantic_status"], "failed")
            self.assertIn("model unavailable", summary2["semantic_error"])


if __name__ == "__main__":
    unittest.main()
