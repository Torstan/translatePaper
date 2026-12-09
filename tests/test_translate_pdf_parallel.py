import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pipeline
import translate_pdf_parallel as parallel


class ParallelCliIntegrationTests(unittest.TestCase):
    def _run_cli(self, root, extra_args, side_effect):
        source_dir, target_dir, work_dir = root / "source", root / "target", root / "work"
        source_dir.mkdir(exist_ok=True)
        (source_dir / "paper.pdf").write_bytes(b"%PDF-1.4\n")
        argv = ["translate_pdf_parallel.py", "--source-dir", str(source_dir), "--target-dir", str(target_dir), "--work-dir", str(work_dir), *extra_args]
        with patch.object(sys, "argv", argv), patch.object(pipeline, "translate_document", side_effect=side_effect):
            parallel.main()
        return work_dir

    def test_run_qa_reports_sorted_plan_artifact_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            job_dir, plans_dir = Path(tmp), Path(tmp) / "plans"
            pages = [(2, []), (1, [])]
            render = pipeline.DocumentRenderResult([pipeline.PageRenderPlan(page, page_size=(612, 792)) for page, _ in pages], {})
            result = pipeline.run_qa_for_job(pages, {"job_dir": job_dir, "plans_dir": plans_dir}, pipeline.DocumentOptions(), render_result=render)
            expected = [str(plans_dir / f"page-{page:03d}.render-plan.json") for page in (1, 2)]
            self.assertEqual(result["plan_artifact_paths"], expected)
            self.assertEqual(json.loads((job_dir / "deterministic_quality_report.json").read_text())["plan_artifact_paths"], expected)

    def test_main_writes_sorted_summary_and_records_strict_failure_with_continue_on_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            def fake_translate(pdf_arg, out_arg, opts):
                self.assertFalse(opts.strict_qa)
                return {
                    "pdf": str(pdf_arg), "output": str(out_arg), "status": "translated",
                    "qa": {"deterministic_issue_count": 0, "deterministic_issues": [], "checked_blocks": 0,
                           "worst_score": None, "worst_items": [], "checked_pages": [3, 1],
                           "plan_artifact_paths": ["/work/job/plans/page-003.render-plan.json", "/work/job/plans/page-001.render-plan.json"]},
                }

            work_dir = self._run_cli(root, [], fake_translate)
            summary_json = json.loads((work_dir / "parallel_translation_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary_json[0]["qa"]["plan_artifact_paths"], ["/work/job/plans/page-001.render-plan.json", "/work/job/plans/page-003.render-plan.json"])
            self.assertEqual(summary_json[0]["qa"]["checked_pages"], [1, 3])

            def fail_strict(_pdf, _out, opts):
                self.assertTrue(opts.strict_qa)
                raise RuntimeError("deterministic QA found 1 issue(s)")

            with self.assertRaisesRegex(RuntimeError, "1 PDF\\(s\\) failed"):
                self._run_cli(root, ["--strict-qa", "--continue-on-error"], fail_strict)
            failed_json = json.loads((work_dir / "parallel_translation_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(failed_json[0]["status"], "failed")
            self.assertIn("- status: failed", (work_dir / "parallel_translation_summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
