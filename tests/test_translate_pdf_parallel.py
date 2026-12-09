import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pipeline
import translate_pdf_parallel as parallel


class ParallelArtifactReportTests(unittest.TestCase):
    def test_run_qa_reports_sorted_plan_artifact_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            job_dir = Path(tmp)
            plans_dir = job_dir / "plans"
            pages = [(2, []), (1, [])]
            render = pipeline.DocumentRenderResult([pipeline.PageRenderPlan(page, page_size=(612, 792)) for page, _ in pages], {})
            result = pipeline.run_qa_for_job(pages, {"job_dir": job_dir, "plans_dir": plans_dir}, (612, 792),
                                             pipeline.DocumentOptions(), render_result=render)
            expected = [str(plans_dir / f"page-{page:03d}.render-plan.json") for page in (1, 2)]
            self.assertEqual(result["plan_artifact_paths"], expected)
            self.assertEqual(json.loads((job_dir / "deterministic_quality_report.json").read_text())["plan_artifact_paths"], expected)
            md = (job_dir / "deterministic_quality_report.md").read_text()
            self.assertLess(md.index(expected[0]), md.index(expected[1]))

    def run_visual_report(self, root, issues, *, strict=False):
        pages_dir, report_dir = root / "pages", root / "visual_qa"
        pages_dir.mkdir(exist_ok=True)
        report_dir.mkdir(exist_ok=True)
        image = pages_dir / "page-001.png"
        image.touch()
        block = {"id": "p001b0001", "text": "12"}
        output = root / "translated.pdf"
        plan = pipeline.PageRenderPlan(1, page_size=(612, 792))
        errors = sum(i["severity"] == "error" for i in issues)
        report = pipeline.qa_visual.VisualQaReport(
            report_dir / "visual_qa_report.json", report_dir / "visual_qa_report.md",
            len(issues), errors, len(issues) - errors,
            payload={"checked_pages": [2, 1], "highest_severity": "error" if errors else "warning", "issues": issues},
        )
        job = {"job_dir": root, "plans_dir": root / "plans", "pages_dir": pages_dir}
        with patch.object(pipeline.qa_visual, "generate_visual_qa_report", return_value=report) as generate:
            result = pipeline.run_qa_for_job(
                [(1, [block])], job, (612, 792), pipeline.DocumentOptions(strict_qa=strict), output,
                render_result=pipeline.DocumentRenderResult([plan], {}),
            )
        generate.assert_called_once_with(
            [str(job["plans_dir"] / "page-001.render-plan.json")], plans=[plan], output_dir=report_dir,
            translated_pdf_path=output, source_png_paths={1: image}, source_blocks_by_page={1: [block]}, page_size=(612, 792),
        )
        return result

    def test_visual_and_ownership_report_counts_and_strict_acceptance(self):
        error = {"category": "blank_clip", "severity": "error", "page_num": 2, "message": "blank source image clip", "source_ids": ["p002b0003"]}
        warning = {"category": "body_flow_whitespace", "severity": "warning", "page_num": 1, "message": "body flow gap is 60.0pt", "source_ids": ["p001b0001"]}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = self.run_visual_report(root, [warning, error])
            self.assertEqual((result["visual_checked_pages"], result["visual_highest_severity"], result["visual_highest_severity_issues"]),
                             ([1, 2], "error", [error]))
            self.assertEqual((result["visual_issue_count"], result["visual_error_count"], result["visual_warning_count"]), (2, 1, 1))
            with self.assertRaisesRegex(RuntimeError, "visual QA found 1 error"):
                self.run_visual_report(root, [error], strict=True)
            warn_only = self.run_visual_report(root, [warning], strict=True)
            self.assertEqual((warn_only["visual_error_count"], warn_only["visual_warning_count"]), (0, 1))

            own_issues = [
                {"category": "ownership_validation", "render_kind": "ownership", "severity": sev, "page_num": 1, "message": msg, "source_ids": [sid]}
                for sev, msg, sid in (("error", "no owner", "p001b0001"), ("warning", "conservative split", "p001b0002"))
            ]
            own_res = self.run_visual_report(root, own_issues)
            self.assertEqual((own_res["ownership_issue_count"], own_res["ownership_error_count"]), (2, 1))
            with self.assertRaisesRegex(RuntimeError, "strict QA failed with 1 ownership error"):
                self.run_visual_report(root, own_issues, strict=True)


class ParallelCliIntegrationTests(unittest.TestCase):
    def _run_cli(self, root, extra_args, side_effect):
        source_dir, target_dir, work_dir = root / "source", root / "target", root / "work"
        source_dir.mkdir(exist_ok=True)
        (source_dir / "paper.pdf").write_bytes(b"%PDF-1.4\n")
        argv = ["translate_pdf_parallel.py", "--source-dir", str(source_dir), "--target-dir", str(target_dir), "--work-dir", str(work_dir), *extra_args]
        with patch.object(sys, "argv", argv), patch.object(pipeline, "translate_document", side_effect=side_effect):
            parallel.main()
        return work_dir

    def test_main_non_strict_writes_sorted_success_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            def fake_translate(pdf_arg, out_arg, opts):
                self.assertFalse(opts.strict_qa)
                return {
                    "pdf": str(pdf_arg), "output": str(out_arg), "status": "translated",
                    "qa": {
                        "deterministic_issue_count": 0, "deterministic_issues": [], "checked_blocks": 0,
                        "worst_score": None, "worst_items": [],
                        "plan_artifact_paths": ["/work/job/plans/page-003.render-plan.json", "/work/job/plans/page-001.render-plan.json"],
                        "visual_issue_count": 2, "visual_error_count": 1, "visual_warning_count": 1,
                        "visual_report_json": "/work/job/visual_qa/visual_qa_report.json",
                        "visual_report_md": "/work/job/visual_qa/visual_qa_report.md",
                        "visual_checked_pages": [3, 1], "visual_highest_severity": "error",
                        "visual_highest_severity_issues": [{"category": "blank_clip", "severity": "error", "page_num": 3, "message": "blank source image clip", "source_ids": ["p003b0001"]}],
                    },
                }
            work_dir = self._run_cli(root, [], fake_translate)
            summary_json = json.loads((work_dir / "parallel_translation_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary_json[0]["status"], "translated")
            self.assertEqual(summary_json[0]["qa"]["plan_artifact_paths"], ["/work/job/plans/page-001.render-plan.json", "/work/job/plans/page-003.render-plan.json"])
            self.assertEqual(summary_json[0]["qa"]["visual_checked_pages"], [1, 3])
            md = (work_dir / "parallel_translation_summary.md").read_text(encoding="utf-8")
            self.assertIn("- visual_error_count: 1", md)
            self.assertIn("- visual_issue: page 003 [error] blank_clip: blank source image clip", md)
            self.assertLess(md.index("page-001.render-plan.json"), md.index("page-003.render-plan.json"))

    def test_main_strict_visual_error_with_continue_on_error_writes_failed_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            def fail_strict(_pdf, _out, opts):
                self.assertTrue(opts.strict_qa)
                raise RuntimeError("visual QA found 1 error(s); see visual_qa_report.md")
            with self.assertRaisesRegex(RuntimeError, "1 PDF\\(s\\) failed"):
                self._run_cli(root, ["--strict-qa", "--continue-on-error"], fail_strict)
            work_dir = root / "work"
            summary_json = json.loads((work_dir / "parallel_translation_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary_json[0]["status"], "failed")
            self.assertIn("visual QA found 1 error", summary_json[0]["error"])
            self.assertIn("- status: failed", (work_dir / "parallel_translation_summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
