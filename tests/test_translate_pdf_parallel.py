import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import translate_pdf_parallel as parallel
import pipeline


class ParallelArtifactReportTests(unittest.TestCase):
    def test_run_qa_reports_sorted_plan_artifact_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            job_dir = Path(tmp)
            plans_dir = job_dir / "plans"
            pages = [(2, []), (1, [])]
            render = pipeline.DocumentRenderResult([
                pipeline.PageRenderPlan(page, page_size=(612, 792)) for page, _ in pages
            ], {})
            result = pipeline.run_qa_for_job(
                pages, {}, {"job_dir": job_dir, "plans_dir": plans_dir}, (612, 792),
                pipeline.DocumentOptions(), render_result=render,
            )
            expected = [str(plans_dir / f"page-{page:03d}.render-plan.json") for page in (1, 2)]
            self.assertEqual(result["plan_artifact_paths"], expected)
            report = json.loads((job_dir / "deterministic_quality_report.json").read_text())
            self.assertEqual(report["plan_artifact_paths"], expected)
            markdown = (job_dir / "deterministic_quality_report.md").read_text()
            self.assertIn("## Plan Artifacts", markdown)
            self.assertLess(markdown.index(expected[0]), markdown.index(expected[1]))

    def test_write_summary_lists_sorted_qa_plan_artifact_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            original_tmp_dir = parallel.TMP_DIR
            original_summary_json = parallel.SUMMARY_JSON
            original_summary_md = parallel.SUMMARY_MD
            original_pipeline_tmp_root = pipeline.TMP_ROOT

            def restore_work_dirs():
                parallel.TMP_DIR = original_tmp_dir
                parallel.SUMMARY_JSON = original_summary_json
                parallel.SUMMARY_MD = original_summary_md
                pipeline.TMP_ROOT = original_pipeline_tmp_root

            self.addCleanup(restore_work_dirs)
            parallel.set_work_dir(Path(tmp))
            result = {
                "pdf": "/docs/example.pdf",
                "output": "/out/example-Chinese.pdf",
                "status": "translated",
                "qa": {
                    "deterministic_issue_count": 0,
                    "deterministic_issues": [],
                    "checked_blocks": 0,
                    "worst_score": None,
                    "worst_items": [],
                    "plan_artifact_paths": [
                        "/work/job/plans/page-003.render-plan.json",
                        "/work/job/plans/page-001.render-plan.json",
                    ],
                    "visual_issue_count": 2,
                    "visual_error_count": 1,
                    "visual_warning_count": 1,
                    "visual_report_json": "/work/job/visual_qa/visual_qa_report.json",
                    "visual_report_md": "/work/job/visual_qa/visual_qa_report.md",
                    "visual_checked_pages": [3, 1],
                    "visual_highest_severity": "error",
                    "visual_highest_severity_issues": [
                        {
                            "category": "blank_clip",
                            "severity": "error",
                            "page_num": 3,
                            "message": "blank source image clip",
                            "source_ids": ["p003b0001"],
                        }
                    ],
                },
            }

            parallel.write_summary([result])

            summary_json = json.loads(parallel.SUMMARY_JSON.read_text(encoding="utf-8"))
            self.assertEqual(
                summary_json[0]["qa"]["plan_artifact_paths"],
                [
                    "/work/job/plans/page-001.render-plan.json",
                    "/work/job/plans/page-003.render-plan.json",
                ],
            )
            self.assertEqual(summary_json[0]["qa"]["visual_checked_pages"], [1, 3])

            summary_md = parallel.SUMMARY_MD.read_text(encoding="utf-8")
            self.assertIn("- plan_artifact: /work/job/plans/page-001.render-plan.json", summary_md)
            self.assertIn("- plan_artifact: /work/job/plans/page-003.render-plan.json", summary_md)
            self.assertIn("- visual_issue_count: 2", summary_md)
            self.assertIn("- visual_error_count: 1", summary_md)
            self.assertIn("- visual_warning_count: 1", summary_md)
            self.assertIn("- visual_report_json: /work/job/visual_qa/visual_qa_report.json", summary_md)
            self.assertIn("- visual_report_md: /work/job/visual_qa/visual_qa_report.md", summary_md)
            self.assertIn("- visual_checked_pages: 1, 3", summary_md)
            self.assertIn("- visual_highest_severity: error", summary_md)
            self.assertIn("- visual_issue: page 003 [error] blank_clip: blank source image clip", summary_md)
            self.assertLess(
                summary_md.index("/work/job/plans/page-001.render-plan.json"),
                summary_md.index("/work/job/plans/page-003.render-plan.json"),
            )

    def run_visual_report(self, root, issues, *, strict=False):
        pages_dir = root / "pages"
        pages_dir.mkdir(exist_ok=True)
        image = pages_dir / "page-001.png"
        image.touch()
        block = {"id": "p001b0001", "text": "12"}
        output = root / "translated.pdf"
        plan = pipeline.PageRenderPlan(1, page_size=(612, 792))
        report_dir = root / "visual_qa"
        report_dir.mkdir(exist_ok=True)
        errors = sum(issue["severity"] == "error" for issue in issues)
        report = pipeline.qa_visual.VisualQaReport(
            report_dir / "visual_qa_report.json", report_dir / "visual_qa_report.md",
            len(issues), errors, len(issues) - errors,
        )
        report.json_path.write_text(json.dumps({
            "checked_pages": [2, 1], "highest_severity": "error" if errors else "warning", "issues": issues,
        }))
        job = {"job_dir": root, "plans_dir": root / "plans", "pages_dir": pages_dir}
        options = pipeline.DocumentOptions(strict_qa=strict, strict_body_flow=strict)
        with patch.object(pipeline.qa_visual, "generate_visual_qa_report", return_value=report) as generate:
            result = pipeline.run_qa_for_job(
                [(1, [block])], {}, job, (612, 792), options, output,
                render_result=pipeline.DocumentRenderResult([plan], {}),
            )
        generate.assert_called_once_with(
            [str(job["plans_dir"] / "page-001.render-plan.json")], plans=[plan], output_dir=report_dir,
            translated_pdf_path=output, source_png_paths={1: image}, source_blocks_by_page={1: [block]},
            page_size=(612, 792), strict_body_flow=strict,
        )
        self.assertEqual(result["visual_report_json"], str(report.json_path))
        self.assertEqual(result["visual_report_md"], str(report.markdown_path))
        return result

    def test_visual_report_severity_counts_and_strict_acceptance(self):
        error = {"category": "blank_clip", "severity": "error", "page_num": 2,
                 "message": "blank source image clip", "source_ids": ["p002b0003"]}
        warning = {"category": "body_flow_whitespace", "severity": "warning", "page_num": 1,
                   "message": "body flow gap is 60.0pt", "source_ids": ["p001b0001"]}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = self.run_visual_report(root, [warning, error])
            self.assertEqual(result["visual_checked_pages"], [1, 2])
            self.assertEqual(result["visual_highest_severity"], "error")
            self.assertEqual(result["visual_highest_severity_issues"], [error])
            self.assertEqual((result["visual_issue_count"], result["visual_error_count"],
                              result["visual_warning_count"]), (2, 1, 1))
            with self.assertRaisesRegex(RuntimeError, "visual QA found 1 error"):
                self.run_visual_report(root, [error], strict=True)
            result = self.run_visual_report(root, [warning], strict=True)
            self.assertEqual((result["visual_issue_count"], result["visual_error_count"],
                              result["visual_warning_count"]), (1, 0, 1))

    def test_ownership_report_counts_and_strict_acceptance(self):
        issues = [
            {"category": "ownership_validation", "render_kind": "ownership", "severity": severity,
             "page_num": 1, "message": message, "source_ids": [source]}
            for severity, message, source in (
                ("error", "no owner", "p001b0001"), ("warning", "conservative split", "p001b0002"))
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = self.run_visual_report(root, issues)
            self.assertEqual((result["ownership_issue_count"], result["ownership_error_count"]), (2, 1))
            with self.assertRaisesRegex(RuntimeError, "strict QA failed with 1 ownership error"):
                self.run_visual_report(root, issues, strict=True)


class ParallelCliIntegrationTests(unittest.TestCase):
    def test_main_non_strict_visual_errors_write_success_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            source_dir = tmp_path / "source"
            target_dir = tmp_path / "target"
            work_dir = tmp_path / "work"
            source_dir.mkdir()
            pdf_path = source_dir / "paper.pdf"
            pdf_path.write_bytes(b"%PDF-1.4\n")

            def fake_translate_one_pdf(pdf_path_arg, output_path_arg, args):
                self.assertFalse(args.strict_qa)
                return {
                    "pdf": str(pdf_path_arg),
                    "output": str(output_path_arg),
                    "status": "translated",
                    "qa": {
                        "deterministic_issue_count": 0,
                        "deterministic_issues": [],
                        "checked_blocks": 0,
                        "worst_score": None,
                        "worst_items": [],
                        "plan_artifact_paths": [],
                        "visual_issue_count": 2,
                        "visual_error_count": 1,
                        "visual_warning_count": 1,
                        "visual_report_json": str(work_dir / "jobs" / "paper" / "visual_qa" / "visual_qa_report.json"),
                        "visual_report_md": str(work_dir / "jobs" / "paper" / "visual_qa" / "visual_qa_report.md"),
                        "visual_checked_pages": [1],
                        "visual_highest_severity": "error",
                        "visual_highest_severity_issues": [
                            {
                                "category": "blank_clip",
                                "severity": "error",
                                "page_num": 1,
                                "message": "blank source image clip",
                                "source_ids": ["p001b0001"],
                            }
                        ],
                    },
                }

            argv = [
                "translate_pdf_parallel.py",
                "--source-dir",
                str(source_dir),
                "--target-dir",
                str(target_dir),
                "--work-dir",
                str(work_dir),
            ]
            with (
                patch.object(sys, "argv", argv),
                patch.object(pipeline, "translate_document", side_effect=fake_translate_one_pdf),
            ):
                parallel.main()

            summary_json = json.loads((work_dir / "parallel_translation_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary_json[0]["status"], "translated")
            self.assertEqual(summary_json[0]["qa"]["visual_error_count"], 1)
            summary_md = (work_dir / "parallel_translation_summary.md").read_text(encoding="utf-8")
            self.assertIn("- status: translated", summary_md)
            self.assertIn("- visual_error_count: 1", summary_md)
            self.assertIn("- visual_highest_severity: error", summary_md)

    def test_main_strict_visual_error_with_continue_on_error_writes_failed_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            source_dir = tmp_path / "source"
            target_dir = tmp_path / "target"
            work_dir = tmp_path / "work"
            source_dir.mkdir()
            pdf_path = source_dir / "paper.pdf"
            pdf_path.write_bytes(b"%PDF-1.4\n")

            def fake_translate_one_pdf(_pdf_path_arg, _output_dir_arg, args):
                self.assertTrue(args.strict_qa)
                raise RuntimeError("visual QA found 1 error(s); see visual_qa_report.md")

            argv = [
                "translate_pdf_parallel.py",
                "--source-dir",
                str(source_dir),
                "--target-dir",
                str(target_dir),
                "--work-dir",
                str(work_dir),
                "--strict-qa",
                "--continue-on-error",
            ]
            with (
                patch.object(sys, "argv", argv),
                patch.object(pipeline, "translate_document", side_effect=fake_translate_one_pdf),
            ):
                with self.assertRaisesRegex(RuntimeError, "1 PDF\\(s\\) failed"):
                    parallel.main()

            summary_json = json.loads((work_dir / "parallel_translation_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary_json[0]["status"], "failed")
            self.assertIn("visual QA found 1 error", summary_json[0]["error"])
            summary_md = (work_dir / "parallel_translation_summary.md").read_text(encoding="utf-8")
            self.assertIn("- status: failed", summary_md)
            self.assertIn("- error: visual QA found 1 error(s); see visual_qa_report.md", summary_md)


if __name__ == "__main__":
    unittest.main()
