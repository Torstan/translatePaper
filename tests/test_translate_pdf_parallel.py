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

    def test_main_writes_sorted_summary_and_records_failure_with_continue_on_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            def fake_translate(pdf_arg, out_arg, opts):
                self.assertFalse(opts.overwrite)
                return {"pdf": str(pdf_arg), "output": str(out_arg), "status": "translated"}

            work_dir = self._run_cli(root, [], fake_translate)
            summary_json = json.loads((work_dir / "parallel_translation_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary_json[0]["status"], "translated")

            def fail_doc(_pdf, _out, _opts):
                raise RuntimeError("plan validation failed")

            with self.assertRaisesRegex(RuntimeError, "1 PDF\\(s\\) failed"):
                self._run_cli(root, ["--continue-on-error"], fail_doc)
            failed_json = json.loads((work_dir / "parallel_translation_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(failed_json[0]["status"], "failed")
            self.assertIn("- status: failed", (work_dir / "parallel_translation_summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
