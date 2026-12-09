import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import backtranslate_check
import qa_semantic


class SemanticQaModuleTests(unittest.TestCase):
    def test_sampling_scoring_and_markdown_cap(self):
        orig = {f"p00{i}b0001": f"Paragraph {i}." for i in range(1, 7)}
        trans = {k: f"译文 {k}" for k in orig}
        self.assertEqual([i["id"] for i in qa_semantic.choose_items_for_qa(orig, trans, "all", 2)], list(trans))
        sampled = qa_semantic.choose_items_for_qa(orig, trans, "sample", 3)
        self.assertEqual((len(sampled), sampled), (3, qa_semantic.choose_items_for_qa(orig, trans, "sample", 3)))

        report = qa_semantic.build_report(
            {"bad": "This sentence describes a lock-free queue.", "good": "Distributed consensus requires agreement."},
            {"bad": "错误译文", "good": "分布式共识需要达成一致。"},
            {"bad": "A banana describes a calendar.", "good": "Distributed consensus requires agreement."},
        )
        self.assertEqual(([r["id"] for r in report], report[1]["score"]), (["bad", "good"], 1.0))

        many = [{"id": f"p001b{i:04d}", "score": round(i / 100, 4), "original": f"o{i}", "translation": f"t{i}", "back_translation": f"b{i}"} for i in range(25)]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "backtranslate_report.md"
            qa_semantic.write_markdown(many, path)
            text = path.read_text(encoding="utf-8")
        self.assertIn("## p001b0019  score=0.19", text)
        self.assertNotIn("## p001b0020", text)

    def test_run_backtranslation_batches_and_standalone_cli(self):
        items = [{"id": f"p001b000{i}", "translation": ch * 8} for i, ch in enumerate(("甲", "乙", "丙"), 1)]
        prompts = []

        def fake_runner(cmd, *, input=None, **kwargs):
            prompts.append(input)
            payload = json.loads(input.split("Items:\n", 1)[1])
            Path(cmd[cmd.index("-o") + 1]).write_text(
                json.dumps({"items": [{"id": it["id"], "back_translation": f"back {it['id']}"} for it in payload["items"]]}),
                encoding="utf-8",
            )
            return SimpleNamespace(returncode=0, stdout="ok", stderr="")

        with tempfile.TemporaryDirectory() as tmp:
            job_dir = Path(tmp)
            with patch("subprocess.run", side_effect=fake_runner):
                result = qa_semantic.run_backtranslation(items, 16, job_dir, retries=1)
            self.assertGreater(len(prompts), 1)
            self.assertEqual(result, {f"p001b000{i}": f"back p001b000{i}" for i in range(1, 4)})

            work_dir = Path(tmp) / "work"
            cli_job = work_dir / "jobs" / "paper"
            cli_job.mkdir(parents=True)
            (cli_job / "source_pages.json").write_text(json.dumps([[{"id": "p001b0001", "text": "Original English text."}]]), encoding="utf-8")
            (cli_job / "translations.json").write_text(json.dumps({"p001b0001": "中文译文"}, ensure_ascii=False), encoding="utf-8")
            with (patch.object(backtranslate_check, "TMP_DIR", work_dir),
                  patch.object(sys, "argv", ["backtranslate_check.py", "--job-name", "paper", "--mode", "all", "--retries", "1"]),
                  patch.object(qa_semantic, "run_backtranslation", return_value={"p001b0001": "Original English text."}) as run_mock):
                backtranslate_check.main()
            run_mock.assert_called_once()
            self.assertEqual(json.loads((cli_job / "backtranslate_report.json").read_text(encoding="utf-8"))[0]["id"], "p001b0001")


if __name__ == "__main__":
    unittest.main()
