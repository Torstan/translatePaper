import json
import subprocess
import sys
import tempfile
import unittest
from itertools import product
from pathlib import Path
from unittest.mock import patch

from PIL import Image

import pipeline
import translate_pdf_parallel as parallel
import translate_pdf_via_codex as serial
import translation_batch


class ReferenceContinuationBatchTests(unittest.TestCase):
    def block(self, source_id, text, bbox):
        x0, y0, x1, y1 = bbox
        return {"id": source_id, "text": text, "xMin": x0, "yMin": y0, "xMax": x1, "yMax": y1}

    def assert_batch_ids(self, pages, expected):
        batches = pipeline.build_translation_batches(pages, max_chars=7000, batch_scope="page")
        self.assertEqual([item["id"] for batch in batches for item in batch.items], expected)

    def test_build_page_batches_keeps_references_untranslated_across_pages(self):
        page_10 = [
            self.block("p010b0012", "References", (108, 597, 164, 608)),
            self.block("p010b0013",
                       "[1] Jimmy Lei Ba, Jamie Ryan Kiros, and Geoffrey E Hinton. Layer "
                       "normalization.", (113, 616, 504, 636)),
        ]
        page_11 = [
            self.block("p011b0001",
                       "[5] Kyunghyun Cho, Bart van Merrienboer, Caglar Gulcehre, and Yoshua Bengio. "
                       "Learning phrase representations.", (113, 75, 505, 106)),
            self.block("p011b0002",
                       "[6] Francois Chollet. Xception: Deep learning with depthwise separable "
                       "convolutions.", (113, 117, 504, 137)),
            self.block("p011b0022", "11", (301, 743, 311, 752)),
        ]

        self.assert_batch_ids([(10, page_10), (11, page_11)], [])

    def test_build_page_batches_keeps_author_year_references_untranslated_across_pages(self):
        page_10 = [
            self.block("p010b0001", "References", (72, 65, 128, 76)),
            self.block("p010b0002",
                       "Alan Akbik, Duncan Blythe, and Roland Vollgraf. 2018. Contextual string "
                       "embeddings for sequence labeling.", (72, 87, 290, 140)),
        ]
        page_11 = [
            self.block("p011b0001",
                       "Mandar Joshi, Eunsol Choi, Daniel S Weld, and Luke Zettlemoyer. 2017. "
                       "Triviaqa: A large scale distantly supervised challenge dataset for reading "
                       "comprehension. In ACL.", (72, 67, 290, 109)),
            self.block("p011b0002",
                       "Matthew Peters, Mark Neumann, Luke Zettlemoyer, and Wen-tau Yih. 2018b. "
                       "Dissecting contextual word embeddings: Architecture and representation.", (307, 67, 526, 140)),
        ]

        self.assert_batch_ids([(10, page_10), (11, page_11)], [])

    def test_build_page_batches_keeps_mixed_reference_appendix_page_selective(self):
        page_10 = [
            self.block("p010b0001", "References", (72, 65, 128, 76)),
            self.block("p010b0002",
                       "Yacine Jernite, Samuel R. Bowman, and David Sontag. 2017. Discourse-based "
                       "objectives for fast unsupervised sentence representation learning.", (307, 723, 526, 765)),
        ]
        page_11 = [
            self.block("p011b0001",
                       "Mandar Joshi, Eunsol Choi, Daniel S Weld, and Luke Zettlemoyer. 2017. "
                       "Triviaqa: A large scale distantly supervised challenge dataset for reading "
                       "comprehension.", (72, 67, 290, 109)),
        ]
        mixed_page_12 = [
            self.block("p012b0001",
                       "for natural language understanding. In Proceedings of the 2018 EMNLP Workshop "
                       "BlackboxNLP: Analyzing and Interpreting Neural Networks for NLP, pages "
                       "353-355.", (83, 67, 290, 109)),
            self.block("p012b0002",
                       "Wei Wang, Ming Yan, and Chen Wu. 2018b. Multi-granularity hierarchical "
                       "attention fusion networks for reading comprehension and question answering. "
                       "In Proceedings of ACL.", (72, 122, 290, 196)),
            self.block("p012b0003",
                       "Appendix for BERT: Pre-training of Deep Bidirectional Transformers for "
                       "Language Understanding", (86, 670, 276, 708)),
            self.block("p012b0004", "Additional Details for BERT", (328, 222, 474, 233)),
            self.block("p012b0005",
                       "We provide examples of the pre-training tasks in the following.", (307, 262, 526, 285)),
        ]

        self.assert_batch_ids([(10, page_10), (11, page_11), (12, mixed_page_12)], ["p012b0003", "p012b0004", "p012b0005"])

    def test_build_page_batches_stops_reference_carryover_on_non_reference_page(self):
        page_10 = [
            self.block("p010b0012", "References", (108, 597, 164, 608)),
            self.block("p010b0013",
                       "[1] Jimmy Lei Ba, Jamie Ryan Kiros, and Geoffrey E Hinton. Layer "
                       "normalization.", (113, 616, 504, 636)),
        ]
        figure_page = [
            self.block("p013b0040",
                       "Figure 3: An example of the attention mechanism following long-distance "
                       "dependencies.", (108, 313, 504, 355)),
            self.block("p013b0041", "13", (301, 743, 311, 752)),
            self.block("p013b0042",
                       "This normal paragraph should be translated after the references section has "
                       "ended.", (108, 380, 504, 410)),
        ]

        self.assert_batch_ids([(10, page_10), (13, figure_page)], ["p013b0042"])


class TranslationBatchTests(unittest.TestCase):
    def test_boundary_repair_cache_requires_unchanged_translation_inputs(self):
        pages = [
            (1, [{"id": "p001b0001", "page": 1, "block_index": 1,
                  "text": "The history appears sequential to each process, and",
                  "xMin": 130, "yMin": 590, "xMax": 486, "yMax": 630}]),
            (2, [{"id": "p002b0001", "page": 2, "block_index": 1,
                  "text": "of operations. Equivalently, each operation appears instantaneously.",
                  "xMin": 130, "yMin": 50, "xMax": 486, "yMax": 90}]),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            job = {"job_dir": root, "boundary_schema_path": root / "schema.json",
                   "boundary_repairs_path": root / "repairs.json"}
            raw = {"p001b0001": "未完成，并且", "p002b0001": "的操作。后续句子。"}
            calls = []

            def run(cmd, **kwargs):
                calls.append(kwargs["input"])
                Path(cmd[cmd.index("-o") + 1]).write_text(json.dumps({"items": [{
                    "key": "p001b0001->p002b0001", "translation": f"完整句子{len(calls)}。",
                    "next_prefix_translation": "",
                }]}))
                return subprocess.CompletedProcess(cmd, 0, "", "")

            with patch("subprocess.run", side_effect=run):
                first = pipeline.postprocess_cross_page_sentence_splits(pages, raw, job_paths=job, model="test")
                repeated = pipeline.postprocess_cross_page_sentence_splits(pages, raw, job_paths=job, model="test")
                changed = pipeline.postprocess_cross_page_sentence_splits(
                    pages, {**raw, "p002b0001": "修改后的译文。"}, job_paths=job, model="test",
                )
            self.assertEqual(first["p001b0001"], "完整句子1。")
            self.assertEqual(repeated["p001b0001"], "完整句子1。")
            self.assertEqual(changed["p001b0001"], "完整句子2。")
            self.assertEqual(len(calls), 2)

    def test_boundary_repairs_retry_invalid_or_stale_output(self):
        good = {"items": [{"key": "a->b", "translation": "完整句子。", "next_prefix_translation": ""}]}
        invalid = [None, "not JSON", "[]", '{"items": []}',
                   json.dumps({"items": good["items"] * 2}),
                   json.dumps({"items": [{**good["items"][0], "key": "other"}]}),
                   json.dumps({"items": [{**good["items"][0], "translation": " "}]}),
                   json.dumps({"items": [{"key": "a->b", "translation": "完整句子。"}]}),
                   json.dumps({"items": [{**good["items"][0], "next_prefix_translation": None}]}),
                   (1, json.dumps(good))]
        candidate = dict(key="a->b", previous_id="a", next_id="b", source_sentence="A sentence.",
                         previous_source="A", next_source="sentence.")
        for bad in invalid:
            with self.subTest(response=bad), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                job = {"job_dir": root, "boundary_schema_path": root / "schema.json"}
                output = root / "boundary-sentence-repair.out.json"
                output.write_text(json.dumps({"items": [{**good["items"][0], "translation": "旧结果"}]}))
                responses = iter([bad, json.dumps(good)])

                def run(cmd, **kwargs):
                    response = next(responses)
                    code = 0
                    if isinstance(response, tuple):
                        code, response = response
                    if response is not None:
                        output.write_text(response)
                    return subprocess.CompletedProcess(cmd, code, "", "")

                with patch("subprocess.run", side_effect=run) as command, patch("time.sleep"):
                    result = pipeline.translate_boundary_sentence_repairs([candidate], {}, job, model="test")
                self.assertEqual(result, {"a->b": {"translation": "完整句子。", "next_prefix_translation": ""}})
                self.assertEqual(command.call_count, 2)

    def test_boundary_repairs_fail_after_invalid_results_exhaust_retries(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            job = {"job_dir": root, "boundary_schema_path": root / "schema.json"}
            candidate = dict(key="a->b", previous_id="a", next_id="b", source_sentence="A sentence.",
                             previous_source="A", next_source="sentence.")
            def run(cmd, **kwargs):
                Path(cmd[cmd.index("-o") + 1]).write_text('{"items": []}')
                return subprocess.CompletedProcess(cmd, 0, "", "")
            with patch("subprocess.run", side_effect=run) as command, patch("time.sleep"):
                with self.assertRaises(RuntimeError):
                    pipeline.translate_boundary_sentence_repairs([candidate], {}, job, model="test")
            self.assertEqual(command.call_count, 3)

    def test_both_clis_draw_selected_pages_with_repaired_text_in_either_render_mode(self):
        pages = [[{"id": f"p{page:03d}b0001", "page": page, "block_index": 1,
                   "text": text, "xMin": 130, "yMin": y, "xMax": 486, "yMax": y + 40}]
                 for page, text, y in [(1, "The history appears sequential to each process, and", 590),
                                       (2, "of operations. Equivalently, each operation appears instantaneously.", 50)]]
        raw = {"p001b0001": "未修复的句子，并且", "p002b0001": "的操作。的操作。后续句子。"}
        expected = {"p001b0001": "完整句子。", "p002b0001": "的操作。后续句子。"}
        pages.append([])
        for entry, mode in product((serial, parallel), ("vector", "raster")):
            with self.subTest(entry=entry.__name__, mode=mode), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                source = root / "input.pdf"
                with pipeline.load_fitz().open() as doc:
                    for _ in pages:
                        doc.new_page(width=623, height=801)
                    doc.save(source)
                job = root / "jobs" / "input"
                (job / "pages").mkdir(parents=True)
                (job / "translated_pages").mkdir()
                (job / "source_pages.json").write_text(json.dumps(pages))
                (job / "source_cache_key.txt").write_text(pipeline.source_cache_key(source, 72, 1, 2, False))
                with Image.new("RGB", (623, 801), "white") as image:
                    for page in (1, 2):
                        image.save(job / "pages" / f"page-{page:03d}.png")

                def repair(cmd, **kwargs):
                    path = Path(cmd[cmd.index("-o") + 1])
                    self.assertEqual(path.name, "boundary-sentence-repair.out.json")
                    path.write_text(json.dumps({"items": [{
                        "key": "p001b0001->p002b0001", "translation": "完整句子。", "next_prefix_translation": "的操作。",
                    }]}))
                    return subprocess.CompletedProcess(cmd, 0, "", "")

                args = ["--work-dir", str(root), "--dpi", "72", "--render-mode", mode, "--page-end", "2",
                        "--model", "test"]
                if entry is serial:
                    args += ["--pdf", str(source), "--pdf-output", str(root / "output.pdf")]
                else:
                    args += ["--source-dir", str(root), "--target-dir", str(root / "out"), "--qa-sample-size", "0"]
                with (
                    patch.object(sys, "argv", [entry.__name__, *args]),
                    patch.multiple(parallel, TMP_DIR=root, SUMMARY_JSON=root / "summary.json", SUMMARY_MD=root / "summary.md"),
                    patch.object(pipeline, "TMP_ROOT", root),
                    patch.object(pipeline, "get_pdf_page_size", return_value=(623, 801)),
                    patch.object(translation_batch, "run_batches", return_value=raw),
                    patch("subprocess.run", side_effect=repair) as command,
                    patch.object(pipeline, "run_qa_for_job", wraps=pipeline.run_qa_for_job) as qa,
                ):
                    entry.main()
                command.assert_called_once()
                if entry is parallel:
                    qa.assert_called_once()
                    self.assertEqual(qa.call_args.args[1], expected)
                else:
                    qa.assert_not_called()
                plans = sorted((job / "plans").glob("*.render-plan.json"))
                self.assertEqual([p.name for p in plans], ["page-001.render-plan.json", "page-002.render-plan.json"])
                self.assertEqual(raw["p002b0001"], "的操作。的操作。后续句子。")
                for path, text in zip(plans, expected.values(), strict=True):
                    plan = pipeline.render_plan.load_render_plan_artifact(path)
                    self.assertEqual(plan.coordinate_space, "pixels" if mode == "raster" else "points")
                    self.assertEqual([item.text for item in plan.items if item.kind == "translated_text"], [text])

    def test_default_translation_batches_reuse_cache_across_worker_counts(self):
        pages = [(page, [{"id": f"p{page:03d}b0001", "page": page, "block_index": 1,
                         "text": "This complete body paragraph explains the experimental results in detail.",
                         "xMin": 20, "yMin": 70, "xMax": 280, "yMax": 130}])
                 for page in (1, 2)]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            job = {"job_dir": root, "schema_path": root / "schema.json",
                   "translations_path": root / "translations.json"}
            requested = []

            def run(cmd, **kwargs):
                items = json.loads(kwargs["input"].split("待翻译条目如下：", 1)[1])["items"]
                requested.append([item["id"] for item in items])
                Path(cmd[cmd.index("-o") + 1]).write_text(json.dumps({"items": [
                    {"id": item["id"], "translation": "完整正文。"} for item in items
                ]}))
                return subprocess.CompletedProcess(cmd, 0, "", "")

            with patch("subprocess.run", side_effect=run):
                first = pipeline.translate_pages(
                    pages, (300, 400), job, pipeline.DocumentOptions(model="test", page_workers=1),
                )
                repeated = pipeline.translate_pages(
                    pages, (300, 400), job, pipeline.DocumentOptions(model="test", page_workers=2),
                )
            self.assertEqual(requested, [["p001b0001"], ["p002b0001"]])
            self.assertEqual(first, ({"p001b0001": "完整正文。", "p002b0001": "完整正文。"}, 2))
            self.assertEqual(repeated, first)

    def run_batch(self, responses, *, stale_output=None):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            job = {"job_dir": root, "schema_path": root / "schema.json",
                   "translations_path": root / "translations.json"}
            items = [{"id": "p001b0001", "text": "First paragraph."}]
            requests = []

            def run(cmd, **kwargs):
                self.assertEqual(cmd[:2], ["codex", "exec"])
                self.assertIn("test-model", cmd)
                self.assertIn("First paragraph.", kwargs["input"])
                self.assertTrue(Path(cmd[cmd.index("--output-schema") + 1]).exists())
                output = Path(cmd[cmd.index("-o") + 1])
                response = responses[len(requests)]
                requests.append(cmd)
                returncode = 0
                if isinstance(response, tuple):
                    returncode, response = response
                if response is not None:
                    output.write_text(response, encoding="utf-8")
                return subprocess.CompletedProcess(cmd, returncode, "stdout", "stderr")

            prefix = "batch-01"
            if stale_output is not None:
                (root / f"{prefix}.out.json").write_text(stale_output)
            with patch("subprocess.run", side_effect=run), patch("time.sleep"):
                result = translation_batch.run_batches(
                    [translation_batch.TranslationBatch(prefix, items)], job, model="test-model",
                )
            self.assertEqual(json.loads(job["translations_path"].read_text()), result)
            return result, len(requests)

    def test_batches_retry_invalid_payloads_before_caching(self):
        good = json.dumps({"items": [{"id": "p001b0001", "translation": "  第一段。  "}]})
        bad_payloads = [
            "not JSON", "[]", '{"items": []}',
            json.dumps({"items": [{"id": "p001b0001", "translation": "  "}]}),
            json.dumps({"items": [{"id": "p001b0001", "translation": "旧译文"}] * 2}),
            json.dumps({"items": [{"id": "p001b0001", "translation": None}]}),
            json.dumps({"items": [{"id": "unexpected", "translation": "额外译文"}]}),
        ]
        for bad in bad_payloads:
            with self.subTest(payload=bad):
                result, count = self.run_batch([bad, good])
                self.assertEqual(result, {"p001b0001": "第一段。"})
                self.assertEqual(count, 2)

    def test_batches_reject_stale_output_when_command_did_not_write(self):
        stale = json.dumps({"items": [{"id": "p001b0001", "translation": "旧译文"}]})
        fresh = json.dumps({"items": [{"id": "p001b0001", "translation": "新译文"}]})
        result, count = self.run_batch([None, fresh], stale_output=stale)
        self.assertEqual(result, {"p001b0001": "新译文"})
        self.assertEqual(count, 2)

    def test_batches_fail_after_exhausting_invalid_responses(self):
        with self.assertRaisesRegex(RuntimeError, "translation.*failed"):
            self.run_batch(["bad JSON"] * 3)

    def test_nonzero_command_exit_retries_even_if_output_looks_valid(self):
        rejected = json.dumps({"items": [{"id": "p001b0001", "translation": "失败结果"}]})
        accepted = json.dumps({"items": [{"id": "p001b0001", "translation": "成功结果"}]})
        result, count = self.run_batch([(1, rejected), accepted])
        self.assertEqual(result, {"p001b0001": "成功结果"})
        self.assertEqual(count, 2)


if __name__ == "__main__":
    unittest.main()
