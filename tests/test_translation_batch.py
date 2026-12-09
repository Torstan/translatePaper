import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pipeline
import translation_batch


def _blk(source_id, text, bbox):
    x0, y0, x1, y1 = bbox
    return {"id": source_id, "text": text, "xMin": x0, "yMin": y0, "xMax": x1, "yMax": y1}


class ReferenceContinuationBatchTests(unittest.TestCase):
    def test_reference_carryover_across_pages_appendix_and_stop(self):
        p10_num = [_blk("p010b0012", "References", (108, 597, 164, 608)),
                   _blk("p010b0013", "[1] Jimmy Lei Ba, Jamie Ryan Kiros, and Geoffrey E Hinton. Layer normalization.", (113, 616, 504, 636))]
        p10_ay = [_blk("p010b0001", "References", (72, 65, 128, 76)),
                  _blk("p010b0002", "Alan Akbik, Duncan Blythe, and Roland Vollgraf. 2018. Contextual string embeddings.", (72, 87, 290, 140))]
        cases = [
            ("numbered_carryover", [(10, p10_num), (11, [
                _blk("p011b0001", "[5] Kyunghyun Cho et al. Learning phrase representations.", (113, 75, 505, 106)),
                _blk("p011b0022", "11", (301, 743, 311, 752)),
            ])], []),
            ("mixed_ref_and_appendix", [(10, p10_ay), (11, [
                _blk("p011b0001", "Mandar Joshi, Eunsol Choi, Daniel S Weld, and Luke Zettlemoyer. 2017. Triviaqa.", (72, 67, 290, 109)),
            ]), (12, [
                _blk("p012b0001", "for natural language understanding. In Proceedings of the 2018 EMNLP Workshop, pages 353-355.", (83, 67, 290, 109)),
                _blk("p012b0002", "Wei Wang, Ming Yan, and Chen Wu. 2018b. Multi-granularity attention. In Proceedings of ACL.", (72, 122, 290, 196)),
                _blk("p012b0005", "We provide examples of the pre-training tasks in the following.", (307, 262, 526, 285)),
            ])], ["p012b0005"]),
            ("stops_on_non_reference_page", [(10, p10_num), (13, [
                _blk("p013b0040", "Figure 3: An example of the attention mechanism.", (108, 313, 504, 355)),
                _blk("p013b0042", "This normal paragraph should be translated after the references section has ended.", (108, 380, 504, 410)),
            ])], ["p013b0042"]),
        ]
        for label, pages, expected in cases:
            with self.subTest(case=label):
                batches = pipeline.build_translation_batches(pages, max_chars=7000)
                self.assertEqual([item["id"] for b in batches for item in b.items], expected)


class TranslationBatchTests(unittest.TestCase):
    def test_boundary_repair_cache_requires_unchanged_inputs_and_validates_prefix(self):
        pages = [
            (1, [{"id": "p001b0001", "page": 1, "block_index": 1, "text": "The history appears sequential to each process, and", "xMin": 130, "yMin": 590, "xMax": 486, "yMax": 630}]),
            (2, [{"id": "p002b0001", "page": 2, "block_index": 1, "text": "of operations. Equivalently, each operation appears instantaneously.", "xMin": 130, "yMin": 50, "xMax": 486, "yMax": 90}]),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            job = {"job_dir": root, "boundary_schema_path": root / "schema.json", "boundary_repairs_path": root / "repairs.json"}
            raw = {"p001b0001": "未完成，并且", "p002b0001": "的操作。后续句子。"}
            calls = []

            def run(cmd, **kwargs):
                calls.append(kwargs["input"])
                Path(cmd[cmd.index("-o") + 1]).write_text(json.dumps({"items": [{
                    "key": "p001b0001->p002b0001", "translation": f"完整句子{len(calls)}。", "next_prefix_translation": "",
                }]}))
                return subprocess.CompletedProcess(cmd, 0, "", "")

            with patch("subprocess.run", side_effect=run):
                first = pipeline.postprocess_cross_page_sentence_splits(pages, raw, job_paths=job, model="test")
                repeated = pipeline.postprocess_cross_page_sentence_splits(pages, raw, job_paths=job, model="test")
                changed = pipeline.postprocess_cross_page_sentence_splits(pages, {**raw, "p002b0001": "修改后的译文。"}, job_paths=job, model="test")
            self.assertEqual((first["p001b0001"], repeated["p001b0001"], changed["p001b0001"], len(calls)),
                             ("完整句子1。", "完整句子1。", "完整句子2。", 2))
        with self.assertRaises(ValueError):
            pipeline.validate_boundary_repair_payload({"items": [{"key": "k", "translation": "ok", "next_prefix_translation": None}]}, {"k"})

    def test_batches_retry_invalid_stale_and_nonzero_payloads_before_caching(self):
        good = json.dumps({"items": [{"id": "p001b0001", "translation": "  第一段。  "}]})
        stale = json.dumps({"items": [{"id": "p001b0001", "translation": "旧译文"}]})
        cases = [
            ("not_json", "not JSON", None), ("empty", '{"items": []}', None),
            ("blank", json.dumps({"items": [{"id": "p001b0001", "translation": "  "}]}), None),
            ("dup", json.dumps({"items": [{"id": "p001b0001", "translation": "旧译文"}] * 2}), None),
            ("unexpected_id", json.dumps({"items": [{"id": "unexpected", "translation": "额外"}]}), None),
            ("stale_no_write", None, stale), ("nonzero_valid_output", (1, good), None),
        ]
        for label, bad, pre in cases:
            with self.subTest(case=label), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                job = {"job_dir": root, "schema_path": root / "schema.json", "translations_path": root / "translations.json"}
                if pre is not None:
                    (root / "batch-01.out.json").write_text(pre)
                responses = iter([bad, good])
                calls = 0

                def run(cmd, **kwargs):
                    nonlocal calls
                    calls += 1
                    resp = next(responses)
                    code, body = resp if isinstance(resp, tuple) else (0, resp)
                    if body is not None:
                        Path(cmd[cmd.index("-o") + 1]).write_text(body, encoding="utf-8")
                    return subprocess.CompletedProcess(cmd, code, "stdout", "stderr")

                with patch("subprocess.run", side_effect=run), patch("time.sleep"):
                    res = translation_batch.run_batches([translation_batch.TranslationBatch("batch-01", [{"id": "p001b0001", "text": "First."}])], job, model="test")
                self.assertEqual((res, calls, json.loads(job["translations_path"].read_text())), ({"p001b0001": "第一段。"}, 2, {"p001b0001": "第一段。"}))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            job = {"job_dir": root, "schema_path": root / "schema.json", "translations_path": root / "translations.json"}
            with patch("subprocess.run", return_value=subprocess.CompletedProcess([], 1, "", "err")), patch("time.sleep"):
                with self.assertRaisesRegex(RuntimeError, "translation failed"):
                    translation_batch.run_batches([translation_batch.TranslationBatch("batch-01", [{"id": "p001b0001", "text": "First."}])], job, model="test", retries=2)


if __name__ == "__main__":
    unittest.main()
