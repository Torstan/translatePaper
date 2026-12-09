import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import pipeline
import translate_pdf_parallel as cli

REPO_ROOT = Path(__file__).resolve().parent.parent


def _build_two_page_paper_pdf(pdf_path: Path) -> None:
    fitz = pipeline.load_fitz()
    with fitz.open() as doc:
        p1 = doc.new_page(width=595, height=842)
        p1.insert_text((72, 90), "Scalable Vector Paper Translation", fontsize=16, fontname="hebo")
        p1.insert_text((72, 132), "1 Introduction", fontsize=12, fontname="hebo")
        p1.insert_text(
            (72, 165),
            "This paper presents a deterministic pipeline for translating academic documents cleanly.",
            fontsize=10,
            fontname="tiro",
        )
        p1.insert_text((294, 800), "1", fontsize=9, fontname="tiro")

        p2 = doc.new_page(width=595, height=842)
        p2.insert_text((72, 90), "2 Experimental Results", fontsize=12, fontname="hebo")
        p2.insert_text(
            (72, 125),
            "Our evaluation demonstrates exact typography alignment across every output page.",
            fontsize=10,
            fontname="tiro",
        )
        # Draw a small multi-shape figure lower on page 2 to verify visual preservation coexists.
        p2.draw_rect(fitz.Rect(100, 260, 220, 340), color=(0, 0, 0), fill=(0.92, 0.94, 0.98), width=1.0)
        p2.draw_rect(fitz.Rect(260, 260, 380, 340), color=(0, 0, 0), fill=(0.92, 0.98, 0.94), width=1.0)
        p2.draw_line(fitz.Point(220, 300), fitz.Point(260, 300), color=(0, 0, 0), width=1.2)
        p2.insert_text((294, 800), "2", fontsize=9, fontname="tiro")
        doc.save(pdf_path)


def _build_image_only_pdf(pdf_path: Path) -> None:
    fitz = pipeline.load_fitz()
    with fitz.open() as doc:
        p1 = doc.new_page(width=400, height=400)
        p1.draw_rect(fitz.Rect(60, 60, 340, 340), color=(0, 0, 0), fill=(0.2, 0.3, 0.4), width=1.0)
        doc.save(pdf_path)


def _translate_batch_items(items: list[dict]) -> list[dict]:
    mapping = {
        "Scalable Vector Paper Translation": "可扩展矢量论文翻译",
        "1 Introduction": "1 引言",
        "2 Experimental Results": "2 实验结果",
    }
    out = []
    for it in items:
        text = it["text"]
        if text in mapping:
            tr = mapping[text]
        elif "deterministic pipeline" in text:
            tr = "本文提出了一种用于清晰翻译学术文档的确定性流水线 （ 支持保真排版 ） 。"
        elif "exact typography alignment" in text:
            tr = "我们的评估证明了每个输出页面上的精确排版对齐。"
        else:
            tr = f"译文：{text}"
        out.append({"id": it["id"], "translation": tr})
    return out


class AgentBatchWorkflowTests(unittest.TestCase):
    def test_export_and_render_two_stage_roundtrip_writes_valid_pdf_and_plans(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "paper.pdf"
            output = root / "paper-Chinese.pdf"
            _build_two_page_paper_pdf(source)
            options = pipeline.DocumentOptions(dpi=150)

            with patch.object(pipeline, "TMP_ROOT", root / "work"):
                exported = pipeline.export_translation_batches(source, options)
                self.assertEqual(exported["status"], "exported")
                self.assertEqual(exported["pages"], 2)
                self.assertGreaterEqual(exported["total_batches"], 2)
                self.assertEqual(exported["completed_batches"], 0)
                self.assertEqual(exported["pending_batches"], exported["total_batches"])
                self.assertEqual(exported["invalid_batches"], 0)

                manifest = json.loads(Path(exported["manifest_path"]).read_text(encoding="utf-8"))
                self.assertEqual(manifest["schema_version"], 1)
                self.assertEqual(manifest["source_cache_key"], exported["source_cache_key"])

                raw_snapshots = {}
                for entry in manifest["batches"]:
                    in_payload = json.loads(Path(entry["input_path"]).read_text(encoding="utf-8"))
                    self.assertEqual(in_payload["prefix"], entry["prefix"])
                    self.assertTrue(all("id" in it and "text" in it and "role" in it for it in in_payload["items"]))
                    out_payload = {"items": _translate_batch_items(in_payload["items"])}
                    out_text = json.dumps(out_payload, ensure_ascii=False, indent=2)
                    Path(entry["output_path"]).write_text(out_text, encoding="utf-8")
                    raw_snapshots[entry["output_path"]] = out_text

                # Re-running export reports all batches completed without overwriting .out.json.
                rechecked = pipeline.export_translation_batches(source, options)
                self.assertEqual(rechecked["completed_batches"], exported["total_batches"])
                self.assertEqual(rechecked["pending_batches"], 0)
                self.assertEqual(rechecked["invalid_batches"], 0)

                result = pipeline.render_document_with_translations(
                    source, output, Path(exported["batches_dir"]), options,
                )
                self.assertEqual(result["status"], "translated")
                self.assertEqual(result["pages"], 2)
                self.assertEqual(Path(result["output"]), output)
                self.assertTrue(output.exists())

                # Raw .out.json files remain unmutated after finalize_translations.
                for path_str, expected_raw in raw_snapshots.items():
                    self.assertEqual(Path(path_str).read_text(encoding="utf-8"), expected_raw)

                # Rendered PDF has 2 pages and finalized Chinese punctuation cleanup.
                with pipeline.load_fitz().open(output) as out_doc:
                    self.assertEqual(len(out_doc), 2)
                    p1_text = out_doc[0].get_text("text")
                    self.assertIn("可扩展矢量论文翻译", p1_text)
                    self.assertIn("（支持保真排版）。", p1_text.replace("\n", ""))

                # Plan snapshots exist with zero validation errors.
                plans = sorted(Path(result["plans_dir"]).glob("page-*.render-plan.json"))
                self.assertEqual(len(plans), 2)
                for ppath in plans:
                    pdata = json.loads(ppath.read_text(encoding="utf-8"))
                    for check_name, errs in pdata["validation_results"].items():
                        self.assertEqual(errs, [], f"{ppath.name} failed {check_name}: {errs}")

    def test_export_reports_partial_and_invalid_batches_and_retranslate_backs_up(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "paper.pdf"
            _build_two_page_paper_pdf(source)
            options = pipeline.DocumentOptions(dpi=150)

            with patch.object(pipeline, "TMP_ROOT", root / "work"):
                exported = pipeline.export_translation_batches(source, options)
                b0, b1 = exported["batches"][0], exported["batches"][1]
                in0 = json.loads(Path(b0["input_path"]).read_text(encoding="utf-8"))
                Path(b0["output_path"]).write_text(
                    json.dumps({"items": _translate_batch_items(in0["items"])}, ensure_ascii=False),
                    encoding="utf-8",
                )
                Path(b1["output_path"]).write_text('{"items": []}', encoding="utf-8")

                status = pipeline.export_translation_batches(source, options)
                self.assertEqual(status["completed_batches"], 1)
                self.assertEqual(status["invalid_batches"], 1)
                self.assertEqual(status["pending_batches"], status["total_batches"] - 2)
                invalid_entry = next(b for b in status["batches"] if b["prefix"] == b1["prefix"])
                self.assertEqual(invalid_entry["status"], "invalid")
                self.assertTrue(invalid_entry.get("error"))

                reset = pipeline.export_translation_batches(source, pipeline.DocumentOptions(dpi=150, retranslate=True))
                self.assertEqual(reset["completed_batches"], 0)
                self.assertEqual(reset["invalid_batches"], 0)
                self.assertEqual(reset["pending_batches"], reset["total_batches"])
                backups = list((root / "work/jobs/paper").glob("agent_batches.backup-*"))
                self.assertEqual(len(backups), 1)
                self.assertTrue((backups[0] / Path(b0["output_path"]).name).exists())

    def test_render_rejects_missing_duplicate_empty_and_stale_manifest_without_touching_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "paper.pdf"
            output = root / "paper-Chinese.pdf"
            output.write_bytes(b"existing-pdf-sentinel")
            _build_two_page_paper_pdf(source)
            options = pipeline.DocumentOptions(dpi=150)

            with patch.object(pipeline, "TMP_ROOT", root / "work"):
                exported = pipeline.export_translation_batches(source, options)
                batches_dir = Path(exported["batches_dir"])
                b0 = exported["batches"][0]
                in0 = json.loads(Path(b0["input_path"]).read_text(encoding="utf-8"))

                # 1. Missing batch outputs
                with self.assertRaisesRegex(ValueError, b0["prefix"]):
                    pipeline.render_document_with_translations(source, output, batches_dir, options)
                self.assertEqual(output.read_bytes(), b"existing-pdf-sentinel")

                # Write all batches, then corrupt b0 with empty translation and duplicate ID
                for entry in exported["batches"]:
                    in_data = json.loads(Path(entry["input_path"]).read_text(encoding="utf-8"))
                    Path(entry["output_path"]).write_text(
                        json.dumps({"items": _translate_batch_items(in_data["items"])}, ensure_ascii=False),
                        encoding="utf-8",
                    )

                # 2. Empty translation
                empty_items = _translate_batch_items(in0["items"])
                empty_items[0]["translation"] = "   "
                Path(b0["output_path"]).write_text(json.dumps({"items": empty_items}), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "empty"):
                    pipeline.render_document_with_translations(source, output, batches_dir, options)
                self.assertEqual(output.read_bytes(), b"existing-pdf-sentinel")

                # 3. Duplicate ID
                dup_items = _translate_batch_items(in0["items"])
                dup_items.append(dict(dup_items[0]))
                Path(b0["output_path"]).write_text(json.dumps({"items": dup_items}), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "duplicate"):
                    pipeline.render_document_with_translations(source, output, batches_dir, options)
                self.assertEqual(output.read_bytes(), b"existing-pdf-sentinel")

                # 4. Stale manifest (source PDF changed since export)
                Path(b0["output_path"]).write_text(
                    json.dumps({"items": _translate_batch_items(in0["items"])}, ensure_ascii=False),
                    encoding="utf-8",
                )
                manifest_path = Path(exported["manifest_path"])
                mdata = json.loads(manifest_path.read_text(encoding="utf-8"))
                mdata["source_cache_key"] = "deadbeef"
                manifest_path.write_text(json.dumps(mdata), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "stale|cache key|re-run"):
                    pipeline.render_document_with_translations(source, output, batches_dir, options)
                self.assertEqual(output.read_bytes(), b"existing-pdf-sentinel")

                # 5. Flat JSON missing required ID
                flat_missing = root / "flat_missing.json"
                flat_missing.write_text(json.dumps({in0["items"][0]["id"]: "仅一个条目"}), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "missing"):
                    pipeline.render_document_with_translations(source, output, flat_missing, options)
                self.assertEqual(output.read_bytes(), b"existing-pdf-sentinel")

    def test_render_supports_flat_json_and_items_json_and_zero_translatable_pages(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "paper.pdf"
            _build_two_page_paper_pdf(source)

            with patch.object(pipeline, "TMP_ROOT", root / "work"):
                exported = pipeline.export_translation_batches(source, pipeline.DocumentOptions(dpi=150))
                all_items = []
                for entry in exported["batches"]:
                    in_data = json.loads(Path(entry["input_path"]).read_text(encoding="utf-8"))
                    all_items.extend(_translate_batch_items(in_data["items"]))

                # Flat dict with extra key, rendering page 1 subset only
                flat_path = root / "flat.json"
                flat_map = {it["id"]: it["translation"] for it in all_items}
                flat_map["p999b0001"] = "无关页译文"
                flat_path.write_text(json.dumps(flat_map, ensure_ascii=False), encoding="utf-8")
                out_flat = root / "subset-flat.pdf"
                res_flat = pipeline.render_document_with_translations(
                    source, out_flat, flat_path, pipeline.DocumentOptions(dpi=150, page_start=1, page_end=1),
                )
                self.assertEqual(res_flat["pages"], 1)
                with pipeline.load_fitz().open(out_flat) as doc:
                    self.assertEqual(len(doc), 1)

                # Single {"items": [...]} JSON for full doc
                items_path = root / "items.json"
                items_path.write_text(json.dumps({"items": all_items}, ensure_ascii=False), encoding="utf-8")
                out_items = root / "full-items.pdf"
                res_items = pipeline.render_document_with_translations(
                    source, out_items, items_path, pipeline.DocumentOptions(dpi=150),
                )
                self.assertEqual(res_items["pages"], 2)

                # Zero-translatable-block page (image-only PDF)
                img_pdf = root / "img_only.pdf"
                _build_image_only_pdf(img_pdf)
                exp_img = pipeline.export_translation_batches(img_pdf, pipeline.DocumentOptions(dpi=150))
                self.assertEqual(exp_img["total_batches"], 0)
                self.assertEqual(exp_img["pending_batches"], 0)
                out_img = root / "img_only-Chinese.pdf"
                res_img = pipeline.render_document_with_translations(
                    img_pdf, out_img, Path(exp_img["batches_dir"]), pipeline.DocumentOptions(dpi=150),
                )
                self.assertEqual(res_img["status"], "translated")
                self.assertEqual(res_img["translated_blocks"], 0)
                self.assertTrue(out_img.exists())

    def test_cli_export_and_translations_flags_and_mutual_exclusion(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "paper.pdf"
            output = root / "paper-Chinese.pdf"
            work = root / "work"
            _build_two_page_paper_pdf(source)

            # Mutual exclusion & missing --pdf checks
            for bad_argv in (
                ["translate_pdf_parallel.py", "--pdf", str(source), "--export-batches", "--translations", str(root)],
                ["translate_pdf_parallel.py", "--source-dir", str(root), "--target-dir", str(root), "--export-batches"],
                ["translate_pdf_parallel.py", "--translations", str(root)],
            ):
                with patch.object(sys, "argv", bad_argv), self.assertRaises(SystemExit) as cm:
                    cli.main()
                self.assertEqual(cm.exception.code, 2)

            # Export via CLI
            buf = io.StringIO()
            with patch.object(sys, "argv", [
                "translate_pdf_parallel.py", "--pdf", str(source), "--export-batches", "--work-dir", str(work),
            ]), redirect_stdout(buf):
                cli.main()
            exported = json.loads(buf.getvalue())
            self.assertEqual(exported["status"], "exported")

            for entry in exported["batches"]:
                in_data = json.loads(Path(entry["input_path"]).read_text(encoding="utf-8"))
                Path(entry["output_path"]).write_text(
                    json.dumps({"items": _translate_batch_items(in_data["items"])}, ensure_ascii=False),
                    encoding="utf-8",
                )

            # Render via CLI
            buf = io.StringIO()
            with patch.object(sys, "argv", [
                "translate_pdf_parallel.py", "--pdf", str(source), "--translations", exported["batches_dir"],
                "--pdf-output", str(output), "--work-dir", str(work), "--dpi", "150",
            ]), redirect_stdout(buf):
                cli.main()
            rendered = json.loads(buf.getvalue())
            self.assertEqual(rendered["status"], "translated")
            self.assertEqual(Path(rendered["output"]), output)
            self.assertTrue(output.exists())

    def test_skill_wrapper_resolves_symlink_and_runs_from_external_cwd(self):
        skill_dir = REPO_ROOT / "skills/translate-paper"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            link_path = root / "linked-skill"
            link_path.symlink_to(skill_dir)
            wrapper = link_path / "scripts/translate_paper.sh"
            ext_cwd = root / "external_workspace"
            ext_cwd.mkdir()
            source = ext_cwd / "demo.pdf"
            output = ext_cwd / "demo-Chinese.pdf"
            work_dir = root / "isolated_work"
            _build_two_page_paper_pdf(source)

            env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
            env["TRANSLATE_PDF_WORK_DIR"] = str(work_dir)

            exp_proc = subprocess.run(
                [str(wrapper), "--pdf", str(source), "--export-batches"],
                cwd=ext_cwd, env=env, capture_output=True, text=True, check=False,
            )
            self.assertEqual(exp_proc.returncode, 0, f"stderr={exp_proc.stderr}")
            exported = json.loads(exp_proc.stdout)
            self.assertTrue(Path(exported["batches_dir"]).is_relative_to(work_dir))

            for entry in exported["batches"]:
                in_data = json.loads(Path(entry["input_path"]).read_text(encoding="utf-8"))
                Path(entry["output_path"]).write_text(
                    json.dumps({"items": _translate_batch_items(in_data["items"])}, ensure_ascii=False),
                    encoding="utf-8",
                )

            ren_proc = subprocess.run(
                [str(wrapper), "--pdf", str(source), "--translations", exported["batches_dir"],
                 "--pdf-output", str(output), "--dpi", "150"],
                cwd=ext_cwd, env=env, capture_output=True, text=True, check=False,
            )
            self.assertEqual(ren_proc.returncode, 0, f"stderr={ren_proc.stderr}")
            rendered = json.loads(ren_proc.stdout)
            self.assertEqual(rendered["status"], "translated")
            self.assertTrue(output.exists())


if __name__ == "__main__":
    unittest.main()
