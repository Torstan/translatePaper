import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import classify
import layout
import pipeline as pdf
import render_pdf
import render_plan


def block(block_id, page, text, x0=100, y0=100, x1=400, y1=120, preserve_image=False):
    data = {
        "id": block_id, "page": page,
        "block_index": int(block_id[-4:]) if block_id[-4:].isdigit() else 1,
        "xMin": x0, "yMin": y0, "xMax": x1, "yMax": y1, "text": text,
    }
    if preserve_image:
        data["preserve_image"] = True
    return data


class DerivedPlanStateTests(unittest.TestCase):
    def test_coverage_and_protection_follow_final_render_items(self):
        source = block("p002b0001", 2, "This paragraph explains the algorithm.")
        plan = pdf.build_page_render_plan(2, [source], {source["id"]: "这段正文解释算法。"}, (623, 801))
        plan.items[0].kind = "original_image_clip"
        plan.items[0].fallback_reason = "explicit_preservation"
        self.assertEqual((plan.ledger[0].render_kind, plan.ledger[0].fallback_reason), ("original_image_clip", "explicit_preservation"))
        self.assertEqual(plan.protected_boxes, [plan.items[0].bbox])
        self.assertEqual(render_plan.validate_plan_coverage(2, [source], plan), [])
        plan.items.clear()
        self.assertEqual((plan.ledger[0].rendered, plan.protected_boxes), (False, []))
        self.assertTrue(render_plan.validate_plan_coverage(2, [source], plan))


class ClassificationAndReferenceTests(unittest.TestCase):
    def test_classifies_roles_and_translation_eligibility(self):
        blocks = [
            block("p001b0001", 1, "Chain-of-Thought Prompting Elicits Reasoning\nin Large Language Models", x0=132, y0=101, x1=480, y1=137),
            block("p001b0002", 1, "1. INTRODUCTION", y0=200, y1=212),
            block("p001b0003", 1, "This paper gives a wait-free implementation.", y0=230, y1=260),
            block("p001b0004", 1, "d j ∈ R k o ( q )", x0=225, y0=285, x1=255, y1=296),
            block("p001b0005", 1, "126", y0=760, y1=770),
            block("p001b0006", 1, "REFERENCES", y0=500, y1=512),
            block("p001b0007", 1, "1. LAMPORT, L. Concurrent reading and writing.", y0=520, y1=535),
        ]
        classes = classify.classify_blocks(blocks, [])
        self.assertEqual(classes, {
            "p001b0001": "title", "p001b0002": "heading", "p001b0003": "body", "p001b0004": "formula_region",
            "p001b0005": "page_number", "p001b0006": "reference", "p001b0007": "reference",
        })
        self.assertEqual(
            [classify.source_requires_chinese_translation(t) for t in (
                "This paper presents a wait-free implementation for concurrent objects.",
                "https://example.com/research.pdf",
                "Copyright © 2026 Example LLC. All rights reserved.",
                "x := y + z",
            )],
            [True, False, False, False],
        )

    def test_adjacent_all_caps_dataset_labels_remain_body_sized(self):
        blocks = [
            block("p006b0009", 6, "SVAMP", x0=422.2, y0=153.0, x1=452.9, y1=161.0),
            block("p006b0010", 6, "MAWPS", x0=464.8, y0=153.0, x1=498.0, y1=161.0),
            block("p006b0011", 6, "2.3 IMPLEMENTATIONS", x0=72.0, y0=190.0, x1=180.0, y1=202.0),
            block("p006b0012", 6, "ABSTRACT", x0=72.0, y0=220.0, x1=120.0, y1=232.0),
        ]
        self.assertEqual(classify.classify_blocks(blocks, []), {"p006b0009": "body", "p006b0010": "body", "p006b0011": "heading", "p006b0012": "heading"})

    def test_reference_detection_distinguishes_bibliography_from_prose_and_lists(self):
        cases = [
            ("bib_entry", "Wilson L Taylor. 1953. Cloze procedure: A new tool for measuring readability. Journalism Bulletin, 30(4):415-433.", True),
            ("bib_continuation", "machine translation. CoRR, abs/1406.1078, 2014.", True),
            ("numbered_prompt", "1. Let's be real, your boyfriend's only in a wheelchair.\n2. I didn't realize that.", False),
            ("inline_citation", "We define semantic uncertainty 23-25 and compare baselines [12], [13].", False),
            ("prose_mentions_acl", "This sentence mentions ACL 2018 results in this section.", False),
            ("numeric_table", "51.9 52.7\n59.1 59.2", False),
        ]
        for label, text, expect_ref in cases:
            with self.subTest(case=label):
                blk = block("p011b0001", 11, text, x0=72, y0=200, x1=515, y1=400)
                is_ref = "p011b0001" in classify.reference_block_ids([blk]) or (label == "bib_continuation" and classify.block_looks_like_reference_continuation(blk))
                self.assertEqual(is_ref, expect_ref)

    def test_reference_column_isolation_and_continuation_across_pages(self):
        blocks = [
            block("p012b0001", 12, "Smith, J. 2018. First reference title. In Proceedings of ACL.", x0=72, y0=70, x1=290, y1=95),
            block("p012b0002", 12, "Jones, A. 2019. Second reference title. Journal of Tests.", x0=72, y0=112, x1=290, y1=137),
            block("p012b0003", 12, "Appendix body text that should be translated, not copied as a reference.", x0=320, y0=70, x1=526, y1=95),
        ]
        plan = pdf.build_page_render_plan(12, blocks, {"p012b0003": "这段附录正文应译为中文。"}, page_size=(623, 801), force_reference=True)
        ref_ids = {s for i in plan.items if i.kind == "original_selectable_text" and i.style_name == "reference" for s in i.source_ids}
        txt_ids = {s for i in plan.items if i.kind == "translated_text" for s in i.source_ids}
        self.assertEqual((ref_ids, txt_ids), ({"p012b0001", "p012b0002"}, {"p012b0003"}))

    def test_visual_regions_preserve_figures_tables_code_and_exclude_prose(self):
        cases = [
            ("figure_with_labels", 3, [
                block("p003b0001", 3, "Fig. 1. Impossibility hierarchy.", x0=180, y0=70, x1=420, y1=195),
                block("p003b0002", 3, "Consensus", x0=185, y0=80, x1=240, y1=90),
                block("p003b0004", 3, "Normal body starts after the figure.", x0=126, y0=215, x1=486, y1=250),
            ], {"p003b0004": "图后正文。"}, {"p003b0001", "p003b0002"}, {"p003b0004"}),
            ("table_and_prose", 596, [
                block("p596b0001", 596, "Table 10-3. Comparison of implementations.", x0=77, y0=80, x1=524, y1=115),
                block("p596b0002", 596, "Metric", x0=84, y0=224, x1=129, y1=241),
                block("p596b0004", 596, "155 GB/s (+94%)", x0=307, y0=485, x1=409, y1=520),
                block("p596b0005", 596, "The table is followed by a normal prose paragraph.", x0=77, y0=540, x1=523, y1=612),
            ], {"p596b0005": "表格后的正文。"}, {"p596b0001", "p596b0004"}, {"p596b0005"}),
            ("pseudocode_and_proof", 22, [
                block("p022b0004", 22, "2\n3", x0=90, y0=100, x1=102, y1=132),
                block("p022b0009", 22, "if help.seq = 0\nthen prefer := help", x0=120, y0=100, x1=260, y1=132),
                block("p022b0015", 22, "Normal proof text follows.", x0=120, y0=160, x1=480, y1=190),
            ], {"p022b0015": "后续证明正文。"}, {"p022b0004", "p022b0009"}, {"p022b0015"}),
            ("formula_after_prose", 15, [
                block("p015b0006", 15, "To show consistency, we use the following assertions:", x0=135, y0=257, x1=385, y1=281),
                block("p015b0007", 15, "(P) = r[P, 1] = 0 ^ r[P, 2] = 0\nQ(P) = r[P, 2] = 1", x0=237, y0=283, x1=617, y1=311),
            ], {"p015b0006": "为证明一致性，我们使用以下断言："}, {"p015b0007"}, {"p015b0006"}),
        ]
        for label, pnum, blocks, trans, expect_img, expect_txt in cases:
            with self.subTest(case=label):
                plan = pdf.build_page_render_plan(pnum, blocks, trans, page_size=(612, 792))
                img_ids = {s for it in plan.items if it.kind == "original_image_clip" for s in it.source_ids}
                txt_ids = {s for it in plan.items if it.kind == "translated_text" for s in it.source_ids}
                self.assertTrue(expect_img <= img_ids and expect_txt <= txt_ids and not (expect_img & txt_ids))

    def test_heading_pair_fallbacks_and_image_only_vs_blank_page(self):
        pair = [block("p001b0001", 1, "3.", x0=80, y0=100, x1=96, y1=116),
                block("p001b0002", 1, "System Architecture", x0=112, y0=100, x1=260, y1=116)]
        for trans, reason in (({}, "missing_translation"), ({"p001b0002": "System Architecture"}, "untranslated_fallback_original")):
            plan = pdf.build_page_render_plan(1, pair, trans, page_size=(400, 400))
            entries = {e.block_id: e for e in plan.ledger}
            self.assertEqual((entries["p001b0001"].fallback_reason, entries["p001b0002"].fallback_reason), (reason, reason))

        fitz = render_pdf.load_fitz()
        with fitz.open() as doc:
            doc.new_page(width=100, height=100).draw_rect((20, 20, 80, 80), fill=(0, 0, 0))
            doc.new_page(width=100, height=100)
            cover_plan = pdf.build_page_render_plan(1, [], {}, (100, 100), fitz=fitz, src_page=doc[0])
            blank_plan = pdf.build_page_render_plan(2, [], {}, (100, 100), fitz=fitz, src_page=doc[1])
        self.assertEqual((len(cover_plan.items), cover_plan.items[0].fallback_reason), (1, "image_only_page"))
        self.assertEqual(blank_plan.items, [])


class TranslationAndCrossPageTests(unittest.TestCase):
    def test_reflow_joins_soft_breaks_and_preserves_theorem_starts(self):
        raw = "引理1给出上界。现在表明当\nP 完成扫描时，节点位于末端。\n引理 2。以下断言是不变的："
        cleaned = pdf.reflow_translation_soft_breaks(raw)
        self.assertIn("表明当 P 完成", cleaned)
        self.assertIn("\n引理 2。以下断言是不变的：", cleaned)

    def test_cross_page_split_sentence_repair_and_running_header_prefix_removal(self):
        p1 = [block("p001b0001", 1, "In other words, the history appears sequential to each process, and", x0=130, y0=590, x1=486, y1=602)]
        repairs = {"p001b0001->p002b0001": {"translation": "换言之，该历史看起来是顺序的，并且尊重实时顺序。", "next_prefix_translation": "的操作。"}}
        p2 = [block("p002b0001", 2, "Wait-FreeSynchronization\nof operations. Equivalently, each operation appears instantaneously.", x0=130, y0=46, x1=486, y1=90)]
        selected = classify.mark_running_headers([(1, p1), (2, p2)], {2: [
            {"bbox": (330, 48, 430, 56), "text": "Wait-FreeSynchronization"},
            {"bbox": (130, 74, 486, 82), "text": "of operations. Equivalently, each operation appears instantaneously."},
        ]})
        repaired = pdf.postprocess_cross_page_sentence_splits(
            selected, {"p001b0001": "换言之，该历史看起来是顺序的，并且", "p002b0001": "无等待同步\n的操作。等价地，每个操作都表现为瞬时生效。"},
            boundary_repairs=repairs,
        )
        self.assertEqual(repaired["p001b0001"], "换言之，该历史看起来是顺序的，并且尊重实时顺序。")
        self.assertEqual(repaired["p002b0001"], "无等待同步\n等价地，每个操作都表现为瞬时生效。")


class CoverageExtractionAndSerializationTests(unittest.TestCase):
    def test_coverage_validation_trivial_missing_skip_and_unknown(self):
        for text, needs in (("", False), ("127", False), ("• 12 •", False), ("https://example.com", False), ("1234", True), ("A source paragraph.", True)):
            with self.subTest(text=text):
                self.assertEqual(bool(render_plan.validate_plan_coverage(2, [block("p002b0001", 2, text)], render_plan.PageRenderPlan(2))), needs)
        unk_plan = render_plan.PageRenderPlan(2, coverage=[render_plan.CoverageSource("p002b0001", "unknown", skipped=True)])
        self.assertTrue(any("illegal skip class unknown" in e for e in render_plan.validate_plan_coverage(2, [block("p002b0001", 2, "Meaningful content.")], unk_plan)))

    def test_ensure_assets_falls_back_to_pymupdf_when_pdftotext_fails(self):
        fitz = render_pdf.load_fitz()
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            source_pdf = tmp / "source.pdf"
            with fitz.open() as doc:
                doc.new_page(width=200, height=120).insert_text((20, 40), "Fallback text")
                doc.save(source_pdf)
            original_tmp = pdf.TMP_ROOT
            pdf.set_work_dir(tmp / "work")
            try:
                job_paths = pdf.build_job_paths(source_pdf, "fallback")
                with patch.object(pdf, "run", side_effect=RuntimeError("pdftotext crashed")):
                    bbox_path = pdf.ensure_assets(source_pdf, 72, job_paths)
                pages = pdf.parse_bbox(bbox_path)
            finally:
                pdf.set_work_dir(original_tmp)
        self.assertTrue(any("Fallback text" in b["text"] for b in pages[0]))

    def test_write_vector_pdf_writes_deterministic_plan_artifact_and_preserves_error_on_write_failure(self):
        fitz = render_pdf.load_fitz()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source_pdf = root / "source.pdf"
            with fitz.open() as doc:
                doc.new_page(width=200, height=200)
                doc.save(source_pdf)
            blocks = [block("p001b0001", 1, "A short source paragraph.", x0=20, y0=20, x1=180, y1=80)]
            translations = {"p001b0001": "稳定的中文正文。"}
            artifacts = []
            for run_name in ("first", "second"):
                plans_dir = root / run_name / "plans"
                pdf.write_vector_pdf(source_pdf, root / run_name / "out.pdf", [(1, blocks)], translations, 72, job_paths={"plans_dir": plans_dir})
                artifacts.append((plans_dir / "page-001.render-plan.json").read_text(encoding="utf-8"))
            self.assertEqual(artifacts[0], artifacts[1])
            parsed = json.loads(artifacts[0])
            self.assertEqual(parsed["validation_results"]["text_fit_errors"], [])

            blocker = root / "plans-blocker"
            blocker.write_text("not a directory", encoding="utf-8")
            short = [block("p001b0001", 1, "A short source line.", x0=10, y0=10, x1=40, y1=20)]
            with self.assertRaisesRegex(RuntimeError, "needs .* height"):
                pdf.write_vector_pdf(source_pdf, root / "out2.pdf", [(1, short)], {"p001b0001": "很长的译文无法放入。" * 100}, 72, job_paths={"plans_dir": blocker})


if __name__ == "__main__":
    unittest.main()
