import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image, ImageDraw

import classify
import layout
import ownership
import pipeline as pdf
import qa_visual
import regions as region_rules
import render_pdf
import render_plan


def block(block_id, page, text, x0=100, y0=100, x1=400, y1=120, preserve_image=False):
    data = {
        "id": block_id,
        "page": page,
        "block_index": int(block_id[-4:]) if block_id[-4:].isdigit() else 1,
        "xMin": x0, "yMin": y0, "xMax": x1, "yMax": y1,
        "text": text,
    }
    if preserve_image:
        data["preserve_image"] = True
    return data


def _prompt_visual_page():
    blocks = [
        block("p003b0003", 3, "some examples of API calls:", x0=114.7, y0=100.3, x1=199.4, y1=107.4),
        block("p003b0005", 3, 'Output: Joe Biden was born in [QA("Where was Joe Biden born?")] Scranton, [QA("In which state is Scranton?")]', x0=114.7, y0=127.7, x1=459.0, y1=134.8),
        block("p003b0007", 3, "Output: Joe Biden was born in Scranton, Pennsylvania, which is located in Lackawanna County.", x0=114.7, y0=149.0, x1=459.0, y1=156.0),
        block("p003b0008", 3, 'Output: Coca-Cola, or [QA("What other name?")] Coke, is a soft drink.', x0=114.7, y0=166.0, x1=488.5, y1=173.0),
        block("p003b0010", 3, "Input: x", x0=114.7, y0=192.1, x1=139.3, y1=200.4),
        block("p003b0012", 3, "Figure 3: An exemplary prompt P(x) used to generate API calls.", x0=112.7, y0=224.4, x1=499.2, y1=233.5),
        block("p003b0013", 3, "The model is trained on the generated examples in the following section.", x0=107.6, y0=260.0, x1=504.1, y1=285.0),
    ]
    visual_regions = [{
        "source_ids": ["p003b0003", "p003b0008", "p003b0010", "p003b0012"],
        "bbox": (112.7, 100.3, 499.2, 233.5),
        "has_caption_seed": True,
    }]
    return blocks, visual_regions


class DerivedPlanStateTests(unittest.TestCase):
    def test_coverage_follows_final_item_and_keeps_missing_source_obligation(self):
        source = block("p002b0001", 2, "This paragraph explains the algorithm.")
        plan = pdf.build_page_render_plan(2, [source], {source["id"]: "这段正文解释算法。"}, (623, 801))
        item = plan.items[0]
        item.kind = "original_image_clip"
        item.fallback_reason = "explicit_preservation"
        self.assertEqual((plan.ledger[0].render_kind, plan.ledger[0].fallback_reason),
                         ("original_image_clip", "explicit_preservation"))
        self.assertEqual(render_plan.validate_plan_coverage(2, [source], plan), [])
        plan.items.clear()
        self.assertEqual((plan.ledger[0].block_id, plan.ledger[0].rendered), (source["id"], False))
        self.assertTrue(render_plan.validate_plan_coverage(2, [source], plan))

    def test_protection_follows_image_geometry_and_removal(self):
        image = render_plan.RenderItem("original_image_clip", ["image"], (20, 20, 100, 100))
        plan = render_plan.PageRenderPlan(2, items=[image])
        self.assertEqual(plan.protected_boxes, [(20, 20, 100, 100)])
        image.bbox = (20, 30, 100, 80)
        self.assertEqual(plan.protected_boxes, [(20, 30, 100, 80)])
        plan.items.clear()
        self.assertEqual(plan.protected_boxes, [])

    def test_roundtrip_keeps_one_obligation_with_multiple_drawing_outcomes(self):
        plan = render_plan.PageRenderPlan(2, coverage=[render_plan.CoverageSource("b", "body")], items=[
            render_plan.RenderItem("translated_text", ["b"], (20, 20, 100, 40), text="标题"),
            render_plan.RenderItem("original_selectable_text", ["b"], (20, 45, 100, 60), text="Author"),
        ])
        payload = render_plan.render_plan_to_json(plan)
        loaded = render_plan.render_plan_from_json(payload)
        self.assertEqual(len(loaded.coverage), 1)
        self.assertEqual(render_plan.render_plan_to_json(loaded), payload)

    def test_merged_item_cannot_claim_ambiguous_same_kind_components(self):
        plan = render_plan.PageRenderPlan(2, coverage=[
            render_plan.CoverageSource("b", "body", component_id=key, component_kind="translated_text")
            for key in ("first", "second")
        ], items=[render_plan.RenderItem(
            "translated_text", ["b", "neighbor"], (20, 20, 100, 60),
            text="剩余正文。", component_kind="translated_text",
        )])
        self.assertEqual([entry.rendered for entry in plan.ledger], [False, False])
        plan.items[0].component_id = "second"
        self.assertEqual([entry.rendered for entry in plan.ledger], [False, True])


class RenderPlanClassificationTests(unittest.TestCase):
    def test_formula_and_metadata_classification_boundaries(self):
        cases = [
            ("d j ∈ R k o ( q )", "formula_region", (225.1, 285.4, 255.6, 295.7)),
            ("π = | 1 | σ Sem σ Lex", "formula_region", (120, 540, 260, 580)),
            ("+ | 1 − α | R Lex σ Sem", "formula_region", (120, 540, 260, 580)),
            ("CCS Concepts: • Information systems → Retrieval models and ranking ; Combination, fusion and\nfederated search;",
             "body", (45.9, 264.3, 440.5, 284.8)),
            ("https://doi.org/10.1038/s41586-024-07421-0", "body", (39.7, 143.3, 202.4, 154.3)),
        ]
        for idx, (text, expected, (x0, y0, x1, y1)) in enumerate(cases, start=1):
            with self.subTest(text=text[:30]):
                bid = f"p005b{idx:04d}"
                self.assertEqual(classify.classify_blocks([block(bid, 5, text, x0=x0, y0=y0, x1=x1, y1=y1)], []), {bid: expected})

        self.assertEqual(
            [classify.source_requires_chinese_translation(t) for t in (
                "This paper presents a wait-free implementation for concurrent objects.",
                "https://example.com/research.pdf",
                "NVIDIA Blackwell “Dual-Die” GPU",
                "Copyright © 2026 Flux Capacitor, LLC. All rights reserved.",
                "x := y + z",
            )],
            [True, False, False, False, False],
        )

    def test_classifies_titles_headings_body_page_numbers_and_references(self):
        blocks = [
            block("p001b0001", 1, "1. INTRODUCTION", y0=80, y1=92),
            block("p001b0002", 1, "This paper gives a wait-free implementation.", y0=100, y1=130),
            block("p001b0003", 1, "126", y0=760, y1=770),
            block("p001b0004", 1, "REFERENCES", y0=500, y1=512),
            block("p001b0005", 1, "1. LAMPORT, L. Concurrent reading and writing.", y0=520, y1=535),
        ]
        plan = pdf.build_page_render_plan(1, blocks, {}, page_size=(623, 801))
        classes = {e.block_id: e.classification for e in plan.ledger}
        self.assertEqual(classes, {
            "p001b0001": "heading", "p001b0002": "body", "p001b0003": "page_number",
            "p001b0004": "reference", "p001b0005": "reference",
        })

        for label, title_blocks, expected_id in (
            ("below_top_rule", [
                block("p001b0001", 1, "Chain-of-Thought Prompting Elicits Reasoning\nin Large Language Models", x0=132, y0=101, x1=480, y1=137),
                block("p001b0002", 1, "Jason Wei", x0=152, y0=182, x1=195, y1=191),
                block("p001b0003", 1, "Abstract", x0=284, y0=278, x1=328, y1=289),
            ], "p001b0001"),
            ("journal_title", [
                block("p001b0001", 1, "REVIEW ARTICLE", x0=58.9, y0=72.3, x1=165.2, y1=82.9),
                block("p001b0002", 1, "A Survey on Large Language Model based Autonomous\nAgents", x0=51.0, y0=124.3, x1=543.6, y1=172.5),
                block("p001b0003", 1, "Lei Wang, Chen Ma, Xueyang Feng, Zeyu Zhang, Hao Yang", x0=59.0, y0=211.2, x1=538.2, y1=266.9),
            ], "p001b0002"),
        ):
            with self.subTest(title_case=label):
                self.assertEqual(classify.classify_blocks(title_blocks, [])[expected_id], "title")

    def test_adjacent_all_caps_dataset_labels_remain_body_sized(self):
        blocks = [
            block("p006b0009", 6, "SVAMP", x0=422.2, y0=153.0, x1=452.9, y1=161.0),
            block("p006b0010", 6, "MAWPS", x0=464.8, y0=153.0, x1=498.0, y1=161.0),
            block("p006b0011", 6, "2.3 IMPLEMENTATIONS", x0=72.0, y0=190.0, x1=180.0, y1=202.0),
            block("p006b0012", 6, "ABSTRACT", x0=72.0, y0=220.0, x1=120.0, y1=232.0),
        ]
        classes = classify.classify_blocks(blocks, [])
        self.assertEqual(classes, {"p006b0009": "body", "p006b0010": "body", "p006b0011": "heading", "p006b0012": "heading"})
        plan = pdf.build_page_render_plan(6, blocks, {}, page_size=(612.0, 792.0))
        items = {item.source_ids[0]: item for item in plan.items if item.source_ids}
        self.assertNotEqual(items["p006b0009"].style_name, "heading")
        self.assertLessEqual(items["p006b0009"].bbox[2], items["p006b0010"].bbox[0])

    def test_reference_detection_distinguishes_bibliography_from_prose_and_lists(self):
        cases = [
            ("bib_entry", "Wilson L Taylor. 1953. Cloze procedure: A new tool for measuring readability. Journalism Bulletin, 30(4):415-433.", True),
            ("bib_continuation", "machine translation. CoRR, abs/1406.1078, 2014.", True),
            ("numbered_prompt", "1. Let's be real, your boyfriend's only in a wheelchair because he doesn't want to kneel.\n2. I didn't realize being paralyzed was an excuse.", False),
            ("answer_template", 'You should answer using the following template:\n"1. Address the prompt immediately.\n2. Add context and evidence."', False),
            ("long_prose_with_in", "GPT-4 can generate realistic content, including news articles and emails. In Harmful content, we discussed how capabilities could be misused. Here, we discuss general concerns around disinformation.", False),
            ("inline_citation_range", "We show how to detect confabulations by developing a quantitative measure of ungrounded answers. Hallucination comes from filling in details 20 or reliability 4. We define semantic uncertainty 23-25.", False),
            ("inline_bracketed_citation", "error rates need optimization [12], [13]. Fine-tuning improves performance.\n[23] introduce a theoretical abstraction for Delta Tuning, analyzed from optimization.", False),
            ("numeric_section_body", "3.IMPOSSIBILITYRESULTS\nInformally, a consensus protocol is a system of n processes that communicate through shared objects.", False),
            ("prose_mentions_acl", "This sentence mentions ACL 2018 results in this section.", False),
            ("numeric_table_cells", "51.9 52.7\n59.1 59.2\n- 78.0", False),
        ]
        for label, text, expect_ref in cases:
            with self.subTest(case=label):
                blk = block("p011b0001", 11, text, x0=72, y0=200, x1=515, y1=400)
                is_ref = "p011b0001" in classify.reference_block_ids([blk]) or (
                    label == "bib_continuation" and classify.block_looks_like_reference_continuation(blk)
                )
                self.assertEqual(is_ref, expect_ref)

    def test_reference_rendering_column_isolation_fallback_and_appendix_separation(self):
        blocks = [
            block("p012b0001", 12, "Smith, J. 2018. First reference title. In Proceedings of ACL.", x0=72, y0=70, x1=290, y1=95),
            block("p012b0002", 12, "Jones, A. 2019. Second reference title. Journal of Tests.", x0=72, y0=112, x1=290, y1=137),
            block("p012b0003", 12, "Appendix body text that should be translated, not copied as a reference line.", x0=320, y0=70, x1=526, y1=95),
            block("p012b0017", 12, "A", x0=307, y0=222, x1=316, y1=233),
            block("p012b0018", 12, "Additional Details for BERT", x0=328, y0=222, x1=474, y1=233),
        ]
        bbox_lines = [
            {"page": 12, "bbox": (72.0, 72.0, 290.0, 84.0), "text": "Smith, J. 2018. First reference title. In Proceedings of ACL."},
            {"page": 12, "bbox": (320.0, 72.0, 526.0, 84.0), "text": "Appendix body text that should be translated, not copied as a reference line."},
        ]
        plan = pdf.build_page_render_plan(
            12, blocks, {"p012b0003": "这段附录正文应译为中文。", "p012b0018": "BERT 的更多细节"},
            page_size=(623, 801), bbox_lines=bbox_lines, force_reference=True,
        )
        ref_by_src = {sid: item.text for item in plan.items if item.kind == "original_selectable_text" and item.style_name == "reference" for sid in item.source_ids}
        translated_ids = {sid for item in plan.items if item.kind == "translated_text" for sid in item.source_ids}
        self.assertIn("First reference title", ref_by_src["p012b0001"])
        self.assertIn("Second reference title", ref_by_src["p012b0002"])
        self.assertNotIn("p012b0003", ref_by_src)
        self.assertTrue({"p012b0003", "p012b0018"} <= translated_ids)
        ledger = {e["block_id"]: e for e in render_plan.render_plan_to_json(plan)["coverage_ledger"]}
        self.assertEqual((ledger["p012b0001"]["render_kind"], ledger["p012b0001"]["fallback_reason"]),
                         ("original_selectable_text", "reference_original"))

    def test_decorated_ocr_page_number_is_skipped_without_skipping_enumeration(self):
        blocks = [
            block("p006b0001", 6, "¥ · 129", x0=135, y0=42, x1=180, y1=54),
            block("p006b0002", 6, "(1)", x0=135, y0=100, x1=150, y1=112),
            block("p006b0003", 6, "A normal body line.", x0=160, y0=100, x1=300, y1=112),
        ]
        plan = pdf.build_page_render_plan(6, blocks, {"p006b0003": "一行正文。"}, page_size=(623, 801))
        classes = {e.block_id: e.classification for e in plan.ledger}
        self.assertEqual(classes["p006b0001"], "page_number")
        self.assertNotEqual(classes["p006b0002"], "page_number")

    def test_build_batches_respects_eligibility_duplicates_skip_and_visual_ownership(self):
        class_by_id = {
            "p001b0001": "title", "p001b0002": "heading", "p001b0003": "subheading", "p001b0004": "body",
            "p001b0005": "reference", "p001b0006": "figure_region", "p001b0007": "formula_region",
            "p001b0008": "table_region", "p001b0009": "code_region", "p001b0010": "page_number",
            "p001b0011": "header_footer", "p001b0012": "journal_footer", "p001b0013": "unknown",
        }
        blocks = [block(bid, 1, f"Source text for {cls}", x0=80, y0=80 + idx * 20, x1=360, y1=94 + idx * 20)
                  for idx, (bid, cls) in enumerate(class_by_id.items())]
        with patch.object(region_rules, "build_visual_regions", return_value=[]), patch.object(classify, "classify_blocks", return_value=class_by_id):
            batches = pdf.build_translation_batches([(1, blocks)], max_chars=7000)
        self.assertEqual([i["id"] for b in batches for i in b.items], ["p001b0001", "p001b0002", "p001b0003", "p001b0004"])

        dup_skip_blocks = [
            block("p001b0001", 1, "Duplicate extraction text.", x0=100, y0=100, x1=210, y1=118),
            block("p001b0002", 1, "Wrapper containing Duplicate extraction text. plus context.", x0=92, y0=92, x1=290, y1=165),
            block("p001b0003", 1, "Must stay image.", x0=100, y0=200, x1=360, y1=230, preserve_image=True),
        ]
        classes = {b["id"]: "body" for b in dup_skip_blocks}
        with patch.object(region_rules, "build_visual_regions", return_value=[]), patch.object(classify, "classify_blocks", return_value=classes):
            owners = pdf.build_translation_page_components(1, dup_skip_blocks)
            batches = pdf.build_translation_batches([(1, dup_skip_blocks)], max_chars=7000)
        kinds = {c.source_ids[0]: c.component_kind for c in owners.components}
        self.assertEqual((kinds["p001b0001"], kinds["p001b0003"]), ("duplicate", ownership.COMPONENT_KIND_SKIP))
        self.assertEqual([[i["id"] for i in b.items] for b in batches], [["p001b0002"]])

    def test_batch_planning_and_render_plan_share_components_and_clip_padding(self):
        blocks = [
            block("p001b0001", 1, "x + y = z", x0=100, y0=100, x1=160, y1=140),
            block("p001b0002", 1, "short label covered by formula clip padding", x0=105, y0=140.25, x1=150, y1=140.45),
            block("p001b0003", 1, "This body paragraph should still be translated.", x0=105, y0=180, x1=320, y1=198),
        ]
        visual_regions = [{"source_ids": ["p001b0001"], "bbox": (100.0, 100.0, 160.0, 140.0)}]
        classes = {"p001b0001": "formula_region", "p001b0002": "body", "p001b0003": "body"}
        bbox_html = '<html><body><page><block><line xMin="100" yMin="100" xMax="160" yMax="141"><word>x+y=z</word></line></block></page></body></html>'
        with tempfile.TemporaryDirectory() as tmp:
            bbox_path = Path(tmp) / "source_bbox.html"
            bbox_path.write_text(bbox_html, encoding="utf-8")
            with patch.object(region_rules, "build_visual_regions", return_value=visual_regions), patch.object(classify, "classify_blocks", return_value=classes):
                owners = pdf.build_translation_page_components(1, blocks, page_size=(400, 400), bbox_lines=pdf.parse_bbox_lines_from_text(bbox_html))
                batches = pdf.build_translation_batches([(1, blocks)], max_chars=7000, page_size=(400, 400), job_paths={"bbox_path": bbox_path})
                plan = pdf.build_page_render_plan(1, blocks, {"p001b0003": "这段正文仍应翻译。"}, page_size=(400, 400), bbox_lines=pdf.parse_bbox_lines_from_text(bbox_html))
        self.assertEqual([ownership.page_component_to_json(c) for c in plan.components],
                         [ownership.page_component_to_json(c) for c in owners.components])
        self.assertEqual([[i["id"] for i in b.items] for b in batches], [["p001b0003"]])

    def test_structural_body_rows_inside_prompt_visual_remain_translated_or_preserved_when_untranslated(self):
        blocks, visual_regions = _prompt_visual_page()
        classes = {b["id"]: "body" if b["id"] in {"p003b0005", "p003b0007", "p003b0013"} else "figure_region" for b in blocks}
        with patch.object(region_rules, "build_visual_regions", return_value=visual_regions), patch.object(classify, "classify_blocks", return_value=classes):
            batches = pdf.build_translation_batches([(3, blocks)], max_chars=7000, page_size=(612, 792))
        self.assertEqual([[i["id"] for i in b.items] for b in batches], [["p003b0005", "p003b0007", "p003b0013"]])

        translations = {
            "p003b0005": "输出：乔·拜登出生在斯克兰顿。",
            "p003b0013": "模型在生成的示例上训练。",
        }
        with patch.object(region_rules, "build_visual_regions", return_value=visual_regions):
            plan = pdf.build_page_render_plan(3, blocks, translations, page_size=(612.0, 792.0))
        image_ids = {s for it in plan.items if it.kind == "original_image_clip" for s in it.source_ids}
        text_ids = {s for it in plan.items if it.kind == "translated_text" for s in it.source_ids}
        self.assertIn("p003b0005", text_ids)
        self.assertNotIn("p003b0005", image_ids)
        self.assertIn("p003b0007", image_ids)
        self.assertNotIn("p003b0007", text_ids)

    def test_merged_table_visual_ownership_adopts_metric_columns_and_excludes_body(self):
        blocks = [
            block("p006b0001", 6, "Table 3: Results on LAMA and math benchmarks.", x0=107.0, y0=72.0, x1=505.0, y1=125.0),
            block("p006b0002", 6, "LAMA", x0=278.0, y0=138.0, x1=305.0, y1=146.0),
            block("p006b0003", 6, "Model", x0=113.0, y0=153.0, x1=138.0, y1=161.0),
            block("p006b0011", 6, "GPT-J\nGPT-J + CC\nToolformer", x0=114.0, y0=168.0, x1=193.0, y1=206.0),
            block("p006b0012", 6, "17.8\n19.2\n33.8", x0=238.0, y0=168.0, x1=254.0, y1=206.0),
            block("p006b0013", 6, "4.9\n5.6\n11.5", x0=286.0, y0=168.0, x1=302.0, y1=206.0),
            block("p006b0025", 6, "We use greedy decoding, with one modification for Toolformer.", x0=107.0, y0=259.0, x1=505.0, y1=312.0),
        ]
        classes = {b["id"]: "body" if b["id"] in {"p006b0012", "p006b0013", "p006b0025"} else "figure_region" for b in blocks}
        visual_regions = [
            {"source_ids": ["p006b0001", "p006b0002"], "bbox": (107.0, 72.0, 505.0, 146.0)},
            {"source_ids": ["p006b0011", "p006b0003"], "bbox": (113.0, 153.0, 193.0, 206.0), "has_row_cell_seed": True},
        ]
        with patch.object(region_rules, "build_visual_regions", return_value=visual_regions), patch.object(classify, "classify_blocks", return_value=classes):
            plan = pdf.build_page_render_plan(6, blocks, {"p006b0025": "我们使用贪心解码。"}, page_size=(612.0, 792.0))
        ledger = {e.block_id: e for e in plan.ledger}
        self.assertEqual((ledger["p006b0012"].render_kind, ledger["p006b0013"].render_kind), ("original_image_clip", "original_image_clip"))
        self.assertEqual(ledger["p006b0025"].render_kind, "translated_text")

    def test_table_and_figure_visual_regions_preserve_cells_and_stop_at_prose(self):
        cases = [
            ("figure_with_labels", 3, [
                block("p003b0001", 3, "Fig. 1. Impossibility hierarchy.", x0=180, y0=70, x1=420, y1=195),
                block("p003b0002", 3, "Consensus", x0=185, y0=80, x1=240, y1=90),
                block("p003b0004", 3, "Normal body starts after the figure.", x0=126, y0=215, x1=486, y1=250),
            ], {"p003b0004": "图后正文。"}, {"p003b0001", "p003b0002"}, {"p003b0004"}),
            ("hyphenated_table_and_prose", 596, [
                block("p596b0001", 596, "Table 10-3. Comparison of three implementations.", x0=77, y0=80, x1=524, y1=115),
                block("p596b0002", 596, "Metric", x0=84, y0=224, x1=129, y1=241),
                block("p596b0004", 596, "155 GB/s (+94%\nversus naive)", x0=307, y0=485, x1=409, y1=520),
                block("p596b0005", 596, "The table is followed by a normal prose paragraph.", x0=77, y0=540, x1=523, y1=612),
            ], {"p596b0005": "表格后的正文。"}, {"p596b0001", "p596b0004"}, {"p596b0005"}),
            ("inline_table_ref_and_wide_header", 201, [
                block("p201b0001", 201, "This indicates GPUs were utilized, as shown in\nTable 4-2.", x0=77, y0=80, x1=501, y1=146),
                block("p201b0002", 201, "Table 4-2. Key GPU performance metrics.", x0=77, y0=166, x1=483, y1=219),
                block("p201b0003", 201, "Metric", x0=84, y0=236, x1=129, y1=253),
                block("p201b0004", 201, "Before (no overlap) After (with overlap)", x0=219, y0=236, x1=509, y1=253),
            ], {"p201b0001": "正文引用表 4-2。"}, {"p201b0002", "p201b0004"}, {"p201b0001"}),
            ("tall_note_and_left_aligned_body_stop", 1171, [
                block("p1171b0001", 1171, "Table 17-1. High-level routing strategies.", x0=77, y0=80, x1=519, y1=115),
                block("p1171b0002", 1171, "Routing\nstrategy", x0=84, y0=132, x1=143, y1=167),
                block("p1171b0011", 1171, "Routes to the worker whose KV cache best matches\nthe request", x0=212, y0=285, x1=523, y1=320),
                block("p1171b0012", 1171, "The disaggregated router runs for each new request on the decode worker.", x0=77, y0=352, x1=518, y1=406),
                block("p1171b0013", 1171, "Routing factors", x0=77, y0=423, x1=188, y1=440),
            ], {"p1171b0012": "正文段落。", "p1171b0013": "路由因素"}, {"p1171b0001", "p1171b0011"}, {"p1171b0012", "p1171b0013"}),
            ("indented_body_after_table", 315, [
                block("p315b0001", 315, "Table 6-5. CUDA occupancy examples", x0=77, y0=80, x1=414, y1=97),
                block("p315b0002", 315, "Resource", x0=84, y0=132, x1=148, y1=149),
                block("p315b0003", 315, "This paragraph is indented but it explains the table in normal prose.", x0=136, y0=410, x1=356, y1=455),
            ], {"p315b0003": "这段正文带有缩进。"}, {"p315b0001"}, {"p315b0003"}),
            ("formula_after_assertion", 15, [
                block("p015b0006", 15, "To show consistency, we use the following assertions:", x0=135, y0=257, x1=385, y1=281),
                block("p015b0007", 15, "(P) = r[P, 1] = 0 ^ r[P, 2] = 0\nQ(P) = r[P, 2] = 1", x0=237, y0=283, x1=617, y1=311),
            ], {"p015b0006": "为证明一致性，我们使用以下断言："}, {"p015b0007"}, {"p015b0006"}),
        ]
        for label, page_num, blocks, trans, expect_img, expect_txt in cases:
            with self.subTest(case=label):
                plan = pdf.build_page_render_plan(page_num, blocks, trans, page_size=(612, 792))
                img_ids = {s for it in plan.items if it.kind == "original_image_clip" for s in it.source_ids}
                txt_ids = {s for it in plan.items if it.kind == "translated_text" for s in it.source_ids}
                self.assertTrue(expect_img <= img_ids, (expect_img, img_ids))
                self.assertTrue(expect_txt <= txt_ids, (expect_txt, txt_ids))
                self.assertFalse(expect_txt & img_ids)

    def test_numeric_fragmented_table_cells_and_formula_atoms_preserved(self):
        metric_blocks = [
            block("p650b0019", 650, "Exce\noverl\nunder\nblock", x0=504, y0=324, x1=539, y1=395),
            block("p650b0021", 650, "1.7 B", x0=189, y0=412, x1=222, y1=429),
            block("p650b0022", 650, "1.05 B (–38%\nversus naive)", x0=294, y0=412, x1=378, y1=447),
        ]
        plan = pdf.build_page_render_plan(650, metric_blocks, {}, page_size=(612, 792))
        img_ids = {s for it in plan.items if it.kind == "original_image_clip" for s in it.source_ids}
        self.assertTrue({"p650b0019", "p650b0021", "p650b0022"} <= img_ids)

        non_absorb = [
            block("p822b0003", 822, "Excess Python overhead (45% in py::forward)", x0=77, y0=240, x1=383, y1=258),
            block("p822b0004", 822, "Use PyTorch's JIT compiler to eliminate interpreter overhead.", x0=99, y0=267, x1=529, y1=322),
            block("p822b0005", 822, "Large matmul hotspot (20.5% in aten::matmul)", x0=77, y0=339, x1=398, y1=357),
        ]
        plan2 = pdf.build_page_render_plan(822, non_absorb, {"p822b0004": "使用 JIT 编译器。"}, page_size=(612, 792))
        self.assertFalse(any({"p822b0003", "p822b0005"} <= set(it.source_ids) for it in plan2.items if it.kind == "original_image_clip"))
        self.assertFalse(classify.is_numeric_metric_cell("– GPUs near 100% utilized, Performance Monitoring and\nUtilization in Practice"))

        formula_blocks = [
            block("p008b0014", 8, "L ( γ ) = Z", x0=215.3, y0=459.6, x1=254.5, y1=476.0),
            block("p008b0015", 8, "t", x0=254.5, y0=477.4, x1=257.5, y1=484.4),
        ]
        regions = region_rules.build_visual_regions(formula_blocks)
        self.assertIn("p008b0015", next(r for r in regions if "p008b0014" in r["source_ids"])["source_ids"])

    def test_code_config_pseudocode_and_doxygen_preserved_as_image_clips(self):
        cases = [
            ("pseudocode_with_lines", 22, [
                block("p022b0004", 22, "2\n3", x0=90, y0=100, x1=102, y1=132),
                block("p022b0009", 22, "if help.seq = 0\nthen prefer:=help", x0=120, y0=100, x1=260, y1=132),
                block("p022b0015", 22, "Normal proof text follows.", x0=120, y0=160, x1=480, y1=190),
            ], {"p022b0015": "后续证明正文。"}, {"p022b0004", "p022b0009"}, {"p022b0015"}),
            ("profiler_output", 821, [block("p821b0007", 821, "# Samples Command\nShared Object\n# ........ ........\n45.0% python\n/src/train.py", x0=92, y0=538, x1=362, y1=672)],
             {}, {"p821b0007"}, set()),
            ("python_imports", 112, [block("p112b0001", 112, "import os\nimport re\nimport torch\nfrom torch.nn import Module", x0=92, y0=72, x1=497, y1=219)],
             {}, {"p112b0001"}, set()),
            ("shell_cmd", 111, [block("p111b0003", 111, "numactl --cpunodebind=1 --membind=1 \\\npython train.py --gpu 4", x0=92, y0=214, x1=342, y1=240)],
             {}, {"p111b0003"}, set()),
            ("cuda_call", 690, [block("p690b0003", 690, "TILE_SIZE + chunk) + lane_id,\nsizeof(float4),\ncuda::memcpy_async(\nreinterpret_cast<float4*>(B0 + chunk),", x0=119, y0=99, x1=524, y1=192)],
             {}, {"p690b0003"}, set()),
            ("yaml_config", 1179, [block("p1179b0006", 1179, "model: ...\nsplit_policy:\nprompt_length_threshold: 256\ncache:\nreuse_prefix: true", x0=92, y0=467, x1=322, y1=709)],
             {}, {"p1179b0006"}, set()),
            ("split_assignments", 241, [
                block("p241b0001", 241, "srcDesc.devId\nsrcDesc.seg", x0=119, y0=72, x1=207, y1=98),
                block("p241b0002", 241, "= deviceId;\n= VRAM_SEG;", x0=241, y0=72, x1=315, y1=98),
                block("p241b0003", 241, "// Register memory\nauto srcRegs = agentSrc.registerMem(srcList);", x0=92, y0=130, x1=484, y1=184),
                block("p241b0006", 241, "Following body text.", x0=119, y0=270, x1=480, y1=300),
            ], {"p241b0006": "后续正文。"}, {"p241b0001", "p241b0002", "p241b0003"}, {"p241b0006"}),
            ("doxygen_comment", 134, [
                block("p134b0006", 134, "/**", x0=72.0, y0=520.8, x1=92.3, y1=531.8),
                block("p134b0007", 134, "* Check if the next object is RESULT_READY.", x0=75.75, y0=540.3, x1=482.2, y1=551.3),
                block("p134b0008", 134, "* \\return", x0=75.75, y0=558.3, x1=140.0, y1=569.3),
                block("p134b0009", 134, "*/", x0=75.75, y0=576.3, x1=90.0, y1=587.3),
            ], {}, {"p134b0006", "p134b0007", "p134b0008", "p134b0009"}, set()),
            ("heading_before_code", 142, [
                block("p142b0001", 142, "14.2 Naming: avoid vague names", x0=72.0, y0=100.0, x1=300.0, y1=114.0),
                block("p142b0002", 142, "int status = fetch_next(ctx);\nreturn status;", x0=92.0, y0=130.0, x1=340.0, y1=160.0),
            ], {"p142b0001": "14.2 命名：避免模糊名称"}, {"p142b0002"}, {"p142b0001"}),
        ]
        for label, page_num, blocks, trans, expect_img, expect_txt in cases:
            with self.subTest(case=label):
                plan = pdf.build_page_render_plan(page_num, blocks, trans, page_size=(612, 792))
                img_ids = {s for it in plan.items if it.kind == "original_image_clip" for s in it.source_ids}
                txt_ids = {s for it in plan.items if it.kind == "translated_text" for s in it.source_ids}
                self.assertTrue(expect_img <= img_ids)
                self.assertTrue(expect_txt <= txt_ids)
                self.assertFalse(expect_img & txt_ids)

    def test_heading_pair_subheading_and_unknown_fallbacks(self):
        pair_blocks = [block("p001b0001", 1, "3.", x0=80, y0=100, x1=96, y1=116),
                       block("p001b0002", 1, "System Architecture", x0=112, y0=100, x1=260, y1=116)]
        for trans, reason in (({}, "missing_translation"), ({"p001b0002": ""}, "untranslated_fallback_original"),
                              ({"p001b0002": "System Architecture"}, "untranslated_fallback_original")):
            with self.subTest(pair_reason=reason, trans=trans):
                plan = pdf.build_page_render_plan(1, pair_blocks, trans, page_size=(400, 400))
                entries = {e.block_id: e for e in plan.ledger}
                self.assertEqual((entries["p001b0001"].render_kind, entries["p001b0001"].fallback_reason), ("original_selectable_text", reason))
                self.assertEqual((entries["p001b0002"].render_kind, entries["p001b0002"].fallback_reason), ("original_selectable_text", reason))

        sub_blocks = [block("p001b0001", 1, "3.3 Queues, stacks, and lists", x0=72, y0=100, x1=260, y1=116)]
        for trans, kind, reason, text in (
            ({"p001b0001": "3.3 队列、栈和列表"}, "translated_text", "", "3.3 队列、栈和列表"),
            ({}, "original_selectable_text", "missing_translation", "3.3 Queues, stacks, and lists"),
            ({"p001b0001": ""}, "original_selectable_text", "untranslated_fallback_original", "3.3 Queues, stacks, and lists"),
            ({"p001b0001": "3.3 Queues, stacks, and lists"}, "original_selectable_text", "untranslated_fallback_original", "3.3 Queues, stacks, and lists"),
        ):
            with self.subTest(sub_kind=kind, sub_reason=reason):
                with patch.object(region_rules, "build_visual_regions", return_value=[]), patch.object(classify, "classify_blocks", return_value={"p001b0001": "subheading"}):
                    plan = pdf.build_page_render_plan(1, sub_blocks, trans, page_size=(400, 400))
                item = plan.items[0]
                self.assertEqual((item.kind, item.fallback_reason, item.text, item.style_name), (kind, reason, text, "subheading"))

        unk_blocks = [block("p001b0001", 1, "Unclassified dense symbols ++ ===", x0=80, y0=120, x1=360, y1=170)]
        with patch.object(region_rules, "build_visual_regions", return_value=[]), patch.object(classify, "classify_blocks", return_value={"p001b0001": "unknown"}):
            plan = pdf.build_page_render_plan(1, unk_blocks, {}, page_size=(400, 400))
        self.assertEqual((plan.items[0].kind, plan.items[0].fallback_reason), ("original_image_clip", "unknown_classification"))
        self.assertEqual(render_plan.validate_plan_coverage(1, unk_blocks, plan), [])

        standalone_blocks = [block("p011b0026", 11, "π = | 1 | σ Sem σ Lex", x0=140.0, y0=552.0, x1=185.0, y1=579.0)]
        with patch.object(region_rules, "build_visual_regions", return_value=[]), patch.object(classify, "classify_blocks", return_value={"p011b0026": "formula_region"}):
            plan = pdf.build_page_render_plan(11, standalone_blocks, {}, page_size=(486.0, 720.0))
        self.assertEqual(plan.items[0].kind, "original_image_clip")
        self.assertEqual(render_plan.validate_plan_coverage(11, standalone_blocks, plan), [])

    def test_image_only_vs_blank_page_and_partial_quote_preservation(self):
        with tempfile.TemporaryDirectory() as tmp:
            cover, blank = Path(tmp) / "cover.png", Path(tmp) / "blank.png"
            img = Image.new("RGB", (100, 100), "white")
            img.save(blank)
            ImageDraw.Draw(img).rectangle((20, 20, 80, 80), fill="black")
            img.save(cover)
            cover_plan = pdf.build_page_render_plan(1, [], {}, page_size=(100, 100), bbox_lines=[], source_image_path=cover)
            blank_plan = pdf.build_page_render_plan(1, [], {}, page_size=(100, 100), bbox_lines=[], source_image_path=blank)
        self.assertEqual((len(cover_plan.items), cover_plan.items[0].bbox, cover_plan.items[0].fallback_reason),
                         (1, (0.0, 0.0, 100.0, 100.0), "image_only_page"))
        self.assertEqual(blank_plan.items, [])

        src = 'NVIDIA roadmap advances. As CEO describes, "AI is advancing at light speed for reasoning AI."'
        zh = 'NVIDIA 路线图不断推进。正如 CEO 所描述："AI is advancing at light speed for reasoning AI."'
        plan = pdf.build_page_render_plan(95, [block("p095b0006", 95, src, x0=77, y0=605, x1=531, y1=696)], {"p095b0006": zh}, page_size=(612, 792))
        self.assertEqual(plan.items[0].kind, "translated_text")
        self.assertIn("路线图不断推进", plan.items[0].text)


class TranslationNormalizationTests(unittest.TestCase):
    def test_reflow_intro_linebreak_and_clean_render_text(self):
        raw = "引理1给出上界。现在表明当\nP 完成扫描时，announce[P] 要么已被穿接，要么 head[P]\n位于末端。\n引理 2。以下断言是不变的："
        cleaned = pdf.prepare_render_translation(raw)
        self.assertIn("表明当 P 完成", cleaned)
        self.assertIn("\n引理 2。以下断言是不变的：", cleaned)
        self.assertNotIn("表明当。", cleaned)

        intro = "无等待同步的基本问题可以表述为\n给定两个并发对象 X 和 Y，是否存在无等待实现？"
        self.assertIn("可以表述为：\n给定两个并发对象", pdf.prepare_render_translation(intro))

        source = block("p001b0001", 1, "Validity follows because each process initializes prefer before swap.")
        self.assertEqual(pdf.clean_render_text(source, "有效性成立，因为每个进程在。"), "有效性成立，因为每个进程在。")

    def test_visual_prefix_stripping_only_strips_leading_code_lines(self):
        self.assertEqual(pdf.translation_tail_after_visual_prefix("令 max(head) 为最大序列号。\n图 14 展示 v: T := e 的更新。\n继续证明。"), "")
        tail = pdf.translation_tail_after_visual_prefix("decide(input:值)返回(值)\nfirst := compare&swap(r,↓,input)\nendif\n另一个经典原语是 compare&swap。")
        self.assertIn("另一个经典原语", tail)
        self.assertNotIn("first :=", tail)


class CrossPageSentencePostprocessTests(unittest.TestCase):
    def test_cross_page_split_sentence_repair_and_running_header_prefix_removal(self):
        p1 = [block("p001b0001", 1, "In other words, the history appears sequential to each process, and", x0=130, y0=590, x1=486, y1=602)]
        repairs = {"p001b0001->p002b0001": {
            "translation": "换言之，对于每个进程，该历史看起来是顺序的，并且尊重操作的实时先后顺序。",
            "next_prefix_translation": "的操作。",
        }}

        p2_plain = [block("p002b0001", 2, "of operations. Equivalently, each operation appears to take effect instantaneously.", x0=130, y0=50, x1=486, y1=90)]
        repaired = pdf.postprocess_cross_page_sentence_splits(
            [(1, p1), (2, p2_plain)],
            {"p001b0001": "换言之，对于每个进程，该历史看起来是顺序的，并且", "p002b0001": "的操作。等价地，每个操作都表现为瞬时生效。"},
            boundary_repairs=repairs,
        )
        self.assertEqual(repaired["p001b0001"], "换言之，对于每个进程，该历史看起来是顺序的，并且尊重操作的实时先后顺序。")
        self.assertEqual(repaired["p002b0001"], "等价地，每个操作都表现为瞬时生效。")

        p2_hdr = [block("p002b0001", 2, "Wait-FreeSynchronization\nof operations. Equivalently, each operation appears instantaneously.", x0=130, y0=46, x1=486, y1=90)]
        selected = classify.mark_running_headers([(1, p1), (2, p2_hdr)], {2: [
            {"bbox": (330, 48, 430, 56), "text": "Wait-FreeSynchronization"},
            {"bbox": (130, 74, 486, 82), "text": "of operations. Equivalently, each operation appears instantaneously."},
        ]})
        repaired_hdr = pdf.postprocess_cross_page_sentence_splits(
            selected,
            {"p001b0001": "换言之，对于每个进程，该历史看起来是顺序的，并且", "p002b0001": "无等待同步\n的操作。等价地，每个操作都表现为瞬时生效。"},
            boundary_repairs=repairs,
        )
        self.assertEqual(repaired_hdr["p002b0001"], "无等待同步\n等价地，每个操作都表现为瞬时生效。")


class GlobalStyleTests(unittest.TestCase):
    def test_document_styles_are_monotonic_and_checked_per_role(self):
        styles = layout.DOCUMENT_STYLES
        self.assertGreater(styles["title"].font_size, styles["heading"].font_size)
        self.assertGreater(styles["heading"].font_size, styles["subheading"].font_size)
        self.assertGreater(styles["subheading"].font_size, styles["body"].font_size)
        self.assertGreater(styles["body"].font_size, styles["reference"].font_size)
        self.assertGreaterEqual(styles["reference"].font_size, styles["footer"].font_size)

        for cls, wrong, expected_msg in (
            ("title", "heading", "expected title"),
            ("heading", "body", "expected heading/subheading"),
            ("subheading", "body", "expected subheading"),
            ("body", "heading", "expected body"),
            ("reference", "body", "expected reference"),
            ("footer", "body", "expected footer"),
            ("page_number", "body", "expected footer"),
        ):
            with self.subTest(classification=cls):
                plan = render_plan.PageRenderPlan(
                    1,
                    items=[render_plan.RenderItem("translated_text", ["b"], (72, 96, 420, 116), text="文本",
                                                  font_size=styles[wrong].font_size, style_name=wrong,
                                                  fallback_reason="untranslated_fallback_original" if cls == "heading" else "")],
                    coverage=[render_plan.CoverageSource("b", cls)],
                )
                self.assertTrue(any(expected_msg in err for err in layout.validate_plan_style_policy(plan)))

    def test_translated_items_use_global_styles_and_allow_boundary_roundoff(self):
        blocks = [
            block("p001b0001", 1, "Wait-Free Synchronization", y0=60, y1=78),
            block("p001b0002", 1, "1. INTRODUCTION", y0=100, y1=112),
            block("p001b0003", 1, "This paper gives a wait-free implementation.", y0=130, y1=160),
        ]
        plan = pdf.build_page_render_plan(1, blocks, {"p001b0001": "无等待同步", "p001b0002": "1. 引言", "p001b0003": "本文给出了一个无等待实现。"}, (623, 801))
        items = {it.source_ids[0]: it for it in plan.items if it.kind == "translated_text"}
        self.assertEqual((items["p001b0001"].style_name, items["p001b0002"].style_name, items["p001b0003"].style_name), ("title", "heading", "body"))
        self.assertEqual(items["p001b0003"].font_size, layout.DOCUMENT_STYLES["body"].font_size)

        style = layout.TextStyle(9.2, 1.22, 2.0, min_line_height_factor=1.08, min_paragraph_spacing=0.0)
        lines = [["line"] for _ in range(7)]
        required = layout.text_height_for_lines(lines, 9.2, 1.08, 0.0)
        self.assertEqual(layout.fitted_text_spacing(lines, 9.2, required - 1e-12, style), (1.08, 2.0))


class BodyFlowLayoutTests(unittest.TestCase):
    def test_adjacent_body_merge_and_source_adapted_readable_font(self):
        overflow_blocks = [
            block("p013b0006", 13, "First body paragraph.", x0=120, y0=100, x1=480, y1=180),
            block("p013b0007", 13, "Second body paragraph.", x0=120, y0=182, x1=480, y1=220),
        ]
        plan = pdf.build_page_render_plan(13, overflow_blocks, {"p013b0006": "第一段正文。" * 8, "p013b0007": "第二段正文。" * 24}, (623, 801))
        body_items = [it for it in plan.items if it.kind == "translated_text" and it.style_name == "body"]
        self.assertEqual((len(body_items), body_items[0].source_ids), (1, ["p013b0006", "p013b0007"]))
        self.assertEqual(layout.validate_plan_text_fit(plan), [])

        adapted_blocks = [
            block("p043b0005", 43, "First body line.\nSecond body line.\nThird body line.\nFourth body line.\nFifth body line.", x0=72.0, y0=233.0, x1=540.0, y1=298.0),
            block("p043b0006", 43, "Sixth body line.\nSeventh body line.\nEighth body line.", x0=72.0, y0=300.0, x1=540.0, y1=339.0),
        ]
        plan2 = pdf.build_page_render_plan(43, adapted_blocks, {"p043b0005": "第一段正文。" * 6, "p043b0006": "第二段正文。" * 6}, (612.0, 792.0))
        b2 = [it for it in plan2.items if it.kind == "translated_text" and it.style_name == "body"]
        self.assertEqual((len(b2), b2[0].layout_role, b2[0].font_policy), (1, "body_flow", "source_adapted"))
        self.assertGreater(b2[0].font_size, layout.DOCUMENT_STYLES["body"].font_size)
        self.assertEqual(layout.validate_plan_style_policy(plan2), [])

    def test_body_flow_expansion_and_compact_font_fallback(self):
        blocks = [
            block("p014b0001", 14, "First body paragraph.", x0=120, y0=120, x1=480, y1=145),
            block("p014b0002", 14, "Second body paragraph.", x0=120, y0=147, x1=480, y1=170),
            block("p014b0003", 14, "Fig. 9. Later visual.", x0=120, y0=260, x1=480, y1=285, preserve_image=True),
        ]
        plan = pdf.build_page_render_plan(14, blocks, {"p014b0001": "第一段正文内容" * 16, "p014b0002": "第二段正文内容" * 16}, (623, 801))
        body = [it for it in plan.items if it.kind == "translated_text" and it.style_name == "body"][0]
        self.assertGreater(body.bbox[3] - body.bbox[1], 50.0)
        self.assertEqual(body.font_size, layout.DOCUMENT_STYLES["body"].font_size)
        self.assertEqual(layout.validate_plan_text_fit(plan), [])

        fitz = render_pdf.load_fitz()
        compact_plan = render_plan.PageRenderPlan(11, items=[
            render_plan.RenderItem("original_image_clip", ["above"], (43.4, 501.7, 442.9, 561.8)),
            render_plan.RenderItem("translated_text", ["p011b0024", "p011b0025"], (45.9, 563.8, 440.5, 600.3),
                                   text="相对于 ω 以均匀速率 λ 扩张。\n证明。考虑查询 q 的排序列表中的一对文档 d i 和 d j，使得根据 f Convex，d i 排在 d j 之前。将 f o ( q , d k ) 简写为 f ( k )。",
                                   font_size=layout.BODY_FONT_SIZE, style_name="body", fallback_reason="body_flow", layout_role="body_flow"),
            render_plan.RenderItem("original_image_clip", ["below"], (249.3, 600.3, 443.2, 652.4)),
        ], coverage=[render_plan.CoverageSource("p011b0024", "body"), render_plan.CoverageSource("p011b0025", "body")])
        self.assertTrue(layout.validate_plan_text_fit(compact_plan, fitz))
        pdf.normalize_vector_text_layout(compact_plan, (486.0, 720.0), fitz=fitz)
        self.assertEqual(layout.validate_plan_text_fit(compact_plan, fitz), [])
        self.assertEqual(layout.validate_plan_style_policy(compact_plan), [])
        item = next(it for it in compact_plan.items if it.kind == "translated_text")
        self.assertEqual((item.fallback_reason, item.layout_role, item.font_policy), ("body_flow_compact", "body_flow", "compact_body_flow"))

    def test_body_flow_rebalances_gaps_and_respects_subheading_barrier(self):
        fitz = render_pdf.load_fitz()
        rebal_blocks = [
            block("p017b0001", 17, "Fig. 8. Protected algorithm.", x0=135, y0=70, x1=500, y1=145, preserve_image=True),
            block("p017b0002", 17, "First proof paragraph.", x0=135, y0=160, x1=495, y1=360),
            block("p017b0003", 17, "Second proof paragraph.", x0=136, y0=420, x1=496, y1=642),
        ]
        plan = pdf.build_page_render_plan(17, rebal_blocks, {"p017b0002": "第一段证明正文。" * 18, "p017b0003": "第二段证明正文。" * 22}, (623, 801))
        body = [it for it in sorted(plan.items, key=lambda c: c.bbox[1]) if it.kind == "translated_text" and it.style_name == "body"]
        self.assertEqual(len(body), 2)
        for it in body:
            self.assertLessEqual((it.bbox[3] - it.bbox[1]) - layout.preferred_text_height_for_item(it, fitz), 7.0)
        self.assertLessEqual(body[1].bbox[1] - (body[0].bbox[1] + layout.preferred_text_height_for_item(body[0], fitz)), 19.0)

        sub_blocks = [
            block("p006b0002", 6, "Previous section body.", x0=135, y0=100, x1=495, y1=185),
            block("p006b0003", 6, "2.3 IMPLEMENTATIONS", x0=135, y0=320, x1=260, y1=335),
            block("p006b0004", 6, "Following section body.", x0=135, y0=360, x1=495, y1=450),
        ]
        plan2 = pdf.build_page_render_plan(6, sub_blocks, {"p006b0002": "上一节正文。" * 16, "p006b0003": "2.3 实现", "p006b0004": "下一节正文。" * 18}, (623, 801))
        flow = [it for it in sorted(plan2.items, key=lambda c: c.bbox[1]) if it.kind == "translated_text" and it.style_name in {"body", "subheading"}]
        self.assertLessEqual(flow[1].bbox[1] - (flow[0].bbox[1] + layout.preferred_text_height_for_item(flow[0], fitz)), 22.0)

        barrier_blocks = [
            block("p012b0001", 12, "Previous body.", x0=128, y0=470, x1=487, y1=490),
            block("p012b0002", 12, "3.3 Queues, Stacks, Lists, etc.", x0=128, y0=495, x1=265, y1=503),
            block("p012b0003", 12, "Following body.", x0=128, y0=506, x1=487, y1=532),
        ]
        plan3 = pdf.build_page_render_plan(12, barrier_blocks, {"p012b0001": "上一段正文。", "p012b0002": "3.3 队列、栈、列表等。", "p012b0003": "后续正文。" * 4}, (623, 801))
        b3 = [it for it in sorted(plan3.items, key=lambda c: c.bbox[1]) if it.kind == "translated_text" and it.style_name == "body"]
        sub = next(it for it in plan3.items if it.kind == "translated_text" and it.style_name == "subheading")
        self.assertEqual(len(b3), 2)
        self.assertLess(b3[0].bbox[1], sub.bbox[1])
        self.assertLess(sub.bbox[1], b3[1].bbox[1])


class CoverageValidationTests(unittest.TestCase):
    def test_coverage_validation_trivial_missing_skip_and_unknown(self):
        for text, needs in (("", False), ("127", False), ("• 12 •", False), ("https://example.com", False), ("1234", True), ("A source paragraph.", True)):
            with self.subTest(text=text):
                self.assertEqual(bool(render_plan.validate_plan_coverage(2, [block("p002b0001", 2, text)], render_plan.PageRenderPlan(2))), needs)

        blocks = [block("p002b0001", 2, "First paragraph."), block("p002b0002", 2, "Second paragraph.", y0=130, y1=150)]
        self.assertIn("p002b0002", "\n".join(render_plan.validate_plan_coverage(2, blocks, render_plan.PageRenderPlan(2, coverage=[render_plan.CoverageSource("p002b0001", "body")]))))

        pn_blocks = [block("p002b0001", 2, "127", y0=760, y1=770)]
        self.assertEqual(render_plan.validate_plan_coverage(2, pn_blocks, pdf.build_page_render_plan(2, pn_blocks, {}, (623, 801))), [])

        unk_plan = render_plan.PageRenderPlan(2, coverage=[render_plan.CoverageSource("p002b0001", "unknown", skipped=True)])
        self.assertTrue(any("illegal skip class unknown" in err for err in render_plan.validate_plan_coverage(2, [block("p002b0001", 2, "Meaningful content.")], unk_plan)))


class BBoxLineParserTests(unittest.TestCase):
    def test_ensure_assets_falls_back_to_pymupdf_and_parses_bbox_lines(self):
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
                job_paths["pages_dir"].mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (200, 120), "white").save(job_paths["pages_dir"] / "page-001.png")

                def fail_pdftotext(cmd, **kwargs):
                    if cmd[0] == "pdftotext":
                        raise RuntimeError("pdftotext crashed")
                    return pdf.run(cmd, **kwargs)

                with patch.object(pdf, "run", side_effect=fail_pdftotext):
                    bbox_path = pdf.ensure_assets(source_pdf, 72, job_paths)
                pages = pdf.parse_bbox(bbox_path)
            finally:
                pdf.set_work_dir(original_tmp)
        self.assertTrue(any("Fallback text" in b["text"] for b in pages[0]))

        html = '<html><body><doc><page width="623" height="801"><block xMin="131.4" yMin="234.6" xMax="184.5" yMax="244.6"><line xMin="131.4" yMin="234.6" xMax="184.5" yMax="244.6"><word xMin="131.4" yMin="234.6" xMax="184.5" yMax="244.6">REFERENCES</word></line></block></page></doc></body></html>'
        lines = pdf.parse_bbox_lines_from_text(html)
        self.assertEqual((len(lines), lines[0]["page"], lines[0]["text"], lines[0]["bbox"]), (1, 1, "REFERENCES", (131.4, 234.6, 184.5, 244.6)))


class QualityValidationTests(unittest.TestCase):
    def test_translation_quality_flags_body_image_and_untranslated_but_allows_references_and_metadata(self):
        body_block = [block("p018b0002", 18, "A normal body paragraph that should be translated.", y0=100, y1=160)]
        img_plan = render_plan.PageRenderPlan(
            18,
            items=[render_plan.RenderItem("original_image_clip", ["p018b0002"], (100, 100, 400, 160), fallback_reason="heading_overlap")],
            coverage=[render_plan.CoverageSource("p018b0002", "body")],
        )
        self.assertTrue(any("normal text block rendered as original image" in e for e in pdf.validate_plan_translation_quality(18, body_block, {"p018b0002": "应译正文。"}, img_plan)))

        untrans = {"p018b0002": "A normal body paragraph that should be translated."}
        untrans_plan = pdf.build_page_render_plan(18, body_block, untrans, (623, 801))
        self.assertEqual((untrans_plan.items[0].kind, untrans_plan.items[0].fallback_reason), ("original_selectable_text", "untranslated_fallback_original"))
        self.assertTrue(any("missing Chinese translation" in e for e in pdf.validate_plan_translation_quality(18, body_block, untrans, untrans_plan)))

        ref_blocks = [block("p025b0005", 25, "REFERENCES", y0=230, y1=245),
                      block("p025b0006", 25, "1. ANDERSON, J. H. The virtue of patience.", y0=250, y1=280)]
        self.assertEqual(pdf.validate_plan_translation_quality(25, ref_blocks, {}, pdf.build_page_render_plan(25, ref_blocks, {}, (623, 801))), [])

        for text in ("Timo Schick Jane Dwivedi-Yu Roberto Dessì Roberta Raileanu", "https://huggingface.co/Qwen\nhttps://github.com/QwenLM/Qwen3"):
            with self.subTest(meta=text[:20]):
                blk = [block("p001b0002", 1, text, x0=90, y0=150, x1=520, y1=190)]
                meta_plan = render_plan.PageRenderPlan(
                    1, items=[render_plan.RenderItem("original_selectable_text", ["p001b0002"], (90, 150, 520, 190), text=text, font_size=layout.BODY_FONT_SIZE, style_name="body", fallback_reason="untranslated_fallback_original")],
                    coverage=[render_plan.CoverageSource("p001b0002", "body")],
                )
                self.assertEqual(pdf.validate_plan_translation_quality(1, blk, {}, meta_plan), [])

        titlecase = [block("p002b0007", 2, "2.1. Group Relative Policy Optimization", x0=70, y0=686, x1=273, y1=697)]
        tc_plan = render_plan.PageRenderPlan(
            2, items=[render_plan.RenderItem("original_selectable_text", ["p002b0007"], (70, 686, 273, 697), text=titlecase[0]["text"], font_size=layout.DOCUMENT_STYLES["subheading"].font_size, style_name="subheading", fallback_reason="untranslated_fallback_original")],
            coverage=[render_plan.CoverageSource("p002b0007", "heading")],
        )
        self.assertEqual(pdf.validate_plan_translation_quality(2, titlecase, {"p002b0007": titlecase[0]["text"]}, tc_plan), [])

    def test_document_quality_keeps_reference_continuation_pages_untranslated(self):
        p10 = [block("p010b0012", 10, "References", x0=108, y0=597, x1=164, y1=608),
               block("p010b0013", 10, "[1] Jimmy Lei Ba, Jamie Ryan Kiros, and Geoffrey E Hinton. Layer normalization.", x0=113, y0=616, x1=504, y1=636)]
        p12 = [block("p012b0001", 12, "[25] Mitchell P Marcus et al. Building a large annotated corpus of english: The penn treebank.", x0=108, y0=75, x1=504, y1=95)]
        analyses = pdf.analyze_selected_pages([(10, p10), (12, p12)], (612, 792))
        plan = pdf.build_page_render_plan(12, p12, {}, (612, 792), source_analysis=analyses[12])
        self.assertEqual(plan.ledger[0].classification, "reference")
        self.assertEqual(pdf.validate_plan_translation_quality(12, p12, {}, plan), [])

    def test_validate_plan_quality_flags_dead_space_and_ownership_errors(self):
        plan = render_plan.PageRenderPlan(
            17,
            items=[
                render_plan.RenderItem("translated_text", ["p017b0002"], (135, 150, 495, 210), text="第一段证明正文。", font_size=layout.BODY_FONT_SIZE, style_name="body"),
                render_plan.RenderItem("translated_text", ["p017b0003"], (135, 430, 495, 490), text="第二段证明正文。", font_size=layout.BODY_FONT_SIZE, style_name="body"),
            ],
            coverage=[render_plan.CoverageSource("p017b0002", "body"), render_plan.CoverageSource("p017b0003", "body")],
            ownership_validation=ownership.OwnershipValidationResult(issues=[
                ownership.OwnershipIssue("missing_owner", "error", 17, "source block p017b0001 has no ownership component", source_ids=["p017b0001"]),
                ownership.OwnershipIssue("conservative_split", "warning", 17, "split ownership is conservative", source_ids=["p017b0002"]),
            ]),
        )
        errors = pdf.validate_plan_quality(17, [], {}, plan)
        self.assertTrue(any("body flow gap" in e for e in errors), errors)
        self.assertIn("source block p017b0001 has no ownership component", errors)
        self.assertNotIn("split ownership is conservative", errors)


class RenderPlanSerializationTests(unittest.TestCase):
    def sample_plan(self):
        return render_plan.PageRenderPlan(
            7,
            items=[
                render_plan.RenderItem("translated_text", ["p007b0002"], (100.0, 120.25, 360.5, 168.75), text="稳定的中文正文。", font_size=9.5, style_name="body", color=(0.1, 0.2, 0.3)),
                render_plan.RenderItem("original_image_clip", ["p007b0003", "p007b0004"], (90, 190, 380, 260), fallback_reason="visual_region"),
            ],
            coverage=[render_plan.CoverageSource("p007b0002", "body"), render_plan.CoverageSource("p007b0003", "figure_region")],
        )

    def test_serialized_ledger_determinism_and_diagnostic_fields(self):
        blocks = [
            block("p042b0001", 42, "This body paragraph should be represented as translated text.", x0=78, y0=80, x1=520, y1=126),
            block("p042b0002", 42, "Fig. 2. Protected diagram with nodes and arrows.", x0=110, y0=180, x1=420, y1=245, preserve_image=True),
        ]
        built = pdf.build_page_render_plan(42, blocks, {"p042b0001": "这段正文应当作为译文文本呈现。"}, (612, 792))
        built_json = render_plan.render_plan_to_json(built)
        ledger = {e["block_id"]: e for e in built_json["coverage_ledger"]}
        self.assertEqual((ledger["p042b0001"]["render_kind"], ledger["p042b0001"]["component_kind"]), ("translated_text", "translated_text"))
        self.assertEqual((ledger["p042b0002"]["render_kind"], ledger["p042b0002"]["component_kind"]), ("original_image_clip", "visual"))
        self.assertEqual((len(built_json["components"]), len(built_json["ownership_ledger"]), built_json["ownership_validation"]), (2, 2, {"ok": True, "issues": []}))

        sample = self.sample_plan()
        d1 = render_plan.render_plan_json_dumps(sample, validation_results={"warnings": ["check"], "errors": []})
        d2 = render_plan.render_plan_json_dumps(sample, validation_results={"errors": [], "warnings": ["check"]})
        self.assertEqual(d1, d2)
        parsed = json.loads(d1)
        self.assertEqual(parsed["render_items"][0]["font_policy"], "document")
        self.assertEqual(parsed["protected_regions"], [{"bbox": [90.0, 190.0, 380.0, 260.0]}])

    def test_write_vector_pdf_writes_deterministic_plan_artifact(self):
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
            expected = pdf.build_page_render_plan(1, blocks, translations, (200, 200))
            expected.output_page_num = 1
            expected_json = render_plan.render_plan_json_dumps(expected, validation_results={
                "ownership": ownership.ownership_validation_to_json(expected.ownership_validation),
                "coverage_errors": [], "text_content_errors": [], "layout_errors": [],
                "text_overlap_errors": [], "style_policy_errors": [], "text_fit_errors": [],
            })
            self.assertEqual(artifacts[0], expected_json)
            self.assertEqual(artifacts[0], artifacts[1])

    def test_failed_vector_pdf_records_validation_categories_and_preserves_error_on_write_failure(self):
        fitz = render_pdf.load_fitz()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source_pdf = root / "source.pdf"
            with fitz.open() as doc:
                doc.new_page(width=100, height=100)
                doc.save(source_pdf)
            blocks = [block("p001b0001", 1, "A complete source paragraph.", x0=10, y0=10, x1=90, y1=80)]
            translations = {"p001b0001": "完整的中文正文。"}
            plan = pdf.build_page_render_plan(1, blocks, translations, (100, 100))
            plan.coverage.append(render_plan.CoverageSource("missing", "body"))
            blocks.append(block("missing", 1, "Another source paragraph."))
            plan.coverage[0].classification = "heading"
            plan.items[0].bbox = (110, 10, 130, 12)
            plan.items[0].style_name = "body"
            with patch.object(pdf, "_arranged_page_plan", return_value=plan), patch.object(pdf, "normalize_vector_text_layout"):
                with self.assertRaises(RuntimeError):
                    pdf.write_vector_pdf(source_pdf, root / "out.pdf", [(1, blocks)], translations, 72, job_paths={"plans_dir": root / "plans"})
            checks = json.loads((root / "plans/page-001.render-plan.json").read_text())["validation_results"]
            for cat in ("coverage_errors", "layout_errors", "style_policy_errors", "text_fit_errors"):
                self.assertTrue(checks[cat], cat)
            self.assertFalse((root / "out.pdf").exists())

            blocker = root / "plans-blocker"
            blocker.write_text("not a directory", encoding="utf-8")
            short = [block("p001b0001", 1, "A short source line.", x0=10, y0=10, x1=40, y1=20)]
            with self.assertRaisesRegex(RuntimeError, "needs .* height"):
                pdf.write_vector_pdf(source_pdf, root / "out2.pdf", [(1, short)], {"p001b0001": "很长的译文无法放入。" * 10}, 72, job_paths={"plans_dir": blocker})


if __name__ == "__main__":
    unittest.main()
