import json
from pathlib import Path
import unittest

import classify
import geometry
import pipeline as pdf
import regions


def block(block_id, page, text, x0=100, y0=100, x1=400, y1=120, preserve_image=False):
    data = {
        "id": block_id, "page": page,
        "block_index": int(block_id[-4:]) if block_id[-4:].isdigit() else 1,
        "xMin": x0, "yMin": y0, "xMax": x1, "yMax": y1, "text": text,
    }
    if preserve_image:
        data["preserve_image"] = True
    return data


class GeometryTests(unittest.TestCase):
    def test_intersection_requires_positive_area_in_both_dimensions(self):
        cases = [
            ((0, 0, 10, 10), (5, 4, 12, 8), (5, 4, 10, 8), 20),
            ((0, 0, 10, 10), (2, 3, 4, 7), (2, 3, 4, 7), 8),
            ((0, 0, 10, 10), (0, 0, 10, 10), (0, 0, 10, 10), 100),
            ((0, 0, 10, 10), (11, 2, 12, 8), None, 0),
            ((0, 0, 10, 10), (2, 11, 8, 12), None, 0),
            ((0, 0, 10, 10), (10, 2, 12, 8), None, 0),
            ((0, 0, 10, 10), (10, 10, 12, 12), None, 0),
            ((0, 0, 0, 10), (-1, 2, 1, 8), None, 0),
            ((4, 4, 2, 2), (0, 0, 10, 10), None, 0),
            ((-2.5, -1.5, 1.5, 2.5), (-0.5, 0.5, 3, 4), (-0.5, 0.5, 1.5, 2.5), 4),
        ]
        for left, right, intersection, area in cases:
            for a, b in ((left, right), (right, left)):
                with self.subTest(left=a, right=b):
                    self.assertEqual(geometry.bbox_intersection(a, b), intersection)
                    self.assertEqual(geometry.bbox_intersects(a, b), intersection is not None)
                    self.assertEqual(geometry.bbox_overlap_area(a, b), area)


class RegionExtractionModuleTests(unittest.TestCase):
    def test_build_visual_regions_preserves_pseudocode_and_excludes_following_prose(self):
        blocks = [
            block("p301b0001", 301, "1: procedure Enq(x)", x0=100, y0=100, x1=245, y1=114),
            block("p301b0002", 301, "2: if tail = null then", x0=100, y0=116, x1=270, y1=130),
            block("p301b0003", 301, "3: return false", x0=100, y0=132, x1=230, y1=146),
            block("p301b0004", 301, "The paragraph after the pseudocode should not be part of the visual region.", x0=100, y0=178, x1=480, y1=214),
        ]
        self.assertEqual(regions.build_visual_regions(blocks), [{
            "source_ids": ["p301b0001", "p301b0002", "p301b0003"],
            "bbox": (100, 100, 270, 146),
            "has_code_seed": True, "has_caption_seed": False, "has_row_cell_seed": False,
        }])

    def test_cap_visual_bbox_bounds_vertical_and_side_intrusion(self):
        vert_blocks = [
            block("p401b0001", 401, "The paragraph before the display.", x0=90, y0=100, x1=500, y1=118),
            block("p401b0002", 401, "x := y + z", x0=120, y0=130, x1=220, y1=144),
            block("p401b0003", 401, "The following paragraph remains translated.", x0=90, y0=152, x1=500, y1=174),
        ]
        capped = regions.cap_visual_bbox(
            (112.0, 126.0, 230.0, 148.0), (104.0, 92.0, 238.0, 166.0),
            vert_blocks, {"p401b0001": "body", "p401b0002": "formula_region", "p401b0003": "body"},
            {"p401b0002"}, (600.0, 800.0),
        )
        self.assertGreaterEqual(capped[1], 118.0)
        self.assertLessEqual(capped[3], 152.0 - regions.TEXT_PROTECTED_GAP_PT)

        side_blocks = [
            block("p016b0012", 16, "MNLI Dev Accuracy", x0=75.6, y0=596.9, x1=81.8, y1=656.3),
            block("p016b0038", 16, "The results are presented in Table 8. In the table, MASK replaces the token.", x0=307.276, y0=360.528, x1=525.545, y1=641.264),
        ]
        side_capped = regions.cap_visual_bbox(
            (70.48, 564.319, 290.271, 763.124), (70.48, 564.319, 312.094, 763.124),
            side_blocks, {"p016b0012": "figure_region", "p016b0038": "body"},
            {"p016b0012"}, (623.0, 801.0),
        )
        self.assertLess(side_capped[2], side_blocks[1]["xMin"])

    def test_first_page_titles_authors_and_doi_metadata_are_not_visual_regions(self):
        cases = [
            ("diagram_ignores_distant_title", [
                block("p001b0001", 1, "Chain-of-Thought Prompting Elicits Reasoning\nin Large Language Models", x0=132, y0=101, x1=480, y1=137),
                block("p001b0002", 1, "Jason Wei", x0=152, y0=182, x1=195, y1=191),
                block("p001b0005", 1, "Standard Prompting", x0=172, y0=455, x1=257, y1=466),
                block("p001b0006", 1, "Chain-of-Thought Prompting", x0=346, y0=455, x1=467, y1=466),
                block("p001b0007", 1, "Model Input", x0=137, y0=469, x1=172, y1=477),
                block("p001b0010", 1, "Figure 1: Chain-of-thought prompting enables reasoning.", x0=108, y0=651, x1=506, y1=671),
            ], {"p001b0005", "p001b0006", "p001b0007"}, {"p001b0001", "p001b0002"}),
            ("journal_header_and_authors", [
                block("p001b0001", 1, "Front. Comput. Sci., 2025, 0(0): 1-42", x0=48.2, y0=32.0, x1=215.1, y1=41.8),
                block("p001b0002", 1, "https://doi.org/10.1007/s11704-024-40231-1", x0=48.2, y0=48.4, x1=242.4, y1=58.2),
                block("p001b0004", 1, "A Survey on Large Language Model based Autonomous\nAgents", x0=51.0, y0=124.3, x1=543.6, y1=172.5),
                block("p001b0005", 1, "Lei Wang, Chen Ma * , Xueyang Feng * , Zeyu Zhang", x0=59.0, y0=211.2, x1=538.2, y1=266.9),
                block("p001b0006", 1, "Gaoling School of Artificial Intelligence, Renmin University, China", x0=71.6, y0=284.6, x1=523.8, y1=295.3),
            ], set(), {"p001b0004", "p001b0005", "p001b0006"}),
            ("nature_doi_above_body", [
                block("p001b0001", 1, "Article", x0=39.7, y0=24.8, x1=85.7, y1=42.5),
                block("p001b0002", 1, "Detecting hallucinations in large language\nmodels using semantic entropy", x0=39.7, y0=44.3, x1=533.7, y1=104.7),
                block("p001b0003", 1, "https://doi.org/10.1038/s41586-024-07421-0", x0=39.7, y0=143.3, x1=202.4, y1=154.3),
            ], set(), {"p001b0001", "p001b0002", "p001b0003"}),
        ]
        for label, blocks, must_visual, must_not_visual in cases:
            with self.subTest(case=label):
                vids = {sid for r in regions.build_visual_regions(blocks) for sid in r["source_ids"]}
                self.assertTrue(must_visual <= vids)
                self.assertFalse(must_not_visual & vids)

    def test_citation_prose_below_figure_caption_is_translatable_body(self):
        blocks = [
            block("p001b0008", 1, "Agent: AppWorld", x0=156.4, y0=524.5, x1=223.8, y1=538.7),
            block("p001b0011", 1, "Accuracy (%)", x0=116.6, y0=558.6, x1=128.9, y1=601.7),
            block("p001b0014", 1, "Figure 1: Overall Performance Results. ACE outperforms baselines across agent tasks.", x0=108.0, y0=652.7, x1=504.0, y1=672.7),
            block("p001b0015", 1, "Modern AI applications based on large language models (LLMs), such as LLM agents (Yao et al.,\n2023; Yang et al., 2024) and compound AI systems (Zaharia et al., 2024), increasingly depend on\ncontext adaptation. Instead of modifying model weights, context adaptation improves performance\nafter model training by incorporating clarified instructions, structured reasoning steps, or domain-", x0=108.0, y0=690.2, x1=504.0, y1=732.0),
        ]
        vregs = regions.build_visual_regions(blocks)
        vids = {sid for r in vregs for sid in r["source_ids"]}
        ownership_result = pdf.build_translation_page_components(1, blocks, page_size=(612.0, 792.0))
        self.assertIn("p001b0014", vids)
        self.assertNotIn("p001b0015", vids)
        self.assertEqual(classify.classify_blocks(blocks, vregs)["p001b0015"], "body")
        self.assertIn("p001b0015", ownership_result.translatable_ids)

    def test_caption_regions_expand_to_labels_tables_and_axes_above(self):
        cases = [
            ("decimal_numeric_table", [
                block("p009b0021", 9, "3 768 12\n6 768 3\n12 768 12", x0=86.5, y0=638.5, x1=137.6, y1=696.4),
                block("p009b0027", 9, "5.84\n5.24\n3.99", x0=152.7, y0=638.5, x1=168.5, y1=696.4),
                block("p009b0031", 9, "Table 6: Ablation over BERT model size.", x0=72.0, y0=716.7, x1=290.3, y1=761.6),
            ], {"p009b0027", "p009b0031"}, set()),
            ("dash_placeholder_table", [
                block("p778b0001", 778, "Table 7: Evaluation results.", x0=307.3, y0=237.0, x1=525.5, y1=281.7),
                block("p778b0002", 778, "Feature-based\nEmbeddings\nLast Hidden", x0=317.0, y0=153.8, x1=449.8, y1=221.6),
                block("p778b0003", 778, "91.0\n95.6\n94.9", x0=461.7, y0=163.8, x1=477.4, y1=221.6),
                block("p778b0004", 778, "-\n-\n-", x0=501.1, y0=163.8, x1=504.0, y1=221.6),
            ], {"p778b0001", "p778b0004"}, set()),
            ("small_diagram_group", [
                block("p902b0001", 902, "Encoder", x0=130, y0=210, x1=178, y1=226),
                block("p902b0002", 902, "Attention", x0=238, y0=184, x1=298, y1=200),
                block("p902b0003", 902, "Decoder", x0=360, y0=210, x1=409, y1=226),
                block("p902b0004", 902, "Figure 2: A compact model diagram.", x0=108, y0=420, x1=504, y1=444),
            ], {"p902b0001", "p902b0002", "p902b0003"}, set()),
            ("embedding_diagram_and_prose", [
                block("p005b0001", 5, "Input", x0=117.3, y0=68.5, x1=132.3, y1=74.8),
                block("p005b0002", 5, "[CLS]", x0=178.0, y0=71.1, x1=190.1, y1=75.6),
                block("p005b0005", 5, "Token\nEmbeddings", x0=117.3, y0=90.9, x1=154.8, y1=105.2),
                block("p005b0006", 5, "E [CLS]", x0=176.5, y0=95.1, x1=192.2, y1=103.5),
                block("p005b0010", 5, "Position\nEmbeddings", x0=117.3, y0=151.5, x1=154.8, y1=165.8),
                block("p005b0012", 5, "Figure 2: BERT input representation.", x0=72.0, y0=185.3, x1=525.5, y1=206.1),
                block("p005b0013", 5, "The NSP task is closely related to representation-learning objectives.", x0=72.0, y0=231.0, x1=290.3, y1=308.5),
            ], {"p005b0001", "p005b0005", "p005b0010", "p005b0012"}, {"p005b0013"}),
            ("table_headers_above_and_heading_below", [
                block("p008b0001", 8, "Dev Set\nMNLI-m QNLI MRPC", x0=135.8, y0=67.6, x1=292.1, y1=95.6),
                block("p008b0002", 8, "Tasks", x0=72.0, y0=77.6, x1=92.2, y1=85.6),
                block("p008b0003", 8, "BERT BASE\nNo NSP", x0=72.0, y0=103.0, x1=129.2, y1=140.9),
                block("p008b0004", 8, "84.4\n83.9", x0=144.3, y0=103.0, x1=160.0, y1=140.9),
                block("p008b0006", 8, "Table 5: Ablation over pre-training tasks.", x0=72.0, y0=156.3, x1=290.3, y1=236.9),
                block("p008b0007", 8, "5.1", x0=72.0, y0=290.9, x1=85.6, y1=300.7),
                block("p008b0008", 8, "Effect of Pre-training Tasks", x0=96.5, y0=290.9, x1=225.3, y1=300.7),
            ], {"p008b0001", "p008b0002", "p008b0003", "p008b0004", "p008b0006"}, {"p008b0007", "p008b0008"}),
            ("axis_labels_above_caption", [
                block("p016b0001", 16, "In Section 3.1, we mention BERT uses a mixed masking strategy.", x0=72.0, y0=473.7, x1=290.3, y1=551.2),
                block("p016b0002", 16, "MNLI Dev Accuracy", x0=75.6, y0=596.9, x1=81.8, y1=656.3),
                block("p016b0003", 16, "84", x0=86.8, y0=580.8, x1=94.8, y1=587.0),
                block("p016b0009", 16, "200", x0=125.1, y0=684.1, x1=137.1, y1=690.3),
                block("p016b0011", 16, "Pre-training Steps (Thousands)", x0=136.5, y0=695.3, x1=223.2, y1=701.5),
                block("p016b0012", 16, "Figure 5: Ablation over training steps.", x0=72.0, y0=716.8, x1=290.3, y1=761.5),
            ], {"p016b0002", "p016b0003", "p016b0009", "p016b0011", "p016b0012"}, {"p016b0001"}),
        ]
        for label, blocks, must_visual, must_not in cases:
            with self.subTest(case=label):
                vids = {sid for r in regions.build_visual_regions(blocks) for sid in r["source_ids"]}
                self.assertTrue(must_visual <= vids, (must_visual, vids))
                self.assertFalse(must_not & vids)

    def test_bert_page9_tables_stay_separate_and_exclude_adjacent_column(self):
        fixture = Path(__file__).resolve().parent / "fixtures/pdf_render/source_pages/bert/page-009.json"
        blocks = json.loads(fixture.read_text(encoding="utf-8"))["blocks"]
        vregs = regions.build_visual_regions(blocks)
        classes = classify.classify_blocks(blocks, vregs)
        ownership_regions = pdf.final_visual_ownership_regions(blocks, classes, vregs, page_size=(623, 801), page_num=9)
        vids = {sid for r in ownership_regions for sid in r["source_ids"]}
        self.assertFalse({"p009b0002", "p009b0003", "p009b0032"} & vids)
        self.assertFalse(any({"p009b0023", "p009b0031"} <= set(r["source_ids"]) for r in ownership_regions))

    def test_nontranslated_coverage_equation_label_and_prose_boundaries(self):
        small_label = block("p501b0001", 501, "Δ", x0=120, y0=120, x1=130, y1=132)
        large_prose = block("p501b0002", 501, "This paper presents a wait-free implementation for concurrent objects. " * 6, x0=90, y0=150, x1=500, y1=230)
        self.assertEqual(
            regions.nontranslated_blocks_covered_by_visual_region([small_label, large_prose], {"p501b0001": "unknown", "p501b0002": "body"}, (100, 100, 510, 240), set()),
            {"p501b0001"},
        )

        eq_blocks = [block("p001b0001", 1, "x_i = y_i + z_i", x0=100, y0=100, x1=260, y1=120),
                     block("p001b0002", 1, "(1)", x0=275, y0=102, x1=295, y1=118)]
        vids = {sid for r in regions.build_visual_regions(eq_blocks) for sid in r["source_ids"]}
        self.assertEqual(("p001b0001" in vids, "p001b0002" in vids), (True, False))

        samples = [
            "50% of the benchmarks run faster on the new hardware.",
            "95% confidence intervals are shown across all five runs.",
            "The runtime loads libc.so.6 dynamically during startup.",
            "Proof: The bound follows from induction.",
        ]
        prose_blocks = [block(f"p001b{i:04d}", 1, text, x0=72, y0=100 + i * 30, x1=520, y1=120 + i * 30) for i, text in enumerate(samples, 1)]
        self.assertEqual(regions.build_visual_regions(prose_blocks), [])


if __name__ == "__main__":
    unittest.main()
