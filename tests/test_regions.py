import json
from pathlib import Path
import unittest

import pipeline as pdf
import regions
import render_plan


def block(block_id, page, text, x0=100, y0=100, x1=400, y1=120, preserve_image=False):
    data = {"id": block_id, "page": page, "block_index": int(block_id[-4:]) if block_id[-4:].isdigit() else 1,
            "xMin": x0, "yMin": y0, "xMax": x1, "yMax": y1, "text": text}
    if preserve_image:
        data["preserve_image"] = True
    return data


class GeometryAndRegionTests(unittest.TestCase):
    def test_intersection_requires_positive_area(self):
        self.assertEqual(render_plan.bbox_intersection((0, 0, 10, 10), (5, 4, 12, 8)), (5, 4, 10, 8))
        self.assertEqual(render_plan.bbox_overlap_area((0, 0, 10, 10), (5, 4, 12, 8)), 20)
        for other in ((10, 2, 12, 8), (11, 2, 12, 8), (4, 4, 2, 2)):
            self.assertIsNone(render_plan.bbox_intersection((0, 0, 10, 10), other))

    def test_cap_visual_bbox_bounds_vertical_and_side_intrusion(self):
        vert_blocks = [
            block("p401b0001", 401, "The paragraph before the display.", x0=90, y0=100, x1=500, y1=118),
            block("p401b0002", 401, "x := y + z", x0=120, y0=130, x1=220, y1=144),
            block("p401b0003", 401, "The following paragraph remains translated.", x0=90, y0=152, x1=500, y1=174),
        ]
        capped = regions.cap_visual_bbox((112.0, 126.0, 230.0, 148.0), (104.0, 92.0, 238.0, 166.0),
                                         vert_blocks, {"p401b0001": "body", "p401b0002": "formula_region", "p401b0003": "body"}, {"p401b0002"}, (600.0, 800.0))
        self.assertGreaterEqual(capped[1], 118.0)
        self.assertLessEqual(capped[3], 152.0 - render_plan.TEXT_PROTECTED_GAP_PT)

        side_blocks = [
            block("p016b0012", 16, "MNLI Dev Accuracy", x0=75.6, y0=596.9, x1=81.8, y1=656.3),
            block("p016b0038", 16, "The results are presented in Table 8. In the table, MASK replaces the token.", x0=307.3, y0=360.5, x1=525.5, y1=641.3),
        ]
        side_capped = regions.cap_visual_bbox((70.5, 564.3, 290.3, 763.1), (70.5, 564.3, 312.1, 763.1),
                                              side_blocks, {"p016b0012": "figure_region", "p016b0038": "body"}, {"p016b0012"}, (623.0, 801.0))
        self.assertLess(side_capped[2], side_blocks[1]["xMin"])

    def test_first_page_titles_authors_and_prose_below_captions_are_not_visual(self):
        blocks = [
            block("p001b0001", 1, "Chain-of-Thought Prompting Elicits Reasoning\nin Large Language Models", x0=132, y0=101, x1=480, y1=137),
            block("p001b0002", 1, "Jason Wei", x0=152, y0=182, x1=195, y1=191),
            block("p001b0005", 1, "Standard Prompting", x0=172, y0=455, x1=257, y1=466),
            block("p001b0006", 1, "Chain-of-Thought Prompting", x0=346, y0=455, x1=467, y1=466),
            block("p001b0007", 1, "Model Input", x0=137, y0=469, x1=172, y1=477),
            block("p001b0010", 1, "Figure 1: Chain-of-thought prompting enables reasoning.", x0=108, y0=651, x1=506, y1=671),
            block("p001b0015", 1, "Modern AI applications based on large language models (LLMs) increasingly depend on context adaptation.", x0=108, y0=690, x1=504, y1=732),
        ]
        vregs = regions.build_visual_regions(blocks)
        vids = {s for r in vregs for s in r["source_ids"]}
        self.assertTrue({"p001b0005", "p001b0006", "p001b0007", "p001b0010"} <= vids)
        self.assertFalse({"p001b0001", "p001b0002", "p001b0015"} & vids)
        self.assertIn("p001b0015", pdf.analyze_page_source(1, blocks, page_size=(612.0, 792.0)).translatable_ids)

    def test_bert_page9_tables_stay_separate_and_exclude_adjacent_column(self):
        blocks = json.loads((Path(__file__).resolve().parent / "fixtures/pdf_render/source_pages/bert/page-009.json").read_text(encoding="utf-8"))["blocks"]
        analysis = pdf.analyze_page_source(9, blocks, page_size=(623, 801))
        vids = {s for r in analysis.visual_regions for s in r["source_ids"]}
        self.assertFalse({"p009b0002", "p009b0003", "p009b0032"} & vids)
        self.assertFalse(any({"p009b0023", "p009b0031"} <= set(r["source_ids"]) for r in analysis.visual_regions))

    def test_prose_and_equation_labels_are_not_swallowed_as_visual_regions(self):
        eq_blocks = [block("p001b0001", 1, "x_i = y_i + z_i", x0=100, y0=100, x1=260, y1=120),
                     block("p001b0002", 1, "(1)", x0=275, y0=102, x1=295, y1=118)]
        vids = {s for r in regions.build_visual_regions(eq_blocks) for s in r["source_ids"]}
        self.assertEqual(("p001b0001" in vids, "p001b0002" in vids), (True, False))

        prose_blocks = [block(f"p001b{i:04d}", 1, t, x0=72, y0=100 + i * 30, x1=520, y1=120 + i * 30) for i, t in enumerate((
            "50% of the benchmarks run faster on the new hardware.",
            "The runtime loads libc.so.6 dynamically during startup.",
            "Proof: The bound follows from induction.",
        ), 1)]
        self.assertEqual(regions.build_visual_regions(prose_blocks), [])

        diagram_blocks = [
            block("p002b0001", 2, "Add and Norm", x0=120, y0=120, x1=200, y1=136),
            block("p002b0002", 2, "Mask for Head", x0=230, y0=120, x1=310, y1=136),
            block("p002b0003", 2, "Input from Encoder", x0=330, y0=120, x1=430, y1=136),
            block("p002b0004", 2, "Figure 1: System architecture.", x0=110, y0=200, x1=440, y1=220),
        ]
        dvids = {s for r in regions.build_visual_regions(diagram_blocks) for s in r["source_ids"]}
        self.assertTrue({"p002b0001", "p002b0002", "p002b0003", "p002b0004"} <= dvids)

    def test_merge_visual_regions_combines_adjacent_clusters(self):
        merged = regions.merge_visual_regions([
            {"source_ids": ["a"], "bbox": (72, 100, 300, 120)},
            {"source_ids": ["b"], "bbox": (72, 128, 320, 145)},
            {"source_ids": ["c"], "bbox": (72, 200, 300, 220)},
        ])
        self.assertEqual([r["source_ids"] for r in merged], [["a", "b"], ["c"]])

    def test_code_regions_keep_their_sources_when_neighboring_text_separates_them(self):
        blocks = [
            block("p002b0001", 2, "The surrounding paragraph is ordinary prose.", x0=80, y0=80, x1=230, y1=99),
            block("p002b0002", 2, "value = build()\nfor item in values:\n    return item", x0=90, y0=102, x1=250, y1=166),
            block("p002b0003", 2, "Column Header", x0=315, y0=80, x1=408, y1=89),
            block("p002b0004", 2, "This text belongs to the adjacent column.", x0=306, y0=96, x1=489, y1=172),
            block("p002b0005", 2, "next = step()\nfor action in items:\n    return action", x0=90, y0=168, x1=288, y1=239),
        ]
        analysis = pdf.analyze_page_source(2, blocks, page_size=(612, 792))
        by_id = {b["id"]: b for b in blocks}
        for sid in ("p002b0002", "p002b0005"):
            with self.subTest(source=sid):
                self.assertTrue(any(sid in r["source_ids"] and
                                    render_plan.bbox_intersection(render_plan.block_bbox(by_id[sid]), r["bbox"]) == render_plan.block_bbox(by_id[sid])
                                    for r in analysis.visual_regions))
        self.assertIn("p002b0004", analysis.translatable_ids)

    def test_code_region_does_not_absorb_a_distant_column_header(self):
        blocks = [
            block("p003b0001", 3, "Dimension\nFramework A\nFramework B", x0=105, y0=99, x1=406, y1=109),
            block("p003b0002", 3, "This is an ordinary row of explanatory prose.", x0=99, y0=116, x1=537, y1=136),
            block("p003b0003", 3, "runner = load()\nfor task in tasks:\n    return task", x0=366, y0=203, x1=537, y1=234),
        ]
        analysis = pdf.analyze_page_source(3, blocks, page_size=(612, 792))
        code = render_plan.block_bbox(blocks[2])
        self.assertTrue(any("p003b0003" in r["source_ids"] and render_plan.bbox_intersection(code, r["bbox"]) == code
                            for r in analysis.visual_regions))
        self.assertIn("p003b0002", analysis.translatable_ids)

    def test_vector_diagram_table_background_card_and_rotated_stamp(self):
        # Composite vector diagram + native icon + separate caption below.
        fig_blocks = [
            block("p005b0001", 5, "Agent Loop", x0=240, y0=110, x1=310, y1=140),
            block("p005b0002", 5, "Tools", x0=360, y0=110, x1=410, y1=140),
            block("p005b0003", 5, "Figure 1 High-level system structure of the tool.", x0=70, y0=222, x1=540, y1=248),
            block("p005b0004", 5, "This body paragraph explains the architecture below the figure.", x0=70, y0=270, x1=540, y1=320),
        ]
        fig_blocks[2].update({"font_size": 9.0, "lead_bold": True})
        fig_blocks[3].update({"font_size": 10.0})
        fig_drawings = [
            {"bbox": (100.0, 64.0, 510.0, 212.0), "kind": "shape", "fill": None, "stroke": (0.5, 0.5, 0.5), "width": 1.0},
            {"bbox": (235.0, 100.0, 315.0, 150.0), "kind": "shape", "fill": (0.95, 0.95, 0.95), "stroke": (0.2, 0.2, 0.2), "width": 1.0},
            {"bbox": (355.0, 100.0, 415.0, 150.0), "kind": "shape", "fill": (0.95, 0.95, 0.95), "stroke": (0.2, 0.2, 0.2), "width": 1.0},
        ]
        fig_images = [(390.0, 115.0, 410.0, 135.0)]
        fig_analysis = pdf.analyze_page_source(5, fig_blocks, page_size=(612, 792), drawings=fig_drawings, image_boxes=fig_images)
        fig_vids = {s for r in fig_analysis.visual_regions for s in r["source_ids"]}
        self.assertTrue({"p005b0001", "p005b0002"} <= fig_vids)
        self.assertNotIn("p005b0003", fig_vids)
        self.assertIn("p005b0003", fig_analysis.translatable_ids)
        self.assertEqual(fig_analysis.classes["p005b0003"], "caption")
        self.assertIn("p005b0004", fig_analysis.translatable_ids)

        # Booktabs horizontal rules table + separate caption above.
        tbl_blocks = [
            block("p004b0001", 4, "Table 1 Design principles and design-space questions.", x0=70, y0=63, x1=540, y1=84),
            block("p004b0002", 4, "Principle", x0=72, y0=99, x1=150, y1=109),
            block("p004b0003", 4, "Deny-first with escalation", x0=72, y0=118, x1=220, y1=138),
            block("p004b0004", 4, "Should unrecognized actions be blocked or escalated?", x0=260, y0=118, x1=530, y1=138),
            block("p004b0005", 4, "Body prose starts below the table rule.", x0=70, y0=220, x1=540, y1=260),
        ]
        tbl_blocks[0].update({"font_size": 9.0, "lead_bold": True})
        tbl_drawings = [
            {"bbox": (70.0, 96.0, 541.0, 96.8), "kind": "hrule", "fill": None, "stroke": (0, 0, 0), "width": 0.8},
            {"bbox": (70.0, 112.0, 541.0, 112.5), "kind": "hrule", "fill": None, "stroke": (0, 0, 0), "width": 0.5},
            {"bbox": (70.0, 195.0, 541.0, 195.8), "kind": "hrule", "fill": None, "stroke": (0, 0, 0), "width": 0.8},
        ]
        tbl_analysis = pdf.analyze_page_source(4, tbl_blocks, page_size=(612, 792), drawings=tbl_drawings)
        tbl_vids = {s for r in tbl_analysis.visual_regions for s in r["source_ids"]}
        self.assertTrue({"p004b0002", "p004b0003", "p004b0004"} <= tbl_vids)
        self.assertIn("p004b0001", tbl_analysis.translatable_ids)
        self.assertIn("p004b0005", tbl_analysis.translatable_ids)

        # Page 1 shaded abstract background card + rotated arXiv margin stamp.
        p1_blocks = [
            block("p001b0001", 1, "Dive into Claude Code: Agent Systems", x0=88, y0=77, x1=524, y1=120),
            block("p001b0002", 1, "This paper describes a comprehensive architecture for agentic coding systems. " * 4, x0=88, y0=180, x1=524, y1=360),
            block("p001b0003", 1, "arXiv:2604.14228v1 [cs.SE] 14 Apr 2026", x0=11, y0=223, x1=37, y1=568),
        ]
        p1_blocks[0].update({"font_size": 18.0, "is_bold": True})
        p1_blocks[1].update({"font_size": 10.0, "is_bold": False})
        p1_blocks[2].update({"font_size": 20.0, "is_rotated": True})
        p1_drawings = [
            {"bbox": (70.8, 65.2, 541.2, 476.1), "kind": "shape", "fill": (0.93, 0.96, 0.99), "stroke": None, "width": 0.0},
        ]
        p1_analysis = pdf.analyze_page_source(1, p1_blocks, page_size=(612, 792), drawings=p1_drawings)
        p1_vids = {s for r in p1_analysis.visual_regions for s in r["source_ids"]}
        self.assertIn("p001b0003", p1_vids)
        self.assertNotIn("p001b0002", p1_vids)
        self.assertEqual(len(p1_analysis.background_drawings), 1)


if __name__ == "__main__":
    unittest.main()
