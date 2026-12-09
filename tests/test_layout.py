from collections import Counter
import unittest
from unittest.mock import patch

import layout
import pipeline as pdf
import render_plan


class FakeFitz:
    def get_text_length(self, text, fontname="helv", fontsize=10.0):
        return len(text) * fontsize * 0.5


class LayoutModuleTests(unittest.TestCase):
    def test_style_hierarchy_wrapping_and_math_font_fallback(self):
        styles = layout.DOCUMENT_STYLES
        self.assertGreater(styles["title"].font_size, styles["heading"].font_size)
        self.assertGreater(styles["heading"].font_size, styles["subheading"].font_size)
        self.assertGreater(styles["subheading"].font_size, styles["body"].font_size)
        self.assertGreater(styles["body"].font_size, styles["reference"].font_size)
        self.assertEqual(layout.text_style("missing").font_size, layout.BODY_FONT_SIZE)

        fitz = FakeFitz()
        self.assertEqual(layout.wrap_mixed_pdf_text(fitz, "alpha beta 中文", max_width=30.0, font_size=10.0), [["alpha"], ["beta ", "中文"]])
        with patch.object(layout, "MATH_VECTOR_FONT_PATHS", ("/missing/STIXMath-Regular.otf",)), patch.object(layout, "_MATH_FITZ_FONT", None):
            self.assertEqual(layout.pdf_token_font_spec("≤")[0], "helv")
            self.assertGreater(layout.pdf_token_width(fitz, "≤", 10.0), 0.0)

        for cls, style, size, ok in (
            ("title", "heading", 11.2, False), ("heading", "subheading", 10.2, True),
            ("body", "body", 7.5, True), ("body", "body", 4.0, False), ("body", "body", 12.0, False),
            ("body", "body", float("nan"), False), ("reference", "reference", 7.0, False),
        ):
            with self.subTest(cls=cls, style=style, size=size):
                item = render_plan.RenderItem("translated_text", ["b"], (20, 20, 200, 80), text="文本", style_name=style, font_size=size)
                self.assertEqual(not layout.text_item_style_issues(item, {cls}), ok)

    def test_expand_and_compact_body_fit(self):
        fitz = FakeFitz()
        expand_plan = render_plan.PageRenderPlan(2, items=[
            render_plan.RenderItem("translated_text", ["b1"], (70.0, 120.0, 520.0, 127.0), text="该名称源自西班牙语中表示 turtle 的词。", font_size=layout.BODY_FONT_SIZE, style_name="body"),
            render_plan.RenderItem("translated_text", ["b2"], (70.0, 170.0, 520.0, 190.0), text="下一段中文。", font_size=layout.BODY_FONT_SIZE, style_name="body"),
        ])
        layout.expand_text_boxes_to_fit(expand_plan, page_size=(612.0, 792.0), fitz=fitz)
        self.assertEqual(layout.validate_plan_text_fit(expand_plan, fitz=fitz), [])

        compact_plan = render_plan.PageRenderPlan(11, items=[
            render_plan.RenderItem("translated_text", ["b1"], (45.0, 563.0, 440.0, 595.0),
                                   text="一段较长的正文内容在固定高度内需要紧凑字号才能完整展示。" * 6, font_size=layout.BODY_FONT_SIZE, style_name="body"),
        ], coverage=[render_plan.CoverageSource("b1", "body")])
        self.assertTrue(layout.validate_plan_text_fit(compact_plan))
        layout.fit_compact_body_items(compact_plan)
        self.assertEqual(layout.validate_plan_text_fit(compact_plan), [])
        self.assertEqual(layout.validate_plan_style_policy(compact_plan), [])

    def test_layout_preserves_columns_and_visual_barrier(self):
        plan = render_plan.PageRenderPlan(page_num=2, page_size=(420, 300))
        blocks = []
        for idx, (box, text) in enumerate([
            ((20, 30, 180, 75), "左栏前段。"), ((230, 30, 390, 75), "右栏前段。"),
            ((20, 140, 180, 185), "左栏后段。"), ((230, 140, 390, 185), "右栏后段。"),
        ], 1):
            bid = f"p002b{idx:04d}"
            blocks.append({"id": bid, "page": 2, "text": "A complete source paragraph.", "xMin": box[0], "yMin": box[1], "xMax": box[2], "yMax": box[3]})
            plan.items.append(render_plan.RenderItem("translated_text", [bid], box, text=text, font_size=layout.BODY_FONT_SIZE, style_name="body"))
            plan.coverage.append(render_plan.CoverageSource(bid, "body"))
        protected = (10, 95, 400, 120)
        plan.items.append(render_plan.RenderItem("original_image_clip", [], protected))
        before = Counter(ch for i in plan.items if i.kind == "translated_text" for ch in i.text if not ch.isspace())
        pdf.layout_page_plan(plan, plan.page_size)
        self.assertEqual(Counter(ch for i in plan.items if i.kind == "translated_text" for ch in i.text if not ch.isspace()), before)
        self.assertEqual(render_plan.validate_plan_layout(plan, plan.page_size, blocks), [])
        self.assertEqual(layout.validate_plan_text_fit(plan), [])
        by_id = {s: i for i in plan.items for s in i.source_ids}
        self.assertLess(by_id["p002b0001"].bbox[2], by_id["p002b0002"].bbox[0])
        self.assertLessEqual(by_id["p002b0001"].bbox[3], protected[1])
        self.assertGreaterEqual(by_id["p002b0003"].bbox[1], protected[3])

    def test_layout_moves_text_away_from_native_images_when_it_still_fits(self):
        for text_box, image_box in (
            ((50, 100, 100, 130), (97, 100, 130, 130)),
            ((50, 160, 150, 190), (80, 160, 94, 190)),
        ):
            with self.subTest(image_box=image_box):
                text = render_plan.RenderItem("translated_text", ["text"], text_box,
                                              text="示例文字", font_size=layout.BODY_FONT_SIZE, style_name="body")
                image = render_plan.RenderItem("original_image_clip", ["image"], image_box,
                                               fallback_reason="native_source_image")
                plan = render_plan.PageRenderPlan(1, items=[image, text], page_size=(300, 300))
                pdf.layout_page_plan(plan, plan.page_size, fitz=FakeFitz())
                self.assertEqual(render_plan.validate_plan_layout(plan, plan.page_size), [])
                self.assertEqual(layout.validate_plan_text_fit(plan, fitz=FakeFitz()), [])
                self.assertEqual(text.text, "示例文字")
                self.assertGreaterEqual(text.bbox[0], text_box[0])
                self.assertLessEqual(text.bbox[2], text_box[2])

    def test_avoiding_an_image_accounts_for_actual_drawn_line_width(self):
        fitz = layout.load_fitz()
        text = render_plan.RenderItem("translated_text", ["text"], (100, 100, 125, 128),
                                      text="示例中文标签", font_size=layout.BODY_FONT_SIZE, style_name="body")
        image = render_plan.RenderItem("original_image_clip", ["image"], (123, 100, 155, 132),
                                       fallback_reason="native_source_image")
        plan = render_plan.PageRenderPlan(1, items=[image, text], page_size=(300, 300))
        pdf.layout_page_plan(plan, plan.page_size, fitz=fitz)
        self.assertEqual(render_plan.validate_plan_layout(plan, plan.page_size), [])
        lines, size, fit, _ = layout.fit_text_box(fitz, text.text, text.bbox[2] - text.bbox[0],
                                                  text.bbox[3] - text.bbox[1], layout.text_style("body"), text.font_size)
        self.assertIsNotNone(fit)
        self.assertLessEqual(text.bbox[0] + max(sum(layout.pdf_token_width(fitz, run, size) for run in line) for line in lines), image.bbox[0])

    def test_unresolvable_image_overlap_remains_a_validation_error(self):
        text = render_plan.RenderItem("translated_text", ["text"], (50, 50, 150, 75),
                                      text="完整保留的译文", font_size=layout.BODY_FONT_SIZE, style_name="body")
        image = render_plan.RenderItem("original_image_clip", ["image"], (40, 40, 160, 85))
        plan = render_plan.PageRenderPlan(1, items=[image, text], page_size=(200, 200))
        pdf.layout_page_plan(plan, plan.page_size, fitz=FakeFitz())
        self.assertEqual(text.text, "完整保留的译文")
        self.assertTrue(render_plan.validate_plan_layout(plan, plan.page_size))

    def test_derive_document_styles_aligns_to_source_and_enforces_hierarchy(self):
        pages = [
            [
                {"id": "p001b0001", "page": 1, "xMin": 80, "yMin": 77, "xMax": 520, "yMax": 120,
                 "text": "Dive into Claude Code: Agent Systems", "font_size": 18.0, "is_bold": True},
                {"id": "p001b0002", "page": 1, "xMin": 70, "yMin": 493, "xMax": 200, "yMax": 510,
                 "text": "1\nIntroduction", "font_size": 12.6, "is_bold": True},
                {"id": "p001b0003", "page": 1, "xMin": 70, "yMin": 520, "xMax": 540, "yMax": 640,
                 "text": "This is normal academic body prose explaining the architecture in detail. " * 6,
                 "font_size": 10.0, "is_bold": False},
                {"id": "p001b0004", "page": 1, "xMin": 80, "yMin": 713, "xMax": 300, "yMax": 723,
                 "text": "1https://example.com/docs", "font_size": 8.0, "is_bold": False},
            ],
            [
                {"id": "p002b0001", "page": 2, "xMin": 70, "yMin": 114, "xMax": 260, "yMax": 128,
                 "text": "2.1\nFive Values and Philosophies", "font_size": 10.5, "is_bold": True},
                {"id": "p002b0002", "page": 2, "xMin": 70, "yMin": 222, "xMax": 540, "yMax": 254,
                 "text": "Figure 1 High-level system structure of the architecture.",
                 "font_size": 9.0, "is_bold": False, "lead_bold": True},
            ],
            [
                {"id": "p003b0001", "page": 3, "xMin": 70, "yMin": 100, "xMax": 180, "yMax": 116,
                 "text": "References", "font_size": 12.6, "is_bold": True},
                {"id": "p003b0002", "page": 3, "xMin": 70, "yMin": 126, "xMax": 540, "yMax": 150,
                 "text": "Alice Smith. Agent systems. arXiv preprint arXiv:2501.00001, 2025.",
                 "font_size": 9.0, "is_bold": False},
            ],
        ]
        styles = layout.derive_document_styles(pages)
        self.assertAlmostEqual(styles["title"].font_size, 18.0, places=1)
        self.assertAlmostEqual(styles["heading"].font_size, 12.6, places=1)
        self.assertAlmostEqual(styles["subheading"].font_size, 10.5, places=1)
        self.assertAlmostEqual(styles["body"].font_size, 10.0, places=1)
        self.assertAlmostEqual(styles["caption"].font_size, 9.0, places=1)
        self.assertAlmostEqual(styles["reference"].font_size, 9.0, places=1)
        self.assertAlmostEqual(styles["footnote"].font_size, 8.0, places=1)
        self.assertTrue(styles["title"].bold and styles["heading"].bold and styles["subheading"].bold)
        self.assertFalse(styles["body"].bold)
        self.assertEqual(styles["body"].cjk_font, "china-ss")
        self.assertEqual(styles["body"].latin_font, "tiro")
        self.assertEqual(styles["heading"].latin_font, "hebo")

    def test_latin1_accents_apostrophe_greek_and_kinsoku_wrapping(self):
        fitz = layout.load_fitz()
        body_style = layout.text_style("body")
        self.assertEqual(layout.pdf_token_font_spec("Castañeda", style=body_style)[0], body_style.latin_font)
        self.assertEqual(layout.pdf_token_font_spec("Kästner", style=body_style)[0], body_style.latin_font)
        self.assertEqual(layout.pdf_token_font_spec("π")[0], layout.MATH_VECTOR_FONT if any(layout.Path(p).exists() for p in layout.MATH_VECTOR_FONT_PATHS) else "helv")
        # Kinsoku: closing punctuation must never start a wrapped line.
        text = "这是一个用于验证中文标点避头尾规则的段落内容，包含括号（测试）。"
        lines = layout.wrap_mixed_pdf_text(fitz, text, max_width=105.0, font_size=10.0, style=body_style)
        for ln in lines:
            joined = "".join(ln).lstrip()
            if joined:
                self.assertNotIn(joined[0], "。，、；：！？）》】」』”’.,;:!?)]")

    def test_heading_purity_math_glyph_routing_compact_breaks_and_bottom_bounds(self):
        fitz = layout.load_fitz()
        body_style = layout.text_style("body")
        has_math = any(layout.Path(p).exists() for p in layout.MATH_VECTOR_FONT_PATHS)
        expected_math = layout.MATH_VECTOR_FONT if has_math else "helv"
        for ch in ("ℓ", "ℎ", "ˆ", "←", "→", "−", "∼", "⌈", "⌉"):
            with self.subTest(char=ch):
                self.assertEqual(layout.pdf_token_font_spec(ch, style=body_style)[0], expected_math)
        self.assertEqual(layout.normalize_drawable_text("∑\ufe01"), "∑")

        # C-TYPO-5: Heading style policy rejects multi-sentence / prose-length text.
        long_heading = render_plan.RenderItem(
            "translated_text", ["p036b0003"], (45, 240, 445, 420),
            text="7.2 长期记忆、上下文管理与持续改进。长程任务所需的记忆超出了普通上下文窗口。智能体必须存储、检索和更新状态，同时避免矛盾积累。检索增强生成是一个强有力的基线 [24]。开放问题包括存储什么以及如何压缩总结。",
            font_size=layout.DOCUMENT_STYLES["subheading"].font_size,
            style_name="subheading",
        )
        self.assertTrue(layout.text_item_style_issues(long_heading, {"heading"}))
        # A legitimate numbered question heading > 80 chars must not trip heading_purity.
        q_heading = render_plan.RenderItem(
            "translated_text", ["p001b0002"], (45, 100, 445, 130),
            text="1. Why Do Large Language Model Agents Still Struggle with Long-Horizon Planning and Self-Correction?",
            font_size=layout.DOCUMENT_STYLES["heading"].font_size,
            style_name="heading",
        )
        self.assertEqual(layout.text_item_style_issues(q_heading, {"heading"}), [])

        # C-TYPO-3: Intra-block paragraph/list breaks use compact paragraph_spacing, not full blank lines.
        bullets = "\n".join(f"• 基准测试条目 {i}：评估智能体能力。" for i in range(1, 6))
        _, _, fit, min_h = layout.fit_text_box(fitz, bullets, width=390.0, height=85.0, style=body_style, font_size=9.9)
        self.assertIsNotNone(fit)
        self.assertLess(min_h, 75.0)

        # C-LAY-3: Drawn geometry rejects bottom-edge clipping past page_height.
        bottom_clip = render_plan.PageRenderPlan(35, page_size=(486.0, 720.0), items=[
            render_plan.RenderItem("translated_text", ["b1"], (45.0, 705.0, 440.0, 735.0),
                                   text="第一行正文内容。\n第二行超出页面底边的内容。", font_size=9.9, style_name="body"),
        ])
        self.assertTrue(any("bottom" in e or "page height" in e for e in layout.validate_plan_drawn_geometry(bottom_clip, (486.0, 720.0), fitz)))

        # C-LAY-2: A heading touching a following reference block still rebalances cleanly,
        # and a bottom-adjacent overlapping pair falls back to page bottom / upward shift instead of abandoning rebalancing.
        ref_plan = render_plan.PageRenderPlan(38, page_size=(486.0, 720.0), items=[
            render_plan.RenderItem("original_selectable_text", ["h"], (45.8, 485.1, 185.8, 503.1), text="References", font_size=11.2, style_name="heading"),
            render_plan.RenderItem("original_selectable_text", ["r"], (49.5, 499.5, 441.4, 540.0), text="[1] Author A. 2025. Paper.\n[2] Author B. 2026. Study.", font_size=8.0, style_name="reference"),
        ])
        layout.rebalance_body_text_flows(ref_plan, (486.0, 720.0), fitz=fitz)
        self.assertEqual(render_plan.validate_plan_text_overlaps(ref_plan), [])

        low_plan = render_plan.PageRenderPlan(35, page_size=(486.0, 720.0), items=[
            render_plan.RenderItem("translated_text", ["a"], (45.0, 620.0, 440.0, 680.0), text="第一段位于页底附近的正文内容。" * 6, font_size=9.9, style_name="body"),
            render_plan.RenderItem("translated_text", ["b"], (45.0, 665.0, 440.0, 705.0), text="第二段与前段略微重叠的正文内容。" * 5, font_size=9.9, style_name="body"),
        ])
        layout.rebalance_body_text_flows(low_plan, (486.0, 720.0), fitz=fitz)
        self.assertEqual(render_plan.validate_plan_text_overlaps(low_plan), [])
        self.assertEqual(layout.validate_plan_drawn_geometry(low_plan, (486.0, 720.0), fitz), [])


if __name__ == "__main__":
    unittest.main()
