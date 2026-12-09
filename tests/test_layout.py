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
        self.assertEqual(layout.wrap_mixed_pdf_text(fitz, "alpha beta 中文", max_width=30.0, font_size=10.0), [["alpha"], ["beta", " ", "中", "文"]])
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

    def test_split_around_protected_expand_and_compact_body_fit(self):
        fitz = FakeFitz()
        plan = render_plan.PageRenderPlan(7, items=[
            render_plan.RenderItem("original_image_clip", ["fig"], (100.0, 100.0, 180.0, 160.0)),
            render_plan.RenderItem("translated_text", ["body"], (90.0, 90.0, 220.0, 180.0), text="第一句。第二句。", font_size=layout.BODY_FONT_SIZE, style_name="body"),
        ], coverage=[render_plan.CoverageSource("body", "body")])
        layout.split_translated_text_around_protected(plan, page_size=(300.0, 300.0), fitz=fitz)
        self.assertTrue(all(i.fallback_reason == "split_around_visual" for i in plan.items if i.kind == "translated_text"))
        self.assertEqual(render_plan.validate_plan_layout(plan, (300.0, 300.0)), [])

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


if __name__ == "__main__":
    unittest.main()
