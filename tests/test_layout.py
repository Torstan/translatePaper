import copy
from collections import Counter
from pathlib import Path
import unittest
from unittest.mock import patch

import layout
import ownership
import pipeline as pdf
import render_pdf
import render_plan
from tests.pdf_render_fixture_runner import iter_render_plan_fixtures


class FakeFitz:
    def get_text_length(self, text, fontname="helv", fontsize=10.0):
        return len(text) * fontsize * 0.5


class LayoutModuleTests(unittest.TestCase):
    def test_style_lookup_spacing_wrapping_and_math_font_fallback(self):
        self.assertEqual(layout.text_style("missing").font_size, layout.BODY_FONT_SIZE)
        lines = [["第一段"], [], ["第二段"]]
        self.assertEqual(layout.text_height_for_lines(lines, 10.0, 1.0, 0.0), 30.0)
        for line_factor, pspace in ((1.2, 3.0), (1.0, 5.0)):
            with self.subTest(line_factor=line_factor, pspace=pspace):
                style = layout.TextStyle(10.0, line_factor, pspace, min_line_height_factor=1.0, min_paragraph_spacing=0.0)
                self.assertEqual(layout.fitted_text_spacing(lines, 10.0, 31.0, style), (1.0, 0.0))

        fitz = FakeFitz()
        ref_item = render_plan.RenderItem(
            "original_selectable_text", ["ref"], (0.0, 0.0, 30.0, 42.0),
            text="referenceone referencetwo referencethree referencefour referencefive referencesix referenceseven",
            font_size=layout.DOCUMENT_STYLES["reference"].font_size, style_name="reference",
        )
        self.assertEqual(layout.text_item_fit_metrics(ref_item, fitz)[0], (1.0, 0.0))
        self.assertEqual(layout.wrap_mixed_pdf_text(fitz, "alpha beta 中文", max_width=30.0, font_size=10.0),
                         [["alpha"], ["beta", " ", "中", "文"]])

        with patch.object(layout, "MATH_VECTOR_FONT_PATHS", ("/missing/STIXMath-Regular.otf",)), patch.object(layout, "_MATH_FITZ_FONT", None):
            self.assertEqual(layout.pdf_token_font("≤"), "helv")
            self.assertGreater(layout.pdf_token_width(fitz, "≤", 10.0), 0.0)

    def test_split_around_protected_updates_ledger_and_rejects_unrecorded_shrink(self):
        fitz = FakeFitz()
        plan = render_plan.PageRenderPlan(
            7,
            items=[
                render_plan.RenderItem("original_image_clip", ["fig"], (100.0, 100.0, 180.0, 160.0)),
                render_plan.RenderItem("translated_text", ["body"], (90.0, 90.0, 220.0, 180.0),
                                       text="第一句。第二句。", font_size=layout.BODY_FONT_SIZE, style_name="body"),
            ],
            coverage=[render_plan.CoverageSource("body", "body")],
        )
        layout.split_translated_text_around_protected(plan, page_size=(300.0, 300.0), fitz=fitz)
        body_items = [i for i in plan.items if i.kind == "translated_text"]
        self.assertTrue(body_items and all(i.fallback_reason == "split_around_visual" for i in body_items))
        self.assertEqual(plan.ledger[0].fallback_reason, "split_around_visual")

        overflow = render_plan.PageRenderPlan(8, items=[render_plan.RenderItem(
            "translated_text", ["body"], (10.0, 10.0, 40.0, 21.0), text="一二三四五六七八九十甲乙丙丁",
            font_size=layout.BODY_FONT_SIZE, style_name="body",
        )])
        self.assertTrue(layout.validate_plan_text_fit(overflow, fitz=fitz))

    def test_expand_release_and_backfill_normalize_tight_prose(self):
        fitz = FakeFitz()
        expand_plan = render_plan.PageRenderPlan(2, items=[
            render_plan.RenderItem("translated_text", ["p002b0004"], (70.0, 120.0, 520.0, 127.0), text="该名称源自 la tortuga，这是西班牙语中表示 turtle 的词。", font_size=layout.BODY_FONT_SIZE, style_name="body"),
            render_plan.RenderItem("translated_text", ["p002b0005"], (70.0, 170.0, 520.0, 190.0), text="下一段中文。", font_size=layout.BODY_FONT_SIZE, style_name="body"),
        ])
        layout.expand_text_boxes_to_fit(expand_plan, page_size=(612.0, 792.0), fitz=fitz)
        self.assertGreater(expand_plan.items[0].bbox[3], 127.0)
        self.assertLess(expand_plan.items[0].bbox[3], 170.0)
        self.assertEqual(layout.validate_plan_text_fit(expand_plan, fitz=fitz), [])

        release_plan = render_plan.PageRenderPlan(
            2,
            components=[ownership.PageComponent("p002c0002", "visual", ["p002b0005", "p002b0006"], (107.6, 153.0, 505.2, 226.3), (106.1, 137.9, 506.2, 251.0), "conservative", ["visual_region"])],
            items=[
                render_plan.RenderItem("original_image_clip", ["p002b0005", "p002b0006"], (106.1, 137.9, 506.2, 251.0), fallback_reason="visual_region", component_id="p002c0002", component_kind="visual"),
                render_plan.RenderItem("translated_text", ["p002b0003"], (114.4, 108.5, 382.9, 128.9), text="在 1400 名参与者中，有 400 人（即 [Calculator(400 / 1400) → 0.29] 29%）通过了测试。", font_size=layout.BODY_FONT_SIZE, style_name="body"),
                render_plan.RenderItem("translated_text", ["p002b0004"], (114.4, 130.9, 383.6, 137.9), text="该名称源自 “la tortuga”，这是西班牙语中表示 [MT(“tortuga”) → turtle] turtle 的词。", font_size=layout.BODY_FONT_SIZE, style_name="body"),
            ],
        )
        pdf.normalize_vector_text_layout(release_plan, page_size=(612.0, 792.0), fitz=fitz)
        visual = next(i for i in release_plan.items if i.kind == "original_image_clip")
        body = next(i for i in release_plan.items if i.source_ids == ["p002b0004"])
        self.assertEqual(layout.validate_plan_text_fit(release_plan, fitz=fitz), [])
        self.assertGreaterEqual(visual.bbox[1], release_plan.components[0].source_bbox[1])
        self.assertLess(body.bbox[3], visual.bbox[1])

        real_fitz = render_pdf.load_fitz()
        visual_bbox = (106.08, 100.375998, 505.92, 125.765999)
        backfill_plan = render_plan.PageRenderPlan(
            3,
            components=[ownership.PageComponent("p003c0001", "visual", ["p003b0003"], (112.718, 100.375998, 499.283, 125.765999), visual_bbox, "conservative", ["visual_region"])],
            items=[
                render_plan.RenderItem("translated_text", ["p003b0001"], (114.748011, 77.539998, 494.253315, 87.485998), text="你的任务是在一段文本中添加对问答 API 的调用。这些问题应帮助你获取所需的信息。", font_size=layout.BODY_FONT_SIZE, style_name="body"),
                render_plan.RenderItem("translated_text", ["p003b0002"], (114.748011, 89.485998, 494.3392, 96.525998), text="以完成该文本。你可以通过写入“[QA(question)]”来调用该 API，其中“question”是你想提出的问题。以下是。", font_size=layout.BODY_FONT_SIZE, style_name="body"),
                render_plan.RenderItem("original_image_clip", ["p003b0003"], visual_bbox, fallback_reason="visual_region", component_id="p003c0001", component_kind="visual"),
            ],
        )
        pdf.normalize_vector_text_layout(backfill_plan, page_size=(612.0, 792.0), fitz=real_fitz)
        b2 = next(i for i in backfill_plan.items if i.source_ids == ["p003b0002"])
        self.assertEqual(layout.validate_plan_text_fit(backfill_plan, fitz=real_fitz), [])
        self.assertLess(b2.bbox[1], 89.49)
        self.assertLessEqual(b2.bbox[3], visual_bbox[1] - layout.TEXT_PROTECTED_GAP_PT)


def visible_text(plan):
    return Counter(ch for item in plan.items if item.kind == "translated_text" for ch in item.text if not ch.isspace())


class LayoutStageTests(unittest.TestCase):
    def test_arrangement_preserves_text_columns_and_visual_barrier(self):
        plan = render_plan.PageRenderPlan(page_num=2, page_size=(420, 300))
        blocks = []
        for idx, (box, text) in enumerate([
            ((20, 30, 180, 75), "左栏前段。"), ((230, 30, 390, 75), "右栏前段。"),
            ((20, 140, 180, 185), "左栏后段。"), ((230, 140, 390, 185), "右栏后段。"),
        ], 1):
            bid = f"p002b{idx:04d}"
            blocks.append({"id": bid, "page": 2, "text": "A complete source paragraph for layout preservation.",
                           "xMin": box[0], "yMin": box[1], "xMax": box[2], "yMax": box[3]})
            plan.items.append(render_plan.RenderItem("translated_text", [bid], box, text=text, font_size=layout.BODY_FONT_SIZE, style_name="body"))
            plan.coverage.append(render_plan.CoverageSource(bid, "body"))
        protected = (10, 95, 400, 120)
        plan.items.append(render_plan.RenderItem("original_image_clip", [], protected))
        before = visible_text(plan)
        pdf.arrange_page_render_items(plan, plan.page_size)
        pdf.normalize_vector_text_layout(plan, plan.page_size)
        self.assertEqual(visible_text(plan), before)
        self.assertEqual(render_plan.validate_plan_coverage(2, blocks, plan), [])
        self.assertEqual(render_plan.validate_plan_layout(plan, plan.page_size), [])
        self.assertEqual(layout.validate_plan_text_fit(plan), [])
        by_id = {sid: item for item in plan.items for sid in item.source_ids}
        self.assertLess(by_id["p002b0001"].bbox[2], by_id["p002b0002"].bbox[0])
        self.assertLessEqual(by_id["p002b0001"].bbox[3], protected[1])
        self.assertGreaterEqual(by_id["p002b0003"].bbox[1], protected[3])

    def test_font_fit_stage_preserves_content_and_is_stable_on_committed_fixtures(self):
        root = Path(__file__).parent / "fixtures/pdf_render"
        for document in ("wait-free", "bert"):
            for fixture in iter_render_plan_fixtures(root, document):
                with self.subTest(document=document, page=fixture.page_num):
                    plan = fixture.plan
                    original_text = visible_text(plan)
                    original_ids = [e.block_id for e in plan.ledger]
                    pdf.normalize_vector_text_layout(plan, plan.page_size)
                    once = render_plan.render_plan_json_dumps(plan)
                    pdf.normalize_vector_text_layout(plan, plan.page_size)
                    self.assertEqual(render_plan.render_plan_json_dumps(plan), once)
                    self.assertEqual(visible_text(plan), original_text)
                    self.assertEqual([e.block_id for e in plan.ledger], original_ids)
                    self.assertEqual(render_plan.validate_plan_coverage(fixture.page_num, fixture.blocks, plan), [])


if __name__ == "__main__":
    unittest.main()
