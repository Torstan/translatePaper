import unittest

import ownership
import render_plan
from render_plan import PageRenderPlan, RenderItem


def block(block_id, text="Body text.", x0=10, y0=20, x1=110, y1=40):
    return {
        "id": block_id,
        "page": int(block_id[1:4]),
        "text": text,
        "xMin": float(x0), "yMin": float(y0), "xMax": float(x1), "yMax": float(y1),
    }


class OwnershipValidationTests(unittest.TestCase):
    def test_plan_export_derives_ownership_from_current_components(self):
        comp = ownership.PageComponent(
            "p007c0001", "translated_text", ["p007b0002", "p007b0001", "p007b0001"],
            (10, 20, 100, 40), None, "inferred", ["body"],
        )
        plan = PageRenderPlan(page_num=7, components=[comp])
        self.assertEqual(render_plan.render_plan_to_json(plan)["ownership_ledger"], [
            {"page_number": 7, "source_id": sid, "component_id": "p007c0001",
             "component_kind": "translated_text", "confidence": "inferred", "reason_codes": ["body"]}
            for sid in ("p007b0001", "p007b0002")
        ])
        plan.components.clear()
        self.assertEqual(render_plan.render_plan_to_json(plan)["ownership_ledger"], [])

    def test_missing_owner_uses_classifier_page_number_boundaries(self):
        for text, required in (("1991", True), ("• 12 •", False)):
            with self.subTest(text=text):
                result = ownership.validate_ownership(2, [block("p002b0001", text)], [])
                self.assertEqual([i.issue_code for i in result.issues], ["missing_owner"] if required else [])

    def test_layer_and_layout_apply_same_clip_boundary_to_both_text_kinds(self):
        box = (10, 10, 60, 50)
        component = ownership.PageComponent("c", "visual", ["v"], box, box, "deterministic")
        clip = RenderItem("original_image_clip", ["v"], box, component_id="c")
        for kind in ("translated_text", "original_selectable_text"):
            for height, overlaps in ((5, False), (6, False), (7, True)):
                with self.subTest(kind=kind, height=height):
                    text = RenderItem(kind, ["b"], (10, 50 - height, 60, 65))
                    plan = PageRenderPlan(2, items=[text, clip], components=[component])
                    result = ownership.validate_render_layer_exclusivity(plan, plan.components)
                    self.assertEqual([i.issue_code for i in result.issues],
                                     ["text_over_visual_component"] if overlaps else [])
                    self.assertEqual(bool(render_plan.validate_plan_layout(plan, (100, 100))), overlaps)

    def test_missing_duplicate_and_skip_owner_rules(self):
        missing = ownership.validate_ownership(
            7, [block("p007b0001", "Owned."), block("p007b0002", "Missing.")],
            [ownership.PageComponent("p007c0001", "translated_text", ["p007b0001"], (10, 20, 110, 40), None, "deterministic", ["body"])],
        )
        self.assertEqual(([i.issue_code for i in missing.issues], missing.issues[0].source_ids), (["missing_owner"], ["p007b0002"]))

        dup = ownership.validate_ownership(
            8, [block("p008b0001", "Dup.")],
            [
                ownership.PageComponent("p008c0001", "translated_text", ["p008b0001"], (10, 20, 110, 40), None, "deterministic", ["body"]),
                ownership.PageComponent("p008c0002", "reference", ["p008b0001"], (10, 20, 110, 40), None, "inferred", ["ref"]),
            ],
        )
        self.assertEqual(([i.issue_code for i in dup.issues], dup.issues[0].component_ids), (["duplicate_owner"], ["p008c0001", "p008c0002"]))

        explicit = ownership.validate_ownership(
            10, [block("p010b0001", "Dup."), block("p010b0002", "Skip.")],
            [
                ownership.PageComponent("p010c0001", ownership.COMPONENT_KIND_DUPLICATE, ["p010b0001"], (10, 20, 110, 40), None, "deterministic"),
                ownership.PageComponent("p010c0002", ownership.COMPONENT_KIND_SKIP, ["p010b0002"], (10, 20, 110, 40), None, "deterministic"),
            ],
        )
        self.assertTrue(explicit.ok)

    def test_mixed_visual_body_split_ownership_constraints(self):
        src = [block("p017b0002", "code line\nPROOF. Body prose.", 135, 71, 495, 239)]
        mk_vis = lambda cid, box: ownership.PageComponent(cid, "visual", ["p017b0002"], box, box, "conservative", ["mixed_visual_body_split", "visual_region"])
        mk_txt = lambda cid, box: ownership.PageComponent(cid, "translated_text", ["p017b0002"], box, None, "inferred", ["body", "mixed_visual_body_split"], parent_component_id="p017c0001")
        cases = [
            ("disjoint_ok", [mk_vis("p017c0001", (135, 71, 495, 164)), mk_txt("p017c0002", (135, 168, 495, 239))], True),
            ("large_overlap_rejected", [mk_vis("p017c0001", (135, 71, 495, 190)), mk_txt("p017c0002", (135, 168, 495, 239))], False),
            ("small_boundary_overlap_ok", [mk_vis("p017c0001", (135, 71, 495, 116.3)), mk_txt("p017c0002", (135, 113.5, 495, 239))], True),
            ("extra_visual_rejected", [mk_vis("p017c0001", (135, 71, 495, 120)), mk_vis("p017c0002", (135, 122, 495, 164)), mk_txt("p017c0003", (135, 168, 495, 239))], False),
        ]
        for label, comps, expect_ok in cases:
            with self.subTest(case=label):
                res = ownership.validate_ownership(17, src, comps)
                self.assertEqual(res.ok, expect_ok)
                if not expect_ok:
                    self.assertEqual(res.issues[0].issue_code, "duplicate_owner")

    def test_visual_clip_undercapture_thresholds(self):
        cases = [
            ("source_short", (100, 100, 200, 200), (100, 100, 200, 200), (100, 100, 200, 180), "visual_clip_undercaptures_source"),
            ("source_tiny_overhang_ok", (100, 100, 200, 201.1), (100, 100, 200, 201.1), (100, 100, 200, 200), None),
            ("source_meaningful_overhang", (100, 100, 200, 202.1), (100, 100, 200, 202.1), (100, 100, 200, 200), "visual_clip_undercaptures_source"),
            ("block_wide_overhang", (100, 100, 240, 200), (100, 100, 200, 200), (100, 100, 200, 200), "visual_clip_undercaptures_owned_block"),
            ("block_tiny_overhang_ok", (100, 100, 200, 201.1), (100, 100, 200, 200), (100, 100, 200, 200), None),
            ("block_meaningful_overhang", (100, 100, 200, 202.1), (100, 100, 200, 200), (100, 100, 200, 200), "visual_clip_undercaptures_owned_block"),
        ]
        for label, blk_box, src_box, clip_box, expected_code in cases:
            with self.subTest(case=label):
                res = ownership.validate_ownership(
                    21, [block("p021b0001", "Figure.", *blk_box)],
                    [ownership.PageComponent("p021c0001", "visual", ["p021b0001"], src_box, clip_box, "conservative", ["figure_region"])],
                )
                self.assertEqual(None if res.ok else res.issues[0].issue_code, expected_code)


class OwnershipBuilderTests(unittest.TestCase):
    def test_builder_assigns_core_visual_and_unknown_components(self):
        blocks = [
            block("p011b0001", "1. Introduction", 72, 80, 190, 96),
            block("p011b0002", "Body paragraph.", 72, 110, 300, 145),
            block("p011b0003", "Smith, J. 2019. Title.", 72, 620, 300, 645),
            block("p011b0004", "11", 300, 760, 320, 772),
            block("p011b0005", "Conference footer", 72, 780, 250, 790),
            block("p011b0006", "T 1 '", 221, 200, 229, 208),
            block("p011b0007", "x := y + z", 120, 500, 240, 525),
        ]
        classes = {
            "p011b0001": "heading", "p011b0002": "body", "p011b0003": "reference",
            "p011b0004": "page_number", "p011b0005": "header_footer",
            "p011b0006": "body", "p011b0007": "unknown",
        }
        comps = ownership.build_page_components(
            11, blocks, classes,
            visual_regions=[{"source_ids": ["p011b0006"], "bbox": (200.0, 180.0, 300.0, 240.0), "kind": "figure_region"}],
            duplicate_ids=set(),
        )
        owners = {sid: items[0].component_kind for sid, items in ownership.components_by_source_id(comps).items()}
        self.assertEqual(owners, {
            "p011b0001": "translated_text", "p011b0002": "translated_text", "p011b0003": "reference",
            "p011b0004": "page_number", "p011b0005": "header_footer",
            "p011b0006": "visual", "p011b0007": "unknown",
        })
        self.assertTrue(ownership.validate_ownership(11, blocks, comps).ok)

    def test_merge_visual_regions_propagates_seed_flags(self):
        merged = ownership.merge_visual_regions([
            {"source_ids": ["p001b0001"], "bbox": (72, 100, 300, 120), "has_code_seed": True},
            {"source_ids": ["p001b0002"], "bbox": (72, 122, 320, 145), "has_code_comment_seed": True},
        ])
        self.assertEqual(len(merged), 1)
        self.assertTrue(merged[0].get("has_code_seed"))
        self.assertTrue(merged[0].get("has_code_comment_seed"))


class RenderLayerOwnershipValidationTests(unittest.TestCase):
    def test_render_layer_exclusivity_contracts(self):
        cases = [
            ("dual_render_rejected", 9, [
                RenderItem("original_image_clip", ["p009b0005"], (80, 600, 306, 656), component_id="p009c0001", component_kind="visual"),
                RenderItem("translated_text", ["p009b0005"], (85, 610, 120, 630), component_id="p009c0002", component_kind="translated_text"),
            ], [
                ownership.PageComponent("p009c0001", "visual", ["p009b0005"], (80, 600, 306, 656), (80, 600, 306, 656), "conservative", ["table_region"]),
                ownership.PageComponent("p009c0002", "translated_text", ["p009b0005"], (85, 610, 120, 630), None, "inferred", ["body"]),
            ], "source_rendered_as_image_and_text"),
            ("mixed_split_allowed", 17, [
                RenderItem("original_image_clip", ["p017b0002"], (135, 72, 499, 164), component_id="p017c0001", component_kind="visual", fallback_reason="visual_region"),
                RenderItem("translated_text", ["p017b0002"], (135, 168, 499, 238), component_id="p017c0002", component_kind="translated_text", fallback_reason="mixed_visual_body"),
            ], [
                ownership.PageComponent("p017c0001", "visual", ["p017b0002"], (135, 72, 499, 164), (135, 72, 499, 164), "conservative", ["code_region", ownership.REASON_MIXED_VISUAL_BODY_SPLIT]),
                ownership.PageComponent("p017c0002", "translated_text", ["p017b0002"], (135, 168, 499, 238), None, "inferred", ["body", ownership.REASON_MIXED_VISUAL_BODY_SPLIT], parent_component_id="p017c0001"),
            ], None),
            ("mixed_split_requires_component_ids", 17, [
                RenderItem("original_image_clip", ["p017b0002"], (135, 71, 495, 164)),
                RenderItem("translated_text", ["p017b0002"], (135, 168, 495, 239), component_id="p017c0002", component_kind="translated_text"),
            ], [
                ownership.PageComponent("p017c0001", "visual", ["p017b0002"], (135, 71, 495, 164), (135, 71, 495, 164), "conservative", ["mixed_visual_body_split", "visual_region"]),
                ownership.PageComponent("p017c0002", "translated_text", ["p017b0002"], (135, 168, 495, 239), None, "inferred", ["body", "mixed_visual_body_split"], parent_component_id="p017c0001"),
            ], "source_rendered_as_image_and_text"),
            ("mixed_split_text_layout_expansion_ok", 140, [
                RenderItem("original_image_clip", ["p140b0002"], (71.25, 96.09, 540.39, 112.755), component_id="p140c0001", component_kind="visual"),
                RenderItem("original_selectable_text", ["p140b0001", "p140b0002", "p140b0003"], (72.0, 113.505, 329.604, 154.177), component_id="p140c0002", component_kind="translated_text"),
            ], [
                ownership.PageComponent("p140c0001", "visual", ["p140b0001", "p140b0002", "p140b0003"], (71.25, 96.09, 540.39, 116.31), (71.25, 96.09, 540.39, 116.31), "conservative", ["mixed_visual_body_split", "visual_region"]),
                ownership.PageComponent("p140c0002", "translated_text", ["p140b0001", "p140b0002", "p140b0003"], (72.0, 113.505, 327.604, 145.556), None, "inferred", ["body", "mixed_visual_body_split"], parent_component_id="p140c0001"),
            ], None),
            ("text_over_unrelated_visual", 15, [
                RenderItem("original_image_clip", ["p015b0009"], (111, 65, 484, 402), component_id="p015c0001", component_kind="visual"),
                RenderItem("translated_text", ["p015b0097"], (120, 100, 250, 140), component_id="p015c0002", component_kind="translated_text"),
            ], [
                ownership.PageComponent("p015c0001", "visual", ["p015b0009"], (111, 65, 484, 402), (111, 65, 484, 402), "conservative", ["figure_region"]),
                ownership.PageComponent("p015c0002", "translated_text", ["p015b0097"], (120, 100, 250, 140), None, "inferred", ["body"]),
            ], "text_over_visual_component"),
            ("uses_clip_bbox_over_source_bbox", 9, [
                RenderItem("original_image_clip", ["p009b0009"], (291, 64, 533, 284), component_id="p009c0001", component_kind="visual"),
                RenderItem("translated_text", ["p009b0010"], (90, 100, 240, 140), component_id="p009c0002", component_kind="translated_text"),
            ], [
                ownership.PageComponent("p009c0001", "visual", ["p009b0009"], (72, 67, 525, 281), (291, 64, 533, 284), "conservative", ["table_region"]),
                ownership.PageComponent("p009c0002", "translated_text", ["p009b0010"], (90, 100, 240, 140), None, "inferred", ["body"]),
            ], None),
            ("text_in_split_clip_gap_ok", 3, [
                RenderItem("original_image_clip", ["p003b0002"], (80, 120, 520, 180), component_id="p003c0001", component_kind="visual"),
                RenderItem("original_image_clip", ["p003b0005"], (220, 260, 370, 285), component_id="p003c0001", component_kind="visual"),
                RenderItem("translated_text", ["p003b0007"], (90, 222, 510, 246), component_id="p003c0002", component_kind="translated_text"),
            ], [
                ownership.PageComponent("p003c0001", "visual", ["p003b0002", "p003b0005"], (80, 120, 520, 285), (80, 120, 520, 285), "conservative", ["visual_region"]),
                ownership.PageComponent("p003c0002", "translated_text", ["p003b0007"], (90, 222, 510, 246), None, "inferred", ["body"]),
            ], None),
            ("image_only_translated_component_ok", 7, [
                RenderItem("original_image_clip", ["p007b0001", "p007b0002"], (100, 100, 500, 300), component_id="p007c0001", component_kind="visual"),
            ], [
                ownership.PageComponent("p007c0001", "visual", ["p007b0001"], (100, 100, 500, 260), (100, 100, 500, 300), "conservative", ["visual_region"]),
                ownership.PageComponent("p007c0002", "translated_text", ["p007b0002"], (180, 270, 230, 290), None, "inferred", ["body"]),
            ], None),
            ("visual_overcaptures_translated_text", 12, [
                RenderItem("original_image_clip", ["p012b0002"], (70, 60, 526, 130), component_id="p012c0001", component_kind="visual"),
                RenderItem("translated_text", ["p012b0001"], (320, 66, 526, 90), component_id="p012c0002", component_kind="translated_text"),
            ], [
                ownership.PageComponent("p012c0001", "visual", ["p012b0002"], (82, 67, 292, 109), (70, 60, 526, 130), "conservative", ["reference_like"]),
                ownership.PageComponent("p012c0002", "translated_text", ["p012b0001"], (320, 66, 526, 90), None, "inferred", ["body"]),
            ], "visual_clip_overcaptures_translated_component"),
            ("visual_overcaptures_shifted_source_bbox", 23, [
                RenderItem("original_image_clip", ["p023b0001"], (90, 90, 300, 200), component_id="p023c0001", component_kind="visual"),
                RenderItem("translated_text", ["p023b0002"], (310, 120, 380, 150), component_id="p023c0002", component_kind="translated_text"),
            ], [
                ownership.PageComponent("p023c0001", "visual", ["p023b0001"], (100, 100, 220, 180), (90, 90, 300, 200), "conservative", ["figure_region"]),
                ownership.PageComponent("p023c0002", "translated_text", ["p023b0002"], (210, 120, 280, 150), None, "inferred", ["heading"]),
            ], "visual_clip_overcaptures_translated_component"),
        ]
        for label, page_num, items, comps, expected_code in cases:
            with self.subTest(case=label):
                res = ownership.validate_render_layer_exclusivity(PageRenderPlan(page_num, items=items), comps)
                self.assertEqual(None if res.ok else res.issues[0].issue_code, expected_code)


if __name__ == "__main__":
    unittest.main()
