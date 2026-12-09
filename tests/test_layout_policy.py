import copy
from pathlib import Path
import unittest

import layout
import pipeline
import qa_visual
import render_plan
from tests.pdf_render_fixture_runner import iter_render_plan_fixtures


class LayoutPolicyTests(unittest.TestCase):
    def item(self, *, role="normal", policy="document", style="body", size=None, reason=""):
        return render_plan.RenderItem(
            "translated_text", ["body"], (20, 30, 280, 90), text="完整的中文正文。", style_name=style,
            font_size=layout.text_style(style).font_size if size is None else size,
            fallback_reason=reason, layout_role=role, font_policy=policy,
        )

    def plan(self, item, classification="body"):
        return render_plan.PageRenderPlan(1, items=[item], page_size=(300, 300),
                                          coverage=[render_plan.CoverageSource("body", classification)])

    def test_diagnostic_reasons_never_exempt_font_or_role_checks(self):
        for reason in ("first_page_abstract", "body_flow_compact", "mixed_visual_body", "source_adapted_font", "journal_footer"):
            with self.subTest(reason=reason):
                issues = layout.text_item_style_issues(self.item(size=1, reason=reason), {"heading"})
                self.assertTrue(any("expected heading/subheading" in msg for _, msg in issues))
                self.assertTrue(any("font size" in msg for _, msg in issues))

    def test_font_policies_have_finite_ranges_and_specific_contexts(self):
        cases = [
            ("normal", "source_adapted", "body", 10.0, True),
            ("normal", "source_adapted", "body", 100.0, False),
            ("normal", "source_adapted", "reference", 6.5, False),
            ("body_flow", "compact_body_flow", "body", 8.0, True),
            ("body_flow", "compact_body_flow", "body", 1.0, False),
            ("body_flow", "compact_body_flow", "body", 12.0, False),
            ("normal", "compact_body_flow", "body", 8.0, False),
            ("body_flow", "compact_body_flow", "heading", 8.0, False),
            ("normal", "document", "body", float("nan"), False),
            ("unknown-role", "document", "body", 9.2, False),
            ("normal", "unknown-policy", "body", 9.2, False),
        ]
        for role, policy, style, size, allowed in cases:
            with self.subTest(role=role, policy=policy, style=style, size=size):
                self.assertEqual(not layout.text_item_style_issues(self.item(role=role, policy=policy, style=style, size=size), {style}), allowed)
        original = self.item(policy="source_adapted", size=10)
        original.kind = "original_selectable_text"
        self.assertTrue(layout.text_item_style_issues(original, {"body"}))

    def test_compact_flow_selection_and_splitting_preserve_explicit_policy(self):
        item = self.item(role="body_flow", reason="explanation edited")
        item.bbox = (20, 30, 280, 48)
        item.text = "完整的中文正文需要在有限空间中完整保留。" * 3
        plan = self.plan(item)
        self.assertTrue(layout.validate_plan_text_fit(plan))
        layout.fit_compact_body_flow_items(plan)
        self.assertEqual(layout.validate_plan_text_fit(plan), [])
        self.assertEqual(item.font_policy, "compact_body_flow")
        self.assertEqual(layout.validate_plan_style_policy(plan), [])

        split_item = self.item(role="body_flow", policy="source_adapted", size=10)
        split_item.text *= 15
        split_item.bbox = (20, 10, 280, 250)
        split_item.component_id, split_item.component_kind = "component", "translated_text"
        split_plan = self.plan(split_item)
        split_plan.items.append(render_plan.RenderItem("original_image_clip", ["figure"], (20, 100, 280, 150)))
        layout.split_translated_text_around_protected(split_plan)
        text_items = [v for v in split_plan.items if v.kind == "translated_text"]
        self.assertGreater(len(text_items), 1)
        for v in text_items:
            self.assertEqual((v.layout_role, v.font_policy, v.component_id, v.component_kind),
                             ("body_flow", "source_adapted", "component", "translated_text"))

    def test_objects_and_json_enforce_same_explicit_font_policy(self):
        for size, valid in ((8.0, True), (1.0, False)):
            for reason in ("", "anything", "body_flow_compact"):
                plan = self.plan(self.item(role="body_flow", policy="compact_body_flow", size=size, reason=reason))
                payload = render_plan.render_plan_to_json(plan)
                self.assertEqual((payload["render_items"][0]["layout_role"], payload["render_items"][0]["font_policy"]),
                                 ("body_flow", "compact_body_flow"))
                for rep in (plan, render_plan.render_plan_from_json(payload)):
                    with self.subTest(size=size, reason=reason, rep=type(rep).__name__):
                        self.assertEqual(not qa_visual.detect_style_issues(rep), valid)

    def test_reference_and_footer_content_policies_do_not_read_reason(self):
        for reason in ("reference_original", "explanation edited"):
            item = self.item(style="reference", reason=reason)
            item.kind = "original_selectable_text"
            self.assertTrue(pipeline._validate_plan_content_policies(self.plan(item, "reference")))
        for reason in ("journal_footer", "explanation edited"):
            item = self.item(role="journal_footer", style="footer", reason=reason)
            plan = self.plan(item, "footer")
            plan.items.append(copy.deepcopy(item))
            self.assertTrue(pipeline._validate_plan_content_policies(plan))

    def test_merging_preserves_font_layout_and_source_role_invariants(self):
        first = self.item(size=10.8)
        second = self.item(policy="source_adapted", size=10)
        second.source_ids, second.bbox = ["second"], (20, 92, 280, 152)
        plan = self.plan(first)
        plan.items.append(second)
        plan.coverage.append(render_plan.CoverageSource("second", "body"))
        pipeline.merge_adjacent_body_text_flows(plan)
        self.assertEqual(len(plan.items), 2)
        self.assertTrue(layout.validate_plan_style_policy(plan))

        for role, cls in (("mixed_visual_body", "reference"), ("bogus", "body")):
            with self.subTest(role=role, cls=cls):
                a, b = self.item(role=role), self.item()
                b.source_ids, b.bbox = ["second"], (20, 92, 280, 152)
                p = self.plan(a, cls)
                p.items.append(b)
                p.coverage.append(render_plan.CoverageSource("second", "body"))
                pipeline.merge_adjacent_body_text_flows(p)
                self.assertEqual(len(p.items), 2)
                self.assertTrue(layout.validate_plan_style_policy(p))

        mixed_ref = self.item(role="body_flow")
        mixed_ref.source_ids.append("reference")
        ref_plan = self.plan(mixed_ref)
        ref_plan.coverage.append(render_plan.CoverageSource("reference", "reference"))
        self.assertTrue(layout.validate_plan_style_policy(ref_plan))

    def test_editing_all_fixture_reasons_does_not_change_final_layout_or_style_checks(self):
        root = Path(__file__).parent / "fixtures/pdf_render"
        for document in ("bert", "wait-free"):
            for fixture in iter_render_plan_fixtures(root, document):
                with self.subTest(document=document, page=fixture.page_num):
                    original = fixture.plan
                    edited = copy.deepcopy(original)
                    for item in edited.items:
                        item.fallback_reason = "edited explanation"
                    for plan in (original, edited):
                        pipeline.normalize_vector_text_layout(plan, plan.page_size)
                    self.assertEqual([(i.bbox, i.text, i.font_size, i.style_name, i.layout_role, i.font_policy) for i in edited.items],
                                     [(i.bbox, i.text, i.font_size, i.style_name, i.layout_role, i.font_policy) for i in original.items])
                    self.assertEqual(layout.validate_plan_style_policy(edited), layout.validate_plan_style_policy(original))


if __name__ == "__main__":
    unittest.main()
