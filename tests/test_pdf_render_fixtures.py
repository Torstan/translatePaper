import unittest
from pathlib import Path
from unittest import mock

import ownership
import qa_visual
import render_plan
import pipeline as pdf
from tests.pdf_render_fixture_runner import (
    RenderPlanFixture,
    assert_render_plan_fixture,
    iter_render_plan_fixtures,
)


FIXTURE_ROOT = Path(__file__).resolve().parent / "fixtures" / "pdf_render"
PAGE_SIZE = (623, 801)


class PdfRenderFixtureRunnerTests(unittest.TestCase):
    def test_golden_pages_build_and_match_render_plan_and_visual_qa_without_codex(self):
        for document, expected_pages in (("wait-free", [3, 15, 17, 25]), ("bert", [9, 12, 15])):
            seen = []
            with mock.patch.object(pdf.translation_batch, "run_batches", side_effect=AssertionError("Codex translation was invoked")):
                for fixture in iter_render_plan_fixtures(FIXTURE_ROOT, document, page_size=PAGE_SIZE):
                    with self.subTest(document=document, page=fixture.page_num):
                        self.assertEqual(fixture.plan.page_num, fixture.page_num)
                        self.assertTrue(fixture.plan.items)
                        self.assertEqual(render_plan.validate_plan_layout(fixture.plan, PAGE_SIZE), [])
                        geometry_issues = qa_visual.detect_geometry_issues(fixture.plan, PAGE_SIZE)
                        if (document, fixture.page_num) == ("wait-free", 25):
                            # Raw OCR source blocks p025b0007..p025b0015 sit inside reference block p025b0006.
                            self.assertEqual({i.category for i in geometry_issues}, {"text_overlap"})
                        else:
                            self.assertEqual(geometry_issues, [])
                        self.assertEqual(qa_visual.detect_style_issues(fixture.plan), [])
                        self.assertEqual(
                            [i for i in qa_visual.detect_ownership_issues(fixture.plan) if i.severity == "error"],
                            [],
                        )
                        assert_render_plan_fixture(fixture)
                        seen.append(fixture.page_num)
            self.assertEqual(seen, expected_pages)

    def test_fixture_runner_rejects_extra_duplicate_split_ledger_entries(self):
        plan = render_plan.PageRenderPlan(1)
        for kind, component_id, parent, box in (
            ("visual", "v", "", (0, 0, 80, 20)),
            ("translated_text", "t", "v", (0, 22, 80, 40)),
        ):
            plan.components.append(ownership.PageComponent(
                component_id, kind, ["b"], box, None, "inferred", ["mixed_visual_body_split"], parent,
            ))
            plan.coverage.append(render_plan.CoverageSource("b", "body", component_id=component_id, component_kind=kind))
            render_kind = "original_image_clip" if kind == "visual" else "translated_text"
            plan.items.append(render_plan.RenderItem(render_kind, ["b"], box, component_id=component_id))
        fixture = RenderPlanFixture(1, [{"id": "b", "text": "Mixed content."}], {},
                                    {"assertions": [{"expect": "coverage_ledger_complete"}]}, plan)
        assert_render_plan_fixture(fixture)
        plan.coverage.append(plan.coverage[-1])
        with self.assertRaisesRegex(AssertionError, r"duplicates=\['b'\]"):
            assert_render_plan_fixture(fixture)


if __name__ == "__main__":
    unittest.main()
