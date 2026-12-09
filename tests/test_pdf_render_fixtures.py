import unittest
from pathlib import Path
from unittest import mock

import layout
import pipeline as pdf
import render_plan
from tests.pdf_render_fixture_runner import assert_render_plan_fixture, iter_render_plan_fixtures

FIXTURE_ROOT = Path(__file__).resolve().parent / "fixtures" / "pdf_render"
PAGE_SIZE = (623, 801)


class PdfRenderFixtureRunnerTests(unittest.TestCase):
    def test_golden_pages_build_and_match_render_plan_contracts_without_codex(self):
        for document, expected_pages in (("wait-free", [3, 15, 17, 25]), ("bert", [9, 12, 15])):
            seen = []
            with mock.patch.object(pdf.translation_batch, "run_batches", side_effect=AssertionError("Codex translation was invoked")):
                for fixture in iter_render_plan_fixtures(FIXTURE_ROOT, document, page_size=PAGE_SIZE):
                    with self.subTest(document=document, page=fixture.page_num):
                        self.assertEqual(fixture.plan.page_num, fixture.page_num)
                        self.assertTrue(fixture.plan.items)
                        self.assertEqual(render_plan.validate_plan_layout(fixture.plan, PAGE_SIZE, fixture.blocks), [])
                        text_overlaps = render_plan.validate_plan_text_overlaps(fixture.plan)
                        if (document, fixture.page_num) == ("wait-free", 25):
                            # Raw OCR source blocks p025b0007..p025b0015 sit inside reference block p025b0006.
                            self.assertTrue(text_overlaps)
                        else:
                            self.assertEqual(text_overlaps, [])
                        style_errors = layout.validate_plan_style_policy(
                            fixture.plan,
                            check_heading_purity=(document, fixture.page_num) not in {("wait-free", 15), ("bert", 15)},
                        )
                        self.assertEqual(style_errors, [])
                        self.assertEqual(layout.validate_plan_text_fit(fixture.plan), [])
                        self.assertEqual(pdf.validate_plan_text_content(fixture.page_num, fixture.blocks, fixture.translations, fixture.plan), [])
                        assert_render_plan_fixture(fixture)
                        seen.append(fixture.page_num)
            self.assertEqual(seen, expected_pages)


if __name__ == "__main__":
    unittest.main()
