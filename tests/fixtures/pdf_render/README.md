# PDF Render Golden Fixtures

This directory stores page-level fixtures for deterministic PDF render-plan and visual QA regression tests.

Use a stable page prefix such as `wait-free/page-001` or a similarly scoped document/page identifier across fixture types. Later fixture data should keep matching page names in each directory:

- `source_pages/`: extracted source page block data.
- `translations/`: cached translations for translation-eligible source blocks.
- `expected_plans/`: expected render-plan assertions such as classifications, render kinds, styles, protected regions, and coverage requirements.

`tests/test_pdf_render_fixtures.py` validates every fixture against its
`expected_plans/` assertions and runs mandatory `render_plan.validate_plan_layout`,
`validate_plan_text_overlaps`, `layout.validate_plan_style_policy`,
`layout.validate_plan_text_fit`, and `pipeline.validate_plan_text_content` checks
directly on the built plan.

## User-Reported Visual Defect Workflow

When a user reports a visual defect in a translated PDF, convert it into a
fixture before accepting a renderer fix. Capture the source PDF, translated PDF,
page number, and the page-level render-plan artifact path from
`work/jobs/<pdf-stem>/plans/page-NNN.render-plan.json`. If available, also keep
the visual QA report and rendered PNG that show the defect.

Create the smallest page set that reproduces the defect. Prefer one page; add
adjacent pages only when cross-page context changes classification, headers,
references, or body flow. Keep the same document/page prefix under
`source_pages/`, `translations/`, and `expected_plans/` so the
fixture runner can compare all inputs for the same defect.

Build the failing fixture first:

1. Add extracted blocks to `source_pages/<document>/page-NNN.json`.
2. Add cached translations for translation-eligible blocks to
   `translations/<document>/page-NNN.json`.
3. Add expected classifications, render kinds, protected-region bboxes, style
   names, and coverage requirements to
   `expected_plans/<document>/page-NNN.json`.
4. Run the targeted fixture test and confirm it fails for the reported defect:

```bash
PYTHONPATH=vendor PYTHONPYCACHEPREFIX=/tmp/translatePaper_pycache python3.12 -m unittest tests.test_pdf_render_fixtures -v
```

Only after the failing fixture exists should the renderer, classifier, layout,
or QA code be changed. The fix is accepted when the new fixture passes together
with the layout and full regression suite:

```bash
PYTHONPATH=vendor PYTHONPYCACHEPREFIX=/tmp/translatePaper_pycache python3.12 -m unittest tests.test_pdf_render_fixtures tests.test_layout -v
```

## Layer & Coverage Assertions

Fixtures should assert both layer assignment and coverage obligations:
- `coverage_ledger_complete`: every non-empty source block has a single coverage ledger entry.
- `original_image_clip`: figure, table, formula, or code source IDs are preserved as image clips (optionally with `bbox_constraints`).
- `source_not_rendered_as`: visual or non-translated source IDs are not rendered in the forbidden layer (e.g. `translated_text` or `original_image_clip`).
- `translated_text` / `translated_text_style` / `translated_text_excludes`: translated prose and headings appear with expected text/style without leaked prefixes or headers.
- `reference_original_text` / `ledger_entry` / `ledger_entries`: reference blocks remain `original_selectable_text` while adjacent body/appendix blocks in another column remain `translated_text`.
- `max_visible_gap`: adjacent flow items do not leave excessive dead whitespace.
