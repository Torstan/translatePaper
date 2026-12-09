# AGENTS.md

This file applies to the whole repository. Follow it whenever you modify code,
tests, fixtures in this project.

## Engineering Principles

- Prefer general design improvements over case-by-case patches. A reported PDF
  defect should normally become a classification rule, layout invariant, QA
  check, fixture, or regression test that protects a class of documents.
- Do not add one-off exceptions keyed to a paper title, page number, exact text
  snippet, or temporary output artifact unless the behavior is explicitly
  documented as data-specific and covered by a test explaining why it is safe.
- Keep complexity visible. If a change adds branching, fallback paths, or new
  heuristics, document the invariant it enforces and the failure mode it avoids.
- Preserve existing behavior unless user request clearly requires changing it. 
  When behavior changes, update tests and notes to make the new contract explicit.
- Use deterministic code for deterministic work. Do not ask Codex or another
  model to make decisions that can be handled by parser logic, geometry checks,
  layout rules, or tests.

## Before Editing

- Read the relevant modules and immediate callers before changing code.
- For user-reported visual issues, first turn the issue into a fixture or
  failing regression where practical. The expected fix should be observable
  without relying on live Codex calls.

## Translation Architecture Boundaries

See the [architecture overview](architecture.html), the [CLI and pipeline
contracts](README.md#requirements) and the [shared validation decision](DECISIONS.md).
The single-PDF and directory CLIs call `pipeline.translate_document`.
The following boundaries apply to both entry points.

- Source analysis (`classify.py`, `regions.py`, `pipeline.analyze_page_source`)
  owns content roles, visual region clustering, source identity, reading
  relationships, duplicate detection, and per-page dimensions. Translation
  results, model choice, and worker count must not redefine those source facts.
  Keep source page numbers distinct from output page numbers.
- Translation (`translation_batch.py`, `pipeline.translate_pages`) owns task
  construction, response validation, cross-page boundary repairs, and final
  text normalization. Downstream rendering receives final translations, not raw
  responses or repair steps. Worker count controls execution concurrency, not
  task content.
- Rendering planning (`pipeline.build_page_render_plan`, `render_plan.py`)
  chooses how each source item is represented and records its source mapping
  and coverage obligation. Single-pass layout (`pipeline.layout_page_plan`,
  `layout.py`) chooses geometry and compact body font fit (`5.0pt..9.2pt`)
  within fixed `DOCUMENT_STYLES`; it must not rewrite translations or
  reclassify source content. Diagnostic reasons such as `fallback_reason` do
  not grant layout or font permissions.
- After layout, `pipeline.validate_final_page_plan` validates coverage,
  source-image coverage, exact-once text conservation, bounds, protected
  overlaps, layer exclusivity, text overlaps, style hierarchy, and text fit
  before drawing. Structural errors block drawing regardless of optional QA
  settings; optional QA (`pipeline.run_qa_for_job`) adds translation-quality,
  blank-clip (via PyMuPDF), output-page-count, and backtranslation checks.
- PDF drawing (`render_pdf.py`, `pipeline.write_vector_pdf`) consumes the
  checked vector plan without inventing new content, fallbacks, or geometry.
  Native source images are planned before layout; drawing does not copy images
  outside the plan.
- Ordinary callers use `pipeline.translate_document`; internal orchestration
  uses complete translation and final-plan operations rather than sequencing
  internal stages. Reuse existing modules and records; add files, stage types,
  or registries only for demonstrated responsibilities.
- Cache extraction and model calls when their actual inputs justify reuse. Keep
  final plans (`page-NNN.render-plan.json`) and QA reports as traceable
  diagnostic artifacts; optional QA acceptance remains a policy decision,
  separate from mandatory pre-draw checks.

## Translation And Rendering Rules

- Titles, headings, subheadings, body text, references, headers/footers, figures,
  formulas, tables, code blocks, and unknown content must remain distinguishable
  in render plans and coverage ledgers.
- Text fit validation and final PDF drawing must use the same wrapping, font
  selection, font-size, and line-height rules.
- Unknown or unsupported non-trivial source content must be preserved and
  reported. It must not be silently dropped.
- Visual regions should protect source figures, formulas, tables, code, and
  other non-translated content without swallowing nearby body prose.
- Fallbacks must be explicit in render items, coverage ledgers, and QA reports.
  Avoid hidden fallbacks that make generated PDFs look successful while losing
  source content.

## Tests And Fixtures

- Every bug fix should add or update a focused test unless the change is purely
  documentation or the existing test already fails for the reported problem.
- Prefer fixture-based tests for rendering defects. They should encode the page
  data, translations, and expected render-plan assertions needed to reproduce
  the issue; `tests/test_pdf_render_fixtures.py` also runs mandatory layout,
  style, fit, and content-conservation checks directly against the tracked
  golden plans.
- Tests should verify intent, not only implementation details. A future change
  that reintroduces overlap, clipping, style drift, missing coverage, or dropped
  content should fail clearly.
- Keep generated caches and local output artifacts out of commits unless they
  are intentional fixtures.

## Required Verification Before Commit

Run the complete discovered suite and compile production and test modules. The
vendored native extensions on macOS require CPython 3.12.

```bash
PYTHONPATH=vendor PYTHONPYCACHEPREFIX=/tmp/translatePaper_pycache \
  python3.12 -m unittest discover -s tests -p "test_*.py" -v
PYTHONPYCACHEPREFIX=/tmp/translatePaper_pycache \
  python3.12 -m py_compile *.py tests/*.py
```

The seven tracked fixture pages run offline without Codex calls or external
local caches.

For rendering or visual-QA changes, run at least one deterministic sample or
fixture path that writes render plans and visual-QA reports. Inspect the report
for issue counts and artifact paths before claiming the change is complete.

## Commit Discipline

- Do not commit unless the regression commands above pass, or clearly state why
  a command could not be run.
- Review `git status --short` before staging. Separate intended source, test,
  spec, and fixture changes from generated files such as `__pycache__/`, `tmp/`,
  `work/`, and `output/`.
- Do not revert unrelated user changes. If unrelated dirty files exist, leave
  them untouched and mention the dirty state when handing off.
