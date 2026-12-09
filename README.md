# translatePaper

Translates English PDF papers to Chinese PDFs. It extracts text, uses Codex CLI, and renders Chinese back to pages. Supports batch jobs, resume, and QA. It keeps the same page id.

## Scripts

- `translate_pdf_parallel.py`: batch CLI; selects documents, schedules jobs and writes summaries.
- `translate_pdf_via_codex.py`: single-PDF CLI.
- `pipeline.py`: shared `translate_document()` workflow, source analysis, rendering and QA orchestration.
- `translation_batch.py`: fixed batch execution, resume, incremental cache saves and model retries.
- `backtranslate_check.py`: standalone semantic backtranslation QA.

## Requirements

Python 3.12+ (with vendored `PyMuPDF` on macOS via `PYTHONPATH=vendor`; `Pillow` is used only by tests), Codex CLI, and Poppler (`pdftotext`). Vector rendering uses PyMuPDF's built-in `china-s` CJK font (and an optional system math font such as STIX/Noto/LM Math for mathematical symbols).

Vector PDF rendering uses PyMuPDF; XeLaTeX and `.tex` files are not used, and
the former raster render mode has been retired (see `DECISIONS.md`).

Serial and parallel entry points both generate missing cross-page sentence
repairs before vector rendering. Translation batches and sentence
repairs share command execution and retries: failed commands, stale output,
invalid fields, and missing, extra, or duplicate IDs/keys cannot enter the cache.
An empty repair prefix is valid; an empty repaired sentence is not.

Both CLIs call `pipeline.translate_document()` with explicit `DocumentOptions`.
Both group within each page. The single-PDF CLI defaults to 10,000 characters
and does not run optional QA; the batch CLI defaults to 7,000 characters and
runs QA unless `--no-qa` is given. Worker count
controls execution concurrency without changing the prepared batch boundaries.

Both CLIs reuse only validated responses whose actual request matches the cache
key, including source text, context, prompt/schema, model and reasoning effort.
They atomically save each successfully collected batch result. ID overlap alone
does not establish freshness; legacy responses without request keys are rerun.
An empty page selection fails before model execution or PDF drawing.

Python consumers import the implementation from `pipeline`, not the CLI scripts.
The existing command names and flags remain available.

`translate_pages` owns grouping, cache recovery, response validation, boundary
repairs and deterministic text normalization, returning final translations and
the requested source-block count. The response cache stays unmodified by repairs
and cleanup so resuming cannot strip a sentence prefix twice.
`write_vector_pdf` consumes those final translations directly. Python callers
should use the complete `translate_document` workflow; offline fixtures
containing raw responses use `finalize_translations` before planning.

`build_final_page_plan` combines planning, single-pass layout adaptation
(`layout_page_plan`), mandatory pre-draw validation and diagnostic saving. It
returns `PageRenderPlan` or raises; when `job_paths` requests artifacts, the
failed plan is recorded as well. `PageRenderPlan.coverage` records source
obligations and explicit skips; `ledger` and `protected_boxes` are derived from
the current render items and must not be updated separately. Layout and
validation share the protected-region overlap predicate (over 6pt vertically and
over 5% of the smaller box's area) and text-overlap predicate (over 3pt
vertically and over 12% of the smaller box's area). Shared source IDs do not
exempt overlapping text; disjoint fragments remain valid. Connected source-ID
groups are verified for exact-once translated content conservation, unchanged
punctuation/case, and source order.

Native source images are planned before text layout, using occurrence IDs such
as `p001i0000` in render items and coverage entries. `source_image_xref` selects
a native resource (positive) or PDF page crop (zero); absent means a visual
region crop. Masks, grouped rows and overlapping images use page crops. Off-page
images preserve their visible intersection using a crop. Existing visual clips
share image coverage rather than drawing the same area twice. Selectable
original text may overlay a native source image where its source block covers
the intersection. Final validation checks each original image obligation after
layout; drawing does not copy images outside the plan. Full-page background and
small edge-icon filters remain unchanged.

Rendering uses fixed `DOCUMENT_STYLES` hierarchy (allowing overflowing body text
to shrink down to 5.0pt) and reports overflow rather than silently falling back
during drawing. Coverage validation uses the document classifier's
trivial-content rule in every entry point.

## Usage

```bash
PYTHONPATH=vendor python3.12 translate_pdf_parallel.py --source-dir /path/to/pdfs --target-dir /path/to/output --document-workers 1 --page-workers 2 --continue-on-error
```

Output: `<original-name>-Chinese.pdf`.

Test two pages by adding `--include paper.pdf --page-start 1 --page-end 2 --no-qa`.

Common options: `--force`, `--retranslate`, `--refresh-source`, `--no-qa`,
`--strict-qa`, `--qa-mode all`, and `--qa-sample-size N`.

Intermediate files: `work/jobs/<pdf-stem>/`. Summary: `work/parallel_translation_summary.md`.

## QA Artifacts

Vector rendering writes page render plans under:

```text
work/jobs/<pdf-stem>/plans/page-NNN.render-plan.json
```

Each plan records its source `page_num`, one-based `output_page_num`, and actual
`page_size` in PDF points, along with `render_items`, derived `coverage_ledger`,
`protected_regions`, and `validation_results` as a diagnostic JSON snapshot.

Vector rendering validates the final layout before drawing each page, including
coverage, source-image coverage, exact-once translated text conservation,
bounds, protected geometry, layer exclusivity (no block rendered in both image
and text layers; visual clips cannot overcapture translated source boxes), text
overlap, style hierarchy, and text fit. Visual blocks require image clips even
when their OCR text is trivial; a text item with the same source ID does not
fulfill that obligation. These checks run even with optional QA disabled.
Failed validation writes all check results, closes PDF resources, and leaves an
existing output PDF unchanged. A report-write failure does not replace the
validation error.

When QA is enabled, unified deterministic quality checks (including blank-clip
detection via PyMuPDF, output PDF page-count validation, and translation quality)
are written to:

```text
work/jobs/<pdf-stem>/deterministic_quality_report.json
work/jobs/<pdf-stem>/deterministic_quality_report.md
```

Deterministic checks and backtranslation run independently before `--strict-qa`
applies acceptance checks. `work/jobs/<pdf-stem>/qa_summary.json` records the
deterministic summary and semantic `completed` / `failed` / `not_run` status; a
backtranslation failure leaves the deterministic report available and still
fails the job.

Use non-strict QA while exploring defects. Use `--strict-qa` before accepting a
batch to fail on deterministic quality errors. QA runs after PDF writing;
rejection by optional QA does not remove or roll back that PDF.

Embedded running headers are removed only with source evidence: a repeated margin
line across pages or separated rows in the extracted PDF geometry. Cleanup happens
before translation lines are joined. If a translated line cannot be matched to the
source header, it is preserved; paper titles and author names are not deletion rules.

## Fixture Workflow

Page-level visual regression fixtures live under `tests/fixtures/pdf_render/`.
For a user-reported visual defect, add the smallest page fixture that reproduces
the issue:

```text
source_pages/<document>/page-NNN.json
translations/<document>/page-NNN.json
expected_plans/<document>/page-NNN.json
```

Then run:

```bash
PYTHONPATH=vendor PYTHONPYCACHEPREFIX=/tmp/translatePaper_pycache python3.12 -m unittest \
  tests.test_pdf_render_fixtures -v
```

Render representative output pages to PNG with Poppler when layout changes:

```bash
pdftoppm -png -f 1 -l 1 translated.pdf output/page
```
