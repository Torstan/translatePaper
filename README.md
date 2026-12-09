# translatePaper

Translates English PDF papers to vector Chinese PDFs using PyMuPDF and Codex CLI, preserving original page numbering, figures, formulas, tables, code listings, and references.

## Modules

- `translate_pdf_parallel.py`: unified CLI for single-PDF (`--pdf`), two-stage agent translation (`--export-batches` / `--translations`), and batch directory (`--source-dir` / `--target-dir`) runs with sorted summaries.
- `pipeline.py`: shared `translate_document()`, `export_translation_batches()`, and `render_document_with_translations()` workflows, PyMuPDF source extraction, analysis, render planning, pre-draw validation, and PDF writing.
- `skills/translate-paper/`: cross-agent skill (`SKILL.md`, symlink-safe `scripts/translate_paper.sh`, and `scripts/install_skill.sh`) shared between Antigravity (`~/.agents/skills/translate-paper`) and Codex (`~/.codex/skills/translate-paper`).
- `translation_batch.py`: fixed batch execution, request-key resume cache, atomic incremental saves, and model retries.
- `classify.py`: text role classification, bibliography continuation, heading pairing, and source-evidenced running-header detection.
- `regions.py`: visual region clustering, merging, and prose-safe clip capping.
- `render_plan.py`: rectangle geometry primitives, `PageRenderPlan` / derived ledger, JSON plan snapshots, and mandatory layout/coverage/exclusivity validators.
- `layout.py`: source-aligned `derive_document_styles` (with `DOCUMENT_STYLES` fallback), bold sans-serif headings + serif body/reference typography, Chinese Kinsoku line wrapping, Latin-1/Greek glyph routing, pure-geometry box expansion/rebalancing, compact body shrink on unexpandable boxes, image-overlap avoidance, and style/fit/drawn-geometry validators.
- `render_pdf.py`: PyMuPDF vector text drawing (bold headings, serif body, bold caption labels), decorative background card/rule redrawing, and high-resolution (`300 dpi` default) uniform visual/native source-image clips.

## Requirements

Python 3.12+ (with vendored `PyMuPDF` on macOS via `PYTHONPATH=vendor`; `Pillow` is used only by tests) and Codex CLI. Vector rendering uses PyMuPDF's built-in `china-s`/`hebo` bold sans-serif for headings and `china-ss`/`tiro` serif for body/captions/references (plus an optional system math font such as STIX/Noto/LM Math for mathematical and Greek symbols). Poppler `pdftotext`, XeLaTeX, raster render mode, cross-page LLM repair, and post-render backtranslation QA have been retired (see `DECISIONS.md`).

The unified CLI (`translate_pdf_parallel.py`) calls `pipeline.translate_document()` with explicit `DocumentOptions`. Batches are grouped per page (default 7,000 characters); worker count controls execution concurrency without changing prepared batch boundaries.

Cached translations are reused only when the actual request matches the SHA-256 request key (source text, prompt/schema, model, reasoning effort). Failed commands, stale output, invalid fields, and missing, extra, or duplicate IDs cannot enter the cache, and each completed batch is saved atomically. Legacy responses without request keys are rerun. An empty page selection fails before model execution or PDF drawing.

Python consumers import the implementation from `pipeline`, not the CLI script. `translate_pages` owns grouping, cache recovery, response validation, and deterministic text cleanup (`finalize_translations`), leaving cached raw responses untouched so resuming never strips a running header twice. Offline fixtures containing raw responses call `finalize_translations` before planning.

`build_final_page_plan` combines planning, pure-geometry layout (`layout_page_plan`), mandatory pre-draw validation, and diagnostic plan saving. `PageRenderPlan.coverage` records source obligations and explicit skips; `ledger` and `protected_boxes` are derived from `plan.items` and must not be updated separately. Layout never mutates, merges, or splits translated text. Validation enforces coverage, source-image coverage, exact-once text conservation, bounds, protected overlap (>6pt vertically and >5% of smaller area), drawn-line geometry overlap against protected clips and page width, layer exclusivity (no block in both layers; visual clips cannot overcapture translated source boxes), text overlap (>3pt vertically and >12% of smaller area), source-aligned style hierarchy (`title > heading > subheading > body >= caption >= reference >= footnote`), document-wide same-tier font uniformity (`validate_document_constraints`), and text fit. Failed validation writes diagnostic results, closes PDF resources, and leaves any existing output PDF unchanged.

Vector drawings (`page.get_drawings()`) and native source images (`get_image_info`) are extracted during source analysis: prose background cards and standalone divider rules are separated into `background_drawings` (redrawn behind text), while composite diagram shapes/icons, rule-bounded tables, and rotated margin text become intact `original_image_clip` regions (`300 dpi` default). Independent figure/table captions outside drawing-backed visual boxes are translated in `caption` style. Selectable original text may overlay a native source image where its source block covers the intersection. Full-page background and small edge-icon filters remain active.

Embedded running headers are removed only with source evidence: a repeated margin line across pages or separated rows in the extracted PDF geometry. If a translated line cannot be matched to the confirmed source header, it is preserved.

Reference entries remain in their original language; extraction line breaks are reflowed as spaces without changing the words.

## Usage

Single PDF (Codex CLI):

```bash
PYTHONPATH=vendor python3.12 translate_pdf_parallel.py --pdf paper.pdf --pdf-output paper-Chinese.pdf
```

Two-stage Agent-direct translation (no `codex` CLI required):

```bash
# 1. Export per-batch input JSON and manifest
PYTHONPATH=vendor python3.12 translate_pdf_parallel.py --pdf paper.pdf --export-batches

# 2. Write <prefix>.out.json files ({"items": [{"id": "...", "translation": "..."}]})
#    inside the reported batches_dir, then validate and render the vector PDF:
PYTHONPATH=vendor python3.12 translate_pdf_parallel.py --pdf paper.pdf \
  --translations work/jobs/paper/agent_batches --pdf-output paper-Chinese.pdf
```

Cross-agent Skill installation (Antigravity + Codex):

```bash
skills/translate-paper/scripts/install_skill.sh --target all
skills/translate-paper/scripts/install_skill.sh --check
```

Batch directory:

```bash
PYTHONPATH=vendor python3.12 translate_pdf_parallel.py --source-dir /path/to/pdfs --target-dir /path/to/output --document-workers 1 --page-workers 2 --continue-on-error
```

Output: `<original-name>-Chinese.pdf`.

Test two pages by adding `--include paper.pdf --page-start 1 --page-end 2`.

Common options: `--force`, `--retranslate`, `--refresh-source`, `--batch-chars`, `--page-workers`, `--model`, `--reasoning-effort`.

Intermediate files: `work/jobs/<pdf-stem>/`. Directory summary: `work/parallel_translation_summary.md` and `.json`. Page plan snapshots: `work/jobs/<pdf-stem>/plans/page-NNN.render-plan.json`.

## Fixture Workflow

Page-level visual regression fixtures live under `tests/fixtures/pdf_render/`:

```text
source_pages/<document>/page-NNN.json
translations/<document>/page-NNN.json
expected_plans/<document>/page-NNN.json
```

Run the full regression suite and compilation check:

```bash
PYTHONPATH=vendor PYTHONPYCACHEPREFIX=/tmp/translatePaper_pycache \
  python3.12 -m unittest discover -s tests -p "test_*.py" -v
PYTHONPYCACHEPREFIX=/tmp/translatePaper_pycache \
  python3.12 -m py_compile *.py tests/*.py
```
