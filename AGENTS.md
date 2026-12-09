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
The unified CLI (`translate_pdf_parallel.py`, supporting `--pdf`,
`--export-batches`, `--translations`, and `--source-dir`) calls
`pipeline.translate_document`, `pipeline.export_translation_batches`, or
`pipeline.render_document_with_translations`. The cross-agent skill under
`skills/translate-paper/` wraps this CLI via `scripts/translate_paper.sh`
without duplicating production code or `vendor/`. The following boundaries
apply to all callers.

- Source extraction and analysis (`classify.py`, `regions.py`,
  `pipeline.extract_pdf_source`, `pipeline.analyze_page_source`) own PyMuPDF
  block/line/typography extraction (`font_size`, `is_bold`, `is_italic`,
  `is_rotated`, `lead_bold`, `has_math_font`), typographic splitting of merged
  heading+body source blocks, vector drawing/native-image extraction, content
  roles, drawing-backed visual/table/formula region clustering, background
  card/rule separation, source identity, duplicate detection, and per-page
  dimensions.
  Translation results, model choice, and worker count must not redefine those
  source facts. Keep source page numbers distinct from output page numbers.
- Translation (`translation_batch.py`, `pipeline.translate_pages`) owns fixed
  batch construction, request-key caching, response validation, and
  deterministic text cleanup (`finalize_translations`). Downstream rendering
  receives final translations without mutating cached raw responses. Worker
  count controls execution concurrency, not task content.
- Rendering planning (`pipeline.build_page_render_plan`, `render_plan.py`)
  chooses how each source item is represented and records its source mapping
  and coverage obligation. Pure-geometry layout (`pipeline.layout_page_plan`,
  `layout.py`) uses a single document-wide source-aligned style table
  (`layout.derive_document_styles`, falling back to `DOCUMENT_STYLES` when
  source blocks lack font metadata) and adjusts only box geometry and bounded
  compact body fit without rewriting, merging, or splitting translated text or
  reclassifying source content.
- After layout, `pipeline.validate_final_page_plan` validates coverage,
  source-image coverage, exact-once text conservation, bounds, protected
  overlaps, drawn-line geometry overlaps, layer exclusivity, text overlaps,
  style hierarchy, and text fit before drawing; `pipeline.validate_document_constraints`
  enforces cross-page font uniformity and hierarchy monotonicity before saving
  the PDF. Structural errors always block drawing and leave existing output
  PDFs unchanged.
- PDF drawing (`render_pdf.py`, `pipeline.write_vector_pdf`) consumes the
  checked vector plan without inventing new content, fallbacks, or geometry.
  Non-diagram background cards and divider rules are redrawn before clips and
  text; native source images and drawing-backed visual/table regions render
  uniformly as high-resolution (`300 dpi` default) page clips.
- Ordinary callers use `pipeline.translate_document` (end-to-end Codex runs) or
  the two-stage pair `pipeline.export_translation_batches` +
  `pipeline.render_document_with_translations` (agent-direct/external
  translations); internal orchestration uses complete translation and
  final-plan operations rather than sequencing internal stages. Reuse existing
  modules and records; add files, stage types, or registries only for
  demonstrated responsibilities.
- Cache extraction and model calls when their actual inputs justify reuse. Keep
  final plans (`page-NNN.render-plan.json`) as traceable diagnostic artifacts.

## Unified Document Constraints (Mandatory)

All code, layout, classification, and rendering modifications MUST obey the
following document-agnostic constraints, enforced by pre-draw page validation
(`pipeline.validate_final_page_plan`) and document-wide validation
(`pipeline.validate_document_constraints`):

### Typography & Font Uniformity (`C-TYPO`)
- **`C-TYPO-1` (Source-aligned document style table)**: Derive a single
  document-wide style table (`layout.derive_document_styles`) from source PDF
  block typography (`title`, `heading`, `subheading`, `body`, `caption`,
  `footnote`, `reference`, `page_number`), falling back to `DOCUMENT_STYLES`
  only when source blocks lack font metadata (e.g. offline JSON fixtures).
- **`C-TYPO-2` (Strict hierarchy monotonicity)**: Across the document, heading
  levels must be strictly ordered and visually distinct:
  `title > heading > subheading > body >= caption >= reference >= footnote`
  (minimum separation `>= 0.5pt` between heading/body tiers).
- **`C-TYPO-3` (Document-wide same-tier uniformity & compact spacing)**: All
  non-compact items of a given style class (`title`, `heading`, `subheading`,
  `body`, `caption`, `reference`, `footnote`) must share the exact same font
  size across every page (tolerance `<= 0.01pt`). Intra-block paragraph/list
  breaks use controlled `paragraph_spacing` rather than full blank-line height
  inflation; prefer vertical flow rebalancing over per-block shrinking and avoid
  arbitrary per-block body font drift.
- **`C-TYPO-4` (Structural headings protected)**: Large bold banners (e.g.
  `Appendix`), multi-line numbered/lettered headings (`1\nIntroduction`,
  `2.1\n...`, `A\n...`), and `References` headings must never be dropped as
  running headers or downgraded to body/tiny reference font sizes.
- **`C-TYPO-5` (Heading purity & running-header exclusion)**: Merged source
  blocks containing standalone bold heading lines followed by regular body
  lines must be split at their visual-line typographic boundary during
  extraction. Run-in subsubsections (`3.2.1 Title. Body prose...`) and
  multi-sentence prose blocks must classify as `body`; `validate_plan_style_policy`
  rejects prose-length or multi-sentence `heading`/`subheading` items before
  drawing. Repeating top/bottom margin running headers/footers on pages `> 1`
  (including `page_num + author` and `title + page_num` bands) must classify as
  `header_footer` and never be promoted to `heading` or `body`.

### Visual & Table Completeness (`C-VIS`)
- **`C-VIS-1` (Composite vector/raster figures intact)**: Cluster vector
  drawings (`page.get_drawings()` shapes/lines/arrows) and embedded raster
  images (`get_image_info`, including raster-only figure pages without vector
  drawings) with internal text labels into complete `original_image_clip`
  regions (excluding prose background cards). Never split a diagram into
  isolated icons + floating translated labels, and always translate independent
  figure captions outside the graphic box in `caption` style.
- **`C-VIS-2` (Rule-bounded tables & display math intact)**: Preserve
  horizontal-rule-bounded tables (e.g. booktabs rules anchored by `Table N`
  captions or beside figure diagrams) and multi-line display equations
  (including math-font vector/matrix equations anchored by `(N)` labels) intact
  as `original_image_clip` regions. Do not cluster short equation fraction bars
  into fake tables or absorb full prose sentences containing inline math into
  formula regions. Independent captions outside the figure or table box are
  translated in `caption` style.
- **`C-VIS-3` (Rotated margin text preserved)**: Non-horizontal rotated text
  (e.g. 90-degree vertical arXiv margin stamps where `abs(dir[1]) > 0.5`) must
  be preserved in-place as `original_image_clip`, never redrawn horizontally.
- **`C-VIS-4` (Crisp resolution & layer exclusivity)**: Clip visual regions at
  high resolution (`300 dpi` default) with strict image/text layer exclusivity
  and zero overcapture of external body prose.

### Zero-Overlap & Anti-Clipping Geometry (`C-LAY`)
- **`C-LAY-1` (Zero text-on-image overlap)**: Neither nominal text boxes nor
  actual drawn lines (`layout.validate_plan_drawn_geometry`) may encroach on
  protected `original_image_clip` regions (preserving the explicit selectable
  original-text overlay contract on native background images).
- **`C-LAY-2` (Zero text-on-text overlap)**: No two text items may
  significantly overlap on a page (covering headings, authors/affiliations,
  body, lists, captions, footnotes, and non-nested references).
- **`C-LAY-3` (Zero page-edge clipping)**: All text lines (checking both right
  and bottom drawn boundaries in `layout.validate_plan_drawn_geometry`) and
  image clips must fit within `[0, page_width] x [0, page_height]` and pass
  exact `fit_text_box` height checks using the same wrapping and metrics as PDF
  drawing.

### Aesthetic & CJK Typesetting (`C-AES`)
- **`C-AES-1` (Weight, serif pairing, and glyph routing)**: Render heading
  tiers (`title`, `heading`, `subheading`) in bold sans-serif (`china-s` vector
  bold + `hebo`), and body/captions/footnotes/references in academic serif
  (`china-ss` + `tiro`), with full Latin-1 accented character support,
  normalized Latin apostrophes, invisible variation-selector cleanup, and
  complete Greek/math/arrow/operator/letterlike symbol routing to
  `STIXTwoMath`, avoiding bulky embedded TTC font bloat.
- **`C-AES-2` (Chinese Kinsoku & punctuation cleanup)**: Line wrapping must
  enforce Chinese punctuation avoidance (no forbidden closing/ending
  punctuation at line starts; no stranded opening brackets at line ends), and
  deterministic cleanup strips stray spaces adjacent to fullwidth CJK
  punctuation without violating exact-once text conservation.
- **`C-AES-3` (Structural page decorations & page numbers)**: Redraw
  non-diagram decorative cards (e.g. shaded abstract panels) and divider rules
  behind text, and preserve clean bottom-centered page numbers.
- **`C-AES-4` (Bibliography entry separation)**: Multi-entry reference blocks
  must preserve per-entry line breaks (e.g. `[1]`, `[2]`, ...) while reflowing
  soft line wraps inside each individual entry.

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
- Fallbacks must be explicit in render items and coverage ledgers.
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

For rendering or layout changes, run at least one deterministic sample or
fixture path that writes render plans (`page-NNN.render-plan.json`). Inspect
the plan's `validation_results` for issue counts and artifact paths before
claiming the change is complete.

## Commit Discipline

- Do not commit unless the regression commands above pass, or clearly state why
  a command could not be run.
- Review `git status --short` before staging. Separate intended source, test,
  spec, and fixture changes from generated files such as `__pycache__/`, `tmp/`,
  `work/`, and `output/`.
- Do not revert unrelated user changes. If unrelated dirty files exist, leave
  them untouched and mention the dirty state when handing off.
