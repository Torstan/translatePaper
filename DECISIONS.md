# Translation pipeline decisions

## Shared evidence for source coverage and protected geometry

Accepted 2026-12-08 (partially superseded 2026-12-09 by [Single-layer plan validation and retirement of parallel ownership/QA/policy subsystems](#single-layer-plan-validation-and-retirement-of-parallel-ownershipqapolicy-subsystems) for the separate `ownership.py` and `qa_visual.py` layers; the shared trivial-content, protected-overlap, native-image overlay, and running-header evidence rules remain active). Source classification determines whether a block needs
coverage. Both ownership validation and the final ledger use that decision.
Decorated page numbers can be skipped. Four-digit numbers require coverage.

Layout, layer exclusivity and visual QA apply the same protected-region rule to
translated and selectable original text. An intersection must exceed both 6 PDF
points in height and 5% of the smaller area to count. The former 4-point layer
threshold could reject a layout that every other check accepted. Capture of
another component's source by an enlarged clip has a separate area budget.
A selectable original text item may overlap a native PDF image where its
own source component covers that intersection. Moving the text over a new
part of the image still triggers validation.

Running-header diagnostics use the source block's confirmed margin line. An
author or title at the start of ordinary prose provides insufficient evidence.
Revisit these thresholds or the source evidence requirement with a reproducible
page fixture. A change affects which plans pass validation before drawing.

## Single vector rendering pipeline and removal of unused modes

Accepted 2026-12-08 (partially superseded 2026-12-09 by [Single-layer plan validation and retirement of parallel ownership/QA/policy subsystems](#single-layer-plan-validation-and-retirement-of-parallel-ownershipqapolicy-subsystems) and [Minimalist single-CLI pipeline, PyMuPDF extraction, pure-geometry layout, and retirement of post-render QA and cross-page repair](#minimalist-single-cli-pipeline-pymupdf-extraction-pure-geometry-layout-and-retirement-of-post-render-qa-and-cross-page-repair) for `translate_pdf_via_codex.py`, which is merged into `translate_pdf_parallel.py`). Both CLIs (`translate_pdf_via_codex.py` and
`translate_pdf_parallel.py`) and `pipeline.py` now support only vector PDF
rendering; `--render-mode raster`, `qa_directory_backtranslation.py`,
unexposed options (`DocumentOptions.batch_scope`, `DocumentOptions.strict_body_flow`),
and the skipped local-cache suite `tests/test_waitfree_regression.py` are retired.

Vector rendering already preserves selectable text, native PDF images, and
pixel-trimmed visual clips, and runs the full ownership, coverage, geometry,
style, and text-fit checks before drawing. Maintaining a parallel raster
coordinate space (`layout.py`, `render_plan.py`, `render_pdf.py`, `pipeline.py`)
duplicated layout logic without vector-level QA guarantees and was unused in
default workflows. The standalone `qa_directory_backtranslation.py` wrapper
duplicated batch QA already executed inside `translate_pdf_parallel.py`, and
`tests/test_waitfree_regression.py` depended on uncommitted local files so all
49 tests skipped while the seven tracked golden fixtures in
`tests/fixtures/pdf_render/` cover the same defect classes offline.

Alternative considered: keeping raster behind a deprecated CLI flag. Rejected
because retaining the dual coordinate system preserves ongoing maintenance and
validation-drift cost with no active callers. Reversal is moderate (re-adding
a raster renderer from git history and defining its coordinate/QA contract).
Revisit only if a target document class cannot be rendered reliably as vector
PDF plus source-image clips and a concrete reproducible fixture demonstrates
the gap.

## Retirement of unvendored OCR, unused parsers, dormant splitters, and redundant PNG paths

Accepted 2026-12-08 (partially superseded 2026-12-09 by [Minimalist single-CLI pipeline, PyMuPDF extraction, pure-geometry layout, and retirement of post-render QA and cross-page repair](#minimalist-single-cli-pipeline-pymupdf-extraction-pure-geometry-layout-and-retirement-of-post-render-qa-and-cross-page-repair) for Poppler `pdftotext` extraction, which is replaced by direct PyMuPDF extraction). Four unused or redundant production subsystems are retired
to keep the vector pipeline lean and verifiable:

1. **Unvendored RapidOCR fallback and `--force-ocr`** (`pipeline.py`, `regions.py`,
   CLI flags): `rapidocr_onnxruntime` is not vendored or installed in this
   environment, and PyMuPDF already provides deterministic bounding-box fallback
   when `pdftotext` fails. Source extraction now relies solely on Poppler with
   PyMuPDF fallback; OCR-only page detection, `build_ocr_preserve_groups`, and
   `--force-ocr` are removed.
2. **`reference_signature` field parser** (`classify.py`, `render_plan.py`,
   `pipeline.py`): No production caller or validator consumed the parsed author/
   year/title signature dictionary. Reference detection now uses a lean boolean
   matcher while keeping reference-continuation semantics intact.
3. **Dormant splitters and ad-hoc classifiers** (`pipeline.py`, `layout.py`,
   `render_plan.py`, `classify.py`): `source_paragraph_render_items`,
   `first_page_title_metadata_render_items`, and the corresponding
   `source_paragraph` / `title_metadata` layout roles had zero tracked fixture
   triggers and are retired. Standalone profiler/YAML classifiers in
   `classify.py` are replaced by compiled code-line patterns.
4. **Unused QA PNG rendering and PIL clip re-cropping** (`qa_visual.py`,
   `render_pdf.py`): `render_pdf_pages_to_png` had no production consumers;
   `qa_visual.generate_visual_qa_report` still validates the output PDF's page
   count without writing `visual_qa/rendered_png/`. `render_pdf.render_plan_item`
   clips visual regions directly from the source PDF via PyMuPDF
   `insert_source_clip` (`get_pixmap` + `insert_image`) instead of re-cropping
   cached whole-page PNGs with Pillow.

Alternative considered: keeping dormant code behind flags or no-op shims.
Rejected because dead branches still expand validation surfaces and drift from
real fixtures. Reversal is straightforward from git history if a concrete
scanned-PDF or multi-paragraph-split fixture later demonstrates a need; revisit
only with an offline reproducing fixture and vendored dependencies where
required.

## Retirement of paper-specific repair heuristics and single-owner QA/layout boundaries

Accepted 2026-12-09 (partially superseded 2026-12-09 by [Single-layer plan validation and retirement of parallel ownership/QA/policy subsystems](#single-layer-plan-validation-and-retirement-of-parallel-ownershipqapolicy-subsystems) and [Minimalist single-CLI pipeline, PyMuPDF extraction, pure-geometry layout, and retirement of post-render QA and cross-page repair](#minimalist-single-cli-pipeline-pymupdf-extraction-pure-geometry-layout-and-retirement-of-post-render-qa-and-cross-page-repair) for `ownership.py`, `qa_visual.py`, `qa_semantic.py`, `backtranslate_check.py`, `pdftotext` XML extraction, cross-page sentence repair, and the `layout_role`/`font_policy` policy tables; the heuristic retirements remain active). Paper-specific repair heuristics with zero active
golden-fixture coverage are retired, and duplicated layout/QA responsibilities
are collapsed to single owners:

1. **Retired dormant post-processing heuristics** (`pipeline.py`, `classify.py`,
   `layout.py`, `render_plan.py`): `repair_numbered_enumeration_flow` (including
   leading-continuation transfer), `drop_redundant_short_body_fragments`,
   `embedded_heading` splitting and validation,
   `convert_unfit_nonprose_text_to_image_clips`, `callout` and
   `dense_visual_row` layout/font policies, `book_chapter_heading_ids`,
   `is_garbled_latin_fragment`, `build_heuristic_toc` (while keeping source-PDF
   outline copying), and bbox-margin reconstruction in cross-page sentence
   splitting (while keeping cross-page sentence repair using
   `source_analysis_by_page`).
2. **Unified layout and font policies** (`layout.py`, `render_plan.py`):
   `layout_role` is narrowed to `normal`, `body_flow`, `mixed_visual_body`, and
   `journal_footer`; `font_policy` is narrowed to `document`, `source_adapted`,
   and `compact_body_flow`. `layout.fit_compact_body_flow_items` is the sole
   compact-body shrink pass, and `wrap_mixed_pdf_text` wraps tokens
   incrementally rather than re-measuring line prefixes quadratically.
3. **Single-owner ownership, QA, and extraction boundaries** (`ownership.py`,
   `qa_visual.py`, `qa_semantic.py`, `backtranslate_check.py`, `pipeline.py`):
   `ownership.py` owns component-level visual overcapture (checking clip
   expansion beyond `source_bbox` in `validate_render_layer_exclusivity`) and
   pre-layout `clip_bbox` undercapture (emitted as warning in
   `validate_ownership`); `qa_visual.detect_image_clip_boundary_issues` checks
   pixel-level clip boundaries and consumes ownership diagnostics without
   duplicating bbox overcapture/undercapture checks. `qa_semantic.run_backtranslation_qa` is
   shared by both `pipeline.py` and `backtranslate_check.py` using deterministic
   uniform-stride sampling instead of the custom `classify_block` heuristic.
   `pipeline._parse_bbox_xml` extracts blocks and line rows in one XML pass, and
   `translate_document` reads page dimensions in one PDF open.

Alternative considered: keeping the retired heuristics behind optional CLI flags
or compatibility wrappers. Rejected because dormant passes and splitters expand
the layout/validation state space and cause recurring contract drift across
`pipeline.py`, `layout.py`, and `qa_visual.py`. Reversal is straightforward from
git history; revisit any retired heuristic only when an offline golden page
fixture under `tests/fixtures/pdf_render/` demonstrates a general document-class
defect that existing layout and ownership rules cannot solve.

## Single-layer plan validation and retirement of parallel ownership/QA/policy subsystems

Accepted 2026-12-09 (partially superseded 2026-12-09 by [Minimalist single-CLI pipeline, PyMuPDF extraction, pure-geometry layout, and retirement of post-render QA and cross-page repair](#minimalist-single-cli-pipeline-pymupdf-extraction-pure-geometry-layout-and-retirement-of-post-render-qa-and-cross-page-repair) for optional post-render QA (`run_qa_for_job`, `qa_semantic.py`, `backtranslate_check.py`), and by [Source-aligned document typography, drawing-backed visual regions, and document-wide constraints](#source-aligned-document-typography-drawing-backed-visual-regions-and-document-wide-constraints) for fixed hardcoded `DOCUMENT_STYLES` on PDFs with extracted font metadata; mandatory single-layer pre-draw validation and fallback `DOCUMENT_STYLES` remain active). To eliminate parallel state models, triple-redundant
validation passes, and paper-specific heuristics across `classify.py`,
`regions.py`, `ownership.py`, `render_plan.py`, `layout.py`, `qa_visual.py`,
and `pipeline.py`, four over-engineered subsystems are retired or consolidated
(partially superseding [Shared evidence for source coverage and protected geometry](#shared-evidence-for-source-coverage-and-protected-geometry)
and [Retirement of paper-specific repair heuristics and single-owner QA/layout boundaries](#retirement-of-paper-specific-repair-heuristics-and-single-owner-qalayout-boundaries)):

1. **Retired `ownership.py` and `mixed_visual_body_split`**: `PageComponent`,
   `ownership_ledger`, `ownership_validation`, unused `confidence` tiers, and
   parent/child mixed visual-body splitting are removed. Visual region merging
   now lives in `regions.merge_visual_regions`, and render-layer exclusivity
   (no block rendered in both image and text layers; visual clips cannot
   overcapture translated text source boxes) is checked directly inside
   `render_plan.validate_plan_exclusivity` / `validate_plan_layout`.
2. **Retired `qa_visual.py` and offline `render_plan_from_json` deserialization**:
   Mandatory bounds, protected-overlap, text-overlap, style, coverage, and
   text-fit checks run once in `pipeline.validate_final_page_plan` before PDF
   drawing. Optional QA (`pipeline.run_qa_for_job`) adds blank-clip detection
   (via PyMuPDF `get_pixmap`, removing `pdftocairo` whole-PDF PNG rendering),
   output PDF page-count checks, and translation-quality checks into a single
   `deterministic_quality_report.json/.md` + `qa_summary.json` alongside
   `backtranslate_report.json/.md`. `page-NNN.render-plan.json` remains a
   one-way diagnostic snapshot.
3. **Retired `source_adapted` font guessing, `layout_role`/`font_policy` tables,
   and `TextSpan` range tracking**: Layout runs in a single pass
   (`pipeline.layout_page_plan`) using fixed `DOCUMENT_STYLES` hierarchy with
   compact body shrink (`5.0pt..9.2pt`) on overflow. Exact-once translation
   conservation, punctuation/case preservation, and source order are verified
   directly in `pipeline.validate_plan_text_content` over connected source-ID
   item groups without maintaining per-item `text_spans`.
4. **Retired remaining paper-specific heuristics**: Hardcoded ACM TOPLAS
   `journal_footer` rules (and OCR typos), Doxygen comment detection,
   paper-specific pseudocode/formula tokens, and hardcoded Chinese punctuation
   injection are removed in favor of compact, general classifiers in
   `classify.py` and `regions.py`.

Alternative considered: keeping `ownership.py`, `qa_visual.py`, and
`render_plan_from_json` as compatibility layers. Rejected because maintaining
three parallel representations of block ownership and three validation wrappers
drives recurring change amplification without production callers. Reversal is
moderate (restoring retired modules from git history before this decision);
revisit only when a real offline CLI consumer requires loading saved JSON plans
or a reproducible fixture demonstrates a general defect that single-layer plan
validation and layout cannot express.

## Minimalist single-CLI pipeline, PyMuPDF extraction, pure-geometry layout, and retirement of post-render QA and cross-page repair

Accepted 2026-12-09. Following a full simplification audit of `main` (2,917 LOC
across 12 production modules) with an approved target of reducing production
code by at least 1,000 lines without harming readability or mandatory pre-draw
safety gates, the following subsystems and duplicate layers are retired or
consolidated:

1. **Pure-geometry layout (`layout.py`, `pipeline.py`)**: Retired the three
   text-mutating layout passes (`merge_contained_text_fragments`,
   `merge_adjacent_body_text_flows`, and `split_translated_text_around_protected`).
   Offline ablation across all seven tracked golden fixtures demonstrated zero
   layout, overlap, style, fit, or content-conservation failures without them.
   Layout now only adjusts geometry and compact body font size
   (`expand_text_boxes_to_fit`, `rebalance_body_text_flows`,
   `fit_compact_body_items`), simplifying exact-once text conservation checks
   in `validate_plan_text_content` and eliminating `wrap_mixed_pdf_text` vs.
   `drawable_pdf_line_tokens` duplicate tokenization.
2. **Retired optional post-render QA and backtranslation (`backtranslate_check.py`,
   `qa_semantic.py`, `pipeline.run_qa_for_job`, `validate_document_quality`)**:
   Mandatory pre-draw validation (`validate_final_page_plan`) already blocks
   invalid PDFs before drawing. Removing the post-render QA wrapper eliminates
   double/triple re-validation of already-checked plans and the noisy, extra-cost
   Codex backtranslation pass (`SequenceMatcher`).
3. **Retired cross-page sentence split LLM repair (`pipeline.py`)**: Removed the
   second Codex CLI pass (`detect_cross_page_sentence_splits`,
   `postprocess_cross_page_sentence_splits`, `boundary_sentence_repairs.json`,
   and exact Chinese prefix stripping), which depended on fragile word-list
   regexes and had zero golden fixture coverage.
4. **Unified PyMuPDF source extraction (`pipeline.py`)**: Replaced external
   Poppler `pdftotext -bbox-layout`, fake XHTML serialization
   (`pymupdf_bbox_html`), and XML parsing (`_parse_bbox_xml`) with direct
   PyMuPDF `page.get_text("dict")` extraction cached alongside line rows,
   removing the external Poppler binary dependency and test-only hook
   `_default_parse_bbox`.
5. **Single unified CLI and uniform native-image clips (`translate_pdf_parallel.py`,
   retired `translate_pdf_via_codex.py`, `render_pdf.py`, `regions.py`)**:
   Merged single-PDF (`--pdf` / `--pdf-output`) and directory (`--source-dir` /
   `--target-dir`) modes into `translate_pdf_parallel.py`. Retired raw-stream
   `source_image_xref` branching and `grouped_image_row_clips` so all preserved
   native source images render uniformly via PyMuPDF `get_pixmap` clips inside
   `render_pdf.render_plan_item` at `dpi`, and retired unused `regions.py` seed
   flags, dead `metadata`/`footer` styles, `RenderItem.color`, and untested
   `should_preserve_first_page_metadata_as_image`.
6. **Lean classification, region clustering, and geometry consolidation
   (`classify.py`, `regions.py`, `render_plan.py`, `geometry.py`,
   `translation_batch.py`)**: Deduplicated regexes and reference/caption
   matchers, moved visual-region finalization into `regions.finalize_visual_regions`,
   replaced the paper-specific `DiveintoClaudeCode` glossary in
   `translation_batch.make_prompt` with general academic instructions, and
   folded core rectangle helpers into `render_plan.py` (retiring `geometry.py`).

Alternative considered: keeping Tier 2/Tier 3 subsystems behind deprecated CLI
flags or compatibility wrappers. Rejected because pure dead-code cleanup alone
only recovers ~340 LOC, while retaining dormant optional subsystems keeps
duplicate validation, second LLM passes, and external Poppler coupling alive.
Reversal is straightforward from git history before this decision; revisit any
retired subsystem only when concrete reproducible PDF fixtures demonstrate a
general document-class requirement that the streamlined vector pipeline cannot
satisfy.

## Source-aligned document typography, drawing-backed visual regions, and document-wide constraints

Accepted 2026-12-09 (partially supersedes [Single-layer plan validation and retirement of parallel ownership/QA/policy subsystems](#single-layer-plan-validation-and-retirement-of-parallel-ownershipqapolicy-subsystems) for hardcoded font sizes on source PDFs that carry span typography metadata; preserves `DOCUMENT_STYLES` as the deterministic fallback for metadata-free offline fixtures and preserves mandatory single-layer pre-draw validation). Audits of modern LaTeX technical reports (`Dive_into_Claude_Code.pdf`, 46 pages) revealed systemic document-class failures when relying solely on text regexes, native raster image info, and static hardcoded font sizes: composite vector diagrams (shapes + arrows + small icons + labels) lost all vector graphics and disintegrated into floating translated labels; space-delimited captions (`Figure 1 High-level...`, `Table 1 Design...`) and booktabs horizontal-rule tables were missed; multi-line split headings (`1\nIntroduction`, `2.1\n...`, `A\n...`) downgraded to body size while large bold `Appendix` banners were dropped as running headers; rotated arXiv sidebars rendered horizontally into abstracts; and static single-weight `china-s`/`helv` lacked visual hierarchy and dropped Latin-1 accented glyphs.

Chosen design:
1. **Rich PyMuPDF source extraction (`pipeline.py`)**: Extract per-block `font_size`, `is_bold`, `is_italic`, `lead_bold`, and `is_rotated` (from line direction vector `dir`) alongside per-page vector drawings (`page.get_drawings()`, classified into `shape`, `hrule`, `vrule`) and native image boxes, cached in `source_graphics.json` keyed by `source_cache_key` (v4).
2. **Source-aligned unified document typography (`layout.derive_document_styles`)**: Derive one strictly ordered style table per document (`title > heading > subheading > body >= caption >= reference >= footnote`) aligned to source font sizes, enforced across all pages by `pipeline.validate_document_constraints` before PDF saving. Render headings in bold sans-serif (`china-s` vector bold `render_mode=2` + `hebo`) and body/captions/references in academic serif (`china-ss` + `tiro`) with Latin-1 accent support, normalized apostrophes, Greek/math routing, and Chinese Kinsoku punctuation wrapping—keeping PDF size compact without embedding large system TTC fonts.
3. **Drawing-backed visual and table region clustering (`regions.py`, `render_pdf.py`)**: Separate prose background cards and standalone divider rules into `background_drawings` (redrawn cleanly behind text), cluster remaining vector shapes/images into complete figure clips and parallel `hrule` groups into complete table clips, preserve rotated margin text as in-place clips, translate independent external figure/table captions in `caption` style, and render clips at `300 dpi` default.
4. **Drawn-line geometry and reference continuation gates (`layout.py`, `classify.py`, `pipeline.py`)**: Add `layout.validate_plan_drawn_geometry` to reject actual drawn-line encroachment on protected clips or page margins, and extend `classify.apply_reference_continuation` for unnumbered author-URL-year references until a new section/appendix starts.

Alternatives considered:
- Embedding macOS system TTC fonts (`Hiragino Sans GB.ttc` / `STHeiti Medium.ttc`): rejected because PyMuPDF `subset_fonts()` fails on TTC index bounds and bloats a 2-line test PDF to >10 MB while reducing cross-platform reproducibility.
- Translating table cell contents in place: rejected because reconstructing arbitrary multi-column LaTeX tables from extracted text blocks degrades alignment and breaks visual fidelity compared to `300 dpi` vector/pixmap clips with translated Chinese table captions.

Reversal cost is moderate (removing drawing extraction and reverting `derive_document_styles` to fixed `DOCUMENT_STYLES` is localized to `pipeline.py`, `regions.py`, `layout.py`, `classify.py`, and `render_pdf.py`). Revisit if a document class uses non-standard vector backgrounds that visually mimic multi-shape diagrams or requires native TTF subset embedding.

## Two-stage agent-direct translation contract and repository-linked cross-agent skill

Accepted 2026-12-09. Turning `translatePaper` into a global skill shared between Antigravity (`~/.agents/skills/translate-paper`) and Codex (`~/.codex/skills/translate-paper`) surfaced two constraints: (1) invoking `codex exec` as a subprocess from inside an interactive agent session duplicates LLM orchestration, requires external CLI credentials/network access, and prevents the active agent from translating batches directly or fixing a single overlong block when `text_fit_errors` trigger; (2) copying the 75 MB macOS `vendor/` PyMuPDF binaries into a standalone skill directory creates drift and bloat.

Chosen design:
1. **Shared preparation and two-stage pipeline entrypoints (`pipeline.py`, `translate_pdf_parallel.py`)**: Factor shared source/graphics/style/analysis preparation into `_prepare_document_context` and add `export_translation_batches` (`--export-batches`) and `render_document_with_translations` (`--translations <path>`), keeping existing `translate_document` and `--source-dir` Codex batch execution intact. Export writes `agent_batches/manifest.json` (keyed by `source_cache_key`) plus per-batch `page-NNN-chunk-MM.in.json` files with item roles and resume status (`completed`, `pending`, `invalid`). Import strictly validates every expected ID (batch directory `*.out.json`, single `{"items": [...]}` file, or flat `{id: translation}` file) and `source_cache_key` freshness before calling `finalize_translations` and `write_vector_pdf` with all mandatory pre-draw and document-wide constraints.
2. **Repository-linked cross-agent skill (`skills/translate-paper/`)**: Maintain `SKILL.md`, a symlink-safe launcher (`scripts/translate_paper.sh` resolving `REPO_ROOT`, `python3.12`, `PYTHONPATH=vendor`, `/tmp/translatePaper_pycache`, and default `/tmp/translatePaper_work`), and an idempotent symlink installer (`scripts/install_skill.sh`) inside this repository as the single source of truth.

Alternatives considered:
- Wrapping only `codex exec`: rejected because it forces external `codex` CLI and network availability even when an active agent is already running in-session.
- Self-contained skill bundling `.py` and 75 MB `vendor/`: rejected because repository fixes would not automatically propagate to the installed skill and vendored native binaries would be duplicated per client.

Reversal cost is low (`export_translation_batches`, `render_document_with_translations`, the two CLI flags, and `skills/translate-paper/` are additive and isolated from `translate_document`). Revisit if cross-machine distribution requires packaging a standalone wheel or container image.

## Typographic source splitting, heading purity, raster figure captions, display math discrimination, and compact paragraph spacing

Accepted 2026-12-09. Comparing full-paper translations of ACM LaTeX papers (`AI Agent Systems: Architectures, Applications, and Evaluation`, 41 pages) exposed seven systemic document-class defects: (1) PyMuPDF merges standalone bold headings with following body paragraphs (e.g. `7.2`, `7.3`, `8 Conclusion`) into single raw blocks that `is_heading_text` promotes wholesale to bold heading/subheading styles; (2) run-in subsubsections (`3.2.1 Agent Modules. At the system level...`) bypass inline-prose guards when `split_prefix` is true; (3) repeating top running headers combining page numbers with author/title (`36 Bin Xu`, `Title 35`) miss `is_running_header_fragment` and promote even-page headers to `11.2pt` bold headings; (4) `split_background_and_visual_drawings` bails out early when `drawings` is empty, ignoring `image_boxes` on raster-only figure pages and swallowing all `Fig. N.` captions as untranslated bitmap clips; (5) `_cluster_table_hrules` misgroups math fraction bars into fake tables absorbing intervening prose while math-font multi-line vector equations (`txexs`/`txmiaX`) fragment without `has_math_font` evidence; (6) intra-block `\n` separators count as a full line height plus `paragraph_spacing` (`~14.3pt`), inflating bullet lists by ~50pt, driving severe compact shrinking (`7.4pt`) and bottom-edge clipping (`721pt > 720pt`) unchecked by `validate_plan_drawn_geometry`; and (7) incomplete `STIXTwoMath` glyph routing drops inline math characters (`ℓ`, `ˆ`, `←`, `→`, `−`, `⌈`, `⌉`), while reference rendering flattens multi-entry `[1]...[N]` blocks into a single unbroken paragraph.

Chosen design:
1. **Visual-line typographic splitting & math-font metadata (`pipeline.py`, `source_cache_key` v5)**: Group same-baseline PyMuPDF line fragments into visual lines inside `extract_pdf_source`, split raw blocks at standalone bold heading → regular body transitions, record per-block `has_math_font`, and bump `source_cache_key` from v4 to v5 so stale extracted caches invalidate automatically.
2. **Heading purity & cross-page running-header exclusion (`classify.py`, `layout.py`, `C-TYPO-5`)**: Detect repeating top/bottom margin running headers/footers across pages (stripping page numbers) and single-page `page_num + author/title` margin bands as `header_footer`; enforce inline-prose and length/sentence guards in `is_heading_text` regardless of `split_prefix`; and enforce heading purity directly in `layout.validate_plan_style_policy` before drawing.
3. **Raster-only figure clustering & display-math vs. table discrimination (`regions.py`, `classify.py`, `C-VIS-1`/`C-VIS-2`)**: Handle `image_boxes` in `split_background_and_visual_drawings` even when `drawings` is empty so external figure captions remain `caption`; exclude math fraction bars from booktabs `_cluster_table_hrules`; and cluster math-font display equations and `(N)`/`. (N)` anchors cleanly while keeping `is_prose_row_text` sentences translatable.
4. **Exact paragraph spacing, bottom-edge drawn-line gate, full math glyph routing, and reference entry separation (`layout.py`, `render_pdf.py`, `pipeline.py`, `C-LAY-3`/`C-AES-1`/`C-AES-4`)**: Treat `[]` paragraph breaks in `_lines_height`, `validate_plan_drawn_geometry`, and `render_pdf.py` as exact `paragraph_spacing` (not `line_height + paragraph_spacing`), add bottom-edge bounds checking to `validate_plan_drawn_geometry`, route full Unicode math operators/arrows/letterlike/delimiters/accents to `STIXTwoMath` while stripping `U+FE00..U+FE0F`, and preserve `[N]` reference entry line breaks when reflowing soft wraps.

Alternatives considered:
- Post-translation splitting of merged heading+body text inside layout: rejected because pure-geometry layout must not rewrite or split translated text (`AGENTS.md`), and the root ambiguity originates in PyMuPDF raw block grouping before translation.
- Raising `SHRINK_FIT_MIN_FONT_SIZE` without fixing double-height list breaks: rejected because artificial blank-line inflation was the root cause of both vertical overflow and excessive shrinking.

Reversal cost is low to moderate (each change is localized to its single owner module and gated by offline tests while preserving metadata-free golden fixtures). Revisit if a document class uses non-standard run-in headings that intentionally span full bold paragraphs or non-bracketed multi-entry reference blocks.
