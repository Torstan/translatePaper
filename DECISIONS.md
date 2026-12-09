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

Accepted 2026-12-08. Both CLIs (`translate_pdf_via_codex.py` and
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

Accepted 2026-12-08. Four unused or redundant production subsystems are retired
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

Accepted 2026-12-09 (partially superseded 2026-12-09 by [Single-layer plan validation and retirement of parallel ownership/QA/policy subsystems](#single-layer-plan-validation-and-retirement-of-parallel-ownershipqapolicy-subsystems) for `ownership.py`, `qa_visual.py`, and the `layout_role`/`font_policy` policy tables; the heuristic retirements, single-pass XML extraction, and shared backtranslation sampling remain active). Paper-specific repair heuristics with zero active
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

Accepted 2026-12-09. To eliminate parallel state models, triple-redundant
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
