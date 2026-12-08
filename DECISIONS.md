# Translation pipeline decisions

## Shared evidence for source coverage and protected geometry

Accepted 2026-12-08. Source classification determines whether a block needs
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
