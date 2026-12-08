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
