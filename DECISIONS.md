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
