---
name: translate-paper
description: >-
  Translate English PDF academic papers or technical reports into vector
  Chinese PDFs while preserving figures, tables, formulas, code listings,
  rotated margin stamps, typography hierarchy, and original page numbering.
  Use when the user asks to translate a PDF paper or document into Chinese,
  translate selected PDF pages, or re-render a translated PDF.
---

# Translate PDF Paper to Chinese

Uses the `translatePaper` PyMuPDF vector pipeline in two deterministic stages so
the current agent performs translation directly (no external `codex` CLI or API
wrapper required) while keeping full visual preservation and mandatory pre-draw
layout/overlap/typography validation.

## Quick Workflow

All commands run through [translate_paper.sh](./scripts/translate_paper.sh),
which resolves the `translatePaper` repository automatically, injects its
vendored PyMuPDF (`python3.12`), and isolates work artifacts under
`/tmp/translatePaper_work` (override with `--work-dir` or
`TRANSLATE_PDF_WORK_DIR`).

### Step 1: Export Translatable Batches

```bash
./scripts/translate_paper.sh --pdf "<input.pdf>" --export-batches \
  [--page-start 1 --page-end 5] [--batch-chars 7000] [--job-name "<slug>"]
```

Parse the JSON printed to stdout:
- `batches_dir` & `manifest_path`: location of per-batch `.in.json` / `.out.json` files.
- `total_batches`, `completed_batches`, `pending_batches`, `invalid_batches`: resume state.
- Add `--retranslate` only if you want to back up existing `.out.json` outputs and start fresh.

If `total_batches == 0` (e.g. image-only or pure reference pages), skip directly to Step 3.

### Step 2: Translate Pending Batches

For every batch whose `status` is `"pending"` or `"invalid"` in `manifest.json`:

1. Read `<prefix>.in.json`:
   ```json
   {
     "prefix": "page-001-chunk-01",
     "page": 1,
     "items": [
       {"id": "p001b0001", "role": "title", "text": "..."}
     ]
   }
   ```
2. Write the corresponding `<prefix>.out.json` using the exact schema:
   ```json
   {
     "items": [
       {"id": "p001b0001", "translation": "..."}
     ]
   }
   ```

**Translation contract (mandatory):**
- Translate each `text` into rigorous, natural Simplified Chinese matching the item's `role` (`title`, `heading`, `caption`, `footnote`, `body`).
- Be faithful to the original meaning: do not summarize, omit, or pad. Keep terminology consistent across batches.
- Preserve URLs, emails, file paths, CLI commands, code identifiers, model/system names, version numbers, author/institution names, math symbols, and citation markers (`[1]`, `(Smith et al., 2024)`) verbatim.
- Return pure numbers, page numbers, or untranslatable identifiers unchanged.
- Preserve a strict 1-to-1 `id` mapping: never drop, duplicate, merge, split, or leave any `translation` blank.
- Use standard Chinese punctuation without stray spaces adjacent to fullwidth punctuation.
- Do not attempt to translate content omitted from `.in.json` — composite figures, rule-bounded tables, formulas, code blocks, rotated margin text, and references are automatically preserved by PyMuPDF.

**Long papers (>10 batches):**
- If your agent runtime supports parallel subagents, delegate disjoint slices of `page-NNN-chunk-MM.in.json -> .out.json` batches to subagents in parallel, passing the translation contract and consistent terminology list.
- Otherwise, process batches incrementally in groups; re-run Step 1 (`--export-batches`) at any time to verify completed vs. remaining/invalid batches without losing progress.

### Step 3: Render & Validate Vector PDF

```bash
./scripts/translate_paper.sh --pdf "<input.pdf>" \
  --translations "<batches_dir>" \
  --pdf-output "<output-Chinese.pdf>" \
  [--page-start 1 --page-end 5] [--dpi 300]
```

Notes:
- `--translations` accepts either `<batches_dir>` (validating `manifest.json` cache key + every `<prefix>.out.json`) or a single JSON file (`{"items": [...]}` or `{"<id>": "<translation>"}`).
- Pass the same `--page-start` / `--page-end` / `--batch-chars` / `--job-name` flags used in Step 1.
- Mandatory pre-draw validation (`validate_final_page_plan` + `validate_document_constraints`) runs before PDF saving; any error blocks drawing and leaves any existing output PDF untouched.

### Step 4: Error Recovery & Verification

1. **Missing or invalid batch errors**: Fix only the specific `<prefix>.out.json` files reported in stderr and re-run Step 3.
2. **Pre-draw layout/fit errors** (e.g. `text_fit_errors` when a Chinese heading or caption is longer than its source box):
   - Inspect `<plans_dir>/page-NNN.render-plan.json` (`validation_results`) to identify the exact offending block `id`.
   - Make that block's translation more concise in its `<prefix>.out.json` while keeping its full meaning, then re-run Step 3 (no other pages need re-translation).
3. **Completion check**: Confirm Step 3 prints `"status": "translated"`, verify the output PDF exists with expected `pages` and `translated_blocks`, and check that `plans/page-NNN.render-plan.json` has empty `validation_results`.

## Optional Unattended Batch Mode

If the user explicitly requests unattended translation of an entire directory of PDFs using the external `codex` CLI instead of direct agent translation, invoke the same launcher with `--source-dir` and `--target-dir`:

```bash
./scripts/translate_paper.sh --source-dir "<in_dir>" --target-dir "<out_dir>" \
  --document-workers 1 --page-workers 2 --continue-on-error
```

## Environment Notes

- Requires macOS `python3.12` (vendored PyMuPDF native extensions in `translatePaper/vendor`). Override paths via `TRANSLATE_PAPER_ROOT` or `TRANSLATE_PAPER_PYTHON` if needed.
- When invoked from a workspace outside `translatePaper` inside a strict filesystem sandbox, the export/render command may need read access to the `translatePaper` repository directory; no network access is required for two-stage agent translation.
