#!/usr/bin/env python3

import argparse
import json
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pipeline


def select_pdfs(source_dir: Path, includes: list[str], max_documents: int) -> list[Path]:
    pdfs = sorted(source_dir.glob("*.pdf"))
    if includes:
        inc = set(includes)
        pdfs = [p for p in pdfs if p.name in inc or p.stem in inc]
    return pdfs[:max_documents] if max_documents else pdfs


def write_summary(results: list[dict], work_dir: Path) -> Path:
    work_dir.mkdir(parents=True, exist_ok=True)
    summary_json, summary_md = work_dir / "parallel_translation_summary.json", work_dir / "parallel_translation_summary.md"
    summary_json.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# PDF Translation Summary", ""]
    for item in results:
        lines.extend([f"## {Path(item['pdf']).name}", "", f"- status: {item['status']}",
                      *(f"- {k}: {item[k]}" for k in ("output", "error") if k in item), ""])
    summary_md.write_text("\n".join(lines), encoding="utf-8")
    return summary_json


def main():
    parser = argparse.ArgumentParser(description="Translate one PDF (--pdf) or a directory of PDFs (--source-dir) to Chinese.")
    for flags, kwargs in (
        ("--pdf", {"default": ""}), ("--pdf-output", {"default": ""}), ("--job-name", {"default": ""}),
        ("--source-dir", {"default": ""}), ("--target-dir", {"default": ""}), ("--work-dir", {"default": str(pipeline.TMP_ROOT)}),
        ("--include", {"action": "append", "default": []}), ("--suffix", {"default": "-Chinese"}),
        ("--dpi", {"type": int, "default": 300}), ("--batch-chars", {"type": int, "default": 7000}),
        ("--document-workers", {"type": int, "default": 1}), ("--page-workers", {"type": int, "default": 2}),
        ("--page-start", {"type": int, "default": 1}), ("--page-end", {"type": int, "default": 0}),
        ("--max-documents", {"type": int, "default": 0}), ("--model", {"default": "gpt-5.5"}),
        ("--reasoning-effort", {"default": "low"}), ("--retries", {"type": int, "default": 3}),
        ("--force", {"action": "store_true"}), ("--retranslate", {"action": "store_true"}),
        ("--refresh-source", {"action": "store_true"}), ("--continue-on-error", {"action": "store_true"}),
        ("--export-batches", {"action": "store_true"}), ("--translations", {"default": ""}),
    ):
        parser.add_argument(flags, **kwargs)
    args = parser.parse_args()

    if args.export_batches and args.translations:
        parser.error("--export-batches and --translations cannot be used together")
    if (args.export_batches or args.translations) and (not args.pdf or args.source_dir):
        parser.error("--export-batches and --translations require --pdf (single-PDF mode)")

    work_dir = Path(args.work_dir)
    pipeline.set_work_dir(work_dir)
    options = pipeline.DocumentOptions(
        dpi=args.dpi, page_start=args.page_start, page_end=args.page_end, refresh_source=args.refresh_source,
        batch_chars=args.batch_chars, page_workers=args.page_workers, retranslate=args.retranslate,
        model=args.model, reasoning_effort=args.reasoning_effort, retries=args.retries,
        overwrite=True if args.pdf else args.force,
    )
    if args.pdf:
        pdf_path = Path(args.pdf)
        if args.export_batches:
            result = pipeline.export_translation_batches(pdf_path, options, job_name=args.job_name or None)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return
        out_path = Path(args.pdf_output) if args.pdf_output else pdf_path.with_name(f"{pdf_path.stem}{args.suffix}.pdf")
        if args.translations:
            result = pipeline.render_document_with_translations(
                pdf_path, out_path, Path(args.translations), options, job_name=args.job_name or None,
            )
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return
        pipeline.translate_document(pdf_path, out_path, options, job_name=args.job_name or None)
        return

    if not args.source_dir or not args.target_dir:
        parser.error("provide either --pdf or both --source-dir and --target-dir")
    pdf_paths = select_pdfs(Path(args.source_dir), args.include, args.max_documents)
    if not pdf_paths:
        raise RuntimeError(f"no PDF files found in {args.source_dir}")

    output_dir, results, summary_json = Path(args.target_dir), [], work_dir / "parallel_translation_summary.json"
    with ThreadPoolExecutor(max_workers=max(1, args.document_workers)) as executor:
        future_map = {executor.submit(pipeline.translate_document, p, output_dir / f"{p.stem}{args.suffix}.pdf", options): p for p in pdf_paths}
        for future in as_completed(future_map):
            pdf_path = future_map[future]
            try:
                result = future.result()
            except Exception as exc:  # noqa: BLE001
                if not args.continue_on_error:
                    raise
                result = {"pdf": str(pdf_path), "status": "failed", "error": str(exc), "traceback": traceback.format_exc()}
            results.append(result)
            summary_json = write_summary(sorted(results, key=lambda item: item["pdf"]), work_dir)
    if failed := [item for item in results if item["status"] == "failed"]:
        raise RuntimeError(f"{len(failed)} PDF(s) failed; see {summary_json}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001
        print(str(exc), file=sys.stderr)
        sys.exit(1)
