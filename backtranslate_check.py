#!/usr/bin/env python3

import argparse
import json
import sys
from pathlib import Path

from qa_semantic import run_backtranslation_qa

TOOL_ROOT = Path(__file__).resolve().parent
TMP_DIR = TOOL_ROOT / "work"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--translations", default="")
    parser.add_argument("--bbox", default="")
    parser.add_argument("--job-name", default="")
    parser.add_argument("--batch-chars", type=int, default=7000)
    parser.add_argument("--mode", choices=["all", "sample"], default="sample")
    parser.add_argument("--sample-size", type=int, default=80)
    parser.add_argument("--model", default="gpt-5.5")
    parser.add_argument("--reasoning-effort", default="low")
    parser.add_argument("--retries", type=int, default=3)
    args = parser.parse_args()

    job_dir = (TMP_DIR / "jobs" / args.job_name) if args.job_name else TMP_DIR
    translations_path = Path(args.translations) if args.translations else job_dir / "translations.json"
    bbox_path = Path(args.bbox) if args.bbox else job_dir / "source_bbox.html"
    source_pages_path = job_dir / "source_pages.json"
    if source_pages_path.exists():
        pages = json.loads(source_pages_path.read_text(encoding="utf-8"))
    else:
        import pipeline
        pages = pipeline.parse_bbox(bbox_path)
    original_map = {block["id"]: block["text"] for page in pages for block in page}
    translations = json.loads(translations_path.read_text(encoding="utf-8"))
    run_backtranslation_qa(
        original_map, translations, job_dir, mode=args.mode, sample_size=args.sample_size,
        batch_chars=args.batch_chars, model=args.model, reasoning_effort=args.reasoning_effort, retries=args.retries,
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001
        print(str(exc), file=sys.stderr)
        sys.exit(1)
