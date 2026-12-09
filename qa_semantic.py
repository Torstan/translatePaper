import difflib
import json
import math
import re
import textwrap
from pathlib import Path

from translation_batch import chunk_items_by_chars, execute_json_task, items_object_schema, validate_text_items


def normalize_english(text: str) -> str:
    text = text.lower().replace("’", "'").replace("“", '"').replace("”", '"')
    text = re.sub(r"\s+", " ", text)
    return re.sub(r"\s*([,.;:!?()])\s*", r"\1", text).strip()


def make_prompt(batch):
    intro = textwrap.dedent(
        """
        You are performing a back-translation quality check.
        Translate each Simplified Chinese academic text back into precise English.

        Requirements:
        1. Preserve technical meaning exactly.
        2. Preserve names, system names, URLs, emails, code identifiers, citations, versions, and file paths.
        3. Do not summarize or explain.
        4. Return strict JSON with this shape:
           {"items":[{"id":"...","back_translation":"..."}]}
        5. Do not omit any item.

        Items:
        """
    ).strip()
    return intro + "\n" + json.dumps({"items": batch}, ensure_ascii=False, indent=2)


def run_backtranslation(items, batch_chars: int, job_dir: Path, *, model: str = "gpt-5.5", reasoning_effort: str = "low", retries: int = 3):
    schema_path = job_dir / "backtranslate_schema.json"
    schema_path.write_text(json.dumps(items_object_schema(["id", "back_translation"]), ensure_ascii=False, indent=2), encoding="utf-8")
    results = {}
    for idx, batch in enumerate(chunk_items_by_chars(items, batch_chars, "translation"), start=1):
        expected_ids = {item["id"] for item in batch}
        results.update(execute_json_task(
            make_prompt(batch), job_dir, f"backtranslate-{idx:02d}", schema_path,
            validate=lambda payload: validate_text_items(payload, expected_ids, "back_translation", str.strip),
            model=model, reasoning_effort=reasoning_effort, retries=retries,
        ))
    return results


def build_report(original_map, translations, backtranslations):
    report = [
        {
            "id": block_id,
            "score": round(difflib.SequenceMatcher(None, normalize_english(orig), normalize_english(backtranslations.get(block_id, ""))).ratio(), 4),
            "original": orig,
            "translation": zh,
            "back_translation": backtranslations.get(block_id, ""),
        }
        for block_id, zh in translations.items()
        if (orig := original_map.get(block_id))
    ]
    report.sort(key=lambda item: item["score"])
    return report


def choose_items_for_qa(original_map, translations, mode: str, sample_size: int):
    del original_map
    all_items = [{"id": block_id, "translation": text} for block_id, text in translations.items()]
    if mode == "all" or len(all_items) <= sample_size:
        return all_items
    if sample_size <= 0:
        return []
    stride = max(1, math.ceil(len(all_items) / sample_size))
    chosen = all_items[::stride][:sample_size]
    if len(chosen) < sample_size:
        chosen_ids = {item["id"] for item in chosen}
        chosen.extend([item for item in all_items if item["id"] not in chosen_ids][: sample_size - len(chosen)])
    return chosen


def run_backtranslation_qa(
    original_map, translations, job_dir: Path, *, mode: str = "sample", sample_size: int = 80,
    batch_chars: int = 7000, model: str = "gpt-5.5", reasoning_effort: str = "low", retries: int = 3,
):
    items = choose_items_for_qa(original_map, translations, mode, sample_size)
    sampled = {item["id"]: item["translation"] for item in items}
    backtranslations = run_backtranslation(items, batch_chars, job_dir, model=model, reasoning_effort=reasoning_effort, retries=retries)
    report = build_report(original_map, sampled, backtranslations)
    (job_dir / "backtranslate_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown(report, job_dir / "backtranslate_report.md")
    return report


def write_markdown(report, path: Path):
    lines = ["# Back-Translation QA Report", ""]
    for item in report[:20]:
        lines.extend([
            f"## {item['id']}  score={item['score']}", "",
            f"Original: {item['original']}", "",
            f"Chinese: {item['translation']}", "",
            f"Back translation: {item['back_translation']}", "",
        ])
    path.write_text("\n".join(lines), encoding="utf-8")
