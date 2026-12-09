"""Execute fixed translation batches with retries, resume and incremental saves."""

import hashlib
import json
import re
import shutil
import subprocess
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

TOOL_ROOT = Path(__file__).resolve().parent
_PROMPT_HEADER = (
    "你在翻译一篇计算机领域的学术论文，请将每个 text 字段翻译为严谨、流畅、自然的简体中文。\n"
    "要求：1. 忠实原意，不省略、不总结、不扩写，保持学术风格与术语统一；"
    "2. 保留 URL、邮箱、路径、命令行、代码标识、模型名、版本号、作者/机构/系统名与引用原样；"
    "3. 对纯数字、页码或无需翻译的标识原样返回；"
    "4. 仅输出 JSON {\"items\":[{\"id\":\"...\",\"translation\":\"...\"}]}，不要输出解释或 Markdown 代码块。\n"
    "待翻译条目如下：\n"
)


@dataclass(frozen=True)
class TranslationBatch:
    prefix: str
    items: list[dict]


def backup_if_exists(path: Path, label: str):
    if path.exists():
        shutil.copy2(path, path.with_name(f"{path.stem}.{label}-{int(time.time())}{path.suffix}"))


def items_object_schema(fields: list[str]) -> dict:
    return {"type": "object", "required": ["items"], "additionalProperties": False,
            "properties": {"items": {"type": "array", "items": {"type": "object", "required": list(fields), "additionalProperties": False, "properties": {n: {"type": "string"} for n in fields}}}}}


def chunk_items_by_chars(items: list[dict], max_chars: int, text_key: str) -> list[list[dict]]:
    chunks, cur, chars = [], [], 0
    for item in items:
        n = len(item[text_key])
        if cur and chars + n > max_chars:
            chunks.append(cur)
            cur, chars = [], 0
        cur.append(item)
        chars += n
    return chunks + ([cur] if cur else [])


def make_prompt(batch) -> str:
    return _PROMPT_HEADER + json.dumps({"items": batch}, ensure_ascii=False, indent=2)


def translation_request_key(batch: TranslationBatch, model: str, reasoning_effort: str) -> str:
    req = {"prompt": make_prompt(batch.items), "schema": items_object_schema(["id", "translation"]), "model": model, "reasoning_effort": reasoning_effort}
    return hashlib.sha256(json.dumps(req, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def normalize_translation(text: str) -> str:
    return re.sub(r"\n{3,}", "\n\n", text.strip())


def validate_text_items(payload, expected_ids: set[str], field: str, normalize: Callable[[str], str]) -> dict[str, str]:
    """Require one nonempty text field per requested id before accepting model output."""
    if not isinstance(payload, dict) or not isinstance(payload.get("items"), list):
        raise ValueError("expected an items array")
    result = {}
    for item in payload["items"]:
        if not isinstance(item, dict) or not isinstance(item.get("id"), str):
            raise ValueError("expected a string item id")
        bid, text = item["id"], item.get(field)
        if bid in result:
            raise ValueError(f"duplicate id: {bid}")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"empty or invalid {field.replace('_', ' ')}: {bid}")
        result[bid] = normalize(text)
    if set(result) != expected_ids:
        raise ValueError(f"mismatched ids, missing={sorted(expected_ids - result.keys())[:5]}, extra={sorted(result.keys() - expected_ids)[:5]}")
    return result


def execute_json_task(
    prompt: str, job_dir: Path, prefix: str, schema_path: Path, *,
    validate: Callable[[object], dict], model: str, reasoning_effort: str = "low", retries: int = 3,
) -> dict:
    """Own command execution and fresh output; tasks own their payload contract."""
    (job_dir / f"{prefix}.prompt.txt").write_text(prompt, encoding="utf-8")
    out_path, log_path = job_dir / f"{prefix}.out.json", job_dir / f"{prefix}.log.txt"
    command = [
        "codex", "exec", "--skip-git-repo-check", "-m", model, "-c", f"model_reasoning_effort='{reasoning_effort}'",
        "--disable", "plugins", "--disable", "shell_snapshot", "--sandbox", "workspace-write", "--ephemeral",
        "--output-schema", str(schema_path), "-o", str(out_path), "-",
    ]
    for attempt in range(1, retries + 1):
        out_path.unlink(missing_ok=True)
        proc = subprocess.run(command, input=prompt, text=True, cwd=TOOL_ROOT, capture_output=True, check=False)
        log = proc.stdout + "\n\nSTDERR\n" + proc.stderr
        if proc.returncode == 0 and out_path.exists():
            try:
                result = validate(json.loads(out_path.read_text(encoding="utf-8")))
            except ValueError as exc:
                log += f"\n\nVALIDATION ERROR\n{exc}\n"
            else:
                log_path.write_text(log, encoding="utf-8")
                return result
        log_path.write_text(log, encoding="utf-8")
        if attempt < retries:
            time.sleep(3 * attempt)
    raise RuntimeError(f"translation failed for {prefix}, see {log_path}")


def run_batches(
    batches: list[TranslationBatch], job_paths, *, model: str,
    reasoning_effort: str = "low", retries: int = 3, workers: int = 1, retranslate: bool = False,
) -> dict[str, str]:
    """Resume only batches whose validated response matches the actual request."""
    cache_path = job_paths["translations_path"]
    request_cache_path = cache_path.with_name(f"{cache_path.stem}.cache.json")
    request_keys = {b.prefix: translation_request_key(b, model, reasoning_effort) for b in batches}
    translations, cached_requests = {}, {}
    if retranslate:
        backup_if_exists(cache_path, "backup")
        backup_if_exists(request_cache_path, "backup")
        request_cache_path.unlink(missing_ok=True)
    elif request_cache_path.exists():
        try:
            loaded = json.loads(request_cache_path.read_text(encoding="utf-8"))
            cached_requests = loaded if isinstance(loaded, dict) else {}
        except (OSError, ValueError):
            pass

    accepted_requests, todo = {}, []
    for batch in batches:
        key, expected = request_keys[batch.prefix], {item["id"] for item in batch.items}
        cached = cached_requests.get(key)
        if isinstance(cached, dict) and set(cached) == expected and all(isinstance(k, str) and isinstance(v, str) and v.strip() for k, v in cached.items()):
            cleaned = {k: normalize_translation(v) for k, v in cached.items()}
            accepted_requests[key] = cleaned
            translations.update(cleaned)
        else:
            todo.append(batch)

    def save_cache() -> None:
        for path, payload in ((cache_path, translations), (request_cache_path, accepted_requests)):
            tmp = path.with_name(f"{path.name}.tmp")
            tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(path)

    if not todo:
        if batches:
            save_cache()
        return translations
    job_paths["schema_path"].write_text(json.dumps(items_object_schema(["id", "translation"]), ensure_ascii=False, indent=2), encoding="utf-8")

    def execute(batch):
        expected_ids = {item["id"] for item in batch.items}
        return batch, execute_json_task(
            make_prompt(batch.items), job_paths["job_dir"], batch.prefix, job_paths["schema_path"],
            validate=lambda p: validate_text_items(p, expected_ids, "translation", normalize_translation),
            model=model, reasoning_effort=reasoning_effort, retries=retries,
        )

    def iter_results():
        if workers <= 1:
            yield from (execute(batch) for batch in todo)
            return
        with ThreadPoolExecutor(max_workers=workers) as executor:
            for future in as_completed([executor.submit(execute, batch) for batch in todo]):
                yield future.result()

    for batch, result in iter_results():
        accepted_requests[request_keys[batch.prefix]] = result
        translations.update(result)
        save_cache()
    return translations
