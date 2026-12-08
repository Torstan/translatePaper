"""Execute fixed translation batches with retries, resume and incremental saves."""

import hashlib
import json
import re
import shutil
import subprocess
import textwrap
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

TOOL_ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class TranslationBatch:
    prefix: str
    items: list[dict]


def backup_if_exists(path: Path, label: str):
    if path.exists():
        backup = path.with_name(f"{path.stem}.{label}-{int(time.time())}{path.suffix}")
        shutil.copy2(path, backup)


def run_batches(
    batches: list[TranslationBatch], job_paths, *, model: str,
    reasoning_effort: str = "low", retries: int = 3, workers: int = 1,
    retranslate: bool = False,
) -> dict[str, str]:
    """Resume only batches whose validated response matches the actual request."""
    cache_path = job_paths["translations_path"]
    request_cache_path = cache_path.with_name(f"{cache_path.stem}.cache.json")
    request_keys = {
        batch.prefix: translation_request_key(batch, model, reasoning_effort)
        for batch in batches
    }
    translations = {}
    cached_requests = {}
    if retranslate:
        backup_if_exists(cache_path, "backup")
        backup_if_exists(request_cache_path, "backup")
        request_cache_path.unlink(missing_ok=True)
    elif request_cache_path.exists():
        try:
            loaded = json.loads(request_cache_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                cached_requests = loaded
        except (OSError, ValueError):
            pass

    accepted_requests = {}
    todo = []
    for batch in batches:
        key = request_keys[batch.prefix]
        cached = cached_requests.get(key)
        try:
            result = validate_translation_payload(
                {"items": [{"id": block_id, "translation": value}
                           for block_id, value in cached.items()]},
                {item["id"] for item in batch.items},
            ) if isinstance(cached, dict) else None
        except ValueError:
            result = None
        if result is None:
            todo.append(batch)
        else:
            accepted_requests[key] = result
            translations.update(result)

    def save_cache() -> None:
        temporary = cache_path.with_name(f"{cache_path.name}.tmp")
        temporary.write_text(json.dumps(translations, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(cache_path)
        request_temporary = request_cache_path.with_name(f"{request_cache_path.name}.tmp")
        request_temporary.write_text(json.dumps(accepted_requests, ensure_ascii=False, indent=2), encoding="utf-8")
        request_temporary.replace(request_cache_path)

    if not todo:
        if batches:
            save_cache()
        return translations
    write_schema(job_paths["schema_path"])

    def execute(batch):
        return execute_translation_batch(
            batch.items, job_paths["job_dir"], batch.prefix, job_paths["schema_path"],
            model=model, reasoning_effort=reasoning_effort, retries=retries,
        )

    def save(batch, result):
        # Only this coordinator writes the cache; workers produce independent results.
        accepted_requests[request_keys[batch.prefix]] = result
        translations.update(result)
        save_cache()

    if workers == 1:
        for batch in todo:
            save(batch, execute(batch))
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(execute, batch): batch for batch in todo}
            for future in as_completed(futures):
                save(futures[future], future.result())
    return translations


def items_object_schema(fields: list[str]) -> dict:
    return {
        "type": "object",
        "properties": {
            "items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {name: {"type": "string"} for name in fields},
                    "required": list(fields),
                    "additionalProperties": False,
                },
            }
        },
        "required": ["items"],
        "additionalProperties": False,
    }


def json_request_key(prompt: str, schema: dict, model: str, reasoning_effort: str) -> str:
    request = {"prompt": prompt, "schema": schema, "model": model, "reasoning_effort": reasoning_effort}
    encoded = json.dumps(request, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def chunk_items_by_chars(items: list[dict], max_chars: int, text_key: str) -> list[list[dict]]:
    chunks: list[list[dict]] = []
    current: list[dict] = []
    current_chars = 0
    for item in items:
        item_chars = len(item[text_key])
        if current and current_chars + item_chars > max_chars:
            chunks.append(current)
            current = []
            current_chars = 0
        current.append(item)
        current_chars += item_chars
    if current:
        chunks.append(current)
    return chunks


def translation_schema() -> dict:
    return items_object_schema(["id", "translation"])


def translation_request_key(batch: TranslationBatch, model: str, reasoning_effort: str) -> str:
    return json_request_key(make_prompt(batch.items), translation_schema(), model, reasoning_effort)


def write_schema(path: Path):
    path.write_text(json.dumps(translation_schema(), ensure_ascii=False, indent=2), encoding="utf-8")

def make_prompt(batch):
    glossary = textwrap.dedent(
        """
        你在翻译一篇计算机领域的学术论文，主题可能涉及 AI 智能体、工具使用、语言模型、推理、系统架构或对齐训练。
        请将每个 text 字段翻译为严谨、流畅、自然的简体中文。

        强制要求：
        1. 忠实原意，不省略信息，不总结，不扩写。
        2. 保持学术写作风格，术语统一。
        3. 保留以下内容原样或仅在必要时做最小调整：
           - URL、邮箱、文件路径、命令行、代码标识、模型名、版本号
           - 作者姓名、机构名、系统名，如 Claude Code、OpenClaw、Anthropic、MCP
           - 引用格式与年份，如 (Chen et al., 2021)
        4. 对纯数字、页码或明显无需翻译的标识，原样返回。
        5. 以完整句子为最小翻译单元。遇到明显跨块或跨页的断句时，不要把残缺片段硬补成新意思，也不要重复相邻片段；后处理会用跨页上下文修复完整句。
        6. 输出必须是 JSON，对象格式固定为 {"items":[{"id":"...","translation":"..."}]}。
        7. 不要输出解释，不要使用 Markdown 代码块。

        术语约定：
        - agentic -> 代理式
        - agent system -> 智能体系统
        - coding agent -> 编码智能体
        - agentic loop -> 代理循环
        - permission system -> 权限系统
        - sandboxing -> 沙箱化
        - context window -> 上下文窗口
        - compaction -> 压缩
        - subagent -> 子代理
        - hook -> 钩子
        - plugin -> 插件
        - skill -> 技能
        - deny-first -> 默认拒绝
        - append-only -> 仅追加
        - trust spectrum -> 信任梯度
        - execution harness / harness -> 执行框架

        如果某个术语约定不适用于当前论文语境，请以原文上下文为准，选择更准确的译法。

        待翻译条目如下：
        """
    ).strip()
    payload = {"items": batch}
    return glossary + "\n" + json.dumps(payload, ensure_ascii=False, indent=2)

def normalize_translation(text: str) -> str:
    text = text.strip()
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text


def validate_text_items(payload, expected_ids: set[str], field: str, normalize: Callable[[str], str]) -> dict[str, str]:
    """Require one nonempty text field per requested id before accepting model output."""
    if not isinstance(payload, dict) or not isinstance(payload.get("items"), list):
        raise ValueError("expected an items array")
    result = {}
    for item in payload["items"]:
        if not isinstance(item, dict) or not isinstance(item.get("id"), str):
            raise ValueError("expected a string item id")
        block_id = item["id"]
        if block_id in result:
            raise ValueError(f"duplicate id: {block_id}")
        text = item.get(field)
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"empty or invalid {field.replace('_', ' ')}: {block_id}")
        result[block_id] = normalize(text)
    if set(result) != expected_ids:
        raise ValueError(
            f"mismatched ids, missing={sorted(expected_ids - result.keys())[:5]}, "
            f"extra={sorted(result.keys() - expected_ids)[:5]}"
        )
    return result


def validate_translation_payload(payload, expected_ids: set[str]) -> dict[str, str]:
    return validate_text_items(payload, expected_ids, "translation", normalize_translation)


def execute_translation_batch(
    items: list[dict],
    job_dir: Path,
    prefix: str,
    schema_path: Path,
    *,
    model: str,
    reasoning_effort: str = "low",
    retries: int = 3,
) -> dict[str, str]:
    expected_ids = {item["id"] for item in items}
    return execute_json_task(
        make_prompt(items), job_dir, prefix, schema_path,
        validate=lambda payload: validate_translation_payload(payload, expected_ids),
        model=model, reasoning_effort=reasoning_effort, retries=retries,
    )


def execute_json_task(
    prompt: str,
    job_dir: Path,
    prefix: str,
    schema_path: Path,
    *,
    validate: Callable[[object], dict],
    model: str,
    reasoning_effort: str = "low",
    retries: int = 3,
) -> dict:
    """Own command execution and fresh output; tasks own their payload contract."""
    (job_dir / f"{prefix}.prompt.txt").write_text(prompt, encoding="utf-8")
    out_path = job_dir / f"{prefix}.out.json"
    log_path = job_dir / f"{prefix}.log.txt"
    command = [
        "codex", "exec", "--skip-git-repo-check", "-m", model,
        "-c", f"model_reasoning_effort='{reasoning_effort}'",
        "--disable", "plugins", "--disable", "shell_snapshot",
        "--sandbox", "workspace-write", "--ephemeral",
        "--output-schema", str(schema_path), "-o", str(out_path), "-",
    ]
    for attempt in range(1, retries + 1):
        # A successful exit without fresh output must not accept an older attempt.
        out_path.unlink(missing_ok=True)
        proc = subprocess.run(
            command, input=prompt, text=True, cwd=TOOL_ROOT,
            capture_output=True, check=False,
        )
        log = proc.stdout + "\n\nSTDERR\n" + proc.stderr
        if proc.returncode == 0 and out_path.exists():
            try:
                payload = json.loads(out_path.read_text(encoding="utf-8"))
                result = validate(payload)
            except ValueError as exc:
                log += f"\n\nVALIDATION ERROR\n{exc}\n"
            else:
                log_path.write_text(log, encoding="utf-8")
                return result
        log_path.write_text(log, encoding="utf-8")
        if attempt < retries:
            time.sleep(3 * attempt)
    raise RuntimeError(f"translation failed for {prefix}, see {log_path}")
