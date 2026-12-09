#!/usr/bin/env python3

import hashlib
import json
import os
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass, replace
from pathlib import Path

import classify
import layout
import qa_semantic as qa
import regions
import render_pdf
import render_plan
import translation_batch
from geometry import (
    bbox_area, bbox_center, bbox_contains_point, bbox_overlap_area,
    bbox_overlap_width as horizontal_overlap, bbox_union, block_bbox,
    clamp_bbox, clamped_expanded_bbox, subtract_bbox,
)
from layout import BODY_FONT_SIZE, DOCUMENT_STYLES, validate_plan_text_fit
from render_pdf import load_fitz, render_plan_item
from render_plan import (
    CoverageSource, DocumentRenderResult, PageRenderPlan, RenderItem,
    TEXT_RENDER_KINDS, bbox_significantly_overlaps_protected, ledger_classifications,
    text_content, validate_plan_coverage, write_render_plan_artifact,
)

TOOL_ROOT = Path(__file__).resolve().parent
TMP_ROOT = Path(os.environ.get("TRANSLATE_PDF_WORK_DIR", TOOL_ROOT / "work"))
VISUAL_CLIP_PAD_X_PT, VISUAL_CLIP_PAD_Y_PT = 8.0, 3.0
FORMULA_CLIP_PAD_X_PT, FORMULA_CLIP_PAD_Y_PT = 1.0, 0.5
IMAGE_ONLY_PAGE_MIN_DARK_PIXELS = 32
_SOURCE_TAIL_WORDS = {"and", "or", "of", "the", "a", "an", "to", "in", "with", "by", "for", "that", "which", "when", "where", "whose", "as", "if", "while"}
_SOURCE_HEAD_WORDS = {"and", "or", "of", "to", "in", "with", "by", "for", "that", "which", "where", "whose", "as", "than"}


def slugify(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", text.strip()).strip("-").lower() or "document"


def build_job_paths(pdf_path: Path, job_name: str | None):
    job_slug = slugify(job_name or pdf_path.stem)
    job_dir = TMP_ROOT / "jobs" / job_slug
    return {
        "job_slug": job_slug, "job_dir": job_dir, "bbox_path": job_dir / "source_bbox.html",
        "source_pages_path": job_dir / "source_pages.json", "plans_dir": job_dir / "plans",
        "schema_path": job_dir / "translation_schema.json", "boundary_repairs_path": job_dir / "boundary_sentence_repairs.json",
        "boundary_schema_path": job_dir / "boundary_sentence_schema.json", "translations_path": job_dir / "translations.json",
    }


def set_work_dir(work_dir: Path):
    global TMP_ROOT
    TMP_ROOT = work_dir


def run(cmd, *, input_text=None, cwd=TOOL_ROOT, check=True):
    proc = subprocess.run(cmd, input=input_text, text=True, cwd=cwd, capture_output=True, check=False)
    if check and proc.returncode != 0:
        raise RuntimeError(f"command failed ({proc.returncode}): {' '.join(cmd)}\nstdout:\n{proc.stdout}\n\nstderr:\n{proc.stderr}")
    return proc


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def pymupdf_bbox_html(pdf_path: Path) -> str:
    """Build pdftotext-like bbox HTML when Poppler bbox extraction crashes."""
    attrs = lambda box: dict(zip(("xMin", "yMin", "xMax", "yMax"), (f"{float(v):.6f}" for v in box)))
    root = ET.Element("html", xmlns="http://www.w3.org/1999/xhtml")
    doc_node = ET.SubElement(ET.SubElement(root, "body"), "doc")
    with load_fitz().open(pdf_path) as doc:
        for page in doc:
            pnode = ET.SubElement(doc_node, "page", width=f"{page.rect.width:.6f}", height=f"{page.rect.height:.6f}")
            for block in page.get_text("dict").get("blocks", []):
                if block.get("type") != 0:
                    continue
                lnodes = []
                for line in block.get("lines", []):
                    words = [(t, s.get("bbox", (0, 0, 0, 0))) for s in line.get("spans", []) if (t := classify.normalize_text(str(s.get("text", ""))))]
                    if words:
                        ln = ET.Element("line", attrs(line.get("bbox", (0, 0, 0, 0))))
                        for text, bbox in words:
                            ET.SubElement(ln, "word", attrs(bbox)).text = text
                        lnodes.append(ln)
                if lnodes:
                    ET.SubElement(pnode, "block", attrs(block.get("bbox", (0, 0, 0, 0)))).extend(lnodes)
    return '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(root, encoding="unicode") + "\n"


def ensure_assets(pdf_path: Path, dpi: int, job_paths, page_start: int = 1, page_end: int = 0, refresh: bool = False) -> Path:
    del dpi, page_start, page_end
    TMP_ROOT.mkdir(parents=True, exist_ok=True)
    job_paths["job_dir"].mkdir(parents=True, exist_ok=True)
    bbox_path = job_paths["bbox_path"]
    if refresh or not bbox_path.exists():
        try:
            bbox_path.write_text(run(["pdftotext", "-bbox-layout", str(pdf_path), "-"], check=True).stdout, encoding="utf-8")
        except Exception as exc:  # noqa: BLE001
            bbox_path.write_text(pymupdf_bbox_html(pdf_path), encoding="utf-8")
            bbox_path.with_suffix(".fallback.txt").write_text(f"source_extraction_fallback=pymupdf_bbox\nreason={exc}\n", encoding="utf-8")
    return bbox_path


def _parse_bbox_xml(raw_text: str) -> tuple[list[list[dict]], dict[int, list[dict]]]:
    nodes = lambda parent, p, tag: parent.findall(p + tag) or parent.findall(p + "{http://www.w3.org/1999/xhtml}" + tag)
    clean = re.sub(r"[\x00-\x08\x0B\x0C\x0E-\x1F]", "", raw_text)
    pages, lines_by_page = [], {}
    for pidx, page in enumerate(nodes(ET.fromstring(clean), ".//", "page"), 1):
        pblocks, plines = [], []
        for bidx, block in enumerate(nodes(page, ".//", "block"), 1):
            lines = []
            for line in nodes(block, "./", "line"):
                if text := classify.normalize_text(" ".join(w.text or "" for w in nodes(line, "./", "word"))):
                    lines.append(text)
                    plines.append({"page": pidx, "text": text, "bbox": tuple(float(line.attrib[k]) for k in ("xMin", "yMin", "xMax", "yMax"))})
            if (btext := classify.normalize_text("\n".join(lines))) and all(k in block.attrib for k in ("xMin", "yMin", "xMax", "yMax")):
                pblocks.append({"id": f"p{pidx:03d}b{bidx:04d}", "page": pidx, "block_index": bidx, **{k: float(block.attrib[k]) for k in ("xMin", "yMin", "xMax", "yMax")}, "text": btext})
        pages.append(pblocks)
        if plines:
            lines_by_page[pidx] = plines
    return pages, lines_by_page


def parse_bbox(bbox_path: Path):
    return _parse_bbox_xml(bbox_path.read_text(encoding="utf-8", errors="replace"))[0]


def bbox_lines_by_page(job_paths) -> dict[int, list[dict]]:
    return _parse_bbox_xml(job_paths["bbox_path"].read_text(encoding="utf-8", errors="replace"))[1] if job_paths and job_paths.get("bbox_path") and job_paths["bbox_path"].exists() else {}


def source_cache_key(pdf_path: Path, dpi: int, page_start: int, page_end: int) -> str:
    digest = hashlib.sha256()
    with pdf_path.open("rb") as src:
        for chunk in iter(lambda: src.read(1024 * 1024), b""):
            digest.update(chunk)
    digest.update(json.dumps({"version": 2, "dpi": dpi, "page_start": page_start, "page_end": page_end}, sort_keys=True).encode("utf-8"))
    return digest.hexdigest()


def _load_document_source(pdf_path: Path, dpi: int, job_paths, page_start: int = 1, page_end: int = 0) -> tuple[list[list[dict]], dict[int, list[dict]]]:
    sp_path = job_paths["source_pages_path"]
    key_path, key = sp_path.with_name("source_cache_key.txt"), source_cache_key(pdf_path, dpi, page_start, page_end)
    valid = key_path.exists() and key_path.read_text(encoding="utf-8").strip() == key
    if valid and sp_path.exists():
        pages, lines_map = json.loads(sp_path.read_text(encoding="utf-8")), bbox_lines_by_page(job_paths)
        return [b for _, b in classify.mark_running_headers(list(enumerate(pages, 1)), lines_map)], lines_map
    ensure_assets(pdf_path, dpi, job_paths, page_start, page_end, refresh=not valid)
    bpath = job_paths["bbox_path"]
    pages, lines_map = _parse_bbox_xml(bpath.read_text(encoding="utf-8", errors="replace")) if (bpath.exists() and parse_bbox is _default_parse_bbox) else (parse_bbox(bpath), bbox_lines_by_page(job_paths))
    pages = [b for _, b in classify.mark_running_headers(list(enumerate(pages, 1)), lines_map)]
    _write_json(sp_path, pages)
    key_path.write_text(key + "\n", encoding="utf-8")
    return pages, lines_map


_default_parse_bbox = parse_bbox


@dataclass(frozen=True)
class PageSourceAnalysis:
    classes: dict[str, str]
    visual_regions: list[dict]
    duplicate_ids: set[str]
    heading_pairs: list[tuple[dict, dict, str]]
    translatable_ids: list[str]
    in_reference_section: bool


def nested_duplicate_block_ids(blocks, classes: dict[str, str] | None = None) -> set[str]:
    skipped, compact = set(), lambda t: re.sub(r"[^A-Za-z0-9\u4e00-\u9fff]+", "", classify.normalize_text(t)).lower()
    for blk in blocks:
        bid, text, box = blk["id"], blk.get("text", ""), block_bbox(blk)
        area = bbox_area(box)
        if classes and classes.get(bid) in classify.NORMAL_TRANSLATED_CLASSES and classify.is_standalone_equation_label(text):
            if any(o["id"] != bid and classes.get(o["id"]) in classify.NORMAL_TRANSLATED_CLASSES and bbox_area(ob := block_bbox(o)) >= max(1.0, area) * 8.0 and bbox_contains_point(ob, bbox_center(box)) for o in blocks):
                skipped.add(bid)
                continue
        if area > 0 and (classes is None or classes.get(bid) in {"body", "heading", "title"}) and len(key := compact(text)) >= 8:
            if any(o["id"] != bid and bbox_area(ob := block_bbox(o)) > area * 2.5 and bbox_overlap_area(box, ob) / area >= 0.85 and key in compact(o.get("text", "")) for o in blocks):
                skipped.add(bid)
    return skipped


def _finalize_visual_regions(blocks, classes, raw_regions, page_size=None) -> list[dict]:
    raw_ids, sized = {s for r in raw_regions for s in r["source_ids"]}, []
    for region in raw_regions:
        sids, sbox = set(region["source_ids"]), tuple(region["bbox"])
        sids.update(regions.nontranslated_blocks_covered_by_visual_region(blocks, classes, sbox, raw_ids))
        px, py = (FORMULA_CLIP_PAD_X_PT, FORMULA_CLIP_PAD_Y_PT) if {classes.get(s, "figure_region") for s in sids} <= {"formula_region"} else (VISUAL_CLIP_PAD_X_PT, VISUAL_CLIP_PAD_Y_PT)
        rbox = regions.cap_visual_bbox(sbox, clamped_expanded_bbox(sbox, page_size, px, py), blocks, classes, raw_ids | sids, page_size) if page_size else sbox
        sids.update(regions.nontranslated_blocks_covered_by_visual_region(blocks, classes, rbox, raw_ids | sids))
        sized.append({**region, "source_ids": sorted(sids), "source_bbox": sbox, "bbox": rbox})
    merged = regions.merge_visual_regions(sized)
    if page_size is not None:
        all_vids, by_id = {s for r in merged for s in r["source_ids"]}, {b["id"]: b for b in blocks}
        for r in merged:
            if sboxes := [block_bbox(by_id[s]) for s in r["source_ids"] if s in by_id]:
                r["bbox"] = regions.cap_visual_bbox(bbox_union(sboxes), r["bbox"], blocks, classes, all_vids, page_size)
    return merged


def analyze_page_source(page_num: int, blocks, *, page_size=None, in_reference_section: bool = False) -> PageSourceAnalysis:
    del page_num
    raw_vregs = regions.build_visual_regions(blocks)
    classes, next_in_ref, _ = classify.apply_reference_continuation(blocks, classify.classify_blocks(blocks, raw_vregs), in_reference_section)
    visual_regions = _finalize_visual_regions(blocks, classes, raw_vregs, page_size)
    visual_ids = {s for r in visual_regions for s in r["source_ids"]}
    heading_pairs = [p for p in classify.standalone_heading_number_pairs(blocks, classes) if p[0]["id"] not in visual_ids and p[1]["id"] not in visual_ids]
    for n, t, _ in heading_pairs:
        classes[n["id"]] = classes[t["id"]] = "heading"
    dup_ids = nested_duplicate_block_ids(blocks, classes)
    skip_ids = dup_ids | visual_ids | {n["id"] for n, _, _ in heading_pairs} | {b["id"] for b in blocks if classify.should_preserve_first_page_metadata_as_image(b) or classify.should_preserve_as_image(b)}
    tids = [b["id"] for b in sorted(blocks, key=lambda it: (it["yMin"], it["xMin"]))
            if b["id"] not in skip_ids and classes.get(b["id"]) in classify.NORMAL_TRANSLATED_CLASSES and not classify.is_trivial_keep(b.get("text", ""))]
    return PageSourceAnalysis(classes, visual_regions, dup_ids, heading_pairs, tids, next_in_ref)


def analyze_selected_pages(selected_pages, page_size, page_sizes_by_page=None) -> dict[int, PageSourceAnalysis]:
    in_ref, out = False, {}
    for pnum, page in selected_pages:
        out[pnum] = analyze_page_source(pnum, page, page_size=(page_sizes_by_page or {}).get(pnum, page_size), in_reference_section=in_ref)
        in_ref = out[pnum].in_reference_section
    return out


def build_translation_batches(selected_pages, max_chars: int, *, page_size=None, source_analysis_by_page=None):
    """Choose source content once; batch boundaries are independent of worker count."""
    analyses = source_analysis_by_page if source_analysis_by_page is not None else analyze_selected_pages(selected_pages, page_size)
    return [
        translation_batch.TranslationBatch(f"page-{pnum:03d}-chunk-{idx:02d}", chunk)
        for pnum, page in selected_pages
        for tids in (set(analyses[pnum].translatable_ids),)
        for idx, chunk in enumerate(translation_batch.chunk_items_by_chars([{"id": b["id"], "text": b["text"]} for b in page if b["id"] in tids], max_chars, "text"), 1)
    ]


def leading_running_header(block) -> str:
    lines, hdr = classify.normalize_text(block.get("text", "")).splitlines(), block.get("running_header", "")
    return hdr if hdr and len(lines) >= 2 and lines[0] == hdr else ""


def strip_block_running_header(block, text: str) -> str:
    hdr, lines = leading_running_header(block), classify.normalize_text(text).splitlines()
    return classify.normalize_text("\n".join(lines[1:] if hdr and len(lines) >= 2 and lines[0] == hdr else lines))


def reflow_translation_soft_breaks(text: str) -> str:
    paras, cur = [], ""
    for raw in translation_batch.normalize_translation(text).split("\n"):
        if not (line := raw.strip()):
            if cur:
                paras.append(cur)
                cur = ""
            continue
        if cur and (re.match(r"^\d+(?:\.\d+)*\.?\s+[\u4e00-\u9fffA-Za-z]|^(?:定理|引理|推论|命题|证明|算法|图|表)\s*\d*", line) or (cur[-1] in "。！？；：.!?;:）】》”’」』" and len(cur) >= 24)):
            paras.append(cur)
            cur = ""
        if not cur:
            cur = line
        else:
            ll, rl = bool(re.match(r"[A-Za-z0-9)\]}）】》]", cur[-1])), bool(re.match(r"[A-Za-z0-9(\[{（【《]", line[0]))
            lc, rc = bool(re.match(r"[\u4e00-\u9fff]", cur[-1])), bool(re.match(r"[\u4e00-\u9fff]", line[0]))
            cur = f"{cur} {line}" if ((ll and (rl or rc)) or (lc and rl)) else cur + line
    return "\n".join(paras + ([cur] if cur else []))


def finalize_translations(selected_pages, translations: dict[str, str]) -> dict[str, str]:
    """Finish deterministic text repairs once, leaving cached responses untouched."""
    final = dict(translations)
    for _, blocks in selected_pages:
        for b in blocks:
            if (raw := translations.get(b["id"])) is not None:
                final[b["id"]] = reflow_translation_soft_breaks(strip_block_running_header(b, raw))
    return final


def detect_cross_page_sentence_splits(selected_pages, *, bbox_lines_by_page=None, source_analysis_by_page=None, _headers_marked: bool = False) -> list[dict]:
    ordered = sorted(selected_pages if _headers_marked else classify.mark_running_headers(selected_pages, bbox_lines_by_page), key=lambda it: it[0])

    def page_cands(pnum, blocks):
        if source_analysis_by_page and pnum in source_analysis_by_page:
            classes, vids = source_analysis_by_page[pnum].classes, {s for r in source_analysis_by_page[pnum].visual_regions for s in r["source_ids"]}
        else:
            vregs = regions.build_visual_regions(blocks)
            classes, vids = classify.classify_blocks(blocks, vregs), {s for r in vregs for s in r["source_ids"]}
        return [(b, txt, cls) for b in sorted(blocks, key=lambda it: (it["yMin"], it["xMin"]))
                if b["id"] not in vids and (txt := strip_block_running_header(b, b.get("text", ""))) and not classify.is_trivial_keep(txt)
                and ((cls := classes.get(b["id"], "unknown")) == "body" or (cls == "header_footer" and classify.source_requires_chinese_translation(txt)))]

    out = []
    for (pn, pb_list), (nn, nb_list) in zip(ordered, ordered[1:]):
        if nn != pn + 1:
            continue
        prev = next(((b, t) for b, t, c in reversed(page_cands(pn, pb_list))
                     if c == "body" and (t.endswith("-") or t[-1] in ",;:，；：" or ((w := re.findall(r"[A-Za-z]+", t)) and w[-1].lower() in _SOURCE_TAIL_WORDS) or not re.search(r"[.!?。！？][\"')\]）】”’]*$", t))), None)
        nxt = next(((b, t) for b, t, _ in page_cands(nn, nb_list)
                    if re.match(r"^[,.;:)\]}，。；：）】a-z]", t) or ((w := re.findall(r"[A-Za-z]+", t)) and w[0].lower() in _SOURCE_HEAD_WORDS)), None)
        if not prev or not nxt:
            continue
        (pb, pt), (nb, nt) = prev, nxt
        joined = classify.normalize_text(f"{pt} {nt}")
        sentence = m.group(1).strip() if (m := re.search(r"^(.+?[.!?])(?:\s|$)", joined)) else joined
        hw = re.findall(r"[A-Za-z0-9]+", re.sub(r"^[,.;:)\]}，。；：）】\s]*", "", nt).split(".")[0])
        if hw and len(hk := classify.compact_alpha_text(" ".join(hw[:2]))) >= 4 and hk in classify.compact_alpha_text(sentence):
            out.append({"key": f"{pb['id']}->{nb['id']}", "previous_id": pb["id"], "next_id": nb["id"],
                        "previous_page": pn, "next_page": nn, "previous_source": pt, "next_source": nt, "source_sentence": sentence})
    return out


def remove_leading_translation_prefix(text: str, prefix: str, *, source_block=None) -> str:
    if not text or not prefix:
        return text
    prep = reflow_translation_soft_breaks(text)
    for var in (prefix.strip(), reflow_translation_soft_breaks(prefix).strip()):
        if var and text.startswith(var):
            return text[len(var):].lstrip()
        if var and prep.startswith(var):
            return prep[len(var):].lstrip()
    lines = text.splitlines()
    if len(lines) >= 2 and source_block and leading_running_header(source_block):
        if (trimmed := remove_leading_translation_prefix(tail := "\n".join(lines[1:]), prefix)) != tail:
            return lines[0] + "\n" + trimmed
    return text


def _boundary_repair_prompt(candidates: list[dict], translations: dict) -> str:
    items = [{**c, "previous_translation": translations.get(c["previous_id"], ""), "next_translation": translations.get(c["next_id"], "")} for c in candidates]
    return ("你在修复学术论文中被分页切断的英文句子翻译。请为每条 source_sentence 给出完整、忠实、自然的简体中文 translation，"
            "并在 next_prefix_translation 填写需要从 next_translation 开头删除以避免重复的中文前缀（无需删除则填\"\"）。只输出 JSON。\n"
            + json.dumps({"items": items}, ensure_ascii=False, indent=2))


def validate_boundary_repair_payload(payload, expected_keys: set[str]) -> dict:
    if not isinstance(payload, dict) or not isinstance(payload.get("items"), list) or any(not isinstance(i, dict) for i in payload["items"]):
        raise ValueError("expected an items array of repair objects")
    trs = translation_batch.validate_translation_payload({"items": [{"id": i.get("key"), "translation": i.get("translation")} for i in payload["items"]]}, expected_keys)
    result = {}
    for item in payload["items"]:
        if not isinstance(prefix := item.get("next_prefix_translation"), str):
            raise ValueError("expected a string next_prefix_translation")
        result[item["key"]] = {"translation": trs[item["key"]], "next_prefix_translation": translation_batch.normalize_translation(prefix)}
    return result


def postprocess_cross_page_sentence_splits(
    selected_pages, translations: dict, *, boundary_repairs: dict | None = None, job_paths=None,
    model: str | None = None, reasoning_effort: str = "low", retries: int = 3, source_analysis_by_page=None, lines_by_page=None,
) -> dict:
    repaired = dict(translations)
    lines_map = (bbox_lines_by_page(job_paths) if job_paths else {}) if lines_by_page is None else lines_by_page
    selected_pages = classify.mark_running_headers(selected_pages, lines_map)
    cands = detect_cross_page_sentence_splits(selected_pages, bbox_lines_by_page=lines_map, source_analysis_by_page=source_analysis_by_page, _headers_marked=True)
    schema = translation_batch.items_object_schema(["key", "translation", "next_prefix_translation"])
    repairs, req_key = {}, (translation_batch.json_request_key(_boundary_repair_prompt(cands, repaired), schema, model, reasoning_effort) if model else "")
    cache_path = Path(job_paths["boundary_repairs_path"]) if job_paths and job_paths.get("boundary_repairs_path") else None
    if req_key and cache_path and cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(cached, dict) and cached.get("request_key") == req_key and isinstance(cached.get("repairs"), dict):
                repairs.update(validate_boundary_repair_payload({"items": [{"key": k, **v} for k, v in cached["repairs"].items()]}, {c["key"] for c in cands}))
        except (OSError, TypeError, ValueError):
            pass
    if boundary_repairs:
        repairs.update(boundary_repairs)
    if (missing := [c for c in cands if c["key"] not in repairs]) and model and job_paths:
        _write_json(job_paths["boundary_schema_path"], schema)
        repairs.update(translation_batch.execute_json_task(
            _boundary_repair_prompt(missing, repaired), job_paths["job_dir"], "boundary-sentence-repair", job_paths["boundary_schema_path"],
            validate=lambda p: validate_boundary_repair_payload(p, {c["key"] for c in missing}),
            model=model, reasoning_effort=reasoning_effort, retries=retries,
        ))
        if not boundary_repairs and cache_path and len(repairs) == len(cands):
            _write_json(cache_path, {"request_key": req_key, "repairs": repairs})
    by_id = {b["id"]: b for _, blocks in selected_pages for b in blocks}
    for c in cands:
        if repair := repairs.get(c["key"]):
            if tr := translation_batch.normalize_translation(repair.get("translation", "")):
                repaired[c["previous_id"]] = tr
            if np := translation_batch.normalize_translation(repair.get("next_prefix_translation", "")):
                repaired[c["next_id"]] = remove_leading_translation_prefix(repaired.get(c["next_id"], ""), np, source_block=by_id.get(c["next_id"]))
    return repaired


def copy_outline(src_doc, out_doc, selected_pages, translations):
    if not (toc := src_doc.get_toc(simple=True)):
        return
    norm = lambda t: re.sub(r"([A-Za-z0-9])- +([A-Za-z0-9])", r"\1-\2", re.sub(r"\s+", " ", classify.normalize_text(t))).strip()
    clean_zh = lambda t: re.sub(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])", "", re.sub(r"\s+", " ", translation_batch.normalize_translation(t))).strip()
    tmap, pmap = {}, {}
    for pnum, blocks in selected_pages:
        for b in blocks:
            if (tr := translations.get(b["id"])) and (src := norm(b["text"])):
                zh = clean_zh(tr)
                tmap.setdefault(src, zh)
                pmap.setdefault(pnum, {})[src] = zh
    sel, out_by_src = [p for p, _ in selected_pages], {p: i for i, (p, _) in enumerate(selected_pages, 1)}
    full = sel == list(range(1, src_doc.page_count + 1))
    if translated := [[lvl if full else 1, tmap.get(k := norm(t)) or next((z for s, z in pmap.get(p, {}).items() if k in s or s in k), t), p if full else out_by_src[p]]
                      for lvl, t, p in toc if full or p in out_by_src]:
        out_doc.set_toc(translated)


def _adjusted_bbox(block, cls: str, page_size) -> tuple[float, float, float, float]:
    x0, y0, x1, y1 = block_bbox(block)
    if cls == "heading":
        x1, y1 = max(x1, x0 + 140.0), max(y1, y0 + 18.0)
    elif cls == "title":
        y1 = max(y1, y0 + 22.0)
    return clamp_bbox((x0, y0, x1, y1), page_size)


def add_source_images_to_plan(plan: PageRenderPlan, source_images: list[RenderItem]) -> None:
    """Share existing visual crops and plan only uncovered image areas."""
    first = len(plan.items)
    for src in source_images:
        rem = [src.bbox]
        for item in plan.items:
            if item.kind != "original_image_clip" or bbox_overlap_area(src.bbox, item.bbox) <= 0:
                continue
            if item.source_image_xref:
                item.source_image_xref = 0
            item.source_ids.extend(s for s in src.source_ids if s not in item.source_ids)
            rem = [p for b in rem for p in subtract_bbox(b, item.bbox)]
        plan.items.extend(replace(src, source_ids=list(src.source_ids), bbox=b, source_image_xref=src.source_image_xref if b == src.bbox else 0) for b in rem)
        plan.coverage.extend(CoverageSource(sid, "unknown") for sid in src.source_ids)
    plan.items = plan.items[first:] + plan.items[:first]


def _can_merge_body(item: RenderItem, classes: dict[str, str]) -> bool:
    icls = {classes[s] for s in item.source_ids if s in classes}
    return item.kind == "translated_text" and item.style_name == "body" and bool(item.text.strip()) and bool(icls) and icls <= {"body"} and not layout.text_item_style_issues(item, icls)


def merge_contained_text_fragments(plan: PageRenderPlan) -> None:
    classes = ledger_classifications(plan)
    items = [(i, it) for i, it in enumerate(plan.items) if it.kind == "translated_text" and it.source_ids]
    removed = set()
    for li, large in items:
        if li in removed or not _can_merge_body(large, classes) or large.bbox[3] - large.bbox[1] < 40.0:
            continue
        la = bbox_area(large.bbox)
        for si, small in items:
            if si != li and si not in removed and _can_merge_body(small, classes) and bbox_area(small.bbox) > 0 and la >= bbox_area(small.bbox) * 6.0:
                if bbox_contains_point(large.bbox, bbox_center(small.bbox)) or bbox_significantly_overlaps_protected(small.bbox, large.bbox):
                    large.text = "\n".join(p for p in (large.text, small.text) if p.strip())
                    large.source_ids.extend(s for s in small.source_ids if s not in large.source_ids)
                    removed.add(si)
    if removed:
        plan.items = [it for i, it in enumerate(plan.items) if i not in removed]


def merge_adjacent_body_text_flows(plan: PageRenderPlan) -> None:
    classes = ledger_classifications(plan)
    protected = [i for i in plan.items if i.kind == "original_image_clip" or (i.kind in TEXT_RENDER_KINDS and i.style_name in {"heading", "subheading", "title", "reference", "footer"})]
    cands = sorted([(i, it) for i, it in enumerate(plan.items) if it.source_ids and it.bbox[3] - it.bbox[1] >= 8.0 and _can_merge_body(it, classes)], key=lambda p: (p[1].bbox[1], p[1].bbox[0]))
    if len(cands) < 2:
        return

    def can_share(l: RenderItem, r: RenderItem) -> bool:
        if re.match(r"^\s*\d+(?:\.\d+)*\.?\s*[\u4e00-\u9fffA-Z]", classify.normalize_text(r.text)) or r.bbox[1] - l.bbox[3] > 16.0 or not layout.boxes_share_column(l.bbox, r.bbox, overlap_ratio=0.55):
            return False
        top, bot, u = min(l.bbox[3], r.bbox[3]), max(l.bbox[1], r.bbox[1]), bbox_union([l.bbox, r.bbox])
        return not any(p.bbox[1] < bot and p.bbox[3] > top and horizontal_overlap(p.bbox, u) > 8.0 for p in protected)

    groups, cur = [], [cands[0]]
    for pair in cands[1:]:
        if can_share(cur[-1][1], pair[1]):
            cur.append(pair)
        else:
            if len(cur) > 1:
                groups.append(cur)
            cur = [pair]
    if len(cur) > 1:
        groups.append(cur)
    reps, removed = {}, set()
    for grp in groups:
        ordered = [it for _, it in grp]
        cbox = bbox_union([it.bbox for it in ordered])
        if not any(bbox_significantly_overlaps_protected(cbox, p.bbox) for p in protected):
            reps[grp[0][0]] = RenderItem("translated_text", list(dict.fromkeys(s for it in ordered for s in it.source_ids)), cbox,
                                         text="\n".join(it.text for it in ordered if it.text.strip()), font_size=BODY_FONT_SIZE,
                                         style_name="body", color=ordered[0].color, fallback_reason="body_flow")
            removed.update(i for i, _ in grp[1:])
    if reps:
        plan.items = [reps.get(i, it) for i, it in enumerate(plan.items) if i not in removed]


def layout_page_plan(plan: PageRenderPlan, page_size, fitz=None) -> None:
    """Resolve text relationships and adapt box geometry/font size in one pass."""
    merge_contained_text_fragments(plan)
    merge_adjacent_body_text_flows(plan)
    layout.split_translated_text_around_protected(plan, page_size, fitz=fitz)
    layout.expand_text_boxes_to_fit(plan, page_size, fitz=fitz)
    layout.rebalance_body_text_flows(plan, page_size, fitz=fitz)
    layout.fit_compact_body_items(plan, fitz=fitz)


def _page_has_dark_pixels(src_page, bbox, fitz, *, threshold: int = 245, min_count: int = 1) -> bool:
    rect = fitz.Rect(bbox)
    return not rect.is_empty and sum(b < threshold for b in src_page.get_pixmap(clip=rect, colorspace=fitz.csGRAY, alpha=False).samples) >= min_count


def build_page_render_plan(
    page_num: int, blocks, translations, page_size, bbox_lines=None, force_reference: bool = False,
    source_analysis: PageSourceAnalysis | None = None, source_images: list[RenderItem] | None = None, fitz=None, src_page=None,
) -> PageRenderPlan:
    if source_analysis is None:
        blocks = classify.mark_running_headers([(page_num, blocks)], {page_num: bbox_lines or []})[0][1]
    plan = PageRenderPlan(page_num=page_num, page_size=tuple(page_size))
    if not blocks and src_page is not None and not source_images:
        full_box = (0.0, 0.0, float(page_size[0]), float(page_size[1]))
        if _page_has_dark_pixels(src_page, full_box, fitz or load_fitz(), min_count=IMAGE_ONLY_PAGE_MIN_DARK_PIXELS):
            plan.items.append(RenderItem("original_image_clip", [], full_box, fallback_reason="image_only_page"))
            return plan
    analysis = source_analysis or analyze_page_source(page_num, blocks, page_size=page_size, in_reference_section=force_reference)
    classes, visual_ids, paired_ids = dict(analysis.classes), {s for r in analysis.visual_regions for s in r["source_ids"]}, set()
    for r in analysis.visual_regions:
        plan.items.append(RenderItem("original_image_clip", list(r["source_ids"]), tuple(r["bbox"]), fallback_reason="visual_region"))
        plan.coverage.extend(CoverageSource(sid, classes.get(sid, "figure_region")) for sid in r["source_ids"])

    for nblk, tblk, ntext in analysis.heading_pairs:
        sname = layout.style_name_for_heading_text(ntext)
        style, raw_t = layout.text_style(sname), translations.get(tblk["id"])
        fb = ("missing_translation" if raw_t is None
              else "untranslated_fallback_original" if (not classify.normalize_text(raw_t) or classify.compact_alpha_text(raw_t) == classify.compact_alpha_text(tblk.get("text", "")) or classify.translation_appears_untranslated(tblk.get("text", ""), raw_t)) else None)
        if fb is not None:
            for blk in (nblk, tblk):
                if txt := classify.normalize_text(blk.get("text", "")):
                    plan.items.append(RenderItem("original_selectable_text", [blk["id"]], _adjusted_bbox(blk, "heading", page_size), text=txt, font_size=style.font_size, style_name=sname, fallback_reason=fb))
        else:
            nb, tb = _adjusted_bbox(nblk, "heading", page_size), _adjusted_bbox(tblk, "heading", page_size)
            x0, y0 = min(nb[0], tb[0]), min(nb[1], tb[1])
            pbox = clamp_bbox((x0, y0, max(max(nb[2], tb[2]) + 12.0, x0 + 160.0), max(nb[3], tb[3], y0 + style.font_size * style.line_height_factor + 2.0)), page_size)
            plan.items.append(RenderItem("translated_text", [nblk["id"], tblk["id"]], pbox, text=f"{classify.normalize_text(nblk['text']).split(chr(10), 1)[0]} {raw_t.strip()}", font_size=style.font_size, style_name=sname, fallback_reason="standalone_heading_pair"))
        for blk in (nblk, tblk):
            plan.coverage.append(CoverageSource(blk["id"], "heading"))
            paired_ids.add(blk["id"])

    for block in blocks:
        bid, text = block["id"], classify.normalize_text(block.get("text", ""))
        if not text or bid in visual_ids or bid in paired_ids:
            continue
        cls = classes.get(bid, "unknown")
        if bid in analysis.duplicate_ids or cls in {"page_number", "header_footer"}:
            plan.coverage.append(CoverageSource(bid, "nested_duplicate" if bid in analysis.duplicate_ids else cls, skipped=True))
            continue
        bbox = _adjusted_bbox(block, cls, page_size)
        if classify.should_preserve_first_page_metadata_as_image(block):
            plan.items.append(RenderItem("original_image_clip", [bid], clamped_expanded_bbox(block_bbox(block), page_size, 1.0, 1.0), fallback_reason="first_page_metadata_original"))
        elif cls == "reference":
            plan.items.append(RenderItem("original_selectable_text", [bid], bbox, text=text, font_size=DOCUMENT_STYLES["reference"].font_size, style_name="reference", fallback_reason="reference_original"))
        elif cls in classify.NORMAL_TRANSLATED_CLASSES:
            sname, tr = layout.style_name_for_block(block, cls), translations.get(bid)
            style = layout.text_style(sname)
            if tr and not classify.translation_appears_untranslated(text, tr):
                plan.items.append(RenderItem("translated_text", [bid], bbox, text=tr, font_size=style.font_size, style_name=sname))
            elif tr is None and block.get("preserve_image"):
                plan.items.append(RenderItem("original_image_clip", [bid], bbox, fallback_reason="missing_translation_preserve_image"))
            else:
                plan.items.append(RenderItem("original_selectable_text", [bid], bbox, text=text, font_size=style.font_size, style_name=sname, fallback_reason="missing_translation" if tr is None else "untranslated_fallback_original"))
        else:
            plan.items.append(RenderItem("original_image_clip", [bid], bbox, fallback_reason="unknown_classification"))
        plan.coverage.append(CoverageSource(bid, cls))

    add_source_images_to_plan(plan, source_images or [])
    layout_page_plan(plan, page_size, fitz=fitz)
    return plan


def validate_plan_text_content(page_num: int, blocks, translations, plan: PageRenderPlan) -> list[str]:
    """Verify exact-once content conservation, punctuation/case, and source order."""
    expected = {b["id"]: text_content(classify.normalize_text(b.get("text", "")).split("\n", 1)[0]) for b in blocks}
    expected.update({k: text_content(v) for k, v in translations.items() if v is not None})
    groups: list[tuple[list[str], list[RenderItem]]] = []
    for item in sorted((it for it in plan.items if it.kind == "translated_text"), key=lambda i: (i.bbox[1], i.bbox[0])):
        sids = list(item.source_ids)
        hit = [g for g in groups if set(g[0]) & set(sids)]
        groups = [g for g in groups if g not in hit] + [(list(dict.fromkeys([s for g in hit for s in g[0]] + sids)), [it for g in hit for it in g[1]] + [item])]
    return [f"page {page_num} text {sids} is missing, duplicates, reorders or changes translated content"
            for sids, gitems in groups if text_content("".join(it.text for it in gitems)) != "".join(expected.get(s, "") for s in sids)]


def validate_final_page_plan(plan: PageRenderPlan, blocks, fitz, translations=None, *, source_images=()) -> tuple[dict, list[str]]:
    if plan.page_size is None:
        raise ValueError(f"final plan for page {plan.page_num} has no page size")
    checks = {
        "coverage_errors": validate_plan_coverage(plan.page_num, blocks, plan) + render_plan.validate_source_image_coverage(plan, source_images),
        "text_content_errors": validate_plan_text_content(plan.page_num, blocks, translations, plan) if translations is not None else [],
        "layout_errors": render_plan.validate_plan_layout(plan, plan.page_size, blocks),
        "text_overlap_errors": render_plan.validate_plan_text_overlaps(plan),
        "style_policy_errors": layout.validate_plan_style_policy(plan),
        "text_fit_errors": validate_plan_text_fit(plan, fitz),
    }
    return checks, [e for msgs in checks.values() for e in msgs]


def build_final_page_plan(
    page_num, blocks, translations, page_size, *, bbox_lines=None, force_reference=False,
    output_page_num=None, job_paths=None, fitz=None, source_analysis=None, source_images=None, src_page=None,
) -> PageRenderPlan:
    fitz = fitz or load_fitz()
    plan = build_page_render_plan(page_num, blocks, translations, page_size, bbox_lines=bbox_lines, force_reference=force_reference,
                                  source_analysis=source_analysis, source_images=source_images, fitz=fitz, src_page=src_page)
    plan.page_size, plan.output_page_num = page_size, output_page_num
    checks, errors = validate_final_page_plan(plan, blocks, fitz, translations, source_images=source_images or [])
    if errors:
        write_render_plan_artifact(plan, checks, job_paths, ignore_errors=True)
        raise RuntimeError("\n".join(errors[:20]))
    write_render_plan_artifact(plan, checks, job_paths)
    return plan


def validate_plan_translation_quality(page_num: int, blocks, translations, plan: PageRenderPlan) -> list[str]:
    errors, ledger_by_id = validate_plan_text_content(page_num, blocks, translations, plan), {e.block_id: e for e in plan.ledger}
    rendered: dict[str, list[str]] = {}
    for it in sorted(plan.items, key=lambda c: (c.bbox[1], c.bbox[0])):
        if it.kind in TEXT_RENDER_KINDS and it.text.strip():
            for sid in it.source_ids:
                rendered.setdefault(sid, []).append(it.text)
    for blk in blocks:
        bid, entry = blk["id"], ledger_by_id.get(blk["id"])
        if entry is None or entry.classification not in classify.NORMAL_TRANSLATED_CLASSES or not classify.source_requires_chinese_translation(src := blk.get("text", "")):
            continue
        if entry.render_kind == "original_image_clip":
            errors.append(f"page {page_num} block {bid} normal text block rendered as original image ({entry.fallback_reason or 'no reason'})")
        elif entry.render_kind == "original_selectable_text":
            errors.append(f"page {page_num} block {bid} normal text block is missing Chinese translation")
        elif classify.translation_appears_untranslated(src, "\n".join(rendered.get(bid, ())) or translations.get(bid, "")):
            errors.append(f"page {page_num} block {bid} appears untranslated or mostly English")
    headers = {b["id"]: h for b in blocks if (h := leading_running_header(b))}
    errors.extend(f"page {page_num} reference block {e.block_id} is not selectable text" for e in plan.ledger if e.classification == "reference" and e.render_kind != "original_selectable_text")
    for it in plan.items:
        if it.kind not in TEXT_RENDER_KINDS or not it.text.strip():
            continue
        sname = layout.render_text_style_name(it)
        if it.kind == "original_selectable_text" and sname == "reference" and classify.cjk_char_count(it.text) > 0:
            errors.append(f"page {page_num} reference item {it.source_ids} contains translated Chinese text")
        elif sname not in {"reference", "footer"} and page_num > 1 and any(headers.get(k) == classify.normalize_text(it.text).split("\n", 1)[0] for k in it.source_ids):
            errors.append(f"page {page_num} item {it.source_ids} contains running header text")
    return errors


def detect_blank_image_clips(src_page, plan: PageRenderPlan, fitz=None) -> list[str]:
    fitz = fitz or load_fitz()
    return [f"page {plan.page_num} blank source image clip {it.source_ids}" for it in plan.items if it.kind == "original_image_clip" and not _page_has_dark_pixels(src_page, it.bbox, fitz)]


def validate_document_quality(selected_pages, translations, plans: list[PageRenderPlan], *, source_pdf_path: Path | None = None, output_pdf_path: Path | None = None) -> list[str]:
    blocks_by_page = dict(selected_pages)
    if len(plans) != len(blocks_by_page) or {p.page_num for p in plans} != set(blocks_by_page):
        raise ValueError("final plans do not match selected source pages")
    errors, fitz = [], load_fitz()
    if output_pdf_path is not None:
        with fitz.open(output_pdf_path) as out_doc:
            for plan in plans:
                if not 1 <= (out_p := int(plan.output_page_num or plan.page_num)) <= out_doc.page_count:
                    raise ValueError(f"source page {plan.page_num} maps to missing output page {out_p}")
    src_doc = fitz.open(source_pdf_path) if source_pdf_path is not None and source_pdf_path.exists() else None
    try:
        for plan in plans:
            if plan.page_size is None:
                raise ValueError(f"final plan for page {plan.page_num} has no page size")
            blocks = blocks_by_page[plan.page_num]
            errors.extend(validate_final_page_plan(plan, blocks, fitz, translations)[1])
            errors.extend(validate_plan_translation_quality(plan.page_num, blocks, translations, plan))
            if src_doc is not None and 1 <= plan.page_num <= src_doc.page_count:
                errors.extend(detect_blank_image_clips(src_doc[plan.page_num - 1], plan, fitz))
    finally:
        if src_doc is not None:
            src_doc.close()
    return list(dict.fromkeys(errors))


def write_vector_pdf(pdf_path: Path, pdf_output: Path, selected_pages, translations, dpi: int, job_paths=None, source_analysis_by_page=None, lines_by_page=None) -> DocumentRenderResult:
    fitz = load_fitz()
    with fitz.open(pdf_path) as src_doc, fitz.open() as out_doc:
        lines_map = bbox_lines_by_page(job_paths) if lines_by_page is None else lines_by_page
        if source_analysis_by_page is None:
            selected_pages = classify.mark_running_headers(selected_pages, lines_map)
        total, in_ref, plans = len(selected_pages), False, []
        for out_idx, (page_num, blocks) in enumerate(selected_pages, 1):
            if out_idx == 1 or out_idx % 50 == 0 or out_idx == total:
                print(f"vector render {out_idx}/{total} source_page={page_num}", file=sys.stderr, flush=True)
            src_page = src_doc[page_num - 1]
            rect = src_page.rect
            plan = build_final_page_plan(
                page_num, blocks, translations, (rect.width, rect.height), bbox_lines=lines_map.get(page_num),
                force_reference=in_ref, output_page_num=out_idx, job_paths=job_paths, fitz=fitz,
                source_analysis=None if source_analysis_by_page is None else source_analysis_by_page[page_num],
                source_images=render_pdf.source_image_items(src_page, page_num), src_page=src_page,
            )
            plans.append(plan)
            in_ref = any(e.classification == "reference" for e in plan.ledger)
            out_page = out_doc.new_page(width=rect.width, height=rect.height)
            out_page.draw_rect(rect, color=None, fill=(1, 1, 1))
            for item in plan.items:
                render_plan_item(out_page, src_page, fitz, item, dpi)
        copy_outline(src_doc, out_doc, selected_pages, translations)
        pdf_output.parent.mkdir(parents=True, exist_ok=True)
        out_doc.save(pdf_output, garbage=4, deflate=True)
    return DocumentRenderResult(plans, translations)


def run_qa_for_job(selected_pages, job_paths, options, output_pdf_path: Path | None = None, *, render_result: DocumentRenderResult | None = None, source_pdf_path: Path | None = None) -> dict:
    if render_result is None:
        raise ValueError("QA requires the actual render result")
    checks = ["coverage", "text_content", "layout", "translation_quality", "vector_text_fit", "blank_clips", "output_pages"]
    det_issues = validate_document_quality(selected_pages, render_result.translations, render_result.plans, source_pdf_path=source_pdf_path, output_pdf_path=output_pdf_path)
    plan_paths = sorted({str(p) for pnum, _ in selected_pages if (p := render_plan.render_plan_artifact_path(job_paths, pnum)) is not None})
    _write_json(job_paths["job_dir"] / "deterministic_quality_report.json", {"issue_count": len(det_issues), "issues": det_issues, "plan_artifact_paths": plan_paths, "checks_performed": checks})
    det_md = ["# Deterministic PDF Quality Report", "", f"- issue_count: {len(det_issues)}", f"- checks_performed: {', '.join(checks)}", *(f"- {i}" for i in det_issues[:100]),
              *(["", "## Plan Artifacts", *(f"- {p}" for p in plan_paths)] if plan_paths else [])]
    (job_paths["job_dir"] / "deterministic_quality_report.md").write_text("\n".join(det_md), encoding="utf-8")
    result = {"deterministic_issue_count": len(det_issues), "deterministic_issues": det_issues[:10], "plan_artifact_paths": plan_paths,
              "checked_pages": sorted({p.page_num for p in render_result.plans}), "checked_blocks": 0, "worst_score": None, "worst_items": [], "semantic_status": "not_run"}
    semantic_exc = None
    try:
        report = qa.run_backtranslation_qa({b["id"]: b["text"] for _, pg in selected_pages for b in pg}, render_result.translations, job_paths["job_dir"],
                                           mode=options.qa_mode, sample_size=options.qa_sample_size, batch_chars=options.qa_batch_chars,
                                           model=options.model, reasoning_effort=options.reasoning_effort, retries=options.retries)
        result.update(semantic_status="completed", checked_blocks=len(report), worst_score=report[0]["score"] if report else None, worst_items=report[:5])
    except (RuntimeError, OSError, ValueError) as exc:
        result.update(semantic_status="failed", semantic_error=str(exc))
        semantic_exc = exc
    _write_json(job_paths["job_dir"] / "qa_summary.json", result)
    if semantic_exc is not None:
        raise semantic_exc
    if det_issues and options.strict_qa:
        raise RuntimeError(f"deterministic QA found {len(det_issues)} issue(s); see {job_paths['job_dir'] / 'deterministic_quality_report.md'}")
    return result


@dataclass(frozen=True)
class DocumentOptions:
    dpi: int = 200
    page_start: int = 1
    page_end: int = 0
    refresh_source: bool = False
    batch_chars: int = 10000
    page_workers: int = 1
    retranslate: bool = False
    model: str = "gpt-5.5"
    reasoning_effort: str = "low"
    retries: int = 3
    overwrite: bool = True
    qa: bool = False
    qa_mode: str = "sample"
    qa_sample_size: int = 100
    qa_batch_chars: int = 7000
    strict_qa: bool = False


def translate_pages(selected_pages, page_size, job_paths, options: DocumentOptions, source_analysis_by_page=None, lines_by_page=None) -> tuple[dict[str, str], int]:
    batches = build_translation_batches(selected_pages, options.batch_chars, page_size=page_size, source_analysis_by_page=source_analysis_by_page)
    translations = translation_batch.run_batches(batches, job_paths, model=options.model, reasoning_effort=options.reasoning_effort, retries=options.retries, workers=options.page_workers, retranslate=options.retranslate)
    translations = postprocess_cross_page_sentence_splits(selected_pages, translations, job_paths=job_paths, model=options.model, reasoning_effort=options.reasoning_effort, retries=options.retries, source_analysis_by_page=source_analysis_by_page, lines_by_page=lines_by_page)
    return finalize_translations(selected_pages, translations), len({it["id"] for b in batches for it in b.items})


def translate_document(pdf_path: Path, output_path: Path, options: DocumentOptions, *, job_name: str | None = None) -> dict:
    if output_path.exists() and not options.overwrite:
        return {"pdf": str(pdf_path), "output": str(output_path), "status": "skipped", "reason": "output exists; use --force to regenerate"}
    job_paths = build_job_paths(pdf_path, job_name)
    job_paths["job_dir"].mkdir(parents=True, exist_ok=True)
    if options.refresh_source:
        translation_batch.backup_if_exists(job_paths["source_pages_path"], "source-backup")
        job_paths["source_pages_path"].unlink(missing_ok=True)
    with load_fitz().open(pdf_path) as sdoc:
        if sdoc.page_count == 0:
            raise RuntimeError(f"PDF has no pages: {pdf_path}")
        pdf_size = (float(sdoc[0].rect.width), float(sdoc[0].rect.height))
        all_sizes = {i + 1: (float(sdoc[i].rect.width), float(sdoc[i].rect.height)) for i in range(sdoc.page_count)}
    pages, lines_map = _load_document_source(pdf_path, options.dpi, job_paths, options.page_start, options.page_end)
    selected = [(i, p) for i, p in enumerate(pages, 1) if options.page_start <= i <= (options.page_end or len(pages))]
    if not selected:
        raise RuntimeError(f"no pages selected for {pdf_path}")
    analysis = analyze_selected_pages(selected, pdf_size, page_sizes_by_page={p: all_sizes.get(p, pdf_size) for p, _ in selected})
    translations, tblocks = translate_pages(selected, pdf_size, job_paths, options, analysis, lines_by_page=lines_map)
    render_res = write_vector_pdf(pdf_path, output_path, selected, translations, options.dpi, job_paths=job_paths, source_analysis_by_page=analysis, lines_by_page=lines_map)
    result = {"pdf": str(pdf_path), "output": str(output_path), "status": "translated", "job_slug": job_paths["job_slug"],
              "pages": len(selected), "source_blocks": sum(len(p) for _, p in selected), "translated_blocks": tblocks}
    if options.qa:
        result["qa"] = run_qa_for_job(selected, job_paths, options, output_pdf_path=output_path, render_result=render_res, source_pdf_path=pdf_path)
    return result
