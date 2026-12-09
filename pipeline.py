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
import geometry
import layout
import ownership
import qa_semantic as qa
import qa_visual
import regions
import render_pdf
import render_plan
import translation_batch
from geometry import (
    bbox_area, bbox_center, bbox_contains_point, bbox_intersection, bbox_overlap_area,
    bbox_overlap_height, bbox_overlap_width as horizontal_overlap, bbox_union, block_bbox,
    clamp_bbox, clamped_expanded_bbox, expanded_bbox, subtract_bbox,
)
from layout import BODY_FONT_SIZE, DOCUMENT_STYLES, JOURNAL_FOOTER_FONT_SIZE, validate_plan_text_fit
from render_pdf import load_fitz, render_plan_item
from render_plan import (
    CoverageSource, DocumentRenderResult, PageRenderPlan, RenderItem, TextSpan,
    bbox_significantly_overlaps_protected, ledger_classifications, slice_text_spans,
    text_content, validate_plan_coverage, write_render_plan_artifact,
)

TOOL_ROOT = Path(__file__).resolve().parent
TMP_ROOT = Path(os.environ.get("TRANSLATE_PDF_WORK_DIR", TOOL_ROOT / "work"))
JOURNAL_FOOTER_WIDTH_PT = 260.0
JOURNAL_FOOTER_HEIGHT_PT = 8.0
VISUAL_CLIP_PAD_X_PT = 8.0
VISUAL_CLIP_PAD_Y_PT = 3.0
FORMULA_CLIP_PIXEL_SEARCH_PAD_X_PT = 70.0
FORMULA_CLIP_PIXEL_SEARCH_PAD_Y_PT = 2.0
FORMULA_CLIP_PAD_X_PT = 1.0
FORMULA_CLIP_PAD_Y_PT = 0.5
IMAGE_ONLY_PAGE_MIN_DARK_PIXELS = 32
BODY_FLOW_FALLBACK = "body_flow"
BODY_FLOW_SOURCE_ADAPTED_FALLBACK = "body_flow_source_adapted_font"


def slugify(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", text.strip()).strip("-").lower() or "document"


def build_job_paths(pdf_path: Path, job_name: str | None):
    job_slug = slugify(job_name or pdf_path.stem)
    job_dir = TMP_ROOT / "jobs" / job_slug
    return {
        "job_slug": job_slug, "job_dir": job_dir,
        "bbox_path": job_dir / "source_bbox.html",
        "source_pages_path": job_dir / "source_pages.json",
        "pages_dir": job_dir / "pages", "plans_dir": job_dir / "plans",
        "schema_path": job_dir / "translation_schema.json",
        "boundary_repairs_path": job_dir / "boundary_sentence_repairs.json",
        "boundary_schema_path": job_dir / "boundary_sentence_schema.json",
        "translations_path": job_dir / "translations.json",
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


def _bbox_attrs(bbox) -> dict[str, str]:
    return dict(zip(("xMin", "yMin", "xMax", "yMax"), (f"{float(v):.6f}" for v in bbox)))


def pymupdf_bbox_html(pdf_path: Path) -> str:
    """Build pdftotext-like bbox HTML when Poppler bbox extraction crashes."""
    root = ET.Element("html", xmlns="http://www.w3.org/1999/xhtml")
    doc_node = ET.SubElement(ET.SubElement(root, "body"), "doc")
    with load_fitz().open(pdf_path) as doc:
        for page in doc:
            page_node = ET.SubElement(doc_node, "page", width=f"{page.rect.width:.6f}", height=f"{page.rect.height:.6f}")
            for block in page.get_text("dict").get("blocks", []):
                if block.get("type") != 0:
                    continue
                line_nodes = []
                for line in block.get("lines", []):
                    words = [(t, s.get("bbox", (0, 0, 0, 0))) for s in line.get("spans", [])
                             if (t := classify.normalize_text(str(s.get("text", ""))))]
                    if not words:
                        continue
                    ln = ET.Element("line", _bbox_attrs(line.get("bbox", (0, 0, 0, 0))))
                    for text, bbox in words:
                        ET.SubElement(ln, "word", _bbox_attrs(bbox)).text = text
                    line_nodes.append(ln)
                if line_nodes:
                    bn = ET.SubElement(page_node, "block", _bbox_attrs(block.get("bbox", (0, 0, 0, 0))))
                    bn.extend(line_nodes)
    return '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(root, encoding="unicode") + "\n"


def ensure_assets(pdf_path: Path, dpi: int, job_paths, page_start: int = 1, page_end: int = 0, refresh: bool = False) -> Path:
    TMP_ROOT.mkdir(parents=True, exist_ok=True)
    job_paths["job_dir"].mkdir(parents=True, exist_ok=True)
    job_paths["pages_dir"].mkdir(parents=True, exist_ok=True)
    bbox_path = job_paths["bbox_path"]
    if refresh or not bbox_path.exists():
        try:
            bbox_path.write_text(run(["pdftotext", "-bbox-layout", str(pdf_path), "-"], check=True).stdout, encoding="utf-8")
        except Exception as exc:  # noqa: BLE001
            bbox_path.write_text(pymupdf_bbox_html(pdf_path), encoding="utf-8")
            bbox_path.with_suffix(".fallback.txt").write_text(f"source_extraction_fallback=pymupdf_bbox\nreason={exc}\n", encoding="utf-8")
    if refresh:
        for img in job_paths["pages_dir"].glob("page-*.png"):
            img.unlink()
    needs_render = (
        any(not (job_paths["pages_dir"] / f"page-{p:03d}.png").exists() for p in range(page_start, page_end + 1))
        if page_end else not (job_paths["pages_dir"] / "page-001.png").exists()
    )
    if needs_render:
        cmd = ["pdftocairo", "-png", "-r", str(dpi)] + (["-f", str(page_start), "-l", str(page_end)] if page_end else [])
        run(cmd + [str(pdf_path), str(job_paths["pages_dir"] / "page")], check=True)
        for src in sorted(job_paths["pages_dir"].glob("page-*.png")):
            if m := re.search(r"page-(\d+)\.png$", src.name):
                norm = job_paths["pages_dir"] / f"page-{int(m.group(1)):03d}.png"
                if src != norm:
                    src.rename(norm)
    return bbox_path


def _bbox_nodes(parent, path: str, tag: str):
    return parent.findall(path + tag) or parent.findall(path + "{http://www.w3.org/1999/xhtml}" + tag)


def _bbox_line_text(line) -> str:
    return classify.normalize_text(" ".join(w.text or "" for w in _bbox_nodes(line, "./", "word")))


def _parse_bbox_xml(raw_text: str) -> tuple[list[list[dict]], dict[int, list[dict]]]:
    """Parse bbox XML once into page block lists and per-page line rows."""
    clean = re.sub(r"[\x00-\x08\x0B\x0C\x0E-\x1F]", "", raw_text)
    pages, lines_by_page = [], {}
    for page_idx, page in enumerate(_bbox_nodes(ET.fromstring(clean), ".//", "page"), start=1):
        page_blocks, page_lines = [], []
        for block_idx, block in enumerate(_bbox_nodes(page, ".//", "block"), start=1):
            lines = []
            for line in _bbox_nodes(block, "./", "line"):
                if text := _bbox_line_text(line):
                    lines.append(text)
                    page_lines.append({"page": page_idx, "text": text, "bbox": tuple(float(line.attrib[k]) for k in ("xMin", "yMin", "xMax", "yMax"))})
            if (block_text := classify.normalize_text("\n".join(lines))) and all(k in block.attrib for k in ("xMin", "yMin", "xMax", "yMax")):
                page_blocks.append({
                    "id": f"p{page_idx:03d}b{block_idx:04d}", "page": page_idx, "block_index": block_idx,
                    **{k: float(block.attrib[k]) for k in ("xMin", "yMin", "xMax", "yMax")}, "text": block_text,
                })
        pages.append(page_blocks)
        if page_lines:
            lines_by_page[page_idx] = page_lines
    return pages, lines_by_page


def parse_bbox(bbox_path: Path):
    return _parse_bbox_xml(bbox_path.read_text(encoding="utf-8", errors="replace"))[0]


def parse_bbox_lines_from_text(raw_text: str) -> list[dict]:
    return [line for lines in _parse_bbox_xml(raw_text)[1].values() for line in lines]


def bbox_lines_by_page(job_paths) -> dict[int, list[dict]]:
    if not job_paths or not job_paths.get("bbox_path") or not job_paths["bbox_path"].exists():
        return {}
    return _parse_bbox_xml(job_paths["bbox_path"].read_text(encoding="utf-8", errors="replace"))[1]


def source_cache_key(pdf_path: Path, dpi: int, page_start: int, page_end: int) -> str:
    digest = hashlib.sha256()
    with pdf_path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    digest.update(json.dumps({"version": 2, "dpi": dpi, "page_start": page_start, "page_end": page_end}, sort_keys=True).encode("utf-8"))
    return digest.hexdigest()


def _load_document_source(pdf_path: Path, dpi: int, job_paths, page_start: int = 1, page_end: int = 0) -> tuple[list[list[dict]], dict[int, list[dict]]]:
    source_pages_path = job_paths["source_pages_path"]
    cache_key_path = source_pages_path.with_name("source_cache_key.txt")
    cache_key = source_cache_key(pdf_path, dpi, page_start, page_end)
    cache_valid = cache_key_path.exists() and cache_key_path.read_text(encoding="utf-8").strip() == cache_key
    if cache_valid and source_pages_path.exists():
        pages = json.loads(source_pages_path.read_text(encoding="utf-8"))
        lines_by_page = bbox_lines_by_page(job_paths)
        return [b for _, b in classify.mark_running_headers(list(enumerate(pages, 1)), lines_by_page)], lines_by_page
    ensure_assets(pdf_path, dpi, job_paths, page_start, page_end, refresh=not cache_valid)
    bbox_path = job_paths["bbox_path"]
    if bbox_path.exists() and parse_bbox is _default_parse_bbox:
        pages, lines_by_page = _parse_bbox_xml(bbox_path.read_text(encoding="utf-8", errors="replace"))
    else:
        pages, lines_by_page = parse_bbox(bbox_path), bbox_lines_by_page(job_paths)
    pages = [b for _, b in classify.mark_running_headers(list(enumerate(pages, 1)), lines_by_page)]
    _write_json(source_pages_path, pages)
    cache_key_path.write_text(cache_key + "\n", encoding="utf-8")
    return pages, lines_by_page


_default_parse_bbox = parse_bbox


def load_or_build_source_pages(pdf_path: Path, dpi: int, job_paths, page_start: int = 1, page_end: int = 0):
    return _load_document_source(pdf_path, dpi, job_paths, page_start, page_end)[0]


def final_visual_region_bbox(
    blocks, classes, region, *, page_size=None, page_num: int = 1,
    source_image_path: Path | None = None, bbox_lines=None, visual_ids=None,
) -> tuple[tuple[float, float, float, float], tuple | None]:
    visual_ids = visual_ids or set(region["source_ids"])
    region_classes = {classes.get(sid, "figure_region") for sid in region["source_ids"]}
    is_formula_class = bool(region_classes) and region_classes <= {"formula_region"}
    pad_x, pad_y = (FORMULA_CLIP_PAD_X_PT, FORMULA_CLIP_PAD_Y_PT) if is_formula_class else (VISUAL_CLIP_PAD_X_PT, VISUAL_CLIP_PAD_Y_PT)
    block_by_id = {b["id"]: b for b in blocks}
    region_blocks = [block_by_id[sid] for sid in region["source_ids"] if sid in block_by_id]
    has_caption = any(classify.contains_visual_caption(b.get("text", "")) for b in region_blocks)
    has_table_caption = any(classify.is_table_caption(b.get("text", "")) for b in region_blocks)
    has_code = bool(region.get("has_code_seed"))
    formula_only = is_formula_class and not has_caption and not has_code
    has_code_comment = bool(region.get("has_code_comment_seed"))
    mixed_split = (split_mixed_visual_body_rows(region["bbox"], bbox_lines)
                   if has_code and not has_code_comment and not has_table_caption and bbox_lines else None)
    visual_source_bbox = cap_source_bbox = region["bbox"]
    body_bbox = mixed_split[1] if mixed_split else None
    if mixed_split and page_size is not None:
        visual_source_bbox = mixed_split[0]
    if formula_only and bbox_lines and page_size is not None:
        if (line_bbox := regions.formula_region_bbox_from_lines(region, bbox_lines, page_size)) is not None:
            visual_source_bbox = cap_source_bbox = line_bbox
    elif formula_only and region_blocks:
        cap_source_bbox = bbox_union([block_bbox(b) for b in region_blocks])
    if page_size is None:
        return visual_source_bbox, body_bbox
    search_pad_x = (FORMULA_CLIP_PIXEL_SEARCH_PAD_X_PT if formula_only else 12.0 if region.get("has_caption_seed")
                    else 4.0 if (region.get("has_row_cell_seed") or has_code) else regions.VISUAL_CLIP_PIXEL_SEARCH_PAD_X_PT)
    search_pad_y = FORMULA_CLIP_PIXEL_SEARCH_PAD_Y_PT if (formula_only or mixed_split) else (2.0 if has_code else regions.VISUAL_CLIP_PIXEL_SEARCH_PAD_Y_PT)
    region_bbox = regions.visual_clip_bbox(
        visual_source_bbox, page_size, pad_x=pad_x, pad_y=pad_y, page_num=page_num,
        source_image_path=source_image_path, use_pixel_bounds=True,
        pixel_search_pad_x=search_pad_x, pixel_search_pad_y=search_pad_y,
        pixel_final_pad=0.75 if (not formula_only and has_code) else regions.VISUAL_CLIP_PIXEL_FINAL_PAD_PT,
    )
    if formula_only:
        region_bbox = (
            region_bbox[0], max(region_bbox[1], cap_source_bbox[1] - regions.VISUAL_CLIP_PIXEL_FINAL_PAD_PT),
            region_bbox[2], min(region_bbox[3], cap_source_bbox[3] + regions.VISUAL_CLIP_PIXEL_FINAL_PAD_PT),
        )
    if has_code_comment:
        region_bbox = clamp_bbox(bbox_union([region_bbox, visual_source_bbox]), page_size)
    return regions.cap_visual_bbox(cap_source_bbox, region_bbox, blocks, classes, visual_ids, page_size), body_bbox


@dataclass(frozen=True)
class TranslationPageOwnership:
    classes: dict[str, str]
    components: list[ownership.PageComponent]
    validation: ownership.OwnershipValidationResult
    visual_regions: list[dict]
    translatable_ids: list[str]
    in_reference_section: bool


def final_visual_ownership_regions(
    page, classes, visual_regions, *, page_size=None, page_num: int = 1,
    source_image_path: Path | None = None, bbox_lines=None,
) -> list[dict]:
    block_by_id = {b["id"]: b for b in page}
    raw_visual_ids = {sid for region in visual_regions for sid in region["source_ids"]}
    preliminary, cap_guard_ids = [], set(raw_visual_ids)
    for region in visual_regions:
        sbox, sids = region.get("bbox"), set(region["source_ids"])
        if region.get("has_row_cell_seed"):
            seed_boxes = [block_bbox(block_by_id[sid]) for sid in sids if sid in block_by_id]
            sids.update(
                b["id"] for b in page
                if b["id"] not in sids and classes.get(b["id"]) not in {"page_number", "header_footer", "journal_footer", "reference"}
                and (t := classify.normalize_text(b.get("text", ""))) and not classify.source_requires_chinese_translation(t)
                and any(regions.is_adjacent_visual_table_row_cell(sb, block_bbox(b), t, include_metric_columns=True) for sb in seed_boxes)
            )
        if sbox is not None:
            sids.update(regions.nontranslated_blocks_covered_by_visual_region(page, classes, sbox, raw_visual_ids))
            cap_guard_ids.update(regions.translated_blocks_structurally_covered_by_visual_region(page, classes, sbox, sids))
        preliminary.append((region, sbox, sids))
        cap_guard_ids.update(sids)

    ownership_regions = []
    for region, sbox, prelim_ids in preliminary:
        rbox, body_bbox = final_visual_region_bbox(
            page, classes, region, page_size=page_size, page_num=page_num,
            source_image_path=source_image_path, bbox_lines=bbox_lines, visual_ids=cap_guard_ids,
        )
        sids = prelim_ids | regions.nontranslated_blocks_covered_by_visual_region(page, classes, rbox, cap_guard_ids)
        rec = {**region, "source_ids": sorted(sids), "source_bbox": rbox if body_bbox is not None else sbox or rbox, "bbox": rbox}
        if body_bbox is not None:
            rec.update(mixed_body_source_ids=sorted(region["source_ids"]), mixed_body_bbox=tuple(body_bbox))
        ownership_regions.append(rec)

    merged = ownership.merge_visual_regions(ownership_regions)
    for region in merged:
        if page_size is None or region.get("bbox") is None:
            continue
        sboxes = [block_bbox(block_by_id[sid]) for sid in region.get("source_ids", []) if sid in block_by_id]
        if not sboxes:
            continue
        cap_box = bbox_union(sboxes)
        region["bbox"] = regions.cap_visual_bbox(cap_box, tuple(region["bbox"]), page, classes, cap_guard_ids)
        if region.get("has_code_comment_seed"):
            region["bbox"] = clamp_bbox(bbox_union([tuple(region["bbox"]), cap_box]), page_size)
    return merged


def block_has_valid_chinese_translation(block, translations) -> bool:
    bid = block.get("id")
    if not bid or bid not in (translations or {}):
        return False
    src = classify.strip_journal_footer_lines(block.get("text", ""))
    translated = translations[bid]
    return classify.source_requires_chinese_translation(src) and bool(translated.strip()) and not classify.translation_appears_untranslated(src, translated)


def mixed_visual_body_components(components) -> list[ownership.PageComponent]:
    return [c for c in components if c.component_kind == ownership.COMPONENT_KIND_TRANSLATED_TEXT and ownership.REASON_MIXED_VISUAL_BODY_SPLIT in c.reason_codes]


def annotate_plan_with_component_metadata(plan: PageRenderPlan, components_by_source_id: dict[str, list[ownership.PageComponent]]) -> None:
    single = lambda sid: c[0] if len(c := components_by_source_id.get(sid, [])) == 1 else None
    for entry in plan.coverage:
        if (entry.component_id and entry.component_kind) or (not entry.skipped and not any(entry.block_id in i.source_ids for i in plan.items)):
            continue
        if (comp := single(entry.block_id)) is not None:
            entry.component_id, entry.component_kind = comp.component_id, comp.component_kind
    for item in plan.items:
        if item.component_id and item.component_kind:
            continue
        comps = [c for sid in item.source_ids if (c := single(sid)) is not None]
        cids, ckinds = {c.component_id for c in comps}, {c.component_kind for c in comps}
        if len(comps) == len(set(item.source_ids)) and len(cids) == 1:
            item.component_id = next(iter(cids))
        if len(ckinds) == 1:
            item.component_kind = next(iter(ckinds))


def build_translation_page_components(
    page_num: int, page, *, page_size=None, job_paths=None, bbox_lines=None,
    source_image_path: Path | None = None, in_reference_section: bool = False,
) -> TranslationPageOwnership:
    raw_visual_regions = regions.build_visual_regions(page)
    classes = classify.classify_blocks(page, raw_visual_regions)
    classes, next_in_ref, _ = classify.apply_reference_continuation(page, classes, in_reference_section)
    source_image = source_image_path or (regions.source_page_image_path(job_paths, page_num) if job_paths else None)
    visual_regions = final_visual_ownership_regions(
        page, classes, raw_visual_regions, page_size=page_size, page_num=page_num,
        source_image_path=source_image, bbox_lines=bbox_lines,
    )
    visual_ids = {sid for region in visual_regions for sid in region["source_ids"]}
    heading_pairs = classify.standalone_heading_number_pairs(page, classes)
    heading_number_ids = {number["id"] for number, _, _ in heading_pairs}
    for number, title, _ in heading_pairs:
        if number["id"] not in visual_ids and title["id"] not in visual_ids:
            classes[number["id"]] = classes[title["id"]] = "heading"
    duplicate_ids = nested_duplicate_block_ids(page, classes)
    skip_ids = {b["id"] for b in page if classify.should_preserve_first_page_metadata_as_image(b) or classify.should_preserve_as_image(b)}
    components = ownership.build_page_components(page_num, page, classes, visual_regions=visual_regions, duplicate_ids=duplicate_ids, skip_ids=skip_ids)
    validation = ownership.validate_ownership(page_num, page, components)
    block_by_id = {b["id"]: b for b in page}
    translatable_ids = []
    for c in sorted(components, key=lambda it: (it.source_bbox[1], it.source_bbox[0], it.component_id)):
        if c.component_kind != ownership.COMPONENT_KIND_TRANSLATED_TEXT:
            continue
        for sid in c.source_ids:
            if sid in heading_number_ids or classify.is_trivial_keep(block_by_id[sid]["text"]):
                continue
            if classes.get(sid) not in classify.NORMAL_TRANSLATED_CLASSES and ownership.REASON_MIXED_VISUAL_BODY_SPLIT not in c.reason_codes:
                continue
            if sid not in translatable_ids:
                translatable_ids.append(sid)
    return TranslationPageOwnership(classes, components, validation, visual_regions, translatable_ids, next_in_ref)


def analyze_selected_pages(selected_pages, page_size, job_paths=None, page_sizes_by_page=None, lines_by_page=None) -> dict[int, TranslationPageOwnership]:
    lines_by_page = bbox_lines_by_page(job_paths) if lines_by_page is None else lines_by_page
    in_ref, analyses = False, {}
    for page_num, page in selected_pages:
        analysis = build_translation_page_components(
            page_num, page, page_size=(page_sizes_by_page or {}).get(page_num, page_size),
            job_paths=job_paths, bbox_lines=lines_by_page.get(page_num), in_reference_section=in_ref,
        )
        analyses[page_num], in_ref = analysis, analysis.in_reference_section
    return analyses


def build_translation_batches(selected_pages, max_chars: int, *, page_size=None, job_paths=None, source_analysis_by_page=None):
    """Choose source content once; batch boundaries are independent of worker count."""
    analyses = source_analysis_by_page if source_analysis_by_page is not None else analyze_selected_pages(selected_pages, page_size, job_paths)
    batches = []
    for page_num, page in selected_pages:
        tids = set(analyses[page_num].translatable_ids)
        items = [{"id": b["id"], "text": b["text"]} for b in page if b["id"] in tids]
        for idx, chunk in enumerate(translation_batch.chunk_items_by_chars(items, max_chars, "text"), 1):
            batches.append(translation_batch.TranslationBatch(f"page-{page_num:03d}-chunk-{idx:02d}", chunk))
    return batches


TERMINAL_PUNCTUATION = set("。！？；：.!?;:）】》”’」』")
NON_TERMINAL_PUNCTUATION = set("，、,")
_CONTINUATION_TAILS = ("当", "如果", "由于", "因为", "和", "或", "与", "在", "为", "由", "对", "其中", "以及", "如下", "表明")
_SOURCE_TAIL_WORDS = {"and", "or", "of", "the", "a", "an", "to", "in", "with", "by", "for", "that", "which", "when", "where", "whose", "as", "if", "while"}
_SOURCE_HEAD_WORDS = {"and", "or", "of", "to", "in", "with", "by", "for", "that", "which", "where", "whose", "as", "than"}


def join_render_lines(left: str, right: str) -> str:
    if not left or not right:
        return left or right
    latin_l, latin_r = bool(re.match(r"[A-Za-z0-9)\]}）】》]", left[-1])), bool(re.match(r"[A-Za-z0-9(\[{（【《]", right[0]))
    cjk_l, cjk_r = bool(re.match(r"[\u4e00-\u9fff]", left[-1])), bool(re.match(r"[\u4e00-\u9fff]", right[0]))
    return f"{left} {right}" if ((latin_l and (latin_r or cjk_r)) or (cjk_l and latin_r)) else left + right


def _is_paragraph_boundary(left: str, right: str) -> bool:
    if not left or not right or not re.match(r"[\u4e00-\u9fffA-Za-z0-9(（“]", right):
        return False
    if re.search(r"[A-Za-z_][A-Za-z0-9_]*(?:\[[^\]]+\]|\([^)]+\))$", left):
        return False
    if re.search(r"(表述为|如下|如下所示|定义为|记为|形式为)$", left):
        return True
    if left.endswith(_CONTINUATION_TAILS) or left[-1] in NON_TERMINAL_PUNCTUATION:
        return False
    return (left[-1] in TERMINAL_PUNCTUATION and len(left) >= 24) or (classify.cjk_char_count(left) >= 45 and classify.cjk_char_count(right) >= 6)


def reflow_translation_soft_breaks(text: str) -> str:
    paragraphs, current = [], ""
    for raw_line in translation_batch.normalize_translation(text).split("\n"):
        line = raw_line.strip()
        if not line:
            if current:
                paragraphs.append(current)
                current = ""
            continue
        starts_para = bool(re.match(r"^\d+(?:\.\d+)*\.?\s+[\u4e00-\u9fffA-Za-z]|^(?:定理|引理|推论|命题|证明|算法|图|表)\s*\d*", line))
        if current and (starts_para or _is_paragraph_boundary(current, line)):
            paragraphs.append(current)
            current = ""
        current = join_render_lines(current, line) if current else line
    if current:
        paragraphs.append(current)
    return "\n".join(paragraphs)


def prepare_render_translation(text: str) -> str:
    repaired = []
    for line in reflow_translation_soft_breaks(classify.strip_journal_footer_lines(text)).split("\n"):
        s = line.strip()
        if len(s) >= 12 and s[-1] not in TERMINAL_PUNCTUATION and s[-1] not in NON_TERMINAL_PUNCTUATION and not re.fullmatch(r"[A-Za-z0-9_.,:;()[\]{}<>=+\-*/&| \t]+", s):
            line = line.rstrip() + ("：" if re.search(r"(表述为|如下|如下所示|定义为|记为|形式为)$", s) else "。")
        repaired.append(line)
    return "\n".join(repaired)


def leading_running_header(block) -> str:
    lines = classify.normalize_text(block.get("text", "")).splitlines()
    header = block.get("running_header", "")
    return header if header and len(lines) >= 2 and lines[0] == header else ""


def strip_block_running_header(block, text: str) -> str:
    header = leading_running_header(block)
    lines = classify.normalize_text(text).splitlines()
    if header and len(lines) >= 2 and lines[0] == header:
        lines = lines[1:]
    return classify.normalize_text("\n".join(lines))


def _source_boundary_text(block) -> str:
    return classify.strip_journal_footer_lines(strip_block_running_header(block, block.get("text", "")))


def detect_cross_page_sentence_splits(
    selected_pages, *, bbox_lines_by_page: dict[int, list[dict]] | None = None,
    source_analysis_by_page: dict[int, TranslationPageOwnership] | None = None, _headers_marked: bool = False,
) -> list[dict]:
    pages = selected_pages if _headers_marked else classify.mark_running_headers(selected_pages, bbox_lines_by_page)
    ordered = sorted(pages, key=lambda item: item[0])

    def page_candidates(page_num, blocks):
        if source_analysis_by_page and page_num in source_analysis_by_page:
            analysis = source_analysis_by_page[page_num]
            classes = analysis.classes
            visual_ids = {sid for r in analysis.visual_regions for sid in r["source_ids"]}
        else:
            vregs = regions.build_visual_regions(blocks)
            classes = classify.classify_blocks(blocks, vregs)
            visual_ids = {sid for r in vregs for sid in r["source_ids"]}
        result = []
        for b in sorted(blocks, key=lambda it: (it["yMin"], it["xMin"])):
            if b["id"] in visual_ids or not (txt := _source_boundary_text(b)) or classify.is_trivial_keep(txt):
                continue
            cls = classes.get(b["id"], "unknown")
            if cls == "body" or (cls == "header_footer" and classify.source_requires_chinese_translation(txt)):
                result.append((b, txt, cls))
        return result

    def likely_continues(text: str) -> bool:
        words = re.findall(r"[A-Za-z]+", text)
        return (text.endswith("-") or text[-1] in ",;:，；：" or (bool(words) and words[-1].lower() in _SOURCE_TAIL_WORDS)
                or not re.search(r"[.!?。！？][\"')\]）】”’]*$", text))

    def starts_continuation(text: str) -> bool:
        words = re.findall(r"[A-Za-z]+", text)
        return bool(re.match(r"^[,.;:)\]}，。；：）】a-z]", text)) or (bool(words) and words[0].lower() in _SOURCE_HEAD_WORDS)

    candidates = []
    for (p_num, p_blocks), (n_num, n_blocks) in zip(ordered, ordered[1:]):
        if n_num != p_num + 1:
            continue
        prev = next(((b, t) for b, t, cls in reversed(page_candidates(p_num, p_blocks)) if cls == "body" and likely_continues(t)), None)
        nxt = next(((b, t) for b, t, _ in page_candidates(n_num, n_blocks) if starts_continuation(t)), None)
        if prev is None or nxt is None:
            continue
        pb, pt = prev
        nb, nt = nxt
        joined = classify.normalize_text(f"{pt} {nt}")
        m = re.search(r"^(.+?[.!?])(?:\s|$)", joined)
        sentence = m.group(1).strip() if m else joined
        head_words = re.findall(r"[A-Za-z0-9]+", re.sub(r"^[,.;:)\]}，。；：）】\s]*", "", nt).split(".")[0])
        head_key = classify.compact_alpha_text(" ".join(head_words[:2])) if head_words else ""
        if len(head_key) < 4 or head_key not in classify.compact_alpha_text(sentence):
            continue
        candidates.append({
            "key": f"{pb['id']}->{nb['id']}", "previous_id": pb["id"], "next_id": nb["id"],
            "previous_page": p_num, "next_page": n_num, "previous_source": pt, "next_source": nt, "source_sentence": sentence,
        })
    return candidates


def remove_leading_translation_prefix(text: str, prefix: str, *, source_block=None) -> str:
    if not text or not prefix:
        return text
    prepared = prepare_render_translation(text)
    for variant in (prefix.strip(), prepare_render_translation(prefix).strip()):
        if not variant:
            continue
        if text.startswith(variant):
            return text[len(variant):].lstrip()
        if prepared.startswith(variant):
            return prepared[len(variant):].lstrip()
    lines = text.splitlines()
    if len(lines) >= 2 and source_block and leading_running_header(source_block):
        tail = "\n".join(lines[1:])
        if (trimmed := remove_leading_translation_prefix(tail, prefix)) != tail:
            return lines[0] + "\n" + trimmed
    return text


def validate_boundary_repair_payload(payload, expected_keys: set[str]) -> dict:
    if not isinstance(payload, dict) or not isinstance(payload.get("items"), list) or any(not isinstance(i, dict) for i in payload["items"]):
        raise ValueError("expected an items array of repair objects")
    items = payload["items"]
    translations = translation_batch.validate_translation_payload(
        {"items": [{"id": i.get("key"), "translation": i.get("translation")} for i in items]}, expected_keys,
    )
    result = {}
    for item in items:
        if not isinstance(prefix := item.get("next_prefix_translation"), str):
            raise ValueError("expected a string next_prefix_translation")
        result[item["key"]] = {"translation": translations[item["key"]], "next_prefix_translation": translation_batch.normalize_translation(prefix)}
    return result


def _boundary_repair_prompt(candidates: list[dict], translations: dict) -> str:
    items = [
        {"key": c["key"], "source_sentence": c["source_sentence"], "previous_source": c["previous_source"],
         "next_source": c["next_source"], "previous_translation": translations.get(c["previous_id"], ""),
         "next_translation": translations.get(c["next_id"], "")}
        for c in candidates
    ]
    return (
        "你在修复学术论文中被分页切断的英文句子翻译。每个 item 给出跨页拼接后的 source_sentence、"
        "上一页已有译文 previous_translation、下一页开头已有译文 next_translation。"
        "请为 source_sentence 给出一条完整、忠实、自然的简体中文 translation。"
        "next_prefix_translation 填写 next_translation 开头中对应该跨页残片、需要从下一页删除以避免重复的中文前缀；"
        "如果没有需要删除的前缀，填空字符串。不要解释，不要 Markdown，只输出 JSON。\n"
        + json.dumps({"items": items}, ensure_ascii=False, indent=2)
    )


def postprocess_cross_page_sentence_splits(
    selected_pages, translations: dict, *, boundary_repairs: dict | None = None,
    job_paths=None, model: str | None = None, reasoning_effort: str = "low", retries: int = 3,
    source_analysis_by_page: dict[int, TranslationPageOwnership] | None = None,
    lines_by_page: dict[int, list[dict]] | None = None,
) -> dict:
    repaired = dict(translations)
    lines_map = (bbox_lines_by_page(job_paths) if job_paths else {}) if lines_by_page is None else lines_by_page
    selected_pages = classify.mark_running_headers(selected_pages, lines_map)
    candidates = detect_cross_page_sentence_splits(
        selected_pages, bbox_lines_by_page=lines_map, source_analysis_by_page=source_analysis_by_page, _headers_marked=True,
    )
    schema = translation_batch.items_object_schema(["key", "translation", "next_prefix_translation"])
    repairs, request_key = {}, (translation_batch.json_request_key(_boundary_repair_prompt(candidates, repaired), schema, model, reasoning_effort) if model else "")
    cache_path = Path(job_paths["boundary_repairs_path"]) if job_paths and job_paths.get("boundary_repairs_path") else None
    if request_key and cache_path and cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(cached, dict) and cached.get("request_key") == request_key and isinstance(cached.get("repairs"), dict):
                repairs.update(validate_boundary_repair_payload(
                    {"items": [{"key": k, **v} for k, v in cached["repairs"].items()]}, {c["key"] for c in candidates},
                ))
        except (OSError, TypeError, ValueError):
            pass
    if boundary_repairs:
        repairs.update(boundary_repairs)
    missing = [c for c in candidates if c["key"] not in repairs]
    if missing and model and job_paths:
        schema_path = job_paths["boundary_schema_path"]
        _write_json(schema_path, schema)
        repairs.update(translation_batch.execute_json_task(
            _boundary_repair_prompt(missing, repaired), job_paths["job_dir"], "boundary-sentence-repair", schema_path,
            validate=lambda p: validate_boundary_repair_payload(p, {c["key"] for c in missing}),
            model=model, reasoning_effort=reasoning_effort, retries=retries,
        ))
        if not boundary_repairs and cache_path and len(repairs) == len(candidates):
            _write_json(cache_path, {"request_key": request_key, "repairs": repairs})

    blocks_by_id = {b["id"]: b for _, blocks in selected_pages for b in blocks}
    for c in candidates:
        if not (repair := repairs.get(c["key"])):
            continue
        if trans := translation_batch.normalize_translation(repair.get("translation", "")):
            repaired[c["previous_id"]] = trans
        if next_prefix := translation_batch.normalize_translation(repair.get("next_prefix_translation", "")):
            repaired[c["next_id"]] = remove_leading_translation_prefix(
                repaired.get(c["next_id"], ""), next_prefix, source_block=blocks_by_id.get(c["next_id"]),
            )
    return repaired


def translation_for_block(block, translations):
    """Select final translated text or an explicit source-text fallback, without repair."""
    return translations.get(block["id"]) or ("" if classify.is_trivial_keep(block["text"]) else block["text"])


def compact_duplicate_text(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9\u4e00-\u9fff]+", "", classify.normalize_text(text)).lower()


def nested_duplicate_block_ids(blocks, classes: dict[str, str] | None = None) -> set[str]:
    skipped = set()
    for block in blocks:
        bid, text = block["id"], block.get("text", "")
        box, area = block_bbox(block), bbox_area(block_bbox(block))
        if classes is not None and classes.get(bid) in classify.NORMAL_TRANSLATED_CLASSES and classify.is_standalone_equation_label(text):
            center = bbox_center(box)
            if any(o["id"] != bid and classes.get(o["id"]) in classify.NORMAL_TRANSLATED_CLASSES
                   and bbox_area(ob := block_bbox(o)) >= max(1.0, area) * 8.0 and bbox_contains_point(ob, center) for o in blocks):
                skipped.add(bid)
                continue
        if area <= 0 or (classes is not None and classes.get(bid) not in {"body", "heading", "title"}):
            continue
        compact = compact_duplicate_text(text)
        if len(compact) < 8:
            continue
        if any(o["id"] != bid and bbox_area(ob := block_bbox(o)) > area * 2.5
               and bbox_overlap_area(box, ob) / area >= 0.85 and compact in compact_duplicate_text(o.get("text", ""))
               for o in blocks):
            skipped.add(bid)
    return skipped


def copy_outline(src_doc, out_doc, selected_pages, translations):
    toc = src_doc.get_toc(simple=True)
    if not toc:
        return
    norm_key = lambda t: re.sub(r"([A-Za-z0-9])- +([A-Za-z0-9])", r"\1-\2", re.sub(r"\s+", " ", classify.normalize_text(t))).strip()
    clean_zh = lambda t: re.sub(r"^(第\s*\d+\s*章)(?=\S)", r"\1 ", re.sub(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])", "", re.sub(r"\s+", " ", translation_batch.normalize_translation(t)))).strip()
    title_map, page_map_titles = {}, {}
    for page_num, blocks in selected_pages:
        for b in blocks:
            if (tr := translations.get(b["id"])) and (src := norm_key(b["text"])):
                zh = clean_zh(tr)
                title_map.setdefault(src, zh)
                page_map_titles.setdefault(page_num, {})[src] = zh

    def translate_title(title: str, page_num: int) -> str:
        key = norm_key(title)
        if key in title_map:
            return title_map[key]
        return next((zh for s, zh in page_map_titles.get(page_num, {}).items() if key == s or key in s or s in key), title)

    selected_nums = [p for p, _ in selected_pages]
    full_doc = selected_nums == list(range(1, src_doc.page_count + 1))
    out_page_by_src = {p: idx for idx, p in enumerate(selected_nums, start=1)}
    translated_toc = [
        [level if full_doc else 1, translate_title(title, page_num), page_num if full_doc else out_page_by_src[page_num]]
        for level, title, page_num in toc if full_doc or page_num in out_page_by_src
    ]
    if translated_toc:
        out_doc.set_toc(translated_toc)


def journal_footer_bbox(page_size) -> tuple[float, float, float, float]:
    w, h = page_size
    fw = min(JOURNAL_FOOTER_WIDTH_PT, max(40.0, w - 24.0))
    x0, y0 = (w - fw) / 2.0, min(h - JOURNAL_FOOTER_HEIGHT_PT - 4.0, max(0.0, h - 152.0))
    return round(x0, 3), round(y0, 3), round(x0 + fw, 3), round(y0 + JOURNAL_FOOTER_HEIGHT_PT, 3)


def journal_footer_render_items(bbox_lines, page_size) -> list[RenderItem]:
    if not bbox_lines:
        return []
    candidates = [ln for ln in bbox_lines if ln["bbox"][1] > page_size[1] * 0.72]
    return [
        RenderItem("original_selectable_text", [], journal_footer_bbox(page_size),
                   text=classify.normalize_text(ln["text"]), font_size=JOURNAL_FOOTER_FONT_SIZE,
                   style_name="footer", fallback_reason="journal_footer", layout_role="journal_footer")
        for ln in regions.merge_bbox_line_fragments(candidates) if classify.is_journal_footer_text(ln["text"])
    ][:1]


def reference_block_ids_for_bbox_line(line: dict, reference_blocks) -> list[str]:
    lbox, lcenter, lw = line["bbox"], bbox_center(line["bbox"]), max(1.0, line["bbox"][2] - line["bbox"][0])
    return sorted({
        b["id"] for b in reference_blocks
        if bbox_contains_point(rbox := expanded_bbox(block_bbox(b), pad_x=4.0, pad_y=3.0), lcenter)
        or (bbox_overlap_height(lbox, rbox) > 0 and horizontal_overlap(lbox, rbox) >= lw * 0.55)
    })


def reference_line_render_items(blocks, bbox_lines, page_size, classes: dict[str, str] | None = None) -> list[RenderItem]:
    if not bbox_lines:
        return []
    ref_ids = {bid for bid, cls in (classes or {}).items() if cls == "reference"} or classify.reference_block_ids(blocks)
    ref_blocks = [b for b in blocks if b["id"] in ref_ids]
    if not ref_blocks:
        return []
    ref_lines = [
        {**ln, "source_ids": sids} for ln in bbox_lines
        if (txt := classify.normalize_text(ln.get("text", ""))) and not classify.is_journal_footer_text(txt)
        and (sids := reference_block_ids_for_bbox_line(ln, ref_blocks))
    ]
    items = []
    for ln in regions.merge_bbox_line_fragments(ref_lines):
        if classify.is_journal_footer_text(ln["text"]):
            continue
        x0, y0, x1, y1 = ln["bbox"]
        bbox = clamp_bbox((x0, y0, x1 + 2.0, y1 + 2.0), page_size)
        if bbox[2] > bbox[0] and bbox[3] > bbox[1]:
            items.append(RenderItem(
                "original_selectable_text", sorted({str(s) for s in (ln.get("source_ids") or reference_block_ids_for_bbox_line(ln, ref_blocks))}),
                bbox, text=ln["text"], font_size=DOCUMENT_STYLES["reference"].font_size,
                style_name="reference", fallback_reason="reference_original",
            ))
    return items


def adjusted_render_bbox(block, classification: str, page_size) -> tuple[float, float, float, float]:
    x0, y0, x1, y1 = block_bbox(block)
    if classification == "heading":
        x1, y1 = max(x1, x0 + 140.0), max(y1, y0 + 18.0)
    elif classification == "title":
        y1 = max(y1, y0 + 22.0)
    return clamp_bbox((x0, y0, x1, y1), page_size)


def refined_text_bbox_from_lines(block, bbox, bbox_lines, page_size) -> tuple[float, float, float, float]:
    if not bbox_lines or bbox[0] > 4.0:
        return bbox
    bcomp = text_content(classify.normalize_text(block.get("text", ""))).lower()
    matches = [
        ln["bbox"] for ln in bbox_lines
        if bcomp and (lc := text_content(classify.normalize_text(ln.get("text", ""))).lower()) and (lc in bcomp or bcomp in lc)
    ]
    if not matches:
        return bbox
    matched = bbox_union(matches)
    return clamp_bbox((matched[0], bbox[1], max(bbox[2], matched[2] + 2.0), bbox[3]), page_size)


def add_standalone_heading_pair_render_items(plan: PageRenderPlan, heading_pairs, translations, page_size) -> set[str]:
    rendered_ids = set()
    for number_block, title_block, number_text in heading_pairs:
        translated_title = translation_for_block(title_block, translations)
        style_name = layout.style_name_for_heading_text(number_text)
        style = layout.text_style(style_name)
        raw_t = translations.get(title_block["id"], "")
        if title_block["id"] not in translations:
            fallback = "missing_translation"
        elif (not classify.normalize_text(raw_t) or not translated_title
              or classify.compact_alpha_text(raw_t) == classify.compact_alpha_text(title_block.get("text", ""))
              or classify.translation_appears_untranslated(title_block.get("text", ""), translated_title)):
            fallback = "untranslated_fallback_original"
        else:
            fallback = None
        if fallback is not None:
            for blk in (number_block, title_block):
                if txt := (classify.short_heading_text(blk.get("text", "")) or classify.normalize_text(blk.get("text", ""))):
                    plan.items.append(RenderItem(
                        "original_selectable_text", [blk["id"]], adjusted_render_bbox(blk, "heading", page_size),
                        text=classify.strip_journal_footer_lines(txt), font_size=style.font_size,
                        style_name=style_name, fallback_reason=fallback,
                    ))
                    plan.coverage.append(CoverageSource(blk["id"], "heading"))
                    rendered_ids.add(blk["id"])
            continue
        if not translated_title.strip():
            continue
        nbox, tbox = adjusted_render_bbox(number_block, "heading", page_size), adjusted_render_bbox(title_block, "heading", page_size)
        x0, y0 = min(nbox[0], tbox[0]), min(nbox[1], tbox[1])
        pair_bbox = clamp_bbox((x0, y0, max(max(nbox[2], tbox[2]) + 12.0, x0 + 160.0), max(nbox[3], tbox[3], y0 + style.font_size * style.line_height_factor + 2.0)), page_size)
        plan.items.append(RenderItem(
            "translated_text", [number_block["id"], title_block["id"]], pair_bbox,
            text=f"{classify.normalize_text(number_block['text']).split(chr(10), 1)[0]} {translated_title.strip()}",
            font_size=style.font_size, style_name=style_name, fallback_reason="standalone_heading_pair",
        ))
        for blk in (number_block, title_block):
            plan.coverage.append(CoverageSource(blk["id"], "heading"))
            rendered_ids.add(blk["id"])
    return rendered_ids


def clean_render_text(block, text: str, raw_text: str | None = None) -> str:
    text = classify.strip_journal_footer_lines(strip_block_running_header(block, text) if raw_text is None else text)
    if raw_text and (visual_tail := translation_tail_after_visual_prefix(raw_text)) and classify.cjk_char_count(visual_tail) >= 6:
        text = prepare_render_translation(visual_tail)
    lines = text.split("\n")
    if (len(lines) >= 2 and re.fullmatch(r"[a-z][a-z-]{3,}", lines[0].strip()) and re.search(r"[\u4e00-\u9fff]", lines[1])
            and classify.normalize_text(block.get("text", "")).split("\n", 1)[0].strip() == lines[0].strip()):
        return classify.strip_journal_footer_lines("\n".join(lines[1:]).strip())
    return classify.strip_journal_footer_lines(text)


def finalize_translations(selected_pages, translations: dict[str, str]) -> dict[str, str]:
    """Finish deterministic text repairs once, leaving cached responses untouched."""
    final = dict(translations)
    for _, blocks in selected_pages:
        for block in blocks:
            if (raw := translations.get(block["id"])) is not None:
                final[block["id"]] = clean_render_text(block, prepare_render_translation(strip_block_running_header(block, raw)), raw)
    return final


def item_can_repair_body_text(item: RenderItem, classes: dict[str, str]) -> bool:
    """Allow prose repairs only within valid, unanchored layout roles."""
    return (
        item.kind in ownership.TEXT_RENDER_KINDS
        and item.style_name == "body"
        and bool(item.text.strip())
        and not layout.text_item_style_issues(item, item_classifications(item, classes))
    )


def rows_inside_bbox(bbox_lines, box) -> list[dict]:
    if not bbox_lines:
        return []
    x0, y0, x1, y1 = box
    return regions.merge_bbox_line_fragments([
        ln for ln in bbox_lines if x0 - 2.0 <= (c := bbox_center(ln["bbox"]))[0] <= x1 + 2.0 and y0 - 2.0 <= c[1] <= y1 + 2.0
    ])


def split_mixed_visual_body_rows(region_bbox, bbox_lines):
    visual_boxes, body_boxes, saw_code, in_body = [], [], False, False
    for row in sorted(rows_inside_bbox(bbox_lines, region_bbox), key=lambda it: it["bbox"][1]):
        text = row["text"]
        if classify.is_visual_row_text(text) and not in_body:
            visual_boxes.append(row["bbox"])
            saw_code = saw_code or classify.is_code_row_text(text) or classify.is_code_listing_block(text)
        elif visual_boxes and (in_body or classify.is_prose_row_text(text)):
            in_body = True
            body_boxes.append(row["bbox"])
        elif visual_boxes:
            visual_boxes.append(row["bbox"])
    if not saw_code or not visual_boxes or not body_boxes:
        return None
    body_bbox = bbox_union(body_boxes)
    return (bbox_union(visual_boxes), body_bbox) if body_bbox[3] - body_bbox[1] >= 18.0 else None


def is_translation_visual_prefix_line(line: str) -> bool:
    n = classify.normalize_text(line)
    if not n or (classify.cjk_char_count(n) >= 3 and not classify.is_code_row_text(n)):
        return False
    compact = re.sub(r"\s+", "", n.lower())
    return classify.is_visual_row_text(n) or "announce[" in compact or "head[" in compact


def translation_tail_after_visual_prefix(text: str) -> str:
    first_seen, saw_prefix, body_lines = False, False, []
    for line in text.split("\n"):
        s = line.strip()
        if not s:
            if saw_prefix and body_lines:
                body_lines.append(line)
            continue
        if not first_seen:
            first_seen = True
            if is_translation_visual_prefix_line(s):
                saw_prefix = True
                continue
            return ""
        if saw_prefix and not body_lines and (is_translation_visual_prefix_line(s) or not (classify.cjk_char_count(s) >= 3 or classify.is_prose_row_text(s))):
            continue
        if saw_prefix:
            body_lines.append(line)
    return "\n".join(body_lines).strip() if saw_prefix and body_lines else ""


def mixed_visual_body_component_render_item(component, translations, page_size, bbox_lines=None) -> RenderItem | None:
    body_sids, body_texts = [], []
    for sid in component.source_ids:
        tr = translations.get(sid, "")
        tail = translation_tail_after_visual_prefix(tr)
        if not tail and classify.cjk_char_count(tr) >= 3 and not is_translation_visual_prefix_line(tr.split("\n", 1)[0]):
            tail = tr
        if tail:
            body_sids.append(sid)
            body_texts.append(tail)
    kind, reason = "translated_text", "mixed_visual_body"
    if not body_texts:
        body_texts = [row["text"] for row in rows_inside_bbox(bbox_lines or [], component.source_bbox) if classify.normalize_text(row.get("text", ""))]
        body_sids, kind, reason = (list(component.source_ids) if body_texts else []), "original_selectable_text", "mixed_visual_body_original"
    if not body_texts:
        return None
    x0, y0, x1, y1 = component.source_bbox
    return RenderItem(
        kind, body_sids, clamp_bbox((x0, y0, x1 + 2.0, y1 + 2.0), page_size),
        text="\n".join(body_texts), font_size=BODY_FONT_SIZE, style_name="body", fallback_reason=reason,
        layout_role="mixed_visual_body", component_id=component.component_id, component_kind=component.component_kind,
    )


def _visual_exclusion_boxes(blocks, classes, translations, components, matching_comp, region_bbox, page_size, bbox_lines=None, image_source_ids=()):
    gap = regions.TEXT_PROTECTED_GAP_PT
    boxes = []
    for block in blocks:
        cls = classes.get(block["id"])
        if cls not in classify.NORMAL_TRANSLATED_CLASSES or not block_has_valid_chinese_translation(block, translations):
            continue
        if not regions.block_is_visually_covered_by_region(block, region_bbox):
            continue
        bbox = adjusted_render_bbox(block, cls, page_size)
        if cls in {"body", "heading", "subheading", "title", "reference"}:
            bbox = refined_text_bbox_from_lines(block, bbox, bbox_lines or [], page_size)
        boxes.append(clamped_expanded_bbox(bbox, page_size, pad_x=gap, pad_y=gap))
    image_id_set = set(image_source_ids)
    for c in components:
        if (c.component_kind == ownership.COMPONENT_KIND_TRANSLATED_TEXT
                and (matching_comp is None or c.component_id != matching_comp.component_id)
                and not set(c.source_ids) <= image_id_set and bbox_overlap_area(c.source_bbox, region_bbox) > 0.0):
            boxes.append(clamped_expanded_bbox(c.source_bbox, page_size, pad_x=gap, pad_y=gap))
    return boxes


def _source_dark_pixels(source_image_path: Path | None, bbox, page_size) -> int | None:
    gray = regions.load_optional_source_grayscale(source_image_path, page_size)
    if gray is None:
        return None
    with gray:
        return regions.dark_pixel_count(gray, bbox, page_size)


def split_visual_clip_around_translated_text(region_bbox, exclusion_boxes, page_size, source_image_path=None):
    clip_boxes = [tuple(region_bbox)]
    for excl in sorted(exclusion_boxes, key=lambda b: (b[1], b[0], b[3], b[2])):
        clip_boxes = [
            cand for cb in clip_boxes
            for cand in ([cb] if bbox_intersection(cb, excl) is None
                         else [c for c in subtract_bbox(cb, excl) if c[2] - c[0] >= 2.0 and c[3] - c[1] >= 2.0 and bbox_area(c) >= 8.0])
        ]
        if not clip_boxes:
            break
    filtered = [
        clipped for box in sorted(clip_boxes, key=lambda it: (it[1], it[0], it[3], it[2]))
        if (clipped := clamp_bbox(box, page_size))[2] - clipped[0] >= 2.0 and clipped[3] - clipped[1] >= 2.0
        and (source_image_path is None or (dp := _source_dark_pixels(source_image_path, clipped, page_size)) is None or dp > 0)
    ]
    return geometry.dedupe_boxes(filtered) or [tuple(region_bbox)]


def source_ids_for_visual_clip(clip_bbox, source_ids, block_by_id):
    return sorted(dict.fromkeys(
        sid for sid in source_ids
        if (blk := block_by_id.get(sid)) is not None
        and (bbox_contains_point(clip_bbox, bbox_center(bb := block_bbox(blk))) or bbox_overlap_area(bb, clip_bbox) > 0.5)
    ))


def add_source_images_to_plan(plan: PageRenderPlan, source_images: list[RenderItem]) -> None:
    """Share existing visual crops and plan only uncovered image areas."""
    first_native_index = len(plan.items)
    for source in source_images:
        remaining = [source.bbox]
        for item in plan.items:
            if item.kind != "original_image_clip" or bbox_overlap_area(source.bbox, item.bbox) <= 0:
                continue
            if item.source_image_xref:
                item.source_image_xref = 0
            item.source_ids.extend(sid for sid in source.source_ids if sid not in item.source_ids)
            remaining = [piece for box in remaining for piece in subtract_bbox(box, item.bbox)]
        for box in remaining:
            plan.items.append(replace(
                source, source_ids=list(source.source_ids), bbox=box,
                source_image_xref=source.source_image_xref if box == source.bbox else 0,
            ))
        for sid in source.source_ids:
            plan.coverage.append(CoverageSource(sid, "unknown"))
    plan.items = plan.items[first_native_index:] + plan.items[:first_native_index]


def build_page_render_plan(
    page_num: int, blocks, translations, page_size, bbox_lines=None,
    source_image_path: Path | None = None, force_reference: bool = False,
    source_analysis: TranslationPageOwnership | None = None, source_images: list[RenderItem] | None = None,
) -> PageRenderPlan:
    return _arranged_page_plan(
        page_num, blocks, translations, page_size, bbox_lines, source_image_path,
        force_reference, source_analysis, source_images,
    )


def _arranged_page_plan(
    page_num: int, blocks, translations, page_size, bbox_lines=None,
    source_image_path: Path | None = None, force_reference: bool = False,
    source_analysis: TranslationPageOwnership | None = None, source_images: list[RenderItem] | None = None,
    fitz=None,
) -> PageRenderPlan:
    if source_analysis is None:
        blocks = classify.mark_running_headers([(page_num, blocks)], {page_num: bbox_lines or []})[0][1]
    plan = PageRenderPlan(page_num=page_num, page_size=tuple(page_size))
    if not blocks and source_image_path:
        full_box = (0.0, 0.0, float(page_size[0]), float(page_size[1]))
        if (dp := _source_dark_pixels(source_image_path, full_box, page_size)) is not None and dp >= IMAGE_ONLY_PAGE_MIN_DARK_PIXELS:
            plan.items.append(RenderItem("original_image_clip", [], full_box, fallback_reason="image_only_page"))
            add_source_images_to_plan(plan, source_images or [])
            return plan
    own = source_analysis or build_translation_page_components(
        page_num, blocks, page_size=page_size, bbox_lines=bbox_lines,
        source_image_path=source_image_path, in_reference_section=force_reference,
    )
    plan.components = list(own.components)
    visual_regions, classes = own.visual_regions, dict(own.classes)
    block_by_id = {b["id"]: b for b in blocks}
    visual_ids = {sid for r in visual_regions for sid in r["source_ids"]}
    components_by_source = ownership.components_by_source_id(plan.components)
    visual_comp_ids = {str(s) for c in plan.components if c.component_kind == ownership.COMPONENT_KIND_VISUAL for s in c.source_ids}
    footer_items = journal_footer_render_items(bbox_lines or [], page_size)
    reference_items = reference_line_render_items(blocks, bbox_lines or [], page_size, classes)
    plan.items.extend(footer_items + reference_items)
    ref_line_sids = {sid for item in reference_items for sid in item.source_ids}

    visual_covered = set()
    meta_ids = {b["id"] for b in blocks if classify.should_preserve_first_page_metadata_as_image(b)}
    for mb in blocks:
        if mb["id"] in meta_ids:
            visual_covered.update(regions.nontranslated_blocks_covered_by_visual_region(
                blocks, classes, clamped_expanded_bbox(block_bbox(mb), page_size, pad_x=1.0, pad_y=1.0), meta_ids,
            ))

    for region in visual_regions:
        comp = next((c for c in plan.components if c.component_kind == ownership.COMPONENT_KIND_VISUAL and set(c.source_ids) & set(region["source_ids"])), None)
        rbox = tuple(region["bbox"]) if region.get("bbox") else (comp.clip_bbox if comp and comp.clip_bbox else None)
        if rbox is None:
            rbox, _ = final_visual_region_bbox(blocks, classes, region, page_size=page_size, page_num=page_num, source_image_path=source_image_path, bbox_lines=bbox_lines, visual_ids=visual_ids)
        cid, ckind = (comp.component_id, comp.component_kind) if comp else ("", "")
        visual_covered.update(regions.nontranslated_blocks_covered_by_visual_region(blocks, classes, rbox, visual_ids))
        img_sids = list(comp.source_ids if comp else region["source_ids"])
        missing_body = {
            sid for sid in regions.translated_blocks_structurally_covered_by_visual_region(blocks, classes, rbox, set(img_sids))
            if not block_has_valid_chinese_translation(block_by_id[sid], translations)
        }
        img_sids.extend(sorted(missing_body - set(img_sids)))
        visual_covered.update(missing_body)
        exclusions = _visual_exclusion_boxes(blocks, classes, translations, plan.components, comp, rbox, page_size, bbox_lines, img_sids)
        clips = split_visual_clip_around_translated_text(rbox, exclusions, page_size, source_image_path=source_image_path)
        clip_pairs = [(b, ids) for b in clips if (ids := source_ids_for_visual_clip(b, img_sids, block_by_id))] or ([(rbox, img_sids)] if img_sids else [])
        for cbox, cids in clip_pairs:
            plan.items.append(RenderItem("original_image_clip", cids, cbox, fallback_reason="visual_region", component_id=cid, component_kind=ckind))
        for sid in img_sids:
            plan.coverage.append(CoverageSource(sid, classes.get(sid, "figure_region"), component_id=cid, component_kind=ckind))

    for comp in mixed_visual_body_components(plan.components):
        if (body_item := mixed_visual_body_component_render_item(comp, translations, page_size, bbox_lines)) is not None:
            plan.items.append(body_item)
            plan.coverage.extend(CoverageSource(sid, "body", component_id=comp.component_id, component_kind=comp.component_kind) for sid in comp.source_ids)

    covered_ids = {s.block_id for s in plan.coverage}
    for comp in plan.components:
        if comp.component_kind != ownership.COMPONENT_KIND_VISUAL:
            continue
        for sid in comp.source_ids:
            if sid not in covered_ids and (blk := block_by_id.get(sid)) is not None:
                plan.items.append(RenderItem(
                    "original_image_clip", [sid], clamped_expanded_bbox(block_bbox(blk), page_size, pad_x=1.0, pad_y=1.0),
                    fallback_reason="visual_component_fallback_clip", component_id=comp.component_id, component_kind=comp.component_kind,
                ))
                plan.coverage.append(CoverageSource(sid, classes.get(sid, "figure_region"), component_id=comp.component_id, component_kind=comp.component_kind))
                covered_ids.add(sid)

    heading_pairs = [p for p in classify.standalone_heading_number_pairs(blocks, classes) if p[0]["id"] not in visual_comp_ids and p[1]["id"] not in visual_comp_ids]
    paired_ids = add_standalone_heading_pair_render_items(plan, heading_pairs, translations, page_size)
    covered_ids = {s.block_id for s in plan.coverage}

    for block in blocks:
        bid, text = block["id"], classify.normalize_text(block.get("text", ""))
        if not text or bid in visual_comp_ids or bid in paired_ids:
            continue
        cls = classes.get(bid, "unknown")
        if bid in visual_covered:
            if bid not in covered_ids:
                covered_ids.add(bid)
                plan.coverage.append(CoverageSource(bid, cls))
            continue
        bbox = adjusted_render_bbox(block, cls, page_size)
        if cls in {"body", "heading", "title", "reference"}:
            bbox = refined_text_bbox_from_lines(block, bbox, bbox_lines or [], page_size)
        if any(c.component_kind == ownership.COMPONENT_KIND_DUPLICATE for c in components_by_source.get(bid, ())):
            plan.coverage.append(CoverageSource(bid, "nested_duplicate", skipped=True))
            continue
        if cls in {"page_number", "header_footer"}:
            plan.coverage.append(CoverageSource(bid, cls, skipped=True))
            continue
        if cls == "journal_footer":
            if not footer_items:
                plan.items.append(RenderItem(
                    "original_selectable_text", [bid], journal_footer_bbox(page_size),
                    text=classify.normalize_text(block["text"]), font_size=JOURNAL_FOOTER_FONT_SIZE,
                    style_name="footer", fallback_reason="journal_footer", layout_role="journal_footer",
                ))
        elif classify.should_preserve_first_page_metadata_as_image(block):
            plan.items.append(RenderItem(
                "original_image_clip", [bid], clamped_expanded_bbox(block_bbox(block), page_size, pad_x=1.0, pad_y=1.0),
                fallback_reason="first_page_metadata_original",
            ))
        elif cls == "reference":
            if bid not in ref_line_sids:
                plan.items.append(RenderItem(
                    "original_selectable_text", [bid], bbox, text=text,
                    font_size=DOCUMENT_STYLES["reference"].font_size, style_name="reference", fallback_reason="reference_original",
                ))
        elif cls in classify.NORMAL_TRANSLATED_CLASSES:
            translated = translation_for_block(block, translations)
            style_name = layout.style_name_for_block(block, cls)
            style = layout.text_style(style_name)
            font_size = layout.render_font_size_for_style(block, style_name)
            font_policy = "source_adapted" if abs(font_size - style.font_size) > 0.01 else "document"
            if translated and bid in translations and not classify.translation_appears_untranslated(text, translated):
                plan.items.append(RenderItem(
                    "translated_text", [bid], bbox, text=translated, font_size=font_size, style_name=style_name,
                    fallback_reason="source_adapted_font" if font_policy == "source_adapted" else "", font_policy=font_policy,
                ))
            elif translated and bid in translations:
                plan.items.append(RenderItem(
                    "original_selectable_text", [bid], bbox, text=classify.strip_journal_footer_lines(text),
                    font_size=style.font_size, style_name=style_name, fallback_reason="untranslated_fallback_original",
                ))
            elif block.get("preserve_image") and not classify.is_body_enumeration_line(text):
                plan.items.append(RenderItem("original_image_clip", [bid], bbox, fallback_reason="missing_translation_preserve_image"))
            else:
                plan.items.append(RenderItem(
                    "original_selectable_text", [bid], bbox, text=classify.strip_journal_footer_lines(text),
                    font_size=style.font_size, style_name=style_name, fallback_reason="missing_translation",
                ))
        else:
            plan.items.append(RenderItem("original_image_clip", [bid], bbox, fallback_reason="unknown_classification"))
        plan.coverage.append(CoverageSource(bid, cls))

    add_source_images_to_plan(plan, source_images or [])
    annotate_plan_with_component_metadata(plan, components_by_source)
    bind_plan_text_spans(plan, blocks, translations)
    arrange_page_render_items(plan, page_size, fitz=fitz)
    plan.ownership_validation = render_plan.validate_plan_ownership(plan, blocks)
    return plan


def arrange_page_render_items(plan: PageRenderPlan, page_size, fitz=None) -> None:
    """Resolve text relationships on source placement, then adapt geometry once."""
    merge_contained_text_fragments(plan)
    merge_adjacent_body_text_flows(plan)
    layout.split_translated_text_around_protected(plan, page_size, fitz=fitz)
    layout.release_visual_clip_overcapture_for_text_fit(plan, page_size, fitz=fitz)
    layout.expand_text_boxes_to_fit(plan, page_size, fitz=fitz)
    layout.rebalance_body_text_flows(plan, page_size, fitz=fitz)


def validate_plan_translation_quality(page_num: int, blocks, translations, plan: PageRenderPlan) -> list[str]:
    errors = validate_plan_text_content(page_num, blocks, translations, plan)
    ledger_by_id = {entry.block_id: entry for entry in plan.ledger}
    rendered_by_id = rendered_text_by_source_id(plan)
    for blk in blocks:
        bid = blk["id"]
        entry = ledger_by_id.get(bid)
        if entry is None or entry.classification not in classify.NORMAL_TRANSLATED_CLASSES:
            continue
        src = classify.strip_journal_footer_lines(blk.get("text", ""))
        if not classify.source_requires_chinese_translation(src):
            continue
        if entry.render_kind == "original_image_clip":
            errors.append(f"page {page_num} block {bid} normal text block rendered as original image ({entry.fallback_reason or 'no reason'})")
        elif entry.render_kind == "original_selectable_text":
            errors.append(f"page {page_num} block {bid} normal text block is missing Chinese translation")
        elif classify.translation_appears_untranslated(src, rendered_by_id.get(bid, "") or translations.get(bid, "")):
            errors.append(f"page {page_num} block {bid} appears untranslated or mostly English")
    return errors


def plan_source_texts(blocks, translations, plan: PageRenderPlan) -> dict[str, str]:
    texts = {b["id"]: text_content(b.get("text", "")) for b in blocks}
    mixed_ids = {sid for c in mixed_visual_body_components(plan.components) for sid in c.source_ids}
    texts.update({k: text_content((translation_tail_after_visual_prefix(v) or v) if k in mixed_ids and v else v) for k, v in translations.items()})
    return texts


def bind_plan_text_spans(plan: PageRenderPlan, blocks, translations) -> None:
    """Record text ranges before layout; geometry transformations must carry them."""
    texts, cursors = plan_source_texts(blocks, translations, plan), {}
    for item in plan.items:
        if item.kind != "translated_text":
            continue
        remaining, spans = text_content(item.text), []
        for sid in item.source_ids:
            source, start = texts.get(sid, ""), cursors.get(sid, 0)
            if len(item.source_ids) == 1:
                if remaining and (found := source.find(remaining, start)) >= 0:
                    spans.append(TextSpan(sid, found, found + len(remaining), item.component_id))
                    cursors[sid] = found + len(remaining)
                break
            length = 0
            while start + length < len(source) and length < len(remaining) and source[start + length] == remaining[length]:
                length += 1
            if length:
                comp = next((c for c in plan.components if c.source_ids == [sid]), None)
                spans.append(TextSpan(sid, start, start + length, comp.component_id if comp else item.component_id))
                cursors[sid], remaining = start + length, remaining[length:]
        item.text_spans = spans


def validate_plan_text_content(page_num: int, blocks, translations, plan: PageRenderPlan) -> list[str]:
    """Require exact-once final text ranges and unchanged text after layout."""
    errors, texts = [], plan_source_texts(blocks, translations, plan)
    items = [it for it in sorted(plan.items, key=lambda i: (i.bbox[1], i.bbox[0])) if it.kind == "translated_text"]
    if items and not any(it.text_spans for it in items):
        temp = replace(plan, items=[replace(it) for it in items])
        bind_plan_text_spans(temp, blocks, translations)
        items = temp.items
    ranges = {}
    for item in items:
        expected = ""
        for span in item.text_spans:
            source = texts.get(span.source_id, "")
            if span.source_id not in item.source_ids or not 0 <= span.start < span.end <= len(source):
                errors.append(f"page {page_num} text {item.source_ids} has invalid text span")
                continue
            expected += source[span.start:span.end]
            ranges.setdefault(span.source_id, []).append((span.start, span.end))
        if text_content(item.text) != expected:
            errors.append(f"page {page_num} text {item.source_ids} is missing, duplicates or changes translated content")
    for sid in {s for it in items for s in it.source_ids if s in translations and text_content(translations[s])}:
        cursor = 0
        for start, end in ranges.get(sid, []):
            if start != cursor:
                errors.append(f"page {page_num} block {sid} is missing, duplicates or reorders translated content")
                break
            cursor = end
        if cursor != len(texts[sid]):
            errors.append(f"page {page_num} block {sid} has incomplete translated content coverage")
    flows = {}
    for item in items:
        if item.layout_role == "body_flow" and len(item.source_ids) > 1:
            flows.setdefault(tuple(item.source_ids), []).append(item.text)
    for sids, pieces in flows.items():
        if any(set(it.source_ids).intersection(sids) and (it.layout_role != "body_flow" or tuple(it.source_ids) != sids) for it in items):
            continue
        if text_content("".join(pieces)) != "".join(texts.get(s, "") for s in sids):
            errors.append(f"page {page_num} body flow {list(sids)} is missing or reorders translated content")
    return errors


def rendered_text_by_source_id(plan: PageRenderPlan) -> dict[str, str]:
    rendered: dict[str, list[str]] = {}
    for item in sorted(plan.items, key=lambda c: (c.bbox[1], c.bbox[0])):
        if item.kind in ownership.TEXT_RENDER_KINDS and item.text.strip():
            for sid in item.source_ids:
                rendered.setdefault(sid, []).append(item.text)
    return {sid: "\n".join(parts) for sid, parts in rendered.items()}


def _validate_plan_content_policies(plan: PageRenderPlan, blocks=()) -> list[str]:
    errors = [
        f"page {plan.page_num} reference block {e.block_id} is not selectable text"
        for e in plan.ledger if e.classification == "reference" and e.render_kind != "original_selectable_text"
    ]
    if len([i for i in plan.items if i.layout_role == "journal_footer"]) > 1:
        errors.append(f"page {plan.page_num} has multiple journal footers")
    if classify.is_journal_footer_text("\n".join(i.text for i in plan.items if i.kind == "translated_text")):
        errors.append(f"page {plan.page_num} journal footer leaked into translated text")
    headers = {b["id"]: h for b in blocks if (h := leading_running_header(b))}
    for item in plan.items:
        if item.kind not in ownership.TEXT_RENDER_KINDS or not item.text.strip():
            continue
        sname = layout.render_text_style_name(item)
        if item.kind == "original_selectable_text" and sname == "reference" and classify.cjk_char_count(item.text) > 0:
            errors.append(f"page {plan.page_num} reference item {item.source_ids} contains translated Chinese text")
        elif sname not in {"reference", "footer"} and plan.page_num > 1:
            first_line = classify.normalize_text(item.text).split("\n", 1)[0]
            if any(headers.get(k) == first_line for k in item.source_ids):
                errors.append(f"page {plan.page_num} item {item.source_ids} contains running header text")
    return errors


def validate_plan_quality(page_num: int, blocks, translations, plan: PageRenderPlan) -> list[str]:
    return (
        validate_plan_translation_quality(page_num, blocks, translations, plan)
        + render_plan.validate_plan_text_overlaps(plan)
        + [f"page {i.page_num} body flow {i.message}" for i in qa_visual.detect_body_flow_whitespace_issues(plan)]
        + _validate_plan_content_policies(plan, blocks)
        + layout.validate_plan_style_policy(plan)
        + [i.message for i in plan.ownership_validation.issues if i.severity == "error"]
    )


def validate_footer_consistency(plans: list[PageRenderPlan]) -> list[str]:
    shapes = [(p.page_num, i.kind, i.style_name, i.font_size, i.color) for p in plans for i in p.items if i.layout_role == "journal_footer"]
    if not shapes:
        return []
    bad = [p for p, *s in shapes if tuple(s) != shapes[0][1:]]
    return [f"journal footer style is inconsistent on pages {bad[:10]}"] if bad else []


def normalize_vector_text_layout(plan: PageRenderPlan, page_size, fitz=None) -> None:
    """Release visual padding, fit geometry, then adapt compact body_flow fonts."""
    layout.release_visual_clip_overcapture_for_text_fit(plan, page_size, fitz=fitz)
    layout.expand_text_boxes_to_fit(plan, page_size, fitz=fitz)
    layout.rebalance_body_text_flows(plan, page_size, fitz=fitz)
    layout.fit_compact_body_flow_items(plan, fitz=fitz)


def validate_document_quality(selected_pages, translations, plans: list[PageRenderPlan], job_paths=None) -> list[str]:
    """Inspect final plans without rebuilding, repairing text or changing geometry."""
    del job_paths
    blocks_by_page = dict(selected_pages)
    if len(plans) != len(blocks_by_page) or {p.page_num for p in plans} != set(blocks_by_page):
        raise ValueError("final plans do not match selected source pages")
    errors, fitz = [], load_fitz()
    for plan in plans:
        if plan.page_size is None:
            raise ValueError(f"final plan for page {plan.page_num} has no page size")
        blocks = blocks_by_page[plan.page_num]
        errors.extend(validate_plan_coverage(plan.page_num, blocks, plan))
        errors.extend(render_plan.validate_plan_layout(plan, plan.page_size))
        errors.extend(validate_plan_quality(plan.page_num, blocks, translations, plan))
        errors.extend(validate_plan_text_fit(plan, fitz))
    return errors + validate_footer_consistency(plans)


def item_classifications(item: RenderItem, classes: dict[str, str]) -> set[str]:
    return {classes[sid] for sid in item.source_ids if sid in classes}


def item_can_merge_body_text(item: RenderItem, classes: dict[str, str]) -> bool:
    if item.kind != "translated_text" or not item_can_repair_body_text(item, classes):
        return False
    icls = item_classifications(item, classes)
    return bool(icls) and (item.layout_role == "mixed_visual_body" or icls <= {"body"})


def merge_contained_text_fragments(plan: PageRenderPlan) -> None:
    classes = ledger_classifications(plan)
    text_items = [(idx, it) for idx, it in enumerate(plan.items) if it.kind == "translated_text" and it.source_ids]
    merge_targets: dict[int, list[tuple[float, int, RenderItem]]] = {}
    remove_indices = set()
    for large_idx, large in text_items:
        large_h = large.bbox[3] - large.bbox[1]
        if not item_can_merge_body_text(large, classes) or large_h < 40.0:
            continue
        large_area = bbox_area(large.bbox)
        for small_idx, small in text_items:
            if small_idx == large_idx or small_idx in remove_indices or not item_can_merge_body_text(small, classes):
                continue
            if bbox_area(small.bbox) <= 0 or large_area < bbox_area(small.bbox) * 6.0:
                continue
            if not (bbox_contains_point(large.bbox, bbox_center(small.bbox)) or bbox_significantly_overlaps_protected(small.bbox, large.bbox)):
                continue
            merge_targets.setdefault(large_idx, []).append(((bbox_center(small.bbox)[1] - large.bbox[1]) / max(1.0, large_h), small_idx, small))
            remove_indices.add(small_idx)
    for large_idx, fragments in merge_targets.items():
        large = plan.items[large_idx]
        for rel_y, _, small in sorted(fragments, key=lambda it: it[0]):
            paras = large.text.split("\n")
            split_i = max(0, min(len(paras), int(round(max(0.0, min(1.0, rel_y)) * len(paras)))))
            prefix, suffix = "\n".join(paras[:split_i]), "\n".join(paras[split_i:])
            cut = len(text_content(prefix))
            large.text_spans = slice_text_spans(large.text_spans, 0, cut) + small.text_spans + slice_text_spans(large.text_spans, cut, len(text_content(large.text)))
            large.text = "\n".join(p for p in (prefix, small.text, suffix) if p.strip())
            large.source_ids.extend(sid for sid in small.source_ids if sid not in large.source_ids)
    if remove_indices:
        plan.items = [it for idx, it in enumerate(plan.items) if idx not in remove_indices]


def item_is_body_flow_text(item: RenderItem, classes: dict[str, str]) -> bool:
    return bool(item.source_ids) and item.bbox[3] - item.bbox[1] >= 8.0 and item_can_merge_body_text(item, classes)


def merge_adjacent_body_text_flows(plan: PageRenderPlan) -> None:
    classes = ledger_classifications(plan)
    protected = [
        i for i in plan.items
        if i.kind == "original_image_clip" or (i.kind in ownership.TEXT_RENDER_KINDS and i.style_name in {"heading", "subheading", "title", "reference", "footer"})
    ]
    candidates = sorted([(idx, i) for idx, i in enumerate(plan.items) if item_is_body_flow_text(i, classes)], key=lambda p: (p[1].bbox[1], p[1].bbox[0]))
    if len(candidates) < 2:
        return

    def can_share(left: RenderItem, right: RenderItem) -> bool:
        if re.match(r"^\s*\d+(?:\.\d+)*\.?\s*[\u4e00-\u9fffA-Z]", classify.normalize_text(right.text)):
            return False
        if right.bbox[1] - left.bbox[3] > 16.0 or not layout.boxes_share_column(left.bbox, right.bbox, overlap_ratio=0.55):
            return False
        top, bottom, union = min(left.bbox[3], right.bbox[3]), max(left.bbox[1], right.bbox[1]), bbox_union([left.bbox, right.bbox])
        return not any(p.bbox[1] < bottom and p.bbox[3] > top and horizontal_overlap(p.bbox, union) > 8.0 for p in protected)

    groups, current = [], [candidates[0]]
    for idx, item in candidates[1:]:
        if can_share(current[-1][1], item):
            current.append((idx, item))
        else:
            if len(current) > 1:
                groups.append(current)
            current = [(idx, item)]
    if len(current) > 1:
        groups.append(current)
    replacements, remove_indices = {}, set()
    for group in groups:
        ordered = [it for _, it in group]
        cbox = bbox_union([it.bbox for it in ordered])
        if any(bbox_significantly_overlaps_protected(cbox, p.bbox) for p in protected):
            continue
        font_item = max(ordered, key=lambda it: it.font_size or BODY_FONT_SIZE)
        fsize = font_item.font_size or BODY_FONT_SIZE
        replacements[group[0][0]] = RenderItem(
            "translated_text", list(dict.fromkeys(sid for it in ordered for sid in it.source_ids)), cbox,
            text="\n".join(it.text for it in ordered if it.text.strip()), font_size=fsize, style_name="body",
            color=ordered[0].color,
            fallback_reason=BODY_FLOW_SOURCE_ADAPTED_FALLBACK if fsize > DOCUMENT_STYLES["body"].font_size + layout.TEXT_FIT_EPSILON_PT else BODY_FLOW_FALLBACK,
            layout_role="body_flow", font_policy=font_item.font_policy,
            text_spans=[sp for it in ordered for sp in it.text_spans],
            component_id=ordered[0].component_id if len({it.component_id for it in ordered}) == 1 else "",
            component_kind=ordered[0].component_kind if len({it.component_kind for it in ordered}) == 1 else "",
        )
        remove_indices.update(idx for idx, _ in group[1:])
    if replacements:
        plan.items = [replacements.get(idx, it) for idx, it in enumerate(plan.items) if idx not in remove_indices]


def validate_final_page_plan(plan: PageRenderPlan, blocks, fitz, translations=None, *, source_images=()) -> tuple[dict, list[str]]:
    """Refresh diagnostics after layout and collect every mandatory vector check."""
    if plan.page_size is None:
        raise ValueError(f"final plan for page {plan.page_num} has no page size")
    plan.ownership_validation = render_plan.validate_plan_ownership(plan, blocks)
    checks = {
        "coverage_errors": validate_plan_coverage(plan.page_num, blocks, plan) + render_plan.validate_source_image_coverage(plan, source_images),
        "text_content_errors": validate_plan_text_content(plan.page_num, blocks, translations, plan) if translations is not None else [],
        "layout_errors": render_plan.validate_plan_layout(plan, plan.page_size),
        "text_overlap_errors": render_plan.validate_plan_text_overlaps(plan),
        "style_policy_errors": layout.validate_plan_style_policy(plan),
        "text_fit_errors": validate_plan_text_fit(plan, fitz),
    }
    errors = [i.message for i in plan.ownership_validation.issues if i.severity == "error"] + [e for msgs in checks.values() for e in msgs]
    return {"ownership": ownership.ownership_validation_to_json(plan.ownership_validation), **checks}, errors


def build_final_page_plan(
    page_num, blocks, translations, page_size, *, bbox_lines=None,
    source_image_path=None, force_reference=False, output_page_num=None,
    job_paths=None, fitz=None, source_analysis=None, source_images=None,
) -> PageRenderPlan:
    """Build, adapt and validate a vector plan; save requested diagnostic artifacts."""
    fitz = fitz or load_fitz()
    plan = _arranged_page_plan(
        page_num, blocks, translations, page_size, bbox_lines=bbox_lines,
        source_image_path=source_image_path, force_reference=force_reference,
        source_analysis=source_analysis, source_images=source_images, fitz=fitz,
    )
    plan.page_size, plan.output_page_num = page_size, output_page_num
    normalize_vector_text_layout(plan, page_size, fitz=fitz)
    validation_results, errors = validate_final_page_plan(plan, blocks, fitz, translations, source_images=source_images or [])
    if errors:
        write_render_plan_artifact(plan, validation_results, job_paths, ignore_errors=True)
        raise RuntimeError("\n".join(errors[:20]))
    write_render_plan_artifact(plan, validation_results, job_paths)
    return plan


def write_vector_pdf(pdf_path: Path, pdf_output: Path, selected_pages, translations, dpi: int,
                     job_paths=None, source_analysis_by_page=None, lines_by_page=None) -> DocumentRenderResult:
    fitz = load_fitz()
    with fitz.open(pdf_path) as src_doc, fitz.open() as out_doc:
        lines_map = bbox_lines_by_page(job_paths) if lines_by_page is None else lines_by_page
        if source_analysis_by_page is None:
            selected_pages = classify.mark_running_headers(selected_pages, lines_map)
        total, in_ref, plans = len(selected_pages), False, []
        for out_idx, (page_num, blocks) in enumerate(selected_pages, start=1):
            if out_idx == 1 or out_idx % 50 == 0 or out_idx == total:
                print(f"vector render {out_idx}/{total} source_page={page_num}", file=sys.stderr, flush=True)
            src_page = src_doc[page_num - 1]
            rect = src_page.rect
            plan = build_final_page_plan(
                page_num, blocks, translations, (rect.width, rect.height),
                bbox_lines=lines_map.get(page_num), source_image_path=regions.source_page_image_path(job_paths, page_num),
                force_reference=in_ref, output_page_num=out_idx, job_paths=job_paths, fitz=fitz,
                source_analysis=None if source_analysis_by_page is None else source_analysis_by_page[page_num],
                source_images=render_pdf.source_image_items(src_page, page_num),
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


def render_translated_pdf(
    pdf_path: Path, pdf_output: Path, selected_pages, translations,
    dpi: int, job_paths, *, source_analysis_by_page=None, lines_by_page=None,
) -> DocumentRenderResult:
    """Render final translations; model execution and sentence repairs belong to translation."""
    return write_vector_pdf(pdf_path, pdf_output, selected_pages, translations, dpi, job_paths=job_paths, source_analysis_by_page=source_analysis_by_page, lines_by_page=lines_by_page)


def run_qa_for_job(
    selected_pages, job_paths, page_size, options, output_pdf_path: Path | None = None, *,
    render_result: DocumentRenderResult | None = None,
) -> dict:
    if render_result is None:
        raise ValueError("QA requires the actual render result")
    original_map = {b["id"]: b["text"] for _, page in selected_pages for b in page}
    checks = ["coverage", "text_content", "layout", "translation_quality", "vector_text_fit", "footer_consistency"]
    translations = render_result.translations
    det_issues = validate_document_quality(selected_pages, translations, render_result.plans, job_paths=job_paths)
    plan_paths = sorted({str(p) for page_num, _ in selected_pages if (p := render_plan.render_plan_artifact_path(job_paths, page_num)) is not None})
    _write_json(job_paths["job_dir"] / "deterministic_quality_report.json", {
        "issue_count": len(det_issues), "issues": det_issues, "plan_artifact_paths": plan_paths, "checks_performed": checks,
    })
    det_md = ["# Deterministic PDF Quality Report", "", f"- issue_count: {len(det_issues)}", "", f"- checks_performed: {', '.join(checks)}"]
    det_md.extend(f"- {issue}" for issue in det_issues[:100])
    if plan_paths:
        det_md.extend(["", "## Plan Artifacts", *(f"- {p}" for p in plan_paths)])
    (job_paths["job_dir"] / "deterministic_quality_report.md").write_text("\n".join(det_md), encoding="utf-8")

    result = {
        "deterministic_issue_count": len(det_issues), "deterministic_issues": det_issues[:10],
        "plan_artifact_paths": plan_paths, "deterministic_checks_performed": checks,
        "checked_blocks": 0, "worst_score": None, "worst_items": [],
        "visual_status": "not_run", "semantic_status": "not_run",
    }
    failures = []
    if output_pdf_path is not None:
        try:
            report = qa_visual.generate_visual_qa_report(
                plan_paths, plans=render_result.plans, output_dir=job_paths["job_dir"] / "visual_qa",
                translated_pdf_path=output_pdf_path,
                source_png_paths={int(p): png for p, _ in selected_pages if (png := regions.source_page_image_path(job_paths, p)) is not None},
                source_blocks_by_page={int(p): list(blocks) for p, blocks in selected_pages}, page_size=page_size,
            )
            payload = report.payload or {}
            issues_list = payload.get("issues", [])
            highest = str(payload.get("highest_severity", "none") or "none")
            own_issues = [i for i in issues_list if str(i.get("render_kind", "")) == "ownership"]
            result.update(
                visual_status="completed", visual_issue_count=report.issue_count, visual_error_count=report.error_count,
                visual_warning_count=report.warning_count, visual_report_json=str(report.json_path),
                visual_report_md=str(report.markdown_path),
                visual_checked_pages=sorted({int(p) for p in payload.get("checked_pages", [])}),
                visual_highest_severity=highest,
                visual_highest_severity_issues=[i for i in issues_list if str(i.get("severity", "")) == highest][:5],
                ownership_issue_count=len(own_issues),
                ownership_error_count=sum(str(i.get("severity", "")) == "error" for i in own_issues),
            )
        except (RuntimeError, OSError, ValueError) as exc:
            result.update(visual_status="failed", visual_error=str(exc))
            failures.append(exc)
    try:
        report = qa.run_backtranslation_qa(
            original_map, translations, job_paths["job_dir"], mode=options.qa_mode, sample_size=options.qa_sample_size,
            batch_chars=options.qa_batch_chars, model=options.model, reasoning_effort=options.reasoning_effort, retries=options.retries,
        )
        result.update(semantic_status="completed", checked_blocks=len(report),
                      worst_score=report[0]["score"] if report else None, worst_items=report[:5])
    except (RuntimeError, OSError, ValueError) as exc:
        result.update(semantic_status="failed", semantic_error=str(exc))
        failures.append(exc)
    _write_json(job_paths["job_dir"] / "qa_summary.json", result)
    if failures:
        raise failures[0]
    if det_issues and options.strict_qa:
        raise RuntimeError(f"deterministic QA found {len(det_issues)} issue(s); see {job_paths['job_dir'] / 'deterministic_quality_report.md'}")
    if getattr(options, "strict_qa", False) and result.get("visual_error_count", 0) > 0:
        if result.get("ownership_error_count", 0) > 0:
            raise RuntimeError(f"strict QA failed with {result['ownership_error_count']} ownership error(s); see {result['visual_report_md']}")
        raise RuntimeError(f"visual QA found {result['visual_error_count']} error(s); see {result['visual_report_md']}")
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


def translate_pages(selected_pages, page_size, job_paths, options: DocumentOptions,
                    source_analysis_by_page=None, lines_by_page=None) -> tuple[dict[str, str], int]:
    """Translate selected source pages and apply boundary repairs exactly once."""
    batches = build_translation_batches(
        selected_pages, options.batch_chars, page_size=page_size, job_paths=job_paths,
        source_analysis_by_page=source_analysis_by_page,
    )
    translated_blocks = len({item["id"] for batch in batches for item in batch.items})
    translations = translation_batch.run_batches(
        batches, job_paths, model=options.model, reasoning_effort=options.reasoning_effort,
        retries=options.retries, workers=options.page_workers, retranslate=options.retranslate,
    )
    translations = postprocess_cross_page_sentence_splits(
        selected_pages, translations, job_paths=job_paths, model=options.model,
        reasoning_effort=options.reasoning_effort, retries=options.retries,
        source_analysis_by_page=source_analysis_by_page, lines_by_page=lines_by_page,
    )
    return finalize_translations(selected_pages, translations), translated_blocks


def translate_document(pdf_path: Path, output_path: Path, options: DocumentOptions, *, job_name: str | None = None) -> dict:
    """Run one document with shared batching and cache rules."""
    if output_path.exists() and not options.overwrite:
        return {"pdf": str(pdf_path), "output": str(output_path), "status": "skipped", "reason": "output exists; use --force to regenerate"}

    job_paths = build_job_paths(pdf_path, job_name)
    job_paths["job_dir"].mkdir(parents=True, exist_ok=True)
    if options.refresh_source:
        translation_batch.backup_if_exists(job_paths["source_pages_path"], "source-backup")
        job_paths["source_pages_path"].unlink(missing_ok=True)

    with load_fitz().open(pdf_path) as source_doc:
        if source_doc.page_count == 0:
            raise RuntimeError(f"PDF has no pages: {pdf_path}")
        pdf_size_pt = (float(source_doc[0].rect.width), float(source_doc[0].rect.height))
        all_page_sizes = {idx + 1: (float(source_doc[idx].rect.width), float(source_doc[idx].rect.height)) for idx in range(source_doc.page_count)}

    pages, lines_by_page = _load_document_source(pdf_path, options.dpi, job_paths, options.page_start, options.page_end)
    page_end = options.page_end or len(pages)
    selected_pages = [(idx, page) for idx, page in enumerate(pages, start=1) if options.page_start <= idx <= page_end]
    if not selected_pages:
        raise RuntimeError(f"no pages selected for {pdf_path}")

    page_sizes_by_page = {p: all_page_sizes.get(p, pdf_size_pt) for p, _ in selected_pages}
    source_analysis = analyze_selected_pages(selected_pages, pdf_size_pt, job_paths, page_sizes_by_page=page_sizes_by_page, lines_by_page=lines_by_page)
    translations, translated_blocks = translate_pages(selected_pages, pdf_size_pt, job_paths, options, source_analysis, lines_by_page=lines_by_page)
    render_result = render_translated_pdf(pdf_path, output_path, selected_pages, translations, options.dpi, job_paths, source_analysis_by_page=source_analysis, lines_by_page=lines_by_page)

    result = {
        "pdf": str(pdf_path), "output": str(output_path), "status": "translated", "job_slug": job_paths["job_slug"],
        "pages": len(selected_pages), "source_blocks": sum(len(p) for _, p in selected_pages), "translated_blocks": translated_blocks,
    }
    if options.qa:
        result["qa"] = run_qa_for_job(selected_pages, job_paths, pdf_size_pt, options, output_pdf_path=output_path, render_result=render_result)
    return result
