#!/usr/bin/env python3

import hashlib
import json
import os
import re
import shutil
import sys
import time
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

import classify
import layout
import regions
import render_pdf
import render_plan
import translation_batch
from layout import DOCUMENT_STYLES, validate_plan_text_fit
from render_pdf import load_fitz, render_plan_item
from render_plan import (
    CoverageSource, DocumentRenderResult, PageRenderPlan, RenderItem,
    bbox_area, bbox_center, bbox_contains_point, bbox_overlap_area,
    block_bbox, clamp_bbox, subtract_bbox, text_content,
    validate_plan_coverage, write_render_plan_artifact,
)

TOOL_ROOT = Path(__file__).resolve().parent
TMP_ROOT = Path(os.environ.get("TRANSLATE_PDF_WORK_DIR", TOOL_ROOT / "work"))
IMAGE_ONLY_PAGE_MIN_DARK_PIXELS = 32


def slugify(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", text.strip()).strip("-").lower() or "document"


def build_job_paths(pdf_path: Path, job_name: str | None) -> dict:
    job_slug = slugify(job_name or pdf_path.stem)
    job_dir = TMP_ROOT / "jobs" / job_slug
    return {
        "job_slug": job_slug, "job_dir": job_dir, "plans_dir": job_dir / "plans",
        "source_pages_path": job_dir / "source_pages.json",
        "schema_path": job_dir / "translation_schema.json",
        "translations_path": job_dir / "translations.json",
    }


def set_work_dir(work_dir: Path) -> None:
    global TMP_ROOT
    TMP_ROOT = work_dir


_BOLD_FONT_RE = re.compile(r"(?i)(?:bold|bd\b|bx\b|semibold|demi|heavy|black|medium|tb\b|tz\b)")
_ITALIC_FONT_RE = re.compile(r"(?i)(?:italic|oblique|ti\d|sl\d|ti\b)")
_MATH_FONT_RE = re.compile(r"(?i)(?:math|txexs|txmia|txsys|cmmi|cmsy|cmex|msam|msbm|mtmi|mtsy|symbol|eufm|eurm)")
_NON_MATH_DECOR_GLYPHS = frozenset("•·●○◦▪■-*∗†‡§¶")


def _extract_page_graphics(page) -> tuple[list[dict], list[list[float]]]:
    """Extract non-trivial vector drawings and preserved native image boxes from a PyMuPDF page."""
    drawings = []
    for dr in page.get_drawings():
        r = dr.get("rect")
        if not r or (r.width < 2.0 and r.height < 2.0):
            continue
        if r.height <= 2.5 and r.width >= 24.0:
            kind = "hrule"
        elif r.width <= 2.5 and r.height >= 16.0:
            kind = "vrule"
        elif r.width >= 4.0 and r.height >= 4.0:
            kind = "shape"
        else:
            continue
        fill = list(dr["fill"]) if dr.get("fill") else None
        stroke = list(dr["color"]) if dr.get("color") else None
        if fill is None and stroke is None:
            continue
        drawings.append({
            "bbox": [round(float(v), 2) for v in (r.x0, r.y0, r.x1, r.y1)],
            "kind": kind,
            "fill": fill,
            "stroke": stroke,
            "width": round(float(dr.get("width") or 0.5), 2),
        })
    page_area = max(1.0, page.rect.get_area())
    image_boxes = []
    for info in page.get_image_info(xrefs=True):
        if (bbox := regions.image_info_preserve_bbox(info, page_area)) is not None:
            image_boxes.append([round(float(v), 2) for v in bbox])
    return drawings, image_boxes


def _group_visual_lines(raw_lines: list[dict]) -> list[list[dict]]:
    """Group same-baseline raw PyMuPDF lines into logical visual lines."""
    vlines: list[list[dict]] = []
    for ln in raw_lines:
        if vlines and not ln["is_rotated"] and not vlines[-1][-1]["is_rotated"]:
            pb, cb = vlines[-1][-1]["bbox"], ln["bbox"]
            ov = min(pb[3], cb[3]) - max(pb[1], cb[1])
            min_h = max(1.0, min(pb[3] - pb[1], cb[3] - cb[1]))
            if (ov >= min_h * 0.50 or abs(pb[1] - cb[1]) <= 2.5) and cb[0] >= pb[2] - 4.0:
                vlines[-1].append(ln)
                continue
        vlines.append([ln])
    return vlines


def _split_heading_body_visual_lines(vlines: list[list[dict]]) -> list[list[dict]]:
    """Split raw blocks when standalone bold heading visual lines precede regular body prose."""
    if len(vlines) < 2:
        return [[ln for vl in vlines for ln in vl]]

    def vl_info(vl: list[dict]) -> tuple[str, bool, bool, float, int]:
        text = classify.normalize_text(" ".join(ln["text"] for ln in vl))
        tot = sum(ln["total_chars"] for ln in vl)
        bold = sum(ln["bold_chars"] for ln in vl)
        math_ch = sum(ln["math_chars"] for ln in vl)
        rot = any(ln["is_rotated"] for ln in vl)
        sc: Counter[float] = Counter()
        for ln in vl:
            sc.update(ln["size_counts"])
        sz = sc.most_common(1)[0][0] if sc else 0.0
        is_bold_line = not rot and tot > 0 and bold * 10 >= tot * 8 and math_ch * 4 < tot
        return text, is_bold_line, rot, sz, tot

    infos = [vl_info(vl) for vl in vlines]
    segments: list[list[dict]] = []
    start = 0
    while start < len(vlines):
        split_at = None
        if infos[start][1]:
            for end in range(start + 1, min(start + 3, len(vlines))):
                if not all(infos[i][1] for i in range(start, end)):
                    break
                if infos[end][1] or infos[end][2]:
                    continue
                hdr_text = classify.normalize_text("\n".join(infos[i][0] for i in range(start, end)))
                hdr_sz = infos[start][3]
                if not (classify.is_heading_text(hdr_text, block={"is_bold": True, "font_size": hdr_sz}) or classify.is_reference_heading(hdr_text)):
                    continue
                rem_text = classify.normalize_text("\n".join(infos[i][0] for i in range(end, len(vlines))))
                if classify.is_prose_row_text(infos[end][0]) or classify.is_prose_row_text(rem_text) or len(rem_text) >= 40:
                    split_at = end
                    break
        if split_at is not None:
            segments.append([ln for vl in vlines[start:split_at] for ln in vl])
            start = split_at
        else:
            segments.append([ln for vl in vlines[start:] for ln in vl])
            break
    return segments


def _build_extracted_block(pidx: int, bidx: int, raw_lines: list[dict]) -> dict | None:
    btext = classify.normalize_text("\n".join(ln["text"] for ln in raw_lines))
    if not btext:
        return None
    x0 = min(ln["bbox"][0] for ln in raw_lines)
    y0 = min(ln["bbox"][1] for ln in raw_lines)
    x1 = max(ln["bbox"][2] for ln in raw_lines)
    y1 = max(ln["bbox"][3] for ln in raw_lines)
    size_counts: Counter[float] = Counter()
    bold_chars = italic_chars = math_chars = total_chars = rot_lines = 0
    lead_bold = raw_lines[0]["lead_bold"]
    for ln in raw_lines:
        size_counts.update(ln["size_counts"])
        bold_chars += ln["bold_chars"]
        italic_chars += ln["italic_chars"]
        math_chars += ln["math_chars"]
        total_chars += ln["total_chars"]
        rot_lines += 1 if ln["is_rotated"] else 0
    blk = {
        "id": f"p{pidx:03d}b{bidx:04d}", "page": pidx, "block_index": bidx,
        "xMin": x0, "yMin": y0, "xMax": x1, "yMax": y1, "text": btext,
    }
    if size_counts:
        blk["font_size"] = size_counts.most_common(1)[0][0]
    if total_chars > 0:
        blk["is_bold"] = bold_chars * 2 >= total_chars
        blk["is_italic"] = italic_chars * 2 >= total_chars
    if lead_bold:
        blk["lead_bold"] = True
    if raw_lines and rot_lines * 2 > len(raw_lines):
        blk["is_rotated"] = True
    if math_chars > 0 and (math_chars >= 2 or total_chars <= 40) and not classify.is_prose_row_text(btext):
        blk["has_math_font"] = True
    return blk


def extract_pdf_source(pdf_path: Path) -> tuple[list[list[dict]], dict[int, list[dict]]]:
    """Extract text blocks (splitting merged heading+body transitions) and line rows via PyMuPDF."""
    pages, lines_by_page = [], {}
    with load_fitz().open(pdf_path) as doc:
        for pidx, page in enumerate(doc, 1):
            pblocks, plines, next_bidx = [], [], 1
            for block in page.get_text("dict").get("blocks", []):
                if block.get("type") != 0:
                    continue
                raw_lines = []
                for line in block.get("lines", []):
                    spans = line.get("spans", [])
                    text = classify.normalize_text("".join(str(s.get("text", "")) for s in spans))
                    if not text:
                        continue
                    lbox = tuple(float(v) for v in line["bbox"])
                    plines.append({"page": pidx, "text": text, "bbox": lbox})
                    ldir = line.get("dir", (1.0, 0.0))
                    is_rot = bool(ldir and abs(float(ldir[1])) > 0.5)
                    sc: Counter[float] = Counter()
                    bch = ich = mch = tch = 0
                    l_bold = seen = False
                    for sp in spans:
                        st = str(sp.get("text", "")).strip()
                        if not st:
                            continue
                        n, sz, fn, fl = len(st), round(float(sp.get("size", 0.0)), 1), str(sp.get("font", "")), int(sp.get("flags", 0))
                        sp_bold = bool((fl & 16) or _BOLD_FONT_RE.search(fn))
                        sp_italic = bool((fl & 2) or _ITALIC_FONT_RE.search(fn))
                        sp_math = bool(_MATH_FONT_RE.search(fn)) and not all(c in _NON_MATH_DECOR_GLYPHS for c in st)
                        if not seen:
                            l_bold, seen = sp_bold, True
                        if sz > 0:
                            sc[sz] += n
                        bch += n if sp_bold else 0
                        ich += n if sp_italic else 0
                        mch += n if sp_math else 0
                        tch += n
                    raw_lines.append({
                        "text": text, "bbox": lbox, "is_rotated": is_rot, "size_counts": sc,
                        "bold_chars": bch, "italic_chars": ich, "math_chars": mch, "total_chars": tch, "lead_bold": l_bold,
                    })
                if not raw_lines:
                    continue
                for seg in _split_heading_body_visual_lines(_group_visual_lines(raw_lines)):
                    if blk := _build_extracted_block(pidx, next_bidx, seg):
                        pblocks.append(blk)
                        next_bidx += 1
            pages.append(pblocks)
            if plines:
                lines_by_page[pidx] = plines
    return pages, lines_by_page


def source_cache_key(pdf_path: Path, page_start: int = 1, page_end: int = 0) -> str:
    with pdf_path.open("rb") as src:
        digest = hashlib.file_digest(src, "sha256")
    digest.update(json.dumps({"version": 5, "page_start": page_start, "page_end": page_end}, sort_keys=True).encode("utf-8"))
    return digest.hexdigest()


def _load_document_source(pdf_path: Path, job_paths, page_start: int = 1, page_end: int = 0, *, page_sizes=None) -> tuple[list[list[dict]], dict[int, list[dict]]]:
    sp_path = job_paths["source_pages_path"]
    key_path, key = sp_path.with_name("source_cache_key.txt"), source_cache_key(pdf_path, page_start, page_end)
    if key_path.exists() and key_path.read_text(encoding="utf-8").strip() == key and sp_path.exists():
        loaded = json.loads(sp_path.read_text(encoding="utf-8"))
        pages, lines_map = (loaded["pages"], {int(k): v for k, v in loaded.get("lines", {}).items()}) if isinstance(loaded, dict) else (loaded, {})
    else:
        pages, lines_map = extract_pdf_source(pdf_path)
        sp_path.parent.mkdir(parents=True, exist_ok=True)
        sp_path.write_text(json.dumps({"pages": pages, "lines": {str(k): v for k, v in lines_map.items()}}, ensure_ascii=False, indent=2), encoding="utf-8")
        key_path.write_text(key + "\n", encoding="utf-8")
    return [b for _, b in classify.mark_running_headers(list(enumerate(pages, 1)), lines_map, page_sizes=page_sizes)], lines_map


def _load_document_graphics(pdf_path: Path, job_paths, page_start: int = 1, page_end: int = 0) -> tuple[dict[int, list[dict]], dict[int, list[list[float]]]]:
    sp_path = job_paths["source_pages_path"]
    g_path = sp_path.with_name("source_graphics.json")
    g_key_path, key = sp_path.with_name("source_graphics_key.txt"), source_cache_key(pdf_path, page_start, page_end)
    if g_key_path.exists() and g_key_path.read_text(encoding="utf-8").strip() == key and g_path.exists():
        loaded = json.loads(g_path.read_text(encoding="utf-8"))
        return {int(k): v for k, v in loaded.get("drawings", {}).items()}, {int(k): v for k, v in loaded.get("images", {}).items()}
    drawings_map, images_map = {}, {}
    with load_fitz().open(pdf_path) as doc:
        for pidx, page in enumerate(doc, 1):
            drws, imgs = _extract_page_graphics(page)
            if drws:
                drawings_map[pidx] = drws
            if imgs:
                images_map[pidx] = imgs
    g_path.parent.mkdir(parents=True, exist_ok=True)
    g_path.write_text(json.dumps({"drawings": {str(k): v for k, v in drawings_map.items()}, "images": {str(k): v for k, v in images_map.items()}}, ensure_ascii=False), encoding="utf-8")
    g_key_path.write_text(key + "\n", encoding="utf-8")
    return drawings_map, images_map


@dataclass(frozen=True)
class PageSourceAnalysis:
    classes: dict[str, str]
    visual_regions: list[dict]
    duplicate_ids: set[str]
    heading_pairs: list[tuple[dict, dict, str]]
    translatable_ids: list[str]
    in_reference_section: bool
    background_drawings: tuple[dict, ...] = ()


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


def analyze_page_source(
    page_num: int, blocks, *, page_size=None, in_reference_section: bool = False,
    drawings=None, image_boxes=None, body_font_size: float | None = None,
) -> PageSourceAnalysis:
    del page_num
    bg_drawings, _, _ = regions.split_background_and_visual_drawings(blocks, drawings or [], image_boxes or [])
    raw_vregs = regions.build_visual_regions(blocks, drawings=drawings, image_boxes=image_boxes)
    classes, next_in_ref, _ = classify.apply_reference_continuation(
        blocks, classify.classify_blocks(blocks, raw_vregs, body_font_size=body_font_size), in_reference_section,
    )
    visual_regions = regions.finalize_visual_regions(blocks, classes, raw_vregs, page_size)
    visual_ids = {s for r in visual_regions for s in r["source_ids"]}
    heading_pairs = [p for p in classify.standalone_heading_number_pairs(blocks, classes) if p[0]["id"] not in visual_ids and p[1]["id"] not in visual_ids]
    for n, t, _ in heading_pairs:
        classes[n["id"]] = classes[t["id"]] = "heading"
    dup_ids = nested_duplicate_block_ids(blocks, classes)
    skip_ids = (
        dup_ids | visual_ids | {n["id"] for n, _, _ in heading_pairs}
        | {b["id"] for b in blocks if classes.get(b["id"]) != "caption" and classify.should_preserve_as_image(b)}
    )
    tids = [b["id"] for b in sorted(blocks, key=lambda it: (it["yMin"], it["xMin"]))
            if b["id"] not in skip_ids and classes.get(b["id"]) in classify.NORMAL_TRANSLATED_CLASSES and not classify.is_trivial_keep(b.get("text", ""))]
    return PageSourceAnalysis(classes, visual_regions, dup_ids, heading_pairs, tids, next_in_ref, tuple(bg_drawings))


def analyze_selected_pages(
    selected_pages, page_size, page_sizes_by_page=None, *,
    drawings_by_page=None, image_boxes_by_page=None, document_styles=None,
) -> dict[int, PageSourceAnalysis]:
    in_ref, out = False, {}
    body_sz = document_styles["body"].font_size if document_styles else None
    for pnum, page in selected_pages:
        out[pnum] = analyze_page_source(
            pnum, page, page_size=(page_sizes_by_page or {}).get(pnum, page_size),
            in_reference_section=in_ref,
            drawings=(drawings_by_page or {}).get(pnum),
            image_boxes=(image_boxes_by_page or {}).get(pnum),
            body_font_size=body_sz,
        )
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


def strip_block_running_header(block, text: str) -> str:
    src_lines, hdr = classify.normalize_text(block.get("text", "")).splitlines(), block.get("running_header", "")
    lines = classify.normalize_text(text).splitlines()
    if hdr and len(src_lines) >= 2 and src_lines[0] == hdr and len(lines) >= 2 and lines[0] == hdr:
        lines = lines[1:]
    return classify.normalize_text("\n".join(lines))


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
        sep = " " if cur and re.search(r"[A-Za-z0-9)\]}）】》][\u4e00-\u9fffA-Za-z0-9(\[{（【《]|[\u4e00-\u9fff][A-Za-z0-9(\[{（【《]", cur[-1] + line[0]) else ""
        cur = f"{cur}{sep}{line}" if cur else line
    joined = "\n".join(paras + ([cur] if cur else []))
    # Clean stray spaces inside Chinese fullwidth punctuation while preserving text_content conservation.
    joined = re.sub(r"([（【《「『“])\s+", r"\1", joined)
    joined = re.sub(r"\s+([）】》」』”，。、；：！？])", r"\1", joined)
    return joined


def finalize_translations(selected_pages, translations: dict[str, str]) -> dict[str, str]:
    """Finish deterministic text cleanup once, leaving cached responses untouched."""
    final = dict(translations)
    for _, blocks in selected_pages:
        for b in blocks:
            if (raw := translations.get(b["id"])) is not None:
                final[b["id"]] = reflow_translation_soft_breaks(strip_block_running_header(b, raw))
    return final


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


def add_source_images_to_plan(plan: PageRenderPlan, source_images: list[RenderItem]) -> None:
    """Share existing visual crops and plan only uncovered native image areas."""
    first = len(plan.items)
    for src in source_images:
        rem = [src.bbox]
        for item in plan.items:
            if item.kind != "original_image_clip" or bbox_overlap_area(src.bbox, item.bbox) <= 0:
                continue
            item.source_ids.extend(s for s in src.source_ids if s not in item.source_ids)
            rem = [p for b in rem for p in subtract_bbox(b, item.bbox)]
        plan.items.extend(replace(src, source_ids=list(src.source_ids), bbox=b) for b in rem)
        plan.coverage.extend(CoverageSource(sid, "unknown") for sid in src.source_ids)
    plan.items = plan.items[first:] + plan.items[:first]


def layout_page_plan(plan: PageRenderPlan, page_size, fitz=None, *, document_styles=None) -> None:
    """Adapt text box geometry and compact body font size without mutating text."""
    layout.expand_text_boxes_to_fit(plan, page_size, fitz=fitz, styles=document_styles)
    layout.rebalance_body_text_flows(plan, page_size, fitz=fitz, styles=document_styles)
    layout.fit_compact_body_items(plan, fitz=fitz, styles=document_styles)
    layout.avoid_image_overlaps(plan, fitz=fitz, styles=document_styles)


def _is_bottom_centered_page_number(block, text: str, page_size) -> bool:
    if not re.fullmatch(r"\d{1,4}", text.strip()):
        return False
    cx = (block["xMin"] + block["xMax"]) / 2.0
    return block["yMin"] >= page_size[1] - 90.0 and abs(cx - page_size[0] / 2.0) <= 50.0


def _reflow_reference_text(text: str) -> str:
    """Reflow soft line breaks within bibliography entries while preserving [N] entry boundaries."""
    entries: list[str] = []
    cur: list[str] = []
    for raw in classify.normalize_text(text).splitlines():
        line = raw.strip()
        if not line:
            continue
        if cur and re.match(r"^\[\d{1,3}\](?:\s+\S|$)", line):
            entries.append(" ".join(cur))
            cur = [line]
        else:
            cur.append(line)
    if cur:
        entries.append(" ".join(cur))
    return "\n".join(entries)


def build_page_render_plan(
    page_num: int, blocks, translations, page_size, bbox_lines=None, force_reference: bool = False,
    source_analysis: PageSourceAnalysis | None = None, source_images: list[RenderItem] | None = None,
    fitz=None, src_page=None, *, document_styles=None,
) -> PageRenderPlan:
    styles = document_styles or DOCUMENT_STYLES

    def adj_box(blk, cls):
        x0, y0, x1, y1 = block_bbox(blk)
        min_h = 18.0 if cls == "heading" else 22.0 if cls == "title" else 0.0
        return clamp_bbox((x0, y0, max(x1, x0 + 140.0) if cls == "heading" else x1, max(y1, y0 + min_h)), page_size)

    def fallback_reason(src_text: str, raw_tr: str | None, *, match_alpha: bool = False) -> str | None:
        if raw_tr is None:
            return "missing_translation"
        if not classify.normalize_text(raw_tr) or classify.translation_appears_untranslated(src_text, raw_tr) or (match_alpha and classify.compact_alpha_text(raw_tr) == classify.compact_alpha_text(src_text)):
            return "untranslated_fallback_original"
        return None

    if source_analysis is None:
        blocks = classify.mark_running_headers([(page_num, blocks)], {page_num: bbox_lines or []}, page_sizes={page_num: page_size})[0][1]
    plan = PageRenderPlan(page_num=page_num, page_size=tuple(page_size))
    if not blocks and src_page is not None and not source_images:
        full_box, fitz_mod = (0.0, 0.0, float(page_size[0]), float(page_size[1])), fitz or load_fitz()
        if not (rect := fitz_mod.Rect(full_box)).is_empty and sum(b < 245 for b in src_page.get_pixmap(clip=rect, colorspace=fitz_mod.csGRAY, alpha=False).samples) >= IMAGE_ONLY_PAGE_MIN_DARK_PIXELS:
            plan.items.append(RenderItem("original_image_clip", [], full_box, fallback_reason="image_only_page"))
            return plan
    analysis = source_analysis or analyze_page_source(
        page_num, blocks, page_size=page_size, in_reference_section=force_reference,
        body_font_size=styles["body"].font_size if document_styles else None,
    )
    plan.background_drawings = list(analysis.background_drawings)
    classes, visual_ids, paired_ids = dict(analysis.classes), {s for r in analysis.visual_regions for s in r["source_ids"]}, set()
    for r in analysis.visual_regions:
        plan.items.append(RenderItem("original_image_clip", list(r["source_ids"]), tuple(r["bbox"]), fallback_reason="visual_region"))
        plan.coverage.extend(CoverageSource(sid, classes.get(sid, "figure_region")) for sid in r["source_ids"])

    for nblk, tblk, ntext in analysis.heading_pairs:
        sname = layout.style_name_for_heading_text(ntext)
        style, raw_t = layout.text_style(sname, styles), translations.get(tblk["id"])
        fb = fallback_reason(tblk.get("text", ""), raw_t, match_alpha=True)
        if fb is not None:
            plan.items.extend(RenderItem("original_selectable_text", [blk["id"]], adj_box(blk, "heading"), text=txt, font_size=style.font_size, style_name=sname, fallback_reason=fb)
                              for blk in (nblk, tblk) if (txt := classify.normalize_text(blk.get("text", ""))))
        else:
            nb, tb = adj_box(nblk, "heading"), adj_box(tblk, "heading")
            x0, y0 = min(nb[0], tb[0]), min(nb[1], tb[1])
            pbox = clamp_bbox((x0, y0, max(max(nb[2], tb[2]) + 12.0, x0 + 160.0), max(nb[3], tb[3], y0 + style.font_size * style.line_height_factor + 2.0)), page_size)
            plan.items.append(RenderItem("translated_text", [nblk["id"], tblk["id"]], pbox, text=f"{classify.normalize_text(nblk['text']).split(chr(10), 1)[0]} {raw_t.strip()}", font_size=style.font_size, style_name=sname, fallback_reason="standalone_heading_pair"))
        plan.coverage.extend(CoverageSource(blk["id"], "heading") for blk in (nblk, tblk))
        paired_ids.update((nblk["id"], tblk["id"]))

    for block in blocks:
        bid, text = block["id"], classify.normalize_text(block.get("text", ""))
        if not text or bid in visual_ids or bid in paired_ids:
            continue
        cls = classes.get(bid, "unknown")
        if bid in analysis.duplicate_ids or cls == "header_footer":
            plan.coverage.append(CoverageSource(bid, "nested_duplicate" if bid in analysis.duplicate_ids else cls, skipped=True))
            continue
        if cls == "page_number":
            if document_styles is not None and _is_bottom_centered_page_number(block, text, page_size):
                pstyle = layout.text_style("page_number", styles)
                bx0, by0, bx1, by1 = block_bbox(block)
                pbox = clamp_bbox((bx0 - 6.0, by0, bx1 + 6.0, max(by1, by0 + pstyle.font_size * 1.3)), page_size)
                plan.items.append(RenderItem("original_selectable_text", [bid], pbox, text=text, font_size=pstyle.font_size, style_name="page_number", fallback_reason="page_number_original"))
                plan.coverage.append(CoverageSource(bid, cls))
            else:
                plan.coverage.append(CoverageSource(bid, cls, skipped=True))
            continue
        bbox = adj_box(block, cls)
        if cls == "reference":
            sname = layout.style_name_for_block(block, cls)
            rstyle = layout.text_style(sname, styles)
            rbox = adj_box(block, "heading") if sname == "heading" else bbox
            plan.items.append(RenderItem("original_selectable_text", [bid], rbox, text=_reflow_reference_text(text), font_size=rstyle.font_size, style_name=sname, fallback_reason="reference_original"))
        elif cls in classify.NORMAL_TRANSLATED_CLASSES:
            sname, tr = layout.style_name_for_block(block, cls), translations.get(bid)
            style, fb = layout.text_style(sname, styles), fallback_reason(text, tr)
            if fb is None:
                plan.items.append(RenderItem("translated_text", [bid], bbox, text=tr, font_size=style.font_size, style_name=sname))
            elif tr is None and block.get("preserve_image"):
                plan.items.append(RenderItem("original_image_clip", [bid], bbox, fallback_reason="missing_translation_preserve_image"))
            else:
                plan.items.append(RenderItem("original_selectable_text", [bid], bbox, text=text, font_size=style.font_size, style_name=sname, fallback_reason=fb))
        else:
            plan.items.append(RenderItem("original_image_clip", [bid], bbox, fallback_reason="unknown_classification"))
        plan.coverage.append(CoverageSource(bid, cls))

    add_source_images_to_plan(plan, source_images or [])
    layout_page_plan(plan, page_size, fitz=fitz, document_styles=styles)
    return plan


def validate_plan_text_content(page_num: int, blocks, translations, plan: PageRenderPlan) -> list[str]:
    """Verify exact-once content conservation, punctuation/case, and source order."""
    expected = {b["id"]: text_content(classify.normalize_text(b.get("text", "")).split("\n", 1)[0]) for b in blocks}
    expected.update({k: text_content(v) for k, v in translations.items() if v is not None})
    groups: list[tuple[list[str], list[RenderItem]]] = []
    errors = []
    for item in sorted((it for it in plan.items if it.kind == "translated_text"), key=lambda i: (i.bbox[1], i.bbox[0])):
        sids = list(item.source_ids)
        if len(sids) != len(set(sids)):
            errors.append(f"page {page_num} text {sids} duplicates source IDs")
            continue
        hit = [g for g in groups if set(g[0]) & set(sids)]
        groups = [g for g in groups if g not in hit] + [(list(dict.fromkeys([s for g in hit for s in g[0]] + sids)), [it for g in hit for it in g[1]] + [item])]
    errors.extend(f"page {page_num} text {sids} is missing, duplicates, reorders or changes translated content"
                  for sids, gitems in groups if text_content("".join(it.text for it in gitems)) != "".join(expected.get(s, "") for s in sids))
    return errors


def validate_final_page_plan(plan: PageRenderPlan, blocks, fitz, translations=None, *, source_images=(), document_styles=None) -> tuple[dict, list[str]]:
    if plan.page_size is None:
        raise ValueError(f"final plan for page {plan.page_num} has no page size")
    checks = {
        "coverage_errors": validate_plan_coverage(plan.page_num, blocks, plan, source_images),
        "text_content_errors": validate_plan_text_content(plan.page_num, blocks, translations, plan) if translations is not None else [],
        "layout_errors": render_plan.validate_plan_layout(plan, plan.page_size, blocks),
        "drawn_geometry_errors": layout.validate_plan_drawn_geometry(plan, plan.page_size, fitz, styles=document_styles),
        "text_overlap_errors": render_plan.validate_plan_text_overlaps(plan),
        "style_policy_errors": layout.validate_plan_style_policy(plan, styles=document_styles),
        "text_fit_errors": validate_plan_text_fit(plan, fitz, styles=document_styles),
    }
    return checks, [e for msgs in checks.values() for e in msgs]


def validate_document_constraints(plans: list[PageRenderPlan], document_styles: dict | None = None, *, font_tolerance: float = 0.01) -> list[str]:
    """Enforce document-wide typography hierarchy (C-TYPO-2) and cross-page uniformity (C-TYPO-3)."""
    errors: list[str] = []
    if document_styles:
        t, h1, h2, bd = (document_styles[k].font_size for k in ("title", "heading", "subheading", "body"))
        if not (t > h1 > h2 > bd):
            errors.append(f"document style hierarchy violated: title={t}, heading={h1}, subheading={h2}, body={bd}")
    seen_sizes: dict[str, set[float]] = {}
    for plan in plans:
        for item in plan.items:
            if item.kind not in render_plan.TEXT_RENDER_KINDS or item.font_size is None:
                continue
            sname = item.style_name or "body"
            if sname == "body" and item.fallback_reason == "body_flow_compact":
                continue
            seen_sizes.setdefault(sname, set()).add(round(float(item.font_size), 2))
    for sname, sizes in sorted(seen_sizes.items()):
        if len(sizes) > 1 and (max(sizes) - min(sizes)) > font_tolerance:
            errors.append(f"document style {sname!r} has inconsistent font sizes across pages: {sorted(sizes)}")
    return errors


def build_final_page_plan(
    page_num, blocks, translations, page_size, *, bbox_lines=None, force_reference=False,
    output_page_num=None, job_paths=None, fitz=None, source_analysis=None, source_images=None,
    src_page=None, document_styles=None,
) -> PageRenderPlan:
    fitz = fitz or load_fitz()
    plan = build_page_render_plan(
        page_num, blocks, translations, page_size, bbox_lines=bbox_lines, force_reference=force_reference,
        source_analysis=source_analysis, source_images=source_images, fitz=fitz, src_page=src_page,
        document_styles=document_styles,
    )
    plan.page_size, plan.output_page_num = page_size, output_page_num
    checks, errors = validate_final_page_plan(plan, blocks, fitz, translations, source_images=source_images or [], document_styles=document_styles)
    if errors:
        write_render_plan_artifact(plan, checks, job_paths, ignore_errors=True)
        raise RuntimeError("\n".join(errors[:20]))
    write_render_plan_artifact(plan, checks, job_paths)
    return plan


def write_vector_pdf(
    pdf_path: Path, pdf_output: Path, selected_pages, translations, dpi: int,
    job_paths=None, source_analysis_by_page=None, lines_by_page=None, *, document_styles=None,
) -> DocumentRenderResult:
    fitz = load_fitz()
    styles = document_styles or layout.derive_document_styles([p for _, p in selected_pages])
    with fitz.open(pdf_path) as src_doc, fitz.open() as out_doc:
        lines_map = lines_by_page or {}
        if source_analysis_by_page is None:
            page_sizes = {p: (float(src_doc[p - 1].rect.width), float(src_doc[p - 1].rect.height)) for p, _ in selected_pages}
            selected_pages = classify.mark_running_headers(selected_pages, lines_map, page_sizes=page_sizes)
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
                document_styles=styles,
            )
            plans.append(plan)
            in_ref = any(e.classification == "reference" for e in plan.ledger)
            out_page = out_doc.new_page(width=rect.width, height=rect.height)
            out_page.draw_rect(rect, color=None, fill=(1, 1, 1))
            render_pdf.render_background_drawings(out_page, plan.background_drawings, fitz)
            for item in plan.items:
                render_plan_item(out_page, src_page, fitz, item, dpi, styles=styles)
        if doc_errors := validate_document_constraints(plans, styles):
            raise RuntimeError("\n".join(doc_errors[:20]))
        copy_outline(src_doc, out_doc, selected_pages, translations)
        pdf_output.parent.mkdir(parents=True, exist_ok=True)
        out_doc.save(pdf_output, garbage=4, deflate=True)
    return DocumentRenderResult(plans, translations)


@dataclass(frozen=True)
class DocumentOptions:
    dpi: int = 300
    page_start: int = 1
    page_end: int = 0
    refresh_source: bool = False
    batch_chars: int = 7000
    page_workers: int = 1
    retranslate: bool = False
    model: str = "gpt-5.5"
    reasoning_effort: str = "low"
    retries: int = 3
    overwrite: bool = True


def translate_pages(selected_pages, page_size, job_paths, options: DocumentOptions, source_analysis_by_page=None) -> tuple[dict[str, str], int]:
    batches = build_translation_batches(selected_pages, options.batch_chars, page_size=page_size, source_analysis_by_page=source_analysis_by_page)
    translations = translation_batch.run_batches(batches, job_paths, model=options.model, reasoning_effort=options.reasoning_effort, retries=options.retries, workers=options.page_workers, retranslate=options.retranslate)
    return finalize_translations(selected_pages, translations), len({it["id"] for b in batches for it in b.items})


def _prepare_document_context(pdf_path: Path, options: DocumentOptions, job_name: str | None = None) -> dict:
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
    pages, lines_map = _load_document_source(pdf_path, job_paths, options.page_start, options.page_end, page_sizes=all_sizes)
    selected = [(i, p) for i, p in enumerate(pages, 1) if options.page_start <= i <= (options.page_end or len(pages))]
    if not selected:
        raise RuntimeError(f"no pages selected for {pdf_path}")
    drawings_map, images_map = _load_document_graphics(pdf_path, job_paths, options.page_start, options.page_end)
    doc_styles = layout.derive_document_styles(pages)
    analysis = analyze_selected_pages(
        selected, pdf_size, page_sizes_by_page={p: all_sizes.get(p, pdf_size) for p, _ in selected},
        drawings_by_page=drawings_map, image_boxes_by_page=images_map, document_styles=doc_styles,
    )
    return {
        "job_paths": job_paths,
        "pdf_size": pdf_size,
        "pages": pages,
        "selected": selected,
        "lines_map": lines_map,
        "doc_styles": doc_styles,
        "analysis": analysis,
        "cache_key": source_cache_key(pdf_path, options.page_start, options.page_end),
    }


def _atomic_write_json(path: Path, payload: object) -> None:
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _clear_batch_artifacts(batches_dir: Path) -> None:
    if not batches_dir.exists():
        return
    for pattern in ("*.in.json", "*.out.json", "manifest.json"):
        for path in batches_dir.glob(pattern):
            path.unlink(missing_ok=True)


def _backup_batches_dir(batches_dir: Path) -> Path | None:
    if not batches_dir.exists() or not any(batches_dir.glob("*.out.json")):
        return None
    base = batches_dir.with_name(f"{batches_dir.name}.backup-{int(time.time())}")
    target = base
    suffix = 1
    while target.exists():
        target = batches_dir.with_name(f"{base.name}-{suffix}")
        suffix += 1
    shutil.copytree(batches_dir, target)
    return target


def _validate_batch_output_file(out_path: Path, expected_ids: set[str]) -> dict[str, str]:
    payload = json.loads(out_path.read_text(encoding="utf-8"))
    return translation_batch.validate_text_items(
        payload, expected_ids, "translation", translation_batch.normalize_translation,
    )


def export_translation_batches(pdf_path: Path, options: DocumentOptions, *, job_name: str | None = None) -> dict:
    """Extract and analyze selected pages, writing per-batch input JSON and resume manifest for Agent translation."""
    ctx = _prepare_document_context(pdf_path, options, job_name)
    job_paths, selected, analysis = ctx["job_paths"], ctx["selected"], ctx["analysis"]
    batches = build_translation_batches(selected, options.batch_chars, page_size=ctx["pdf_size"], source_analysis_by_page=analysis)
    batches_dir = job_paths["job_dir"] / "agent_batches"
    manifest_path = batches_dir / "manifest.json"
    expected_prefixes = [b.prefix for b in batches]

    stale = False
    if manifest_path.exists():
        try:
            prev = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            stale = True
        else:
            prev_prefixes = [entry.get("prefix") for entry in prev.get("batches", [])] if isinstance(prev, dict) else None
            stale = (
                not isinstance(prev, dict)
                or prev.get("source_cache_key") != ctx["cache_key"]
                or prev.get("batch_chars") != options.batch_chars
                or prev_prefixes != expected_prefixes
            )

    if options.retranslate:
        _backup_batches_dir(batches_dir)
        _clear_batch_artifacts(batches_dir)
    elif stale:
        _clear_batch_artifacts(batches_dir)

    batches_dir.mkdir(parents=True, exist_ok=True)
    batch_entries: list[dict] = []
    completed = pending = invalid = 0
    for batch in batches:
        page_num = int(batch.prefix.split("-")[1])
        classes = analysis[page_num].classes
        in_path = batches_dir / f"{batch.prefix}.in.json"
        out_path = batches_dir / f"{batch.prefix}.out.json"
        in_items = [{"id": it["id"], "role": classes.get(it["id"], "body"), "text": it["text"]} for it in batch.items]
        _atomic_write_json(in_path, {"prefix": batch.prefix, "page": page_num, "items": in_items})

        entry = {
            "prefix": batch.prefix,
            "page": page_num,
            "item_count": len(batch.items),
            "chars": sum(len(it["text"]) for it in batch.items),
            "input_path": str(in_path),
            "output_path": str(out_path),
            "status": "pending",
        }
        if out_path.exists():
            try:
                _validate_batch_output_file(out_path, {it["id"] for it in batch.items})
            except (OSError, ValueError) as exc:
                entry["status"] = "invalid"
                entry["error"] = str(exc)
                invalid += 1
            else:
                entry["status"] = "completed"
                completed += 1
        else:
            pending += 1
        batch_entries.append(entry)

    manifest = {
        "schema_version": 1,
        "pdf": str(pdf_path),
        "job_slug": job_paths["job_slug"],
        "source_cache_key": ctx["cache_key"],
        "page_start": options.page_start,
        "page_end": options.page_end or len(ctx["pages"]),
        "batch_chars": options.batch_chars,
        "pages": len(selected),
        "source_blocks": sum(len(p) for _, p in selected),
        "translatable_blocks": sum(len(b.items) for b in batches),
        "batches": batch_entries,
    }
    _atomic_write_json(manifest_path, manifest)
    return {
        **manifest,
        "status": "exported",
        "batches_dir": str(batches_dir),
        "manifest_path": str(manifest_path),
        "total_batches": len(batch_entries),
        "completed_batches": completed,
        "pending_batches": pending,
        "invalid_batches": invalid,
    }


def _load_external_translations(
    translations_source: Path, batches: list[translation_batch.TranslationBatch], *, expected_cache_key: str,
) -> dict[str, str]:
    if not translations_source.exists():
        raise FileNotFoundError(f"translations source not found: {translations_source}")
    expected_all_ids = {it["id"] for b in batches for it in b.items}

    if translations_source.is_dir():
        manifest_path = translations_source / "manifest.json"
        if manifest_path.exists():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise ValueError(f"invalid batch manifest {manifest_path}: {exc}") from exc
            if not isinstance(manifest, dict) or manifest.get("source_cache_key") != expected_cache_key:
                raise ValueError(
                    f"stale batch manifest in {translations_source} (source cache key mismatch); "
                    "re-run --export-batches before rendering"
                )
        raw, errors = {}, []
        for batch in batches:
            out_path = translations_source / f"{batch.prefix}.out.json"
            if not out_path.exists():
                errors.append(f"{batch.prefix}: missing output file {out_path}")
                continue
            try:
                raw.update(_validate_batch_output_file(out_path, {it["id"] for it in batch.items}))
            except (OSError, ValueError) as exc:
                errors.append(f"{batch.prefix}: {exc}")
        if errors:
            raise ValueError("invalid or incomplete batch translations:\n" + "\n".join(errors))
        return raw

    try:
        payload = json.loads(translations_source.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"failed to read translations JSON {translations_source}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object in {translations_source}")
    if "items" in payload and isinstance(payload["items"], list):
        return translation_batch.validate_text_items(
            payload, expected_all_ids, "translation", translation_batch.normalize_translation,
        )

    missing = sorted(bid for bid in expected_all_ids if bid not in payload)
    invalid = sorted(
        bid for bid in expected_all_ids
        if bid in payload and (not isinstance(payload[bid], str) or not payload[bid].strip())
    )
    if missing or invalid:
        parts = []
        if missing:
            parts.append(f"missing={missing[:5]}")
        if invalid:
            parts.append(f"empty_or_invalid={invalid[:5]}")
        raise ValueError(f"invalid translations in {translations_source}: {', '.join(parts)}")
    return {bid: translation_batch.normalize_translation(payload[bid]) for bid in expected_all_ids}


def render_document_with_translations(
    pdf_path: Path, output_path: Path, translations_source: Path, options: DocumentOptions, *, job_name: str | None = None,
) -> dict:
    """Validate externally supplied translations, run deterministic cleanup, and render checked vector PDF."""
    if output_path.exists() and not options.overwrite:
        return {"pdf": str(pdf_path), "output": str(output_path), "status": "skipped", "reason": "output exists; use --force to regenerate"}
    ctx = _prepare_document_context(pdf_path, options, job_name)
    job_paths, selected, analysis = ctx["job_paths"], ctx["selected"], ctx["analysis"]
    batches = build_translation_batches(selected, options.batch_chars, page_size=ctx["pdf_size"], source_analysis_by_page=analysis)
    raw_translations = _load_external_translations(translations_source, batches, expected_cache_key=ctx["cache_key"])
    final_translations = finalize_translations(selected, raw_translations)
    write_vector_pdf(
        pdf_path, output_path, selected, final_translations, options.dpi,
        job_paths=job_paths, source_analysis_by_page=analysis, lines_by_page=ctx["lines_map"],
        document_styles=ctx["doc_styles"],
    )
    return {
        "pdf": str(pdf_path),
        "output": str(output_path),
        "status": "translated",
        "job_slug": job_paths["job_slug"],
        "pages": len(selected),
        "source_blocks": sum(len(p) for _, p in selected),
        "translated_blocks": len(raw_translations),
        "plans_dir": str(job_paths["plans_dir"]),
    }


def translate_document(pdf_path: Path, output_path: Path, options: DocumentOptions, *, job_name: str | None = None) -> dict:
    if output_path.exists() and not options.overwrite:
        return {"pdf": str(pdf_path), "output": str(output_path), "status": "skipped", "reason": "output exists; use --force to regenerate"}
    ctx = _prepare_document_context(pdf_path, options, job_name)
    job_paths, selected, analysis = ctx["job_paths"], ctx["selected"], ctx["analysis"]
    translations, tblocks = translate_pages(selected, ctx["pdf_size"], job_paths, options, analysis)
    write_vector_pdf(
        pdf_path, output_path, selected, translations, options.dpi,
        job_paths=job_paths, source_analysis_by_page=analysis, lines_by_page=ctx["lines_map"],
        document_styles=ctx["doc_styles"],
    )
    return {"pdf": str(pdf_path), "output": str(output_path), "status": "translated", "job_slug": job_paths["job_slug"],
            "pages": len(selected), "source_blocks": sum(len(p) for _, p in selected), "translated_blocks": tblocks}
