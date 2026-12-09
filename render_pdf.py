from geometry import bbox_intersection
from layout import (
    TextStyle, drawable_pdf_line_tokens, load_fitz, pdf_token_font_spec,
    pdf_token_width, render_text_style_name, text_box_fit_plan, text_style,
)
from render_plan import TEXT_RENDER_KINDS, VECTOR_BODY_COLOR, RenderItem
from regions import grouped_image_row_clips, image_info_preserve_bbox


def insert_vector_textbox(page, fitz, rect, text: str, font_size: float, color, *, style: TextStyle | None = None):
    if not text.strip() or rect.is_empty:
        return True
    plan = text_box_fit_plan(fitz, text, rect.width, rect.height, style or text_style("body"), font_size=font_size)
    if plan is None:
        return False
    draw_mixed_pdf_lines(page, fitz, rect, plan.lines, plan.font_size, plan.font_size * plan.line_height_factor, color, paragraph_spacing=plan.paragraph_spacing)
    return True


def draw_mixed_pdf_lines(page, fitz, rect, lines, font_size: float, line_height: float, color, *, paragraph_spacing: float = 0.0):
    y = rect.y0 + font_size
    for line in lines:
        if y > rect.y1:
            return
        if line == []:
            y += line_height + paragraph_spacing
            continue
        x = rect.x0
        for token in drawable_pdf_line_tokens(line):
            if not token:
                continue
            fontname, fontfile = pdf_token_font_spec(token)
            page.insert_text((x, y), token, fontsize=font_size, fontname=fontname, color=color, **({"fontfile": fontfile} if fontfile else {}))
            x += pdf_token_width(fitz, token, font_size)
        y += line_height


def source_image_items(src_page, page_num: int) -> list[RenderItem]:
    """Choose image resources from source PDF facts before layout or drawing."""
    page_area = max(1.0, src_page.rect.get_area())
    entries = [
        {"index": index, "info": info, "bbox": clipped}
        for index, info in enumerate(src_page.get_image_info(xrefs=True))
        if (bbox := image_info_preserve_bbox(info, page_area)) is not None and (clipped := bbox_intersection(bbox, src_page.rect)) is not None
    ]
    items, grouped_indices = [], set()
    for clip in grouped_image_row_clips(entries, (src_page.rect.width, src_page.rect.height)):
        bx = clip["bbox"]
        if bx[2] > bx[0] and bx[3] > bx[1]:
            items.append(RenderItem("original_image_clip", [f"p{page_num:03d}i{i:04d}" for i in sorted(clip["indices"])],
                                    tuple(bx), fallback_reason="native_image_row", source_image_xref=0))
            grouped_indices.update(clip["indices"])

    for entry in entries:
        if entry["index"] in grouped_indices:
            continue
        info = entry["info"]
        xref = 0 if (info.get("has-mask") or entry["bbox"] != tuple(info["bbox"])) else (info.get("xref") or 0)
        if xref:
            try:
                if not src_page.parent.extract_image(xref).get("image"):
                    xref = 0
            except Exception:  # noqa: BLE001
                xref = 0
        items.append(RenderItem("original_image_clip", [f"p{page_num:03d}i{entry['index']:04d}"],
                                tuple(entry["bbox"]), fallback_reason="native_source_image", source_image_xref=xref))
    return items


def insert_source_clip(src_page, out_page, fitz, bbox, dpi: int):
    rect = fitz.Rect(bbox)
    if not rect.is_empty:
        out_page.insert_image(rect, pixmap=src_page.get_pixmap(matrix=fitz.Matrix(dpi / 72.0, dpi / 72.0), clip=rect, alpha=False), keep_proportion=False)


def render_plan_item(out_page, src_page, fitz, item: RenderItem, dpi: int):
    rect = fitz.Rect(item.bbox)
    if item.kind in TEXT_RENDER_KINDS:
        style = text_style(render_text_style_name(item))
        color = item.color if item.kind == "translated_text" else VECTOR_BODY_COLOR
        if not insert_vector_textbox(out_page, fitz, rect, item.text, item.font_size or style.font_size, color, style=style):
            raise RuntimeError(f"text item {item.source_ids or item.fallback_reason} did not fit during render")
        return
    if item.kind == "original_image_clip":
        if item.source_image_xref:
            stream = src_page.parent.extract_image(item.source_image_xref).get("image")
            if not stream:
                raise RuntimeError(f"missing planned image resource {item.source_image_xref}")
            out_page.insert_image(rect, stream=stream, keep_proportion=False)
            return
        insert_source_clip(src_page, out_page, fitz, item.bbox, dpi)
