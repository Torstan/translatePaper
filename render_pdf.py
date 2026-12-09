from layout import fit_text_box, load_fitz, pdf_token_font_spec, pdf_token_width, text_style
from regions import image_info_preserve_bbox
from render_plan import TEXT_RENDER_KINDS, RenderItem, bbox_intersection


def source_image_items(src_page, page_num: int) -> list[RenderItem]:
    """Plan preserved native source images as uniform page clips before layout."""
    page_area = max(1.0, src_page.rect.get_area())
    return [
        RenderItem("original_image_clip", [f"p{page_num:03d}i{index:04d}"], clipped, fallback_reason="native_source_image")
        for index, info in enumerate(src_page.get_image_info(xrefs=True))
        if (bbox := image_info_preserve_bbox(info, page_area)) is not None and (clipped := bbox_intersection(bbox, src_page.rect)) is not None
    ]


def render_plan_item(out_page, src_page, fitz, item: RenderItem, dpi: int):
    rect = fitz.Rect(item.bbox)
    if rect.is_empty:
        return
    if item.kind in TEXT_RENDER_KINDS and item.text.strip():
        style = text_style(item.style_name or "body")
        lines, size, fit, _ = fit_text_box(fitz, item.text, rect.width, rect.height, style, item.font_size or style.font_size)
        if fit is None:
            raise RuntimeError(f"text item {item.source_ids or item.fallback_reason} did not fit during render")
        y, lh = rect.y0 + size, size * fit[0]
        for line in lines:
            if y > rect.y1:
                return
            if line == []:
                y += lh + fit[1]
                continue
            x = rect.x0
            for token in line:
                fontname, fontfile = pdf_token_font_spec(token)
                out_page.insert_text((x, y), token, fontsize=size, fontname=fontname, color=(0, 0, 0), **({"fontfile": fontfile} if fontfile else {}))
                x += pdf_token_width(fitz, token, size)
            y += lh
    elif item.kind == "original_image_clip":
        out_page.insert_image(rect, pixmap=src_page.get_pixmap(matrix=fitz.Matrix(dpi / 72.0, dpi / 72.0), clip=rect, alpha=False), keep_proportion=False)
