import re

from layout import (
    SERIF_VECTOR_FONT, VECTOR_FONT, fit_text_box, load_fitz, pdf_token_font_spec, pdf_token_width, text_style,
)
from regions import image_info_preserve_bbox
from render_plan import TEXT_RENDER_KINDS, RenderItem, bbox_intersection

_CAPTION_PREFIX_RE = re.compile(r"^((?:图|表|Figure|Table|Fig\.)\s*\d+(?:[-.]\d+)?[:.]?)(\s*)(.*)$", flags=re.S)


def source_image_items(src_page, page_num: int) -> list[RenderItem]:
    """Plan preserved native source images as uniform page clips before layout."""
    page_area = max(1.0, src_page.rect.get_area())
    return [
        RenderItem("original_image_clip", [f"p{page_num:03d}i{index:04d}"], clipped, fallback_reason="native_source_image")
        for index, info in enumerate(src_page.get_image_info(xrefs=True))
        if (bbox := image_info_preserve_bbox(info, page_area)) is not None and (clipped := bbox_intersection(bbox, src_page.rect)) is not None
    ]


def render_background_drawings(out_page, background_drawings: list[dict], fitz) -> None:
    """Redraw non-diagram decorative cards (e.g. shaded abstract panel) and thin divider rules."""
    for d in background_drawings or ():
        x0, y0, x1, y1 = (float(v) for v in d["bbox"])
        fill = tuple(d["fill"]) if d.get("fill") else None
        stroke = tuple(d["stroke"]) if d.get("stroke") else None
        width = float(d.get("width") or 0.5)
        if d.get("kind") == "hrule":
            ym = (y0 + y1) / 2.0
            out_page.draw_line(fitz.Point(x0, ym), fitz.Point(x1, ym), color=stroke or (0.3, 0.3, 0.3), width=max(0.4, width))
        elif fill is not None or stroke is not None:
            rect = fitz.Rect(x0, y0, x1, y1)
            if not rect.is_empty:
                radius = 0.025 if (rect.width >= 200 and rect.height >= 120) else None
                out_page.draw_rect(rect, color=stroke, fill=fill, width=width if stroke else 0.0, radius=radius)


def _draw_token(out_page, fitz, x: float, y: float, token: str, size: float, style, *, force_bold: bool = False) -> float:
    fontname, fontfile = pdf_token_font_spec(token, style=style)
    is_bold = style.bold or force_bold
    kwargs = {"color": (0, 0, 0)}
    if fontfile:
        kwargs["fontfile"] = fontfile
    if is_bold and fontname in (VECTOR_FONT, SERIF_VECTOR_FONT):
        kwargs["render_mode"] = 2
        kwargs["border_width"] = 0.032 if size >= 14.0 else 0.028
    elif force_bold and fontname == "tiro":
        fontname = "tibo"
    elif force_bold and fontname == "helv":
        fontname = "hebo"
    out_page.insert_text((x, y), token, fontsize=size, fontname=fontname, **kwargs)
    return pdf_token_width(fitz, token, size, style=style)


def render_plan_item(out_page, src_page, fitz, item: RenderItem, dpi: int, *, styles=None):
    rect = fitz.Rect(item.bbox)
    if rect.is_empty:
        return
    if item.kind in TEXT_RENDER_KINDS and item.text.strip():
        style = text_style(item.style_name or "body", styles)
        lines, size, fit, _ = fit_text_box(fitz, item.text, rect.width, rect.height, style, item.font_size or style.font_size)
        if fit is None:
            raise RuntimeError(f"text item {item.source_ids or item.fallback_reason} did not fit during render")
        y, lh = rect.y0 + size, size * fit[0]
        is_caption = (item.style_name or "") == "caption"
        for line_idx, line in enumerate(lines):
            if y > rect.y1:
                return
            if line == []:
                y += lh + fit[1]
                continue
            x = rect.x0
            bold_prefix_rem = 0
            if is_caption and line_idx == 0:
                if m := _CAPTION_PREFIX_RE.match("".join(line)):
                    bold_prefix_rem = len(m.group(1))
            for token in line:
                if bold_prefix_rem > 0:
                    head, tail = token[:bold_prefix_rem], token[bold_prefix_rem:]
                    bold_prefix_rem -= len(head)
                    if head:
                        x += _draw_token(out_page, fitz, x, y, head, size, style, force_bold=True)
                    token = tail
                if token:
                    x += _draw_token(out_page, fitz, x, y, token, size, style)
            y += lh
    elif item.kind == "original_image_clip":
        out_page.insert_image(rect, pixmap=src_page.get_pixmap(matrix=fitz.Matrix(dpi / 72.0, dpi / 72.0), clip=rect, alpha=False), keep_proportion=False)
