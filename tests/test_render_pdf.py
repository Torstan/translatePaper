import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

import layout
import pipeline as pdf
import qa_visual
import render_pdf
import render_plan


def _png_bytes(mode, color, paste=None):
    stream = io.BytesIO()
    img = Image.new(mode, (20, 20), color)
    if paste is not None:
        img.paste(*paste)
    img.save(stream, format="PNG")
    return stream.getvalue()


def _make_image_pdf(fitz, path, size, images, *, text=None):
    xrefs = []
    with fitz.open() as doc:
        page = doc.new_page(width=size[0], height=size[1])
        for bbox, spec in images:
            if isinstance(spec, int):
                page.insert_image(bbox, xref=spec)
            else:
                mode, color, kwargs = spec
                xrefs.append(page.insert_image(bbox, stream=_png_bytes(mode, color, kwargs.pop("paste", None)), **kwargs))
        if text is not None:
            page.insert_text(text[0], text[1])
        doc.save(path)
    return xrefs


class RenderPdfExtractionModuleTests(unittest.TestCase):
    def test_native_images_are_planned_per_occurrence_and_keep_mask_appearance(self):
        fitz = render_pdf.load_fitz()
        for mode, color in (("RGB", (180, 20, 40)), ("RGBA", (180, 20, 40, 128))):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                source, output = root / "source.pdf", root / "output.pdf"
                with fitz.open() as doc:
                    page = doc.new_page(width=240, height=300)
                    xref = page.insert_image((20, 40, 80, 100), stream=_png_bytes(mode, color))
                    page.insert_image((140, 180, 200, 240), xref=xref)
                    doc.save(source)
                with fitz.open(source) as doc:
                    expected = doc[0].get_pixmap().samples
                result = pdf.write_vector_pdf(source, output, [(1, [])], {}, 72, {"plans_dir": root / "plans"})
                plan = result.plans[0]
                self.assertEqual([i.source_ids for i in plan.items], [["p001i0000"], ["p001i0001"]])
                self.assertTrue(all(i.source_image_xref == (xref if mode == "RGB" else 0) for i in plan.items))
                self.assertEqual(json.loads((root / "plans/page-001.render-plan.json").read_text())["validation_results"]["coverage_errors"], [])
                with fitz.open(output) as doc:
                    self.assertEqual(doc[0].get_pixmap().samples, expected)

    def test_overlapping_and_adjacent_native_images_preserve_compositing_and_qa(self):
        fitz = render_pdf.load_fitz()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, output = root / "overlap.pdf", root / "overlap-out.pdf"
            _make_image_pdf(fitz, source, (200, 240), [((20, 20, 100, 100), ("RGB", "red", {})), ((50, 50, 120, 120), ("RGB", "blue", {}))])
            with fitz.open(source) as doc:
                expected = doc[0].get_pixmap().samples
                doc[0].get_pixmap().save(root / "overlap.png")
            result = pdf.write_vector_pdf(source, output, [(1, [])], {}, 72)
            with fitz.open(output) as doc:
                self.assertEqual(doc[0].get_pixmap().samples, expected)
            plan = result.plans[0]
            self.assertEqual(qa_visual.detect_image_clip_boundary_issues(plan, root / "overlap.png", (200, 240)), [])
            plan.items.pop()
            self.assertIn("clipped_content", [i.category for i in qa_visual.detect_image_clip_boundary_issues(plan, root / "overlap.png", (200, 240))])

            adj_src, adj_out = root / "adj.pdf", root / "adj-out.pdf"
            _make_image_pdf(fitz, adj_src, (200, 200), [((20, 20, 60, 60), ("RGB", "red", {})), ((61, 20, 101, 60), ("RGB", "blue", {}))])
            with fitz.open(adj_src) as doc:
                adj_pixels = doc[0].get_pixmap().samples
                doc[0].get_pixmap().save(root / "adj.png")
            pdf.write_vector_pdf(adj_src, adj_out, [(1, [])], {}, 72, {"plans_dir": root / "plans"})
            with fitz.open(adj_out) as doc:
                self.assertEqual(doc[0].get_pixmap().samples, adj_pixels)
            report = qa_visual.generate_visual_qa_report([root / "plans/page-001.render-plan.json"], output_dir=root / "qa", source_png_paths={1: root / "adj.png"})
            self.assertEqual(report.issue_count, 0)

    def test_native_image_under_selectable_text_preserves_visible_text(self):
        fitz = render_pdf.load_fitz()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, output = root / "source.pdf", root / "output.pdf"
            _make_image_pdf(fitz, source, (200, 200), [((20, 20, 180, 120), ("RGB", (220, 220, 220), {}))], text=((40, 70), "References"))
            block = {"id": "p001b0001", "page": 1, "text": "References", "xMin": 40, "yMin": 50, "xMax": 180, "yMax": 90}
            result = pdf.write_vector_pdf(source, output, [(1, [block])], {}, 72)
            self.assertEqual([i.kind for i in result.plans[0].items], ["original_image_clip", "original_selectable_text"])
            self.assertEqual(qa_visual.detect_geometry_issues(result.plans[0], (200, 200)), [])
            with fitz.open(output) as doc:
                self.assertIn("References", doc[0].get_text())
                self.assertGreater(sum(v < 100 for v in doc[0].get_pixmap(clip=fitz.Rect(40, 50, 180, 90)).samples), 0)
            result.plans[0].items[1].bbox = (30, 22, 160, 46)
            self.assertIn("text_protected_overlap", [i.category for i in qa_visual.detect_geometry_issues(result.plans[0], result.plans[0].page_size)])

    def test_missing_native_image_coverage_blocks_publication(self):
        fitz = render_pdf.load_fitz()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, output = root / "source.pdf", root / "output.pdf"
            _make_image_pdf(fitz, source, (200, 240), [((20, 20, 100, 100), ("RGB", "red", {}))])
            output.write_bytes(b"previous output")
            with patch.object(pdf, "normalize_vector_text_layout", side_effect=lambda plan, *a, **k: plan.items.clear()), patch.object(pdf, "render_plan_item") as draw:
                with self.assertRaisesRegex(RuntimeError, "source image.*not fully covered"):
                    pdf.write_vector_pdf(source, output, [(1, [])], {}, 72)
                draw.assert_not_called()
            self.assertEqual(output.read_bytes(), b"previous output")

    def test_grouped_row_and_clipped_out_of_bounds_native_images(self):
        fitz = render_pdf.load_fitz()
        with fitz.open() as doc:
            page = doc.new_page(width=300, height=240)
            for x in (20, 120, 220):
                page.insert_image((x, 50, x + 20, 70), stream=_png_bytes("RGB", "red"))
            items = render_pdf.source_image_items(page, 4)
            self.assertEqual((len(items), items[0].source_ids, items[0].source_image_xref), (1, ["p004i0000", "p004i0001", "p004i0002"], 0))
            with fitz.open() as out:
                out_page = out.new_page(width=300, height=240)
                render_pdf.render_plan_item(out_page, page, fitz, items[0], 72)
                self.assertEqual(out_page.get_pixmap().samples, page.get_pixmap().samples)

        for bbox in ((-20, 50, 80, 150), (140, 50, 220, 130), (50, -20, 150, 80), (50, 160, 150, 220), (220, 10, 270, 60)):
            with self.subTest(bbox=bbox), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                source, output = root / "s.pdf", root / "o.pdf"
                _make_image_pdf(fitz, source, (200, 200), [(bbox, ("RGB", "red", {"keep_proportion": False, "paste": ("blue", (10, 0, 20, 10))}))])
                with fitz.open(source) as doc:
                    expected = doc[0].get_pixmap().samples
                result = pdf.write_vector_pdf(source, output, [(1, [])], {}, 72)
                for item in result.plans[0].items:
                    self.assertEqual(item.source_image_xref, 0)
                    self.assertGreaterEqual(min(item.bbox), 0)
                    self.assertLessEqual(max(item.bbox), 200)
                with fitz.open(output) as doc:
                    self.assertEqual(doc[0].get_pixmap().samples, expected)

    def test_native_image_deduplication_and_layout_obstacle(self):
        for visual_box in ((10, 10, 100, 110), (10, 10, 55, 110)):
            with self.subTest(visual_box=visual_box):
                plan = render_plan.PageRenderPlan(1, items=[render_plan.RenderItem("original_image_clip", ["figure"], visual_box)])
                source = render_plan.RenderItem("original_image_clip", ["p001i0000"], (20, 20, 80, 100))
                pdf.add_source_images_to_plan(plan, [source])
                self.assertEqual(render_plan.validate_source_image_coverage(plan, [source]), [])
                self.assertEqual(len(plan.items), 1 if visual_box[2] == 100 else 2)
                plan.items.clear()
                self.assertTrue(render_plan.validate_source_image_coverage(plan, [source]))

        fitz = render_pdf.load_fitz()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, output = root / "s.pdf", root / "o.pdf"
            _make_image_pdf(fitz, source, (240, 300), [((20, 120, 220, 160), ("RGB", "red", {"keep_proportion": False}))])
            block = {"id": "p001b0001", "page": 1, "text": "This is an explanation of the complete method.", "xMin": 20, "yMin": 40, "xMax": 220, "yMax": 220}
            plan = pdf.write_vector_pdf(source, output, [(1, [block])], {"p001b0001": "完整的方法说明。"}, 72).plans[0]
            self.assertEqual(render_plan.validate_plan_layout(plan, (240, 300)), [])
            self.assertEqual("".join(i.text for i in plan.items if i.kind == "translated_text"), "完整的方法说明。")

    def test_render_plan_item_rejects_overflow_and_clips_source_region(self):
        fitz = render_pdf.load_fitz()
        with fitz.open() as src_doc, fitz.open() as out_doc:
            src_page = src_doc.new_page(width=100, height=100)
            src_page.draw_rect(fitz.Rect(10, 10, 40, 40), color=None, fill=(0, 0, 0))
            out_page = out_doc.new_page(width=100, height=100)

            overflow_item = render_plan.RenderItem(
                "translated_text", ["body"], (10, 10, 40, 18),
                text="这是一个很长很长的译文，渲染阶段不能偷偷贴回英文截图。" * 4,
                font_size=layout.DOCUMENT_STYLES["body"].font_size, style_name="body",
            )
            with self.assertRaisesRegex(RuntimeError, "did not fit during render"):
                render_pdf.render_plan_item(out_page, src_page, fitz, overflow_item, 72)

            render_pdf.render_plan_item(out_page, src_page, fitz, render_plan.RenderItem("original_image_clip", ["fig"], (10, 10, 40, 40)), 72)
            pix = out_page.get_pixmap(alpha=False)
            rendered = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
            self.assertLess(sum(rendered.getpixel((20, 20))), 40)


if __name__ == "__main__":
    unittest.main()
