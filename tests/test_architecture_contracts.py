import unittest

import classify
import pipeline


def body(source_id="p002b0001", text="This paragraph explains the algorithm."):
    return dict(id=source_id, page=2, block_index=1, text=text, xMin=100, yMin=100, xMax=400, yMax=150)


class SourceAndHeaderContractTests(unittest.TestCase):
    def test_numbered_heading_preserves_source_punctuation_without_translation_task(self):
        blocks = [dict(body("number", "2.1."), xMin=100, xMax=122, yMin=120, yMax=136),
                  dict(body("title", "System Design"), xMin=132, xMax=280, yMin=120, yMax=136)]
        analysis = pipeline.analyze_page_source(2, blocks, page_size=(623, 801))
        self.assertEqual((analysis.translatable_ids, analysis.classes), (["title"], {"number": "heading", "title": "heading"}))
        plan = pipeline.build_final_page_plan(2, blocks, {"title": "系统设计"}, (623, 801), source_analysis=analysis)
        heading = next(i for i in plan.items if i.fallback_reason == "standalone_heading_pair")
        self.assertEqual(heading.text, "2.1. 系统设计")

    def test_running_header_requires_source_evidence_and_preserves_body_mentions(self):
        for title in ("Wait-Free Synchronization", "Concurrent Data Structures"):
            with self.subTest(title=title):
                blk = {"id": "b", "page": 2, "text": title + "\nof operations. The next sentence.", "xMin": 20, "xMax": 300, "yMin": 46, "yMax": 90}
                marked = classify.mark_running_headers([(2, [blk]), (3, [{**blk, "id": "other", "page": 3}])])[0][1][0]
                self.assertEqual(pipeline.finalize_translations([(2, [marked])], {"b": title + "\n操作。下一句。"})["b"], "操作。下一句。")
                unmatched = pipeline.finalize_translations([(2, [marked])], {"b": "算法保护每一个操作，\n并保证继续运行。"})["b"]
                self.assertEqual(unmatched, "算法保护每一个操作，并保证继续运行。")
                unconfirmed = classify.mark_running_headers([(2, [blk])], {2: [
                    {"bbox": (20, 46, 200, 56), "text": title}, {"bbox": (20, 58, 280, 68), "text": "of operations. The next sentence."},
                ]})[0][1][0]
                self.assertNotIn("running_header", unconfirmed)

    def test_missing_translation_is_preserved_and_reported_not_invented(self):
        source = body(text="(2) In(A) is a set of input events,")
        plan = pipeline.build_page_render_plan(2, [source], {}, (623, 801))
        self.assertEqual([(i.kind, i.text, i.fallback_reason) for i in plan.items], [("original_selectable_text", source["text"], "missing_translation")])


if __name__ == "__main__":
    unittest.main()
