import unittest
from segmentation import split_page_text


class SegmentationTests(unittest.TestCase):
    def test_empty_text(self):
        self.assertEqual(split_page_text(""), [])

    def test_short_page_keeps_lines(self):
        text = "Первый абзац.\n\nВторой абзац."
        self.assertEqual(split_page_text(text), ["Первый абзац.\nВторой абзац."])

    def test_chunk_limit_and_exact_overlap(self):
        text = ("Первая строка с содержанием.\n" * 250)
        chunks = split_page_text(text, 1800, 250)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(0 < len(chunk) <= 1800 for chunk in chunks))
        for previous, current in zip(chunks, chunks[1:]):
            self.assertEqual(previous[-250:], current[:250])

    def test_long_single_paragraph_is_covered(self):
        text = "A" * 4200
        chunks = split_page_text(text, 1800, 250)
        self.assertEqual(len(chunks), 3)
        self.assertEqual(chunks[0] + chunks[1][250:] + chunks[2][250:], text)

    def test_invalid_chunk_size(self):
        with self.assertRaises(ValueError):
            split_page_text("text", 0, 0)

    def test_invalid_overlap(self):
        with self.assertRaises(ValueError):
            split_page_text("text", 10, 10)


if __name__ == "__main__":
    unittest.main()
