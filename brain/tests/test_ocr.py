"""OCR path tests. The real-OCR tests need the Tesseract binary and skip
cleanly where it is absent — the suite must stay green on a bare machine."""

import os
import tempfile
import unittest

from brain.parsers import ParseFailure, parse_image, parse_pdf


def _tesseract_available() -> bool:
    try:
        import pytesseract

        from brain.parsers import _find_tesseract
        _find_tesseract(pytesseract)
        pytesseract.get_tesseract_version()
        return True
    except Exception:
        return False


def _render_text_image(text: str):
    from PIL import Image, ImageDraw, ImageFont
    img = Image.new("RGB", (900, 160), "white")
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.load_default(size=48)
    except TypeError:  # older Pillow: no size arg
        font = ImageFont.load_default()
    draw.text((20, 40), text, fill="black", font=font)
    return img


@unittest.skipUnless(_tesseract_available(), "Tesseract binary not installed")
class TestOcr(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_standalone_image_ocr_with_confidence(self):
        path = os.path.join(self.tmp.name, "note.png")
        _render_text_image("NORMALIZATION REDUCES REDUNDANCY").save(path)
        units = parse_image(path)
        self.assertEqual(len(units), 1)
        self.assertIn("NORMALIZATION", units[0].text.upper())
        self.assertIsNotNone(units[0].ocr_confidence)
        self.assertGreater(units[0].ocr_confidence, 0)

    def test_blank_image_fails_loud(self):
        from PIL import Image
        path = os.path.join(self.tmp.name, "blank.png")
        Image.new("RGB", (200, 200), "white").save(path)
        with self.assertRaisesRegex(ParseFailure, "no text"):
            parse_image(path)

    def test_image_only_pdf_page_is_ocred(self):
        # An image saved as PDF has no text layer — exactly a scanned page.
        path = os.path.join(self.tmp.name, "scan.pdf")
        _render_text_image("FOREIGN KEYS REFERENCE PRIMARY KEYS").save(path)
        units = parse_pdf(path)
        self.assertEqual(len(units), 1)
        self.assertEqual(units[0].page_or_slide, "page 1")
        self.assertIn("FOREIGN", units[0].text.upper())
        self.assertIsNotNone(units[0].ocr_confidence)


if __name__ == "__main__":
    unittest.main()
