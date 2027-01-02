"""Exercise upload validation without models, files, network access or MySQL."""
import hashlib
import io
import unittest

from fastapi import HTTPException
from PIL import Image

from app.ingestion_module import MAX_FILE_SIZE_BYTES, process_ingested_image


def image_bytes(fmt):
    stream = io.BytesIO()
    with Image.new("RGB", (13, 7), "navy") as image:
        image.save(stream, format=fmt)
    return stream.getvalue()


class IngestionTests(unittest.TestCase):
    def test_supported_formats_and_metadata(self):
        for fmt in ("JPEG", "PNG", "WEBP"):
            with self.subTest(fmt=fmt):
                data = image_bytes(fmt)
                result = process_ingested_image(data, f"image/{fmt.lower()}", "dir/photo")
                self.assertEqual(result["filename"], "photo")
                self.assertEqual(result["format"], fmt)
                self.assertEqual(result["dimensions"], "13x7")
                self.assertEqual(result["sha256_hash"], hashlib.sha256(data).hexdigest())

    def test_clipboard_filename(self):
        result = process_ingested_image(image_bytes("PNG"), "image/png", "")
        self.assertEqual(result["filename"], "clipboard_paste.png")

    def assert_rejected(self, data, mime, reason):
        with self.assertRaises(HTTPException) as error:
            process_ingested_image(data, mime, "upload.png")
        self.assertEqual(error.exception.status_code, 400)
        self.assertIn(reason, error.exception.detail)

    def test_empty_upload(self):
        self.assert_rejected(b"", "image/png", "empty")

    def test_oversized_upload(self):
        self.assert_rejected(bytes(MAX_FILE_SIZE_BYTES + 1), "image/png", "maximum")

    def test_invalid_bytes(self):
        self.assert_rejected(b"invalid", "image/png", "invalid")

    def test_unsupported_mime(self):
        self.assert_rejected(image_bytes("PNG"), "text/plain", "Unsupported file type")

    def test_disguised_bitmap(self):
        self.assert_rejected(image_bytes("BMP"), "image/png", "Decoded image format")
