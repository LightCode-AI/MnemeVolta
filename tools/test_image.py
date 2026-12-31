#!/usr/bin/env python3
"""Exercise the offline image path without the TP backend or model weights."""

import base64
import binascii
from io import BytesIO
from pathlib import Path
import struct
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'overlay/mlc-qwen4-exp/scripts'))
import mneme_image

try:
    from PIL import Image
except ImportError:
    Image = None


PNG = 'data:image/png;base64,'
JPEG = 'data:image/jpeg;base64,'


def url(data, prefix=PNG):
    return prefix + base64.b64encode(data).decode('ascii')


def file_bytes(image, fmt='PNG', **kwargs):
    stream = BytesIO()
    image.save(stream, fmt, **kwargs)
    return stream.getvalue()


class InputTests(unittest.TestCase):
    def test_lazy_pillow_startup_check(self):
        with patch.dict(sys.modules, {'PIL': None}), self.assertRaises(RuntimeError):
            mneme_image.check_pillow()

    def test_only_exact_url_prefix_and_canonical_base64(self):
        for value in (None, 1, '/tmp/photo', 'file:///photo', 'https://example.org/i',
                      'data:image/jpg;base64,AA==', 'data:image/png;charset=utf-8;base64,AA==',
                      PNG, PNG + 'A', PNG + 'AA=!', PNG + 'AA==\n', PNG + 'AB==',
                      JPEG + 'AAAA====', PNG + '你好!!'):
            with self.subTest(value=value), patch.object(mneme_image, '_rgb') as rgb:
                with self.assertRaises(ValueError):
                    mneme_image.decode_image(value)
                rgb.assert_not_called()

    def test_file_size_limit_before_base64_and_before_decompression(self):
        self.assertEqual(mneme_image.MAX_BYTES, 8 << 20)
        with patch.object(mneme_image, 'MAX_BYTES', 8), patch.object(mneme_image, '_rgb') as rgb:
            with patch.object(base64, 'b64decode') as decoder, self.assertRaises(ValueError):
                mneme_image.decode_image(PNG + 'A' * 16)
            decoder.assert_not_called()
            with self.assertRaises(ValueError):
                mneme_image.decode_image(url(bytes(9)))  # Same base64 length as 8 bytes.
            rgb.assert_not_called()
            mneme_image.decode_image(url(bytes(8)))
            rgb.assert_called_once_with(bytes(8), 'PNG')


@unittest.skipUnless(Image, 'optional Pillow not installed')
class ImageTests(unittest.TestCase):
    def test_gemma_raster_preserves_native_pixels(self):
        # Resizing via a 512x512 intermediate would destroy one-pixel stripes.
        row = bytes([0, 0, 0, 255, 255, 255]) * 384
        source = Image.frombytes('RGB', (768, 768), row * 768)
        data = url(file_bytes(source))
        self.assertEqual(mneme_image.decode_image(data, side=768), row * 768)
        with self.assertRaises(ValueError):
            mneme_image.decode_image(data, side=4096)

    def decode(self, data, prefix=PNG):
        rgb = mneme_image.decode_image(url(data, prefix))
        self.assertIs(type(rgb), bytes)
        self.assertEqual(len(rgb), 512 * 512 * 3)
        return Image.frombytes('RGB', (512, 512), rgb)

    def test_alpha_and_centered_letterbox(self):
        mneme_image.check_pillow()
        source = Image.new('RGBA', (6, 3), (255, 0, 0, 128))
        image = self.decode(file_bytes(source))
        self.assertEqual(image.getpixel((0, 127)), (255, 255, 255))
        self.assertEqual(image.getpixel((511, 128)), (255, 127, 127))
        self.assertEqual(image.getpixel((0, 383)), (255, 127, 127))
        self.assertEqual(image.getpixel((511, 384)), (255, 255, 255))
        palette = Image.new('P', (1, 1), 0)
        palette.putpalette([0, 0, 0])
        transparent = self.decode(file_bytes(palette, transparency=0))
        self.assertEqual(transparent.getpixel((256, 256)), (255, 255, 255))

    def test_jpeg_exif_rotates_before_resize(self):
        source = Image.new('RGB', (64, 32), 'blue')
        source.paste('red', (0, 0, 32, 32))
        exif = source.getexif()
        exif[274] = 6  # 90 degrees clockwise
        result = self.decode(file_bytes(source, 'JPEG', exif=exif), JPEG)
        self.assertEqual(result.getpixel((127, 0)), (255, 255, 255))
        self.assertGreater(result.getpixel((256, 16))[0], 245)
        self.assertGreater(result.getpixel((256, 496))[2], 245)

    def test_oversized_header_rejected_before_pixel_allocation(self):
        raw = file_bytes(Image.new('RGB', (1, 1)))
        for size in ((8193, 1), (1, 8193), (4097, 4096)):
            ihdr = raw[12:16] + struct.pack('>II', *size) + raw[24:29]
            data = raw[:12] + ihdr + struct.pack('>I', binascii.crc32(ihdr)) + raw[33:]
            with self.subTest(size=size), patch('PIL.PngImagePlugin.PngImageFile.load') as load:
                with self.assertRaises(ValueError):
                    self.decode(data)
                load.assert_not_called()

    def test_mime_mismatch_multiframe_and_broken_inputs(self):
        source = Image.new('RGB', (10, 10), 'blue')
        png, jpeg = file_bytes(source), file_bytes(source, 'JPEG')
        animated = file_bytes(source, save_all=True, append_images=[Image.new('RGB', source.size)])
        corrupt = png[:-13] + bytes([png[-13] ^ 1]) + png[-12:]  # IDAT CRC
        for data, prefix in ((png, JPEG), (jpeg, PNG), (animated, PNG), (png[:-1], PNG),
                             (corrupt, PNG), (jpeg[:-1], JPEG), (b'junk\xff\xd9', JPEG),
                             (file_bytes(source, 'GIF'), PNG)):
            with self.subTest(prefix=prefix, size=len(data)), self.assertRaises(ValueError):
                self.decode(data, prefix)


if __name__ == '__main__':
    unittest.main()
