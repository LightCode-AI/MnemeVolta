"""Bounded, in-memory preprocessing for the two fixed-size vision towers."""

import base64
from io import BytesIO


MAX_BYTES = 8 << 20
MAX_EDGE = 8192
MAX_PIXELS = 1 << 24
SIDE = 512
_FORMATS = {'data:image/png;base64,': 'PNG', 'data:image/jpeg;base64,': 'JPEG'}


def check_pillow():
    """Check only on vision startup; text serving has no Pillow dependency."""
    try:
        from PIL import features
        if features.check('jpg') and features.check('zlib'):
            return
    except ImportError:
        pass
    raise RuntimeError('vision requires Pillow with JPEG and PNG (zlib) support')


def _file(url):
    for prefix, fmt in _FORMATS.items():
        if isinstance(url, str) and url.startswith(prefix):
            break
    else:
        raise ValueError('expected a PNG or JPEG base64 data URL')
    length = len(url) - len(prefix)
    if not length or length % 4 or length > 4 * ((MAX_BYTES + 2) // 3):
        raise ValueError('invalid image size or base64 length')
    encoded = url[len(prefix):]
    data = base64.b64decode(encoded, validate=True)
    # validate=True alone can still accept excess padding or nonzero pad bits.
    if len(data) > MAX_BYTES or base64.b64encode(data).decode('ascii') != encoded:
        raise ValueError('invalid image size or base64 encoding')
    return data, fmt


def _rgb(data, fmt, side=SIDE):
    from PIL import Image, ImageOps

    # Pillow can display some incomplete files; also require the complete end
    # marker (including the IEND CRC which PNG verify() does not check).
    end = b'\x00\x00\x00\x00IEND\xaeB`\x82' if fmt == 'PNG' else b'\xff\xd9'
    if not data.endswith(end):
        raise ValueError('missing image end marker')
    with Image.open(BytesIO(data), formats=[fmt]) as image:
        w, h = image.size
        if (image.format != fmt or getattr(image, 'n_frames', 1) != 1 or
                min(w, h) < 1 or max(w, h) > MAX_EDGE or w * h > MAX_PIXELS):
            raise ValueError('invalid image format, frame count or dimensions')
        image.verify()
    # verify() checks the PNG chunk CRCs but does not actually decode pixels.
    with Image.open(BytesIO(data), formats=[fmt]) as image:
        image.load()
        oriented = ImageOps.exif_transpose(image)
        scale = side / max(oriented.size)
        size = tuple(max(1, round(d * scale)) for d in oriented.size)
        # RGBA also handles palette PNG transparency. Resize premultiplied
        # alpha via Pillow before compositing onto the white letterbox.
        resized = oriented.convert('RGBA').resize(size, Image.Resampling.LANCZOS)
        canvas = Image.new('RGB', (side, side), 'white')
        canvas.paste(resized, tuple((side - d) // 2 for d in size), resized)
        return canvas.tobytes()


def decode_image(url, *, side=SIDE) -> bytes:
    """Return one square RGB8 raster at the model resolution. Never open a path or URL."""
    if side not in (SIDE, 768):
        raise ValueError('unsupported raster resolution')
    try:
        return _rgb(*_file(url)) if side == SIDE else _rgb(*_file(url), side)
    except Exception:
        # Malformed metadata can raise many plugin-specific exceptions. Keep
        # details (and the untrusted data URL) out of requests and logs.
        raise ValueError('invalid image: expected one base64 PNG or JPEG, up to 8 MiB, '
                         '8192 per side and 16777216 pixels') from None
