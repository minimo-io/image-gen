"""Reusable, in-memory image conversion logic shared by the CLI and Studio."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
import math

from PIL import Image, UnidentifiedImageError

DEFAULT_QUALITY = 90
DEFAULT_MAX_PIXELS = 40_000_000
SUPPORTED_FORMATS = frozenset({"PNG", "JPEG"})
SUPPORTED_MODES = frozenset({"auto", "lossless", "lossy"})


class ConversionError(ValueError):
    """The source cannot be converted using the supported input formats."""


@dataclass(frozen=True)
class ConversionResult:
    """Result metadata and WebP bytes, if writing the result was warranted."""

    width: int
    height: int
    source_size: int
    output_size: int
    mode: str
    data: bytes | None
    converted: bool
    reason: str | None = None

    @property
    def savings_bytes(self) -> int:
        return self.source_size - self.output_size

    @property
    def savings_percent(self) -> float:
        if self.source_size <= 0:
            return 0.0
        return (1 - self.output_size / self.source_size) * 100


def _encode(image: Image.Image, quality: int, mode: str) -> bytes:
    output = BytesIO()
    options: dict[str, object] = {"method": 4}
    if mode == "lossless":
        options["lossless"] = True
    else:
        options.update(quality=quality, lossless=False)
    image.save(output, format="WEBP", **options)
    return output.getvalue()


def convert_bytes(
    source: bytes,
    *,
    quality: int | float = DEFAULT_QUALITY,
    mode: str = "auto",
    force: bool = False,
    max_pixels: int | None = DEFAULT_MAX_PIXELS,
) -> ConversionResult:
    """Convert a PNG/JPEG byte string without reading or writing any paths.

    In ``auto`` mode, both lossless and lossy candidates are encoded and the
    smaller candidate wins. Unless ``force`` is set, a result at least as large
    as its source is returned as a skipped conversion with no output bytes.
    The default ``max_pixels`` is a per-image safety limit; pass ``None`` to
    leave pixel-count limits to the caller and Pillow's own decoder safeguards.
    """
    if not isinstance(source, bytes) or not source:
        raise ConversionError("The source image is empty or invalid")
    if isinstance(quality, bool) or not isinstance(quality, (int, float)):
        raise ConversionError("Quality must be a number from 0 to 100")
    if not math.isfinite(quality) or not 0 <= quality <= 100:
        raise ConversionError("Quality must be a number from 0 to 100")
    if not isinstance(mode, str) or mode not in SUPPORTED_MODES:
        raise ConversionError("Mode must be auto, lossless, or lossy")
    if not isinstance(force, bool):
        raise ConversionError("force must be true or false")
    if max_pixels is not None and (
        isinstance(max_pixels, bool) or not isinstance(max_pixels, int) or max_pixels < 1
    ):
        raise ConversionError("Maximum pixel count must be a positive integer")

    try:
        with Image.open(BytesIO(source)) as opened:
            if opened.format not in SUPPORTED_FORMATS:
                raise ConversionError("Expected a PNG or JPEG image")
            width, height = opened.size
            if width < 1 or height < 1:
                raise ConversionError("Image dimensions must be positive")
            if max_pixels is not None and width * height > max_pixels:
                raise ConversionError(
                    "Image dimensions exceed the limit of %s pixels" % f"{max_pixels:,}"
                )
            opened.load()

            # Palette PNGs can carry transparency in image.info rather than
            # having an alpha band. Convert explicitly so WebP keeps that alpha.
            has_alpha = "A" in opened.getbands() or "transparency" in opened.info
            image = opened.convert("RGBA" if has_alpha else "RGB")
            try:
                normalized_quality = int(round(quality))
                if mode == "auto":
                    candidates = []
                    errors = []
                    for candidate_mode in ("lossless", "lossy"):
                        try:
                            candidates.append((
                                _encode(image, normalized_quality, candidate_mode),
                                candidate_mode,
                            ))
                        except (OSError, ValueError) as exc:
                            errors.append(exc)
                    if candidates:
                        data, selected_mode = min(candidates, key=lambda item: len(item[0]))
                    else:
                        raise errors[0]
                else:
                    data = _encode(image, normalized_quality, mode)
                    selected_mode = mode
            finally:
                image.close()
    except ConversionError:
        raise
    except Image.DecompressionBombError as exc:
        raise ConversionError("Image dimensions exceed the safe decoding limit") from exc
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ConversionError("Could not decode or encode the image: %s" % exc) from exc

    source_size = len(source)
    output_size = len(data)
    if output_size >= source_size and not force:
        return ConversionResult(
            source_size=source_size,
            output_size=output_size,
            mode=selected_mode,
            data=None,
            converted=False,
            reason="WebP was not smaller than the original",
            width=width,
            height=height,
        )
    return ConversionResult(
        width=width,
        height=height,
        source_size=source_size,
        output_size=output_size,
        mode=selected_mode,
        data=data,
        converted=True,
    )
