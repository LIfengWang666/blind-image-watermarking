"""Image degradations with explicit pixel units and reproducible metadata."""

from dataclasses import dataclass
import io
import math

from PIL import Image
import numpy as np
from scipy.ndimage import gaussian_filter

from watermarking.hosts import to_u8
from watermarking.host_plots import Row
from watermarking.transforms import RealArray
from watermarking.watermark import ByteImage, Pair


@dataclass(frozen=True)
class Attack:
    """A channel, its strength in native units and optional crop geometry."""

    channel: str
    level: float
    mode: str = ""

    @property
    def label(self: "Attack") -> str:
        """Return a stable condition identifier shared by the result CSVs."""
        stem = self.channel if not self.mode else f"{self.channel}_{self.mode}"
        return stem if self.channel == "clean" else f"{stem}_{self.level:g}"


CLEAN = Attack("clean", 0)
NOISE_LEVELS = (1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128)
JPEG_LEVELS = (95, 85, 75, 65, 60, 55, 50, 45, 40, 35, 25, 20, 10, 5, 1)
BLUR_LEVELS = (0.25, 0.35, 0.45, 0.5, 0.6, 0.75, 1, 1.5, 2, 3, 4, 6)
CROP_LEVELS = (0.968, 0.95, 0.90, 0.75, 0.50, 0.35, 0.25, 0.15, 0.10, 0.05,
               0.025, 0.01, 0.005)
CROP_OFFSETS = {"origin": (0, 0), "block": (8, 8), "pixel": (9, 9),
                "one_pixel": (1, 1), "period": (128, 128)}
BLUR_TRUNCATE = 4.0
ATTACKS = (
    CLEAN,
    *(Attack("noise", v) for v in NOISE_LEVELS),
    *(Attack("jpeg", v) for v in JPEG_LEVELS),
    *(Attack("blur", v) for v in BLUR_LEVELS),
    *(Attack("crop", v, mode) for mode in ("origin", "block", "pixel")
      for v in CROP_LEVELS),
    Attack("crop", 0.968, "one_pixel"),
    Attack("crop", 0.50, "period"),
)
DESIGN_PROBES = (CLEAN, Attack("noise", 4), Attack("jpeg", 75),
             Attack("blur", 0.75), Attack("crop", 0.75, "origin"),
             Attack("crop", 0.75, "block"), Attack("crop", 0.75, "pixel"))


def noise_channel(image: ByteImage, sigma8: float,
                  field: RealArray) -> tuple[ByteImage, Row]:
    """Return noisy pixels and power/clipping data for image, field and SD."""
    if sigma8 < 0 or field.shape != image.shape:
        raise ValueError("Expected sigma >= 0 and a shape-matched field")
    base = image.astype(float) / 255
    raw = base + (sigma8 / 255) * field
    pixels = to_u8(raw)
    return pixels, {
        "noise_sigma8": sigma8,
        "noise_clip_fraction": float(np.mean((raw < 0) | (raw > 1))),
        "noise_realized_power": float(np.mean((pixels / 255 - base)**2)),
    }


def jpeg_channel(image: ByteImage, quality: int) -> tuple[
    ByteImage, tuple[int, ...], bytes,
]:
    """Return pixels, luma table and JPEG bytes from image at given quality."""
    if not 1 <= quality <= 95:
        raise ValueError("channel tests Pillow JPEG quality in [1, 95]")
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="JPEG", quality=quality)
    payload = buffer.getvalue()
    with Image.open(io.BytesIO(payload)) as decoded:
        if (decoded.format != "JPEG" or decoded.mode != "L"
                or decoded.size != image.shape[::-1]):
            raise ArithmeticError("JPEG readback changed format, mode or size")
        pixels = np.array(decoded)
        table = tuple(decoded.quantization[0])
    if len(table) != 64 or min(table) <= 0:
        raise ArithmeticError("Expected a full positive luminance table")
    return pixels, table, payload


def gaussian_kernel(sigma_px: float) -> RealArray:
    """Return a symmetric unit-sum Gaussian kernel at scale sigma_px."""
    if sigma_px < 0 or not math.isfinite(sigma_px):
        raise ValueError("Expected finite nonnegative Gaussian scale")
    if sigma_px == 0:
        return np.ones(1)
    radius = int(BLUR_TRUNCATE * sigma_px + 0.5)
    offsets = np.arange(-radius, radius + 1)
    weights = np.exp(-0.5 * (offsets / sigma_px)**2)
    return weights / weights.sum()


def blur_float(image: RealArray, sigma_px: float) -> RealArray:
    """Return the reflected-edge Gaussian blur of image at scale sigma_px."""
    return gaussian_filter(image, sigma_px, mode="reflect",
                           truncate=BLUR_TRUNCATE)


def blur_gain(kernel: RealArray, row_mode: int, col_mode: int) -> float:
    """Return kernel gain at the row and column mode of an 8-by-8 DCT."""
    offsets = np.arange(kernel.size) - kernel.size // 2
    row_gain = kernel @ np.cos(np.pi * row_mode * offsets / 8)
    col_gain = kernel @ np.cos(np.pi * col_mode * offsets / 8)
    return float(row_gain * col_gain)


def crop_window(shape: tuple[int, int], rho: float, mode: str) -> tuple[
    int, int, int, int,
]:
    """Return origin and size for image shape, retained area and crop mode."""
    if not 0 < rho <= 1:
        raise ValueError("Crop area ratio must be in (0, 1]")
    height, width = shape
    h = max(1, math.floor(height * math.sqrt(rho)))
    w = max(1, math.floor(width * math.sqrt(rho)))
    top, left = CROP_OFFSETS[mode]
    if top + h > height or left + w > width:
        raise ValueError(f"Crop {mode} at {rho:g} does not fit shape {shape}")
    return top, left, h, w


def crop_pixels(image: ByteImage, top: int, left: int, height: int,
                width: int) -> ByteImage:
    """Return the image window of given height and width at (top, left)."""
    h, w = image.shape
    if (min(top, left) < 0 or min(height, width) <= 0
            or top + height > h or left + width > w):
        raise ValueError("Crop window outside image")
    return image[top:top + height, left:left + width].copy()


def degrade(
    image: ByteImage, attack: Attack, pair: Pair,
    field: RealArray | None = None, *, period: int = 16,
) -> tuple[ByteImage, Row]:
    """Return attacked pixels and diagnostics for a carrier pair and field.

    Apply the specified attack to the image. Only noise uses the
    optional unit-normal field. Crop phases use the layout period.
    """
    if attack.channel == "clean":
        return image, {}
    if attack.channel == "noise":
        if field is None:
            raise ValueError("A paired noise field is required")
        return noise_channel(image, attack.level, field)
    if attack.channel == "jpeg":
        quality = int(attack.level)
        pixels, table, payload = jpeg_channel(image, quality)
        (ua, va), (ub, vb) = pair
        return pixels, {
            "jpeg_quality": quality, "jpeg_bytes": len(payload),
            "jpeg_q_a": table[ua * 8 + va], "jpeg_q_b": table[ub * 8 + vb],
            "jpeg_qtable_rowmajor": " ".join(map(str, table)),
        }
    if attack.channel == "blur":
        kernel = gaussian_kernel(attack.level)
        return to_u8(blur_float(image / 255, attack.level)), {
            "blur_sigma_px": attack.level, "blur_radius": kernel.size // 2,
            "blur_gain_a": blur_gain(kernel, *pair[0]),
            "blur_gain_b": blur_gain(kernel, *pair[1]),
        }
    if attack.channel == "crop":
        top, left, height, width = crop_window(image.shape, attack.level,
                                               attack.mode)
        return crop_pixels(image, top, left, height, width), {
            "crop_top": top, "crop_left": left, "crop_h": height,
            "crop_w": width, "crop_actual_area": height * width / image.size,
            "crop_phase_row": (top // 8) % period,
            "crop_phase_col": (left // 8) % period,
            "crop_subblock_row": top % 8, "crop_subblock_col": left % 8,
        }
    raise ValueError(f"Unknown channel: {attack.channel}")
