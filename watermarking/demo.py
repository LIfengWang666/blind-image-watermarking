"""Embed a short message and read it back after JPEG compression and a crop."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from watermarking.attacks import crop_pixels, crop_window
from watermarking.channels import JPEG35_TAIL_RECEIVER, PROTECTED_EMBEDDING
from watermarking.channels import make_receiver_decoder, marked_png
from watermarking.registration import AREA, registration
from watermarking.watermark import ByteImage, Settings, encode_bits
from watermarking.watermark import jpeg_roundtrip, make_layout_key, psnr
from watermarking.watermark import root_seed, stream_rng


def landscape() -> ByteImage:
    """Draw a 768 by 512 grayscale landscape using a fixed random stream."""
    rng = np.random.default_rng(7)
    y, x = np.ogrid[:512, :768]
    light = np.hypot(x - 520, y - 150)
    scene = 105 + 0.32 * y + 68 * np.exp(-light / 175)
    scene[light < 47] = 249
    for layer in range(5):
        horizon = 215 + layer * 60
        ridge = np.full(768, horizon, dtype=float)
        for count in (5, 12, 28, 70, 165, 400):
            heights = rng.normal(0, 107 / count**0.7, count)
            ridge += np.interp(x[0], np.linspace(0, 767, count), heights)
        mist = np.clip((y - horizon + 40) / 3, 0, 60)
        scene = np.where(y > ridge, 146 - layer * 35 + mist, scene)
    return np.rint(scene).astype(np.uint8)


def load_image(path: Path) -> ByteImage:
    """Read a grayscale or RGB PNG with the same integer luminance rule."""
    with Image.open(path) as image:
        if image.format != "PNG" or image.mode not in ("L", "RGB"):
            raise ValueError("Use an 8-bit grayscale or RGB PNG.")
        if min(image.size) < 304:
            raise ValueError("Each side must be at least 304 pixels.")
        if image.mode == "L":
            return np.array(image)
        rgb = np.asarray(image, dtype=np.int32)
        return ((rgb @ [299, 587, 114] + 500) // 1000).astype(np.uint8)


def main() -> None:
    """Compare fixed-grid extraction and registration on the same crop."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="Optional source PNG")
    parser.add_argument("--output-dir", type=Path, default=Path("demo-output"))
    parser.add_argument("--origin", type=int, nargs=2, default=(8, 8),
                        metavar=("TOP", "LEFT"), help="Pixel offsets, 0 to 9")
    parser.add_argument("--seed", default="reference", help="Layout seed")
    parser.add_argument("--message", default="blind watermark / alignment demo",
                        help="Message of up to 32 UTF-8 bytes")
    args = parser.parse_args()
    message = args.message.encode("utf-8")
    if len(message) > 32:
        parser.error("Message exceeds 32 UTF-8 bytes.")
    if any(not 0 <= v <= 9 for v in args.origin):
        parser.error("Each crop offset must be between 0 and 9 pixels.")
    try:
        original = load_image(args.input) if args.input else landscape()
        seed = root_seed(args.seed)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    host = original / 255.0
    settings = Settings(256, hamming=True, period=32, soft=True)
    key = make_layout_key(settings.period, stream_rng(seed, 1))
    decoder = make_receiver_decoder(settings, JPEG35_TAIL_RECEIVER)
    padded = np.frombuffer(message.ljust(32, b"\0"), dtype=np.uint8)
    payload = np.unpackbits(padded).astype(np.int64)
    coded = encode_bits(payload, settings)
    marked = marked_png(host, decoder, key, coded, tau8=4,
                        embedding_mode=PROTECTED_EMBEDDING)

    _, _, height, width = crop_window(marked.shape, AREA, "origin")
    jpeg = jpeg_roundtrip(marked, 75)
    received = crop_pixels(jpeg, *args.origin, height, width)
    suspect = received / 255.0
    # Neither receiver sees the original image, message or crop coordinates.
    fixed = decoder.extract_bits(suspect, key).payload
    origin, recovered, _, _ = registration(suspect, key, decoder)

    diff = marked.astype(np.int16) - original
    magnitude = np.clip(16 * np.abs(diff), 0, 255).astype(np.uint8)
    images = {"host.png": original, "marked.png": marked,
              "difference.png": magnitude, "received.png": received}
    if args.input:
        for name in images:
            target = args.output_dir / name
            if target.exists() and target.samefile(args.input):
                parser.error("The output would overwrite the input image.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, array in images.items():
        Image.fromarray(array).save(args.output_dir / name)

    quality = psnr(float(np.mean((diff / 255.0) ** 2)))
    errors = np.count_nonzero(recovered != payload)
    print(f"Marked image PSNR: {quality:.4f} dB")
    print(f"Crop origin: {tuple(args.origin)} | estimated: {origin}")
    print(f"Fixed-grid errors: {np.count_nonzero(fixed != payload)}/256 bits")
    print(f"Registered errors: {errors}/256 bits")
    if not errors:
        text = np.packbits(recovered).tobytes().rstrip(b"\0").decode("utf-8")
        print(f"Recovered message: {text!r}")
    print(f"Images: {args.output_dir} (absolute differences amplified 16x)")


if __name__ == "__main__":
    main()
