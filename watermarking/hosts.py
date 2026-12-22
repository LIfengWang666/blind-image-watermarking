"""Prepare input images and measure AC energy by transform and frequency band."""

import argparse
import csv
import hashlib
import io
import math
from pathlib import Path
import platform

from PIL import Image, __version__ as pillow_version
import matplotlib
import numpy as np
from numpy.typing import NDArray

from watermarking.host_plots import Example, Row, render_results
from watermarking.transforms import ComplexArray, RealArray, dct2, dct_basis, dft2
from watermarking.transforms import dft_basis, dft_real_ac, idct2, idft2, restore_blocks
from watermarking.transforms import split_blocks

DEV_ORDINALS = (1, 4, 7, 13, 18, 22)
SIZES = (4, 8, 16)
SIZE = 8
BAND_PAIRS = (
    ("low", ((0, 1), (1, 0)), (11, 12)),
    ("mid", ((2, 3), (3, 2)), (24, 22)),
    ("high", ((5, 6), (6, 5)), (113, 121)),
)


def verify_luminance(
    rgb: NDArray[np.int32], gray: NDArray[np.uint8], path: Path,
) -> None:
    """Check gray against RGB for the PNG at path and return None.

    Compute luminance relative to green, using the fact that the
    three weights sum to one. Round from the remainder so this check
    does not reuse the matrix product or its rounding offset.
    """
    red, green, blue = np.moveaxis(rgb, -1, 0)
    difference = 299 * (red - green) + 114 * (blue - green)
    whole, remainder = np.divmod(difference, 1000)
    expected = green + whole + (remainder >= 500)
    if not np.array_equal(expected, gray):
        mismatches = np.count_nonzero(expected != gray)
        raise ArithmeticError(f"{path.name}: {mismatches} gray levels differ")


def read_host(path: Path, source: str) -> tuple[RealArray, Row]:
    """Read an RGB original or a preconverted grayscale copy.

    The Kodak images are RGB PNGs (public-rgb).
    Grayscale mode reads grayscale samples directly.
    """
    original = path.read_bytes()
    with Image.open(io.BytesIO(original)) as png:
        if png.format != "PNG":
            raise ValueError(f"{path.name}: expected a PNG")
        mode = png.mode
        values = np.array(png)
    if source == "public-rgb":
        if mode != "RGB":
            raise ValueError(f"{path.name}: public-rgb requires an RGB PNG")
        rgb = values.astype(np.int32)
        gray = ((rgb @ np.array([299, 587, 114]) + 500) // 1000).astype(
            np.uint8
        )
        verify_luminance(rgb, gray, path)
    elif mode == "L":
        gray = values
    elif mode == "RGB" and np.all(values == values[..., :1]):
        gray = values[..., 0].copy()
    else:
        raise ValueError(
            f"{path.name}: grayscale expects 8-bit grayscale samples. "
            "Use --source public-rgb for the Kodak RGB files."
        )
    metadata: Row = {
        "image_id": path.stem,
        "filename": path.name,
        "source": source,
        "input_mode": mode,
        "source_sha256": hashlib.sha256(original).hexdigest(),
        "gray_sha256": hashlib.sha256(gray.tobytes()).hexdigest(),
        "gray_min": int(gray.min()),
        "gray_max": int(gray.max()),
        "gray_mean": float(gray.mean()),
        "gray_std": float(gray.std()),
    }
    return gray.astype(np.float64) / 255.0, metadata


def to_u8(image: RealArray) -> NDArray[np.uint8]:
    """Clip normalized samples, round to nearest even and return uint8."""
    return np.rint(np.clip(image, 0, 1) * 255).astype(np.uint8)


def verify(label: str, error: float, tolerance: float) -> Row:
    """Return the labelled error record or raise if it fails tolerance."""
    if not np.isfinite(error) or error > tolerance:
        raise ArithmeticError(
            f"{label}: error {error:g} exceeds {tolerance:g}"
        )
    return {"check": label, "error": error, "tolerance": tolerance,
            "passed": True}


def self_checks() -> list[Row]:
    """Return residual records for basis, energy, inverse and grid tests."""
    checks = []
    for size in SIZES:
        basis = dct_basis(size)
        fourier = dft_basis(size)
        identity = np.eye(size)
        # Use a fixed reference sum so this residual is independent of
        # the BLAS reduction order used by a particular thread setting.
        gram = np.array([[math.fsum(row * other) for other in basis]
                         for row in basis])
        checks.append(verify(f"DCT Gram N={size}",
                             float(np.max(np.abs(gram - identity))), 1e-12))
        checks.append(verify(
            f"DFT Gram N={size}",
            float(np.max(np.abs(fourier @ fourier.conj().T - identity))),
            1e-12,
        ))
        constant = np.full((size, size), 0.375)
        expected = np.zeros_like(constant)
        expected[0, 0] = size * 0.375
        checks.append(verify(f"DCT constant N={size}", float(np.max(np.abs(
            dct2(constant, basis) - expected
        ))), 1e-12))
        m, n = np.indices((size, size), dtype=float)
        tone = (2.0 / size) * np.cos(np.pi * (m + 0.5) / size) * np.cos(
            2 * np.pi * (n + 0.5) / size
        )
        expected[:] = 0
        expected[1, 2] = 1
        tone_error = float(np.max(np.abs(dct2(tone, basis) - expected)))
        checks.append(verify(f"DCT (1,2) sample axes N={size}",
                             tone_error, 1e-12))
        ramp = (m + 2 * n) / (3 * (size - 1))
        spectrum = dft2(ramp, fourier)
        checks.append(verify(
            f"Complex DFT round trip N={size}",
            float(np.max(np.abs(idft2(spectrum, fourier) - ramp))),
            1e-12,
        ))
        checks.append(verify(
            f"DFT real AC Parseval N={size}",
            float(abs(np.sum(dft_real_ac(spectrum) ** 2)
                      - np.sum((ramp - ramp.mean()) ** 2))),
            1e-11,
        ))
    image = (np.arange(19 * 27).reshape(19, 27) % 256) / 255
    blocks = split_blocks(image, SIZE)
    checks.append(verify(
        "Offset block matches the corresponding input slice",
        float(np.max(np.abs(blocks[1, 2] - image[8:16, 16:24]))), 0.0,
    ))
    reconstructed = restore_blocks(
        image, idct2(dct2(blocks, dct_basis(SIZE)), dct_basis(SIZE))
    )
    checks.append(verify(
        "Odd-shape coverage and PNG-scale residual",
        float(np.max(np.abs(to_u8(reconstructed).astype(int) - to_u8(image)))),
        0.0,
    ))
    checks.append(verify(
        "Odd-shape preserved margins",
        float(max(np.max(np.abs(image[16:] - reconstructed[16:])),
                  np.max(np.abs(image[:, 24:] - reconstructed[:, 24:])))),
        0.0,
    ))
    return checks


def measure_preparation(image: RealArray, size: int, basis: RealArray,
                        metadata: Row) -> Row:
    """Return image metadata, block coverage and DCT reconstruction errors.

    Split image into blocks of the given size and use their cosine
    basis. Keep the supplied input metadata in the returned row.
    """
    blocks = split_blocks(image, size)
    coefficients = dct2(blocks, basis)
    result = restore_blocks(image, idct2(coefficients, basis))
    gray = to_u8(image)
    with io.BytesIO() as buffer:
        Image.fromarray(to_u8(result)).save(buffer, format="PNG")
        buffer.seek(0)
        with Image.open(buffer) as readback:
            gray_equal = np.array_equal(np.array(readback), gray)
    height, width = image.shape
    rows, cols = blocks.shape[:2]
    shifted = dct2(blocks - 128.0 / 255.0, basis) - coefficients
    dc_shift_expected = -size * 128 / 255
    ac_mask = ~((np.arange(size)[:, None] == 0) & (np.arange(size) == 0))
    dc_shift_max_error = float(
        np.max(np.abs(shifted[..., 0, 0] - dc_shift_expected))
    )
    ac_shift_max = float(np.max(np.abs(shifted[..., ac_mask])))
    roundtrip_error = float(np.max(np.abs(result - image)))
    verify("DCT host round trip", roundtrip_error, 1e-12)
    verify("JPEG-style gray level shift (DC)", dc_shift_max_error, 1e-12)
    verify("JPEG-style gray level shift (AC)", ac_shift_max, 1e-12)
    if not gray_equal:
        raise ArithmeticError(f"{metadata['image_id']}: PNG readback differs")
    return {
        **metadata,
        "height": height,
        "width": width,
        "normalized_min": float(image.min()),
        "normalized_max": float(image.max()),
        "normalized_mean": float(image.mean()),
        "normalized_std": float(image.std()),
        "block_size": size,
        "blocks": rows * cols,
        "coverage": rows * cols * size**2 / image.size,
        "bottom_residual_rows": height - rows * size,
        "right_residual_cols": width - cols * size,
        "roundtrip_max_abs": roundtrip_error,
        "png_pixels_equal": gray_equal,
        "dc_shift_expected": dc_shift_expected,
        "dc_shift_max_error": dc_shift_max_error,
        "ac_shift_max_abs": ac_shift_max,
    }


def compaction_rows(
    image_id: str, common: RealArray, size: int,
    cosine: RealArray, fourier: ComplexArray,
) -> list[Row]:
    """Return ranked AC energy rows for the common region of one host.

    Label rows with image_id and compare the cosine and Fourier
    bases on blocks of the same size within the shared region.
    """
    blocks = split_blocks(common, size)
    active = np.ptp(blocks, axis=(-1, -2)) > 0
    blocks = blocks[active]
    spatial_energy = float(np.sum(
        (blocks - blocks.mean(axis=(-1, -2), keepdims=True)) ** 2
    ))
    if spatial_energy == 0:
        return []
    ac_count = size**2 - 1
    transforms = (
        ("DCT", dct2(blocks, cosine).reshape(-1, size**2)[:, 1:]),
        ("DFT", dft_real_ac(dft2(blocks, fourier))),
    )
    rows = []
    for name, coefficients in transforms:
        ranked = np.sort(coefficients**2, axis=-1)[:, ::-1]
        total_energy = float(ranked.sum())
        verify(f"{image_id} {name} N={size} AC Parseval",
               abs(total_energy - spatial_energy) / spatial_energy, 1e-11)
        cumulative = np.concatenate(([0.0], np.cumsum(ranked.sum(axis=0))))
        for k, fraction in enumerate(cumulative / total_energy):
            rows.append({
                "image_id": image_id,
                "transform": name,
                "size": size,
                "roi_height": common.shape[0],
                "roi_width": common.shape[1],
                "active_blocks": blocks.shape[0],
                "k": k,
                "ac_count": ac_count,
                "retained_fraction": float(fraction),
            })
    return rows


def frequency_rows(
    image_id: str, coefficients: RealArray, active: NDArray[np.bool_],
) -> tuple[list[Row], list[Row]]:
    """Return mode and band energy rows from a host's DCT coefficients.

    The image ID labels each row. The active mask restricts AC energy to
    nonconstant blocks.
    """
    index = np.arange(SIZE)
    radius_sq = index[:, None] ** 2 + index**2
    masks = ((0 < radius_sq) & (radius_sq <= 4),
             (4 < radius_sq) & (radius_sq <= 25), radius_sq > 25)
    energy = np.sum(coefficients[active] ** 2, axis=0)
    energy[0, 0] = np.sum(coefficients[..., 0, 0] ** 2)
    total_ac = float(np.sum(energy[radius_sq > 0]))
    blocks = coefficients.shape[0] * coefficients.shape[1]
    band_names = np.full((SIZE, SIZE), "dc", dtype="<U4")
    bands, frequencies = [], []
    for mask, (name, pair, q8) in zip(masks, BAND_PAIRS):
        band_names[mask] = name
        band_energy = float(energy[mask].sum())
        pair_energy = float(sum(energy[u, v] for u, v in pair))
        q_sum = 0
        row: Row = {
            "image_id": image_id, "band": name,
            "mode_count": int(mask.sum()),
            "band_fraction": band_energy / total_ac if total_ac else "",
            "pair_fraction": pair_energy / total_ac if total_ac else "",
            "mean_per_mode": (band_energy / total_ac / mask.sum()
                              if total_ac else ""),
            "pair_u_a": pair[0][0], "pair_v_a": pair[0][1],
            "pair_u_b": pair[1][0], "pair_v_b": pair[1][1],
            "q8_a": q8[0], "q8_b": q8[1],
            "gap_bound_norm": sum(q8) / 510,
            "blocks": blocks, "active_blocks": int(active.sum()),
        }
        for key, (u, v), step in zip(("a", "b"), pair, q8):
            small = int(np.count_nonzero(
                np.abs(coefficients[..., u, v]) < step / 510
            ))
            q_sum += small
            row[f"below_half_q_count_{key}"] = small
        row["near_zero_proxy"] = q_sum / (2 * blocks)
        bands.append(row)
    for u, v in np.ndindex(SIZE, SIZE):
        freq_fraction = (float(energy[u, v]) / total_ac
                         if total_ac and (u, v) != (0, 0) else "")
        frequencies.append({
            "image_id": image_id, "u": u, "v": v,
            "band": str(band_names[u, v]),
            "sum_sq": float(energy[u, v]), "image_ac_total": total_ac,
            "fraction": freq_fraction,
        })
    return frequencies, bands


def select_examples(image_id: str, blocks: RealArray,
                    coefficients: RealArray) -> tuple[Example, Example]:
    """Return P10/P90 blocks and their DCTs, labelled by host ID."""
    positions = np.argsort(blocks.std(axis=(-1, -2)).ravel(), kind="stable")
    result = []
    for percentile in (0.10, 0.90):
        index = int(positions[round(percentile * (positions.size - 1))])
        row, col = divmod(index, blocks.shape[1])
        result.append(Example(image_id, row * SIZE, col * SIZE,
                              blocks[row, col], coefficients[row, col]))
    return result[0], result[1]


def write_csv(path: Path, rows: list[Row]) -> None:
    """Write rows with their header to the CSV path and return None."""
    if not rows:
        raise ValueError(f"Cannot write an empty measurements file: {path}")
    with path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(input_dir: Path, output_dir: Path, source: str) -> None:
    """Measure PNGs from input_dir in source mode and return None.

    Write the CSV tables, TeX macros and figures to output_dir.
    """
    paths = sorted(
        (path for path in input_dir.rglob("*")
         if path.is_file() and path.suffix.lower() == ".png"),
        key=lambda path: path.stem.casefold(),
    )
    if not paths:
        raise ValueError(f"No PNG files found in {input_dir}")
    if len({path.stem.casefold() for path in paths}) != len(paths):
        raise ValueError("Host filenames must be unique across subdirectories")
    if source == "public-rgb" and {path.stem for path in paths} != {
        f"kodim{i:02}" for i in range(1, 25)
    }:
        raise ValueError("RGB input requires kodim01.png–kodim24.png")
    checks = self_checks()
    cosine = {size: dct_basis(size) for size in SIZES}
    fourier = {size: dft_basis(size) for size in SIZES}
    hosts, compaction, frequencies, bands = [], [], [], []
    examples = None
    multiple = max(SIZES)
    for ordinal, path in enumerate(paths, 1):
        image, metadata = read_host(path, source)
        if min(image.shape) < multiple:
            raise ValueError(
                f"{path.name}: both dimensions must be >= {multiple}"
            )
        common_height, common_width = (
            length // multiple * multiple for length in image.shape
        )
        common = image[:common_height, :common_width]
        for size in SIZES:
            host = measure_preparation(image, size, cosine[size], metadata)
            hosts.append(host)
            compaction.extend(compaction_rows(
                path.stem, common, size, cosine[size], fourier[size]
            ))
        blocks = split_blocks(image, SIZE)
        coefficients = dct2(blocks, cosine[SIZE])
        active = np.ptp(blocks, axis=(-1, -2)) > 0
        freq, band = frequency_rows(path.stem, coefficients, active)
        frequencies.extend(freq)
        for row in band:
            row["partition"] = (
                "development" if ordinal in DEV_ORDINALS else "held_out"
            )
        bands.extend(band)
        if examples is None:
            examples = select_examples(path.stem, blocks, coefficients)
        print(f"{path.name}: {image.shape[0]} x {image.shape[1]}, "
              f"{blocks.shape[0] * blocks.shape[1]} complete 8x8 blocks")
    if source == "public-rgb":
        samples = sum(int(r["height"]) * int(r["width"]) for r in hosts
                      if r["block_size"] == SIZE)
        print(f"Independent RGB conversion matched {samples:,} gray samples.")
    assert examples is not None
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (("hosts", hosts), ("frequency", frequencies),
                       ("bands", bands), ("compaction", compaction),
                       ("checks", checks)):
        filename = "hosts.csv" if name == "hosts" else f"transform_{name}.csv"
        write_csv(output_dir / filename, rows)
    write_csv(output_dir / "transform_examples.csv", [
        {"image_id": example.image_id, "row": example.row, "col": example.col,
         "std": float(example.block.std()),
         "dc_fraction": float(example.coefficients[0, 0] ** 2 /
                              np.sum(example.coefficients ** 2))
         if np.any(example.coefficients) else "",
         "top4_total_fraction": float(np.sort(
             example.coefficients.ravel()**2
         )[-4:].sum() / np.sum(example.coefficients ** 2))
         if np.any(example.coefficients) else "",
         "top4_ac_fraction": float(np.sort(
             example.coefficients.ravel()[1:]**2
         )[-4:].sum() / np.sum(example.coefficients.ravel()[1:] ** 2))
         if np.ptp(example.block) else ""}
        for example in examples
    ])
    write_csv(output_dir / "transform_versions.csv", [
        {"package": "Python", "version": platform.python_version()},
        {"package": "NumPy", "version": np.__version__},
        {"package": "Pillow", "version": pillow_version},
        {"package": "Matplotlib", "version": matplotlib.__version__},
    ])
    render_results(output_dir, source, hosts, frequencies, bands,
                   compaction, examples)
    print(f"transform complete: {len(paths)} hosts, {len(checks)} numerical checks")


def main() -> None:
    """Run checks or process hosts from CLI arguments and return None."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("result"))
    parser.add_argument(
        "--source", choices=("public-rgb", "grayscale"), default="public-rgb",
        help="Use public-rgb for the Kodak RGB files "
             "(default). Use grayscale for preconverted PNGs.",
    )
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        print(f"{len(self_checks())} numerical checks passed")
        return
    if args.input_dir is None:
        parser.error("--input-dir is required unless --self-test is used")
    run(args.input_dir, args.output_dir, args.source)


if __name__ == "__main__":
    main()
