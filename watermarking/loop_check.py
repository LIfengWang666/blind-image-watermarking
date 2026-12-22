"""Compare explicit block loops with the payload pilot on the Kodak hosts."""

import argparse
import csv
from itertools import product
from pathlib import Path

import numpy as np

from watermarking.hosts import read_host, write_csv
from watermarking.host_plots import Row
from watermarking.embedding import read_manifest
from watermarking.transforms import RealArray, dct2, dct_basis, idct2, split_blocks
from watermarking.watermark import Bits, Decoder, G_H, H_C, LayoutKey, SCORE_ZERO_ATOL
from watermarking.watermark import Settings, decode_bits, embed_coefficients
from watermarking.watermark import encode_bits, make_layout, make_layout_key
from watermarking.watermark import png_roundtrip, reconstruct_marked, root_seed
from watermarking.watermark import stream_rng

SIZE = 8
ATOL = 1e-12


def check_hamming() -> int:
    """Check clean and single-error Hamming words. Return the case count."""
    # Each of the 16 messages has eight test cases.
    settings = Settings(4, True)
    if np.any((G_H @ H_C.T) % 2):
        raise ArithmeticError("Hamming parity check failed")
    cases = 0
    for bits in product((0, 1), repeat=4):
        message = np.array(bits, dtype=np.int64)
        word = encode_bits(message, settings)
        for position in range(-1, 7):
            received = word.copy()
            if position >= 0:
                received[position] ^= 1
            recovered = decode_bits(received, settings)
            if not np.array_equal(recovered, message):
                raise ArithmeticError(f"Failed {bits} at bit {position}")
            cases += 1
    return cases


def extract_coeffs(image: RealArray, basis: RealArray) -> RealArray:
    """Return the two DCT carriers per image block using the given basis."""
    # Row-major positions 19 and 26 are (2,3), (3,2).
    height, width = image.shape
    out = []
    for i in range(0, height - height % SIZE, SIZE):
        for j in range(0, width - width % SIZE, SIZE):
            block = image[i:i + SIZE, j:j + SIZE]
            coeffs = basis @ block @ basis.T
            out.append(coeffs.ravel()[[19, 26]])
    return np.asarray(out)


def gap_template() -> RealArray:
    """Return the 8x8 difference of the two unit cosine basis images."""
    # Both indices are nonzero.
    m = np.arange(SIZE)
    a = np.sqrt(2 / SIZE) * np.cos((2 * m + 1) * 2 * np.pi / (2 * SIZE))
    b = np.sqrt(2 / SIZE) * np.cos((2 * m + 1) * 3 * np.pi / (2 * SIZE))
    return np.outer(a, b) - np.outer(b, a)


def max_error(actual: RealArray, expected: RealArray) -> float:
    """Check actual against expected and return the maximum absolute error."""
    if actual.shape != expected.shape:
        raise ValueError("The two calculations have different shapes")
    if not np.allclose(actual, expected, atol=ATOL, rtol=0):
        raise ArithmeticError(f"Absolute error exceeds {ATOL}")
    return float(np.max(np.abs(actual - expected)))


def detect(image: RealArray, key: LayoutKey, settings: Settings) -> RealArray:
    """Return blind slot scores from image pixels, key and pilot settings."""
    # Independently group the received pixel projections by coded position.
    template = gap_template()
    height, width = image.shape
    period = settings.period
    evidence: list[list[float]] = [[] for _ in range(settings.coded_length)]
    for i in range(0, height - height % SIZE, SIZE):
        for j in range(0, width - width % SIZE, SIZE):
            row, col = i // SIZE, j // SIZE
            t = period * (row % period) + col % period
            slot = key.permutation[t] % settings.coded_length
            block = image[i:i + SIZE, j:j + SIZE]
            gap = np.sum(block * template)
            evidence[slot].append(float(key.polarity[t] * gap))
    if not all(evidence):
        raise ValueError("Expected a complete, uncropped pilot image")
    return np.array([np.mean(values) for values in evidence])


def check_host(
    host: RealArray, payload: Bits, key: LayoutKey, settings: Settings,
    tau8: int,
) -> Row:
    """Return transform errors and clean BER for a keyed pilot embedding.

    Use the host pixels, payload, layout key and codec settings to
    embed at margin tau8 in 8-bit DCT units. Neither blind reader
    receives the original host, coded bits or payload.
    """
    # 1. Compare the explicit block loop with the batched NumPy transform.
    basis = dct_basis(SIZE)
    loop = extract_coeffs(host, basis)
    blocks = split_blocks(host, SIZE)
    coeffs = dct2(blocks, basis)
    pair = coeffs[..., [2, 3], [3, 2]].reshape(-1, 2)
    pair_error = max_error(pair, loop)
    rec_error = max_error(idct2(coeffs, basis), blocks)

    # 2. Independently project the pixels onto the difference template.
    direct_gap = np.sum(blocks * gap_template(), axis=(-2, -1))
    gap_error = max_error(direct_gap.ravel(), loop[:, 0] - loop[:, 1])

    # 3. Embed and store an actual 8-bit PNG at the payload pilot margin.
    coded = encode_bits(payload, settings)
    layout = make_layout(blocks.shape[:2], settings, key)
    marked, _, _ = embed_coefficients(
        coeffs, coded, layout, settings.pair, tau8 / 255,
    )
    watermarked = reconstruct_marked(host, marked, basis)
    received = png_roundtrip(watermarked) / 255.0

    # 4. Extract only from the received image with the fixed settings and key.
    scores = detect(received, key, settings)
    decisions = (scores >= -SCORE_ZERO_ATOL).astype(np.int64)
    reading = Decoder(settings).extract_bits(received, key)
    score_error = max_error(reading.score, scores)
    if not np.array_equal(decisions, reading.coded):
        raise ArithmeticError("The two blind readers disagree on a slot")

    # 5. Compare against the known bits only after blind extraction.
    raw_errors = int(np.count_nonzero(decisions != coded))
    final_errors = int(np.count_nonzero(reading.payload != payload))
    return {
        "blocks": len(loop),
        "max_pair_diff": pair_error,
        "max_projection_diff": gap_error,
        "max_rec_diff": rec_error,
        "max_score_diff": score_error,
        "raw_errors": raw_errors,
        "coded_bits": coded.size,
        "raw_ber": raw_errors / coded.size,
        "final_errors": final_errors,
        "payload_bits": payload.size,
        "final_ber": final_errors / payload.size,
    }


def run(input_dir: Path, source: str, seed_label: str, results: Path) -> None:
    """Check input_dir in source mode with seed_label and return None.

    Read the transform manifest and selected pilot settings from results.
    Write one comparison row per host to that same directory.
    """
    hashes = read_manifest(results / "hosts.csv")
    paths = sorted(p for p in input_dir.rglob("*")
                   if p.is_file() and p.suffix.lower() == ".png")
    if sorted(p.stem for p in paths) != sorted(hashes):
        raise ValueError("Use the 24 Kodak PNGs listed in hosts.csv")
    with (results / "pilot_selected.csv").open(encoding="utf-8", newline="") as f:
        pilot = next(row for row in csv.DictReader(f)
                     if row["partition"] == "development")
    k = int(pilot["payload_bits"])
    settings = Settings(k, pilot["codec"] == "hamming74")
    tau8 = int(pilot["tau8"])
    root = root_seed(seed_label)
    message = stream_rng(root, 0).integers(0, 2, 128, dtype=np.int64)
    payload = message[:settings.payload_length]
    key = make_layout_key(settings.period, stream_rng(root, 1))

    cases = check_hamming()
    print(f"Hamming cases passed: {cases}")
    rows: list[Row] = []
    for path in paths:
        host, metadata = read_host(path, source)
        if metadata["gray_sha256"] != hashes[path.stem]:
            raise ValueError(f"{path.name} differs from the transform manifest")
        values = check_host(host, payload, key, settings, tau8)
        rows.append({
            "image_id": path.stem,
            "config_id": pilot["config_id"],
            "tau8": tau8,
            "hamming_suite_cases": cases,
            **values,
        })
    write_csv(results / "loop_check.csv", rows)
    print(f"Checked {sum(int(r['blocks']) for r in rows):,} blocks.")
    for field in ("max_pair_diff", "max_projection_diff", "max_rec_diff",
                  "max_score_diff", "raw_ber", "final_ber"):
        print(f"{field}: {max(float(r[field]) for r in rows):.3e}")


def main() -> None:
    """Read the command-line options, run the loop checks and return None."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--source", choices=("public-rgb", "grayscale"),
                        required=True)
    parser.add_argument("--seed", default="reference")
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    run(args.input_dir, args.source, args.seed, args.results)


if __name__ == "__main__":
    main()
