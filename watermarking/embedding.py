"""Measure candidate payloads and embedding margins on the verified hosts."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import partial
from itertools import product
from pathlib import Path
import platform

from PIL import __version__ as pillow_version, features
import matplotlib
import numpy as np
import scipy

from watermarking.hosts import DEV_ORDINALS, read_host, self_checks as transform_checks
from watermarking.hosts import write_csv
from watermarking.host_plots import Row
from watermarking.transforms import RealArray, dct2, dct_basis, split_blocks
from watermarking.watermark import Bits, Decoder, G_H, H_C, Layout, LayoutKey, Reading
from watermarking.watermark import SCORE_ZERO_ATOL, Settings, SsimReference
from watermarking.watermark import awgn_roundtrip, decode_bits, embed_coefficients
from watermarking.watermark import encode_bits, jpeg_roundtrip, make_layout
from watermarking.watermark import make_layout_key, mode_difference, mse, png_roundtrip
from watermarking.watermark import psnr, reconstruct_marked, root_seed
from watermarking.watermark import rounding_gap_bound, stream_rng

LENGTHS = (32, 64, 128)
MARGINS_8 = (2, 4, 8, 16, 24, 32, 48, 64)
CHANNELS = ("clean", "noise4", "jpeg75", "jpeg50", "jpeg25")
TARGETS = ("noise4", "jpeg75")
TRIALS = 3
PSNR_TARGET = 40.0
BER_TARGET = 0.01


def check(name: str, error: float, tolerance: float = 0.0) -> Row:
    """Return a named error record or raise if the error exceeds tolerance."""
    if not np.isfinite(error) or error > tolerance:
        raise ArithmeticError(f"{name}: {error:g} > {tolerance:g}")
    return {"check": name, "error": error, "tolerance": tolerance,
            "passed": True}


def self_checks() -> list[Row]:
    """Return residuals for codec, embedding, decoder and fidelity tests."""
    rows = [check("Hamming GH^T modulo 2",
                  float(np.max(np.abs((G_H @ H_C.T) % 2))))]
    messages = np.array(list(product((0, 1), repeat=4)), dtype=np.int64)
    hamming = Settings(4, True)
    words = (messages @ G_H) % 2
    weight = np.count_nonzero(words[1:], axis=1)
    rows.append(check("Hamming minimum distance", abs(int(weight.min()) - 3)))
    failures = 0
    for m, c in zip(messages, words):
        for bit in range(-1, 7):
            received = c.copy()
            if bit >= 0:
                received[bit] ^= 1
            failures += int(not np.array_equal(decode_bits(received, hamming),
                                               m))
    rows.append(check("Hamming exhaustive 128 zero/single-error cases",
                      failures))
    payload = np.array([1, 0, 1, 1, 0], dtype=np.int64)
    padded = Settings(len(payload), True)
    decoded = decode_bits(encode_bits(payload, padded), padded)
    rows.append(check("Hamming tail padding removal",
                      float(np.count_nonzero(decoded != payload))))
    pair = Settings(1, False).pair
    grid = np.zeros((1, 1, 8, 8), dtype=float)
    grid[..., 0, 0] = 4.0
    grid[..., 2, 3], grid[..., 3, 2] = 0.02, 0.05
    basis = dct_basis(8)
    marked, gamma, _ = embed_coefficients(
        grid, np.array([0]), Layout(np.array([[0]]), np.array([[-1]])),
        pair, 0.08,
    )
    rows.append(check("Hand pair test, gamma and output difference",
                      max(abs(gamma.item() - 0.055),
                          abs(mode_difference(marked, pair).item() - 0.08)),
                      1e-13))
    expected = grid.copy()
    expected[..., 2, 3], expected[..., 3, 2] = 0.075, -0.005
    rows.append(check("Hand pair test, all 64 coefficient values",
                      float(np.max(abs(marked - expected))), 1e-13))
    marked_again, update, _ = embed_coefficients(
        marked, np.array([0]), Layout(np.array([[0]]), np.array([[-1]])),
        pair, 0.08,
    )
    rows.append(check("Blocks at their target margin keep their modes",
                      float(max(update.item(),
                                np.max(abs(marked_again - marked)))), 1e-13))
    unmarked = reconstruct_marked(np.zeros((8, 8)), grid, basis)
    pixels = reconstruct_marked(np.zeros((8, 8)), marked, basis)
    rows.append(check("Hand pair test, inverse energy",
                      abs(mse(unmarked, pixels) - 0.00009453125), 1e-13))
    rows.append(check("Hand pair test, forward after inverse",
                      float(np.max(abs(dct2(pixels, basis) - marked))),
                      1e-13))
    saturated = np.full((24, 24), 128 / 255)
    uniform = saturated + 4 / 255
    checker = saturated + ((np.indices(saturated.shape).sum(axis=0) % 2) * 2
                           - 1) * 4 / 255
    ssim = SsimReference.prepare(saturated)
    rows.append(check("Matched-PSNR example, normalized MSE",
                      abs(mse(saturated, uniform) - mse(saturated, checker)),
                      1e-13))
    identity_error = abs(ssim.compare(saturated) - 1)
    rows.append(check("SSIM identity", identity_error, 1e-13))
    rows.append(check("SSIM separates equal-PSNR patterns",
                      float(ssim.compare(uniform) <= ssim.compare(checker))))
    rows.append(check("PNG identity",
                      float(np.any(png_roundtrip(saturated) != 128))))
    tiled = LayoutKey(np.arange(256), np.ones(256, dtype=np.int64))
    settings = Settings(64, True)
    large = make_layout((32, 40), settings, tiled)
    small = make_layout((19, 21), settings, tiled)
    rows.append(check("Top-left crop preserves mapped coordinates",
                      float(np.any(large.index[:19, :21] != small.index))))
    empty = Decoder(settings).extract_bits(np.zeros((3, 7)), tiled)
    rows.append(check("Missing code slots remain explicit zero-vote slots",
                      float(np.any(empty.votes) or np.any(empty.coded))))
    example_message = np.array([1, 1, 0, 0], dtype=np.int64)
    example_word = encode_bits(example_message, hamming)
    rows.append(check(
        "Hamming data-first reference word 1100011",
        float(np.any(example_word != np.array([1, 1, 0, 0, 0, 1, 1]))),
    ))
    example_word[2] ^= 1
    syndrome = (example_word @ H_C.T) % 2
    rows.append(check("Hamming index-2 syndrome 011", float(np.any(
        syndrome != np.array([0, 1, 1])
    ))))
    # A sign-sensitive test through the real 8-bit path on an odd host.
    host = np.full((19, 21), 128 / 255)
    b = np.array([0, 1], dtype=np.int64)
    decoder = Decoder(Settings(b.size, False))
    blocks = split_blocks(host, decoder.settings.size)
    signs = LayoutKey(tiled.permutation, -tiled.polarity)
    layout = make_layout(blocks.shape[:2], decoder.settings, signs)
    embedded, _, _ = embed_coefficients(
        dct2(blocks, basis), b, layout, pair, 16 / 255,
    )
    image = png_roundtrip(reconstruct_marked(host, embedded, basis))
    detected = decoder.extract_bits(image / 255, signs)
    rows.append(check("Real PNG blind recovery of both bit values",
                      float(np.count_nonzero(detected.payload != b))))
    rows.append(check("Embedding preserves incomplete border strips",
                      float(np.count_nonzero(image[16:, :] != 128)
                            + np.count_nonzero(image[:16, 16:] != 128))))
    rows.append(check("Pair rounding bound in normalized coefficient units",
                      abs(rounding_gap_bound(basis, pair)
                          - 0.017067776523488), 1e-12))
    return rows


def read_manifest(path: Path) -> dict[str, str]:
    """Return 8x8 host hashes from the transform manifest path by image ID."""
    with path.open(encoding="utf-8", newline="") as stream:
        entries = [r for r in csv.DictReader(stream) if r["block_size"] == "8"]
    hashes = {r["image_id"]: r["gray_sha256"] for r in entries}
    if len(entries) != 24 or len(hashes) != len(entries):
        raise ValueError("pilot expects the 24 unique hosts from transform")
    return hashes


def config_row(settings: Settings, strength8: int, image: str,
               partition: str) -> Row:
    """Return join fields for host, partition, settings and 8-bit margin."""
    k, j = settings.payload_length, settings.coded_length
    mode = "hamming74" if settings.hamming else "repeat"
    return {
        "image_id": image, "partition": partition,
        "config_id": f"k{k}_{mode}_t{strength8}",
        "payload_bits": k, "coded_bits": j, "codec": mode,
        "tau8": strength8, "tau": strength8 / 255,
    }


def trial_row(base: Row, name: str, trial: int, reading: Reading,
              coded: Bits, payload: Bits, rng_tag: str = "") -> Row:
    """Return coded and payload error counts for a labelled decoder reading.

    The base fields, channel name, trial index and optional RNG tag
    identify the row. Coded and payload bits supply the two reference
    streams.
    """
    # Raw errors refer to slots after combining, before Hamming decoding.
    errors = reading.coded != coded
    counts = (0, 0, 0)
    if base["codec"] == "hamming74":
        word_errors = errors.reshape(-1, 7).sum(axis=1)
        counts = tuple(int(np.count_nonzero(p)) for p in
                       (word_errors == 0, word_errors == 1, word_errors >= 2))
    return {
        **base, "channel": name, "trial": trial, "rng_tag": rng_tag,
        "raw_errors": int(np.count_nonzero(errors)),
        "raw_denominator": coded.size,
        "final_errors": int(np.count_nonzero(reading.payload != payload)),
        "final_denominator": payload.size,
        "zero_votes": int(np.count_nonzero(reading.votes == 0)),
        "min_votes": int(reading.votes.min()),
        "median_votes": float(np.median(reading.votes)),
        "max_votes": int(reading.votes.max()),
        "codewords_0": counts[0], "codewords_1": counts[1],
        "codewords_ge2": counts[2],
    }


def measure_config(
    host: RealArray, reference: SsimReference, coefficients: RealArray,
    decoder: Decoder, layout: Layout, key: LayoutKey, payload: Bits,
    base: Row, noise_fields: list[RealArray], image_index: int,
) -> tuple[Row, list[Row]]:
    """Return a fidelity row and channel trials for one keyed embedding.

    The host, reference SSIM moments and coefficients describe the
    input. The decoder, layout and key embed and recover the payload at
    the strength in the base row. The image index labels the paired
    noise fields.
    """
    settings = decoder.settings
    coded = encode_bits(payload, settings)
    threshold = float(base["tau"])
    marked, gamma, signs = embed_coefficients(
        coefficients, coded, layout, settings.pair, threshold,
    )
    pair = settings.pair
    previous_gap = signs * mode_difference(coefficients, pair)
    signed_float = signs * mode_difference(marked, pair)
    margin_error = float(np.max(abs(signed_float
                                    - np.maximum(threshold, previous_gap))))
    check("coefficient margin", margin_error, 1e-13)
    predicted_mse = float(2 * np.sum(gamma**2) / host.size)
    y_float = reconstruct_marked(host, marked, decoder.basis)
    measured_mse = mse(host, y_float)
    energy_error = abs(measured_mse - predicted_mse)
    check("Parseval predicted image error", energy_error, 1e-14)
    y_u8 = png_roundtrip(y_float)
    y = y_u8.astype(float) / 255
    clean = decoder.extract_bits(y, key)
    if np.any(clean.votes == 0):
        raise ArithmeticError("Complete host lacks a coded slot")
    stored_gap = signs * clean.block_gap
    clipped_pixels = np.clip(y_float, 0, 1)
    clipped_coefficients = dct2(
        split_blocks(clipped_pixels, settings.size), decoder.basis,
    )
    clipped_gap = signs * mode_difference(clipped_coefficients, pair)
    # The bound applies to rounding relative to the clipped image.
    rounding_change = float(np.max(abs(stored_gap - clipped_gap)))
    rounding_bound = rounding_gap_bound(decoder.basis, pair)
    check("8-bit rounding gap above its bound",
          max(0.0, rounding_change - rounding_bound), 1e-13)
    clipped = abs(y_float - clipped_pixels) > 1e-12
    stored_mse = mse(host, y)
    fidelity: Row = {
        **base, "blocks": gamma.size,
        "payload_bpp": payload.size / host.size,
        # A zero-margin update on a zero host gap can be round-off alone.
        "changed_blocks": int(np.count_nonzero(gamma > SCORE_ZERO_ATOL)),
        "clip_count": int(np.count_nonzero(clipped)),
        "gamma_max": float(gamma.max()),
        "gamma_median": float(np.median(gamma)),
        "signed_gap_before_median": float(np.median(previous_gap)),
        "min_float_margin": float(signed_float.min()),
        "min_png_margin": float(stored_gap.min()),
        "clip_negative": int(np.count_nonzero(clipped_gap < -SCORE_ZERO_ATOL)),
        "clip_tie": int(np.count_nonzero(abs(clipped_gap) <= SCORE_ZERO_ATOL)),
        "png_negative": int(np.count_nonzero(stored_gap < -SCORE_ZERO_ATOL)),
        "png_tie": int(np.count_nonzero(abs(stored_gap) <= SCORE_ZERO_ATOL)),
        "png_positive": int(np.count_nonzero(stored_gap > SCORE_ZERO_ATOL)),
        "max_rounding_gap_change": rounding_change,
        "rounding_gap_bound": rounding_bound,
        "max_margin_residual": margin_error,
        "mse_float_predicted": predicted_mse,
        "mse_float_measured": measured_mse,
        "parseval_residual": energy_error,
        "mse_png": stored_mse, "psnr_db": psnr(stored_mse),
        "ssim": reference.compare(y),
    }
    trials = [trial_row(base, "clean", 0, clean, coded, payload)]
    for trial, field in enumerate(noise_fields):
        noise = decoder.extract_bits(awgn_roundtrip(y, field, 4) / 255, key)
        trials.append(trial_row(base, "noise4", trial, noise, coded, payload,
                                f"2:{image_index}:{trial}"))
    for quality in (75, 50, 25):
        jpeg = decoder.extract_bits(jpeg_roundtrip(y_u8, quality) / 255, key)
        trials.append(trial_row(base, f"jpeg{quality}", 0, jpeg, coded,
                                payload))
    return fidelity, trials


def summaries(fidelity: list[Row], trials: list[Row]) -> list[Row]:
    """Return image-weighted BER and quality rows from fidelity and trials."""
    quality: dict[tuple[str, str], list[Row]] = defaultdict(list)
    records: dict[tuple[str, str, str, str], list[Row]] = defaultdict(list)
    for row in fidelity:
        quality[str(row["partition"]), str(row["config_id"])].append(row)
    for row in trials:
        group = str(row["partition"]), str(row["config_id"])
        key = group + (str(row["channel"]), str(row["image_id"]))
        records[key].append(row)
    result = []
    for group, host_rows in quality.items():
        names = [str(r["image_id"]) for r in host_rows]
        scores = [float(r["psnr_db"]) for r in host_rows]
        first = host_rows[0]
        row: Row = {
            "partition": group[0], "config_id": group[1],
            "payload_bits": first["payload_bits"], "codec": first["codec"],
            "coded_bits": first["coded_bits"], "tau8": first["tau8"],
            "hosts": len(names), "min_psnr_db": min(scores),
            "median_psnr_db": float(np.median(scores)),
            "median_ssim": float(np.median([r["ssim"] for r in host_rows])),
        }
        for channel in CHANNELS:
            images = [records[group + (channel, name)] for name in names]
            for level in ("raw", "final"):
                errors = f"{level}_errors"
                denom = f"{level}_denominator"
                rate = np.mean([np.mean([
                    int(t[errors]) / int(t[denom]) for t in runs
                ]) for runs in images])
                row[f"{channel}_{level}_ber"] = float(rate)
                row[f"{channel}_{level}_errors"] = sum(
                    int(t[errors]) for runs in images for t in runs
                )
        clean = [records[group + ("clean", name)][0] for name in names]
        row["min_votes"] = min(int(t["min_votes"]) for t in clean)
        row["median_votes"] = float(np.median([t["median_votes"]
                                               for t in clean]))
        row["max_votes"] = max(int(t["max_votes"]) for t in clean)
        row["worst_probe_ber"] = max(float(row[f"{c}_final_ber"])
                                     for c in TARGETS)
        clean_ok = not row["clean_final_errors"]
        row["meets_target"] = bool(clean_ok and
                                   row["median_psnr_db"] >= PSNR_TARGET and
                                   row["worst_probe_ber"] <= BER_TARGET)
        result.append(row)
    return result


def choose_config(rows: list[Row]) -> Row:
    """Return the development configuration selected from summary rows."""
    dev = [r for r in rows if r["partition"] == "development"]
    feasible = [r for r in dev if r["meets_target"]]
    if feasible:
        return min(feasible, key=selection_order)
    return min(dev, key=fallback_order)


def selection_order(row: Row) -> tuple[int, int, float, bool]:
    """Return the capacity, margin, BER and codec rank of a feasible row."""
    return (-int(row["payload_bits"]), int(row["tau8"]),
            float(row["worst_probe_ber"]), row["codec"] != "repeat")


def fallback_order(row: Row) -> tuple[bool, bool, float, int, int, bool]:
    """Return the fallback rank for a development configuration row."""
    return (bool(row["clean_final_errors"]),
            row["median_psnr_db"] < PSNR_TARGET,
            float(row["worst_probe_ber"]), -int(row["payload_bits"]),
            int(row["tau8"]), row["codec"] != "repeat")


def add_controls(
    files: list[Path], source: str, root: int, chosen: Row, message: Bits,
    key: LayoutKey,
) -> tuple[list[Row], tuple[RealArray, RealArray, str]]:
    """Return control trials, a host, its marked image and the image ID.

    Read files in the supplied source mode. Embed the message with
    the chosen configuration and key. Derive the wrong key from root.
    The example pair comes from the host nearest the median PSNR.
    """
    k = int(chosen["payload_bits"])
    tau8 = int(chosen["tau8"])
    settings = Settings(k, chosen["codec"] == "hamming74")
    decoder = Decoder(settings)
    payload = message[:k]
    coded = encode_bits(payload, settings)
    wrong = make_layout_key(settings.period, stream_rng(root, 3))
    rows = []
    samples = []
    for idx, path in enumerate(files, 1):
        host, _ = read_host(path, source)
        coefficients = dct2(split_blocks(host, settings.size), decoder.basis)
        layout = make_layout(coefficients.shape[:2], settings, key)
        marked, _, _ = embed_coefficients(
            coefficients, coded, layout, settings.pair, tau8 / 255,
        )
        pixels = reconstruct_marked(host, marked, decoder.basis)
        y = png_roundtrip(pixels) / 255
        partition = "development" if idx in DEV_ORDINALS else "held_out"
        base = config_row(settings, tau8, path.stem, partition)
        for condition, img, actual_key, tag in (
            ("wrong_key", y, wrong, "3"), ("no_watermark", host, key, "")
        ):
            read = decoder.extract_bits(img, actual_key)
            rows.append(trial_row(base, condition, 0, read, coded, payload,
                                  tag))
        if partition == "held_out":
            samples.append((psnr(mse(host, y)), host, y, path.stem))
    middle = float(np.median([v[0] for v in samples]))
    _, host, marked, name = min(samples, key=lambda v: (abs(v[0] - middle),
                                                        v[3]))
    return rows, (host, marked, name)


def measure_host(
    item: tuple[int, Path], *, source: str, hashes: dict[str, str],
    root: int, message: Bits, key: LayoutKey, basis: RealArray,
) -> tuple[list[Row], list[Row], list[Row], list[Row]]:
    """Return pilot and lower-margin fidelity and trials for one host.

    The item gives the sorted host index and PNG path. Read it in
    source mode and verify its pixels against the transform hashes. The root
    seed and host index determine the noise fields. Every configuration
    uses the supplied message prefix, layout key and DCT basis.
    """
    idx, path = item
    fidelity: list[Row] = []
    trials: list[Row] = []
    lower_fidelity: list[Row] = []
    lower_trials: list[Row] = []
    host, data = read_host(path, source)
    if data["gray_sha256"] != hashes[path.stem]:
        raise ValueError(f"{path.name} differs from the transform grayscale hash")
    coefficients = dct2(split_blocks(host, 8), basis)
    ssim = SsimReference.prepare(host)
    noise_fields = [stream_rng(root, 2, idx, r).standard_normal(host.shape)
                    for r in range(TRIALS)]
    partition = "development" if idx in DEV_ORDINALS else "held_out"
    for length, hamming in product(LENGTHS, (False, True)):
        settings = Settings(length, hamming)
        decoder = Decoder(settings)
        layout = make_layout(coefficients.shape[:2], settings, key)
        levels = MARGINS_8
        if length == 128 and not hamming:
            # This audit probe sits outside the selection grid.
            levels = (0, 1) + levels
        for tau8 in levels:
            base = config_row(settings, tau8, path.stem, partition)
            measured, attempts = measure_config(
                host, ssim, coefficients, decoder, layout, key,
                message[:length], base, noise_fields, idx,
            )
            if tau8 < MARGINS_8[0]:
                lower_fidelity.append(measured)
                lower_trials.extend(attempts)
            else:
                fidelity.append(measured)
                trials.extend(attempts)
    print(f"{idx}/{len(hashes)} {path.stem}: pilot sweep complete", flush=True)
    return fidelity, trials, lower_fidelity, lower_trials


def run(input_dir: Path, manifest: Path, source: str,
        seed_label: str, output_dir: Path, workers: int = 1) -> None:
    """Write seeded pilot results for hosts and return None.

    Read input_dir in source mode and verify the manifest. Derive all
    random streams from seed_label. Use up to workers processes and
    write the ordered measurements and plots to output_dir.
    """
    from watermarking.embedding_plots import render_results

    hashes = read_manifest(manifest)
    paths = sorted((p for p in input_dir.rglob("*")
                    if p.is_file() and p.suffix.lower() == ".png"),
                   key=lambda path: path.stem)
    if len(paths) != len(hashes) or {p.stem for p in paths} != set(hashes):
        raise ValueError("pilot filenames must match the complete transform manifest")
    checks = transform_checks() + self_checks()
    root = root_seed(seed_label)
    message = stream_rng(root, 0).integers(0, 2, max(LENGTHS), dtype=np.int64)
    key = make_layout_key(Settings(64, False).period, stream_rng(root, 1))
    basis = dct_basis(8)
    measure = partial(
        measure_host, source=source, hashes=hashes, root=root,
        message=message, key=key, basis=basis,
    )
    items = list(enumerate(paths, 1))
    if workers == 1:
        blocks = list(map(measure, items))
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(items))) as pool:
            blocks = list(pool.map(measure, items))
    fidelity: list[Row] = []
    trials: list[Row] = []
    lower_fidelity: list[Row] = []
    lower_trials: list[Row] = []
    for data, attempts, lower_data, lower_attempts in blocks:
        fidelity.extend(data)
        trials.extend(attempts)
        lower_fidelity.extend(lower_data)
        lower_trials.extend(lower_attempts)
    summary = summaries(fidelity, trials)
    chosen = choose_config(summary)
    lower_summary = summaries(lower_fidelity, lower_trials)
    controls, pictures = add_controls(
        paths, source, root, chosen, message, key,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "pilot_fidelity.csv", fidelity)
    write_csv(output_dir / "pilot_trials.csv", trials + controls)
    write_csv(output_dir / "pilot_summary.csv", summary)
    write_csv(output_dir / "pilot_lower_margin.csv", lower_summary)
    write_csv(output_dir / "pilot_lower_fidelity.csv", lower_fidelity)
    write_csv(output_dir / "pilot_lower_trials.csv", lower_trials)
    write_csv(output_dir / "pilot_checks.csv", checks)
    write_csv(output_dir / "pilot_selected.csv", [
        row for row in summary if row["config_id"] == chosen["config_id"]
    ])
    write_csv(output_dir / "pilot_versions.csv", [
        {"package": name, "version": version} for name, version in (
            ("Python", platform.python_version()), ("NumPy", np.__version__),
            ("SciPy", scipy.__version__), ("Pillow", pillow_version),
            ("Matplotlib", matplotlib.__version__),
            ("JPEG codec", features.version_codec("jpg") or "unknown"),
        )
    ])
    render_results(output_dir, fidelity, trials, summary, chosen, pictures)
    print(f"pilot selected {chosen['config_id']} on development; "
          f"{len(fidelity)} fidelity rows, {len(trials)} trial rows")


def main() -> None:
    """Run the pilot or deterministic checks from the CLI and return None."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path)
    parser.add_argument("--manifest", type=Path,
                        default=Path("result/hosts.csv"))
    parser.add_argument("--source", choices=("public-rgb", "grayscale"),
                        default="public-rgb")
    parser.add_argument("--output-dir", type=Path, default=Path("result"))
    parser.add_argument("--seed", default="reference")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--workers", type=int, default=1,
                        help="Parallel hosts to run (default: 1)")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.self_test:
        print(f"{len(transform_checks() + self_checks())} "
              "transform and pilot numerical checks passed")
        return
    if args.input_dir is None:
        parser.error("--input-dir is required for pilot")
    run(args.input_dir, args.manifest, args.source, args.seed,
        args.output_dir, args.workers)


if __name__ == "__main__":
    main()
