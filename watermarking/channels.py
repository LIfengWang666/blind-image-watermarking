"""Measure channel robustness from the verified pilot 8-bit PNG pipeline."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import dataclass
from functools import cache, partial
import hashlib
from pathlib import Path
import platform

from PIL import __version__ as pillow_version, features
import matplotlib
import numpy as np
import scipy
from scipy.special import ndtr

from watermarking.hosts import read_host, write_csv
from watermarking.host_plots import Row
from watermarking.embedding import DEV_ORDINALS, config_row, read_manifest, trial_row
from watermarking.attacks import ATTACKS, Attack, DESIGN_PROBES, blur_float, degrade
from watermarking.attacks import jpeg_channel
from watermarking.transforms import RealArray, dct2, split_blocks
from watermarking.watermark import Bits, ByteImage, Decoder, LayoutKey, Reading
from watermarking.watermark import SCORE_ZERO_ATOL, Settings, apply_jpeg75_common_offset
from watermarking.watermark import embed_coefficients, encode_bits, jpeg_roundtrip
from watermarking.watermark import make_layout, make_layout_key, mode_difference, mse
from watermarking.watermark import png_roundtrip, psnr, reconstruct_marked, root_seed
from watermarking.watermark import stream_rng

NOISE_TRIALS = 5
STANDARD_EMBEDDING = "standard"
JPEG75_OFFSET_EMBEDDING = "jpeg75_offset"
SLOT_EMBEDDING = "jpeg75_slot"
PROTECTED_EMBEDDING = "jpeg75_protected"
PROTECTED_PAIR_TARGET_8 = 2.30
PILOT_QUALITIES = (34, 35, 36)
RMSE_LIMIT_8 = 2.55
PAIR_TARGET_8 = 2.48
STANDARD_RECEIVER = "standard"
HIGH_BOOST_RECEIVER = "high_boost"
EDGE_WEIGHTED_RECEIVER = "edge_weighted"
JPEG35_ROUTED_RECEIVER = "jpeg35_routed"
JPEG35_TAIL_RECEIVER = "jpeg35_tail"
JPEG35_GRID_ROWS, JPEG35_GRID_COLS = np.array([
    (r, c) for r in range(5) for c in range(5) if 2 <= r + c <= 5
]).T
BER_GOAL = 0.01
META_FIELDS = (
    "noise_sigma8", "noise_clip_fraction", "noise_realized_power",
    "jpeg_quality", "jpeg_bytes", "jpeg_q_a", "jpeg_q_b",
    "jpeg_qtable_rowmajor", "blur_sigma_px", "blur_radius", "blur_gain_a",
    "blur_gain_b", "crop_top", "crop_left", "crop_h", "crop_w",
    "crop_actual_area", "crop_phase_row", "crop_phase_col",
    "crop_subblock_row", "crop_subblock_col",
)
MEAN_FIELDS = (
    "coverage", "full_recovery", "covered_raw_ber", "min_votes",
    "median_votes", "max_votes", "signed_score_mean", "gap_delta_rms",
    "gap_rms_ratio", "noise_ideal_raw_ber", "noise_clip_fraction",
    "noise_realized_power", "jpeg_quality", "jpeg_q_a", "jpeg_q_b",
    "jpeg_bytes", "blur_gain_a", "blur_gain_b", "crop_actual_area",
    "input_mse", "coded_blocks", "zero_score_slots",
)


@dataclass(frozen=True)
class Receiver:
    """Keep the decoder, key and reference streams for the evaluator.

    Only the decoder and key participate in blind extraction. The
    evaluator uses coded, payload and clean after extraction.
    """

    decoder: Decoder
    key: LayoutKey
    coded: Bits
    payload: Bits
    clean: Reading


def high_boost(suspect: RealArray) -> RealArray:
    """Return the aligned suspect image with high frequencies boosted."""
    smooth = blur_float(suspect, 0.75)
    return suspect + 2 * (suspect - smooth)


class HighBoostDecoder(Decoder):
    """Restore high-frequency evidence before the existing soft decoder."""

    def extract_bits(
        self: "HighBoostDecoder", suspect: RealArray,
        key: LayoutKey,
    ) -> Reading:
        """Return a keyed reading of the high-boosted suspect pixels."""
        return super().extract_bits(high_boost(suspect), key)


def block_edge_variation(blocks: RealArray) -> RealArray:
    """Return the mean edge deviation for each input block in 8-bit units."""
    edges = (blocks[..., 0, :], blocks[..., -1, :],
             blocks[..., :, 0], blocks[..., :, -1])
    return sum(
        np.abs(edge - edge.mean(axis=-1, keepdims=True)).mean(axis=-1)
        for edge in edges
    ) / 4


class EdgeWeightedDecoder(Decoder):
    """Downweight soft votes from blocks with more active borders."""

    def extract_bits(
        self: "EdgeWeightedDecoder", suspect: RealArray,
        key: LayoutKey,
    ) -> Reading:
        """Return a keyed reading of suspect pixels with edge weights."""
        size = self.settings.size
        corrected = split_blocks(high_boost(suspect), size)
        blocks = 255 * split_blocks(suspect, size)
        variation = block_edge_variation(blocks)
        median = float(np.median(variation)) if variation.size else 0.0
        weights = np.clip((0.5 + variation / max(1.0, median)) ** -1,
                          0.025, 40)
        coefficients = dct2(corrected, self.basis)
        return self.read_coefficients(coefficients, key, weights)


@cache
def jpeg35_luma_table() -> np.ndarray:
    """Return the fixed JPEG 35 luminance table from a test image."""
    sample = np.zeros((8, 8), dtype=np.uint8)
    _, table, _ = jpeg_channel(sample, 35)
    return np.asarray(table).reshape(8, 8)


@dataclass(frozen=True)
class LatticeTest:
    """Set bin tolerance in DCT units, minimum support and match fraction."""

    tolerance: float = 1.5
    minimum: int = 128
    agreement: float = 0.75


@dataclass(frozen=True)
class BinWeights:
    """Set the odds floor and four coefficients of the corrected bin score."""

    floor: float = 0.01
    edge: float = 0.2
    occupancy: float = 0.125
    boost: float = 0.0125
    residual: float = -0.08


def jpeg35_lattice_stats(
    raw: RealArray, test: LatticeTest = LatticeTest(),
) -> tuple[bool, int, float]:
    """Return the test decision, support and match rate for raw block DCTs."""
    steps = jpeg35_luma_table()[JPEG35_GRID_ROWS, JPEG35_GRID_COLS]
    chosen = 255 * raw[..., JPEG35_GRID_ROWS, JPEG35_GRID_COLS]
    multiple = np.rint(chosen / steps)
    active = multiple != 0
    count = int(np.count_nonzero(active))
    matches = np.abs(chosen - multiple * steps) <= test.tolerance
    fraction = np.count_nonzero(active & matches) / count if count else 0.0
    match = count >= test.minimum and fraction >= test.agreement
    return bool(match), count, float(fraction)


def jpeg35_soft_gaps(
    raw: RealArray, boosted: RealArray, settings: Settings,
    floor: float = 0.01,
) -> RealArray:
    """Return scores for the carrier pair in settings from both DCT arrays.

    Bound bin probabilities by floor and 1 - floor before taking log odds.
    The earlier receiver adds 0.05 times the boosted minus raw gap.
    """
    (u, v), (p, q) = settings.pair
    table = jpeg35_luma_table()
    qa, qb = int(table[u, v]), int(table[p, q])
    a, b = 255 * raw[..., u, v], 255 * raw[..., p, q]
    residual = 255 * boosted[..., u, v] - 255 * boosted[..., p, q] - (a - b)
    delta = qa * np.rint(a / qa) - qb * np.rint(b / qb)
    z = delta + (qa + qb) / 2

    def square_positive(value: RealArray) -> RealArray:
        """Return the squared positive part of each input value."""
        return np.maximum(value, 0) ** 2

    area = (square_positive(z) - square_positive(z - qa)
            - square_positive(z - qb) + square_positive(z - qa - qb))
    order = np.clip(area / (2 * qa * qb), 0, 1)
    probability = floor + (1 - 2 * floor) * order
    return np.log(probability / (1 - probability)) + 0.05 * residual


class Jpeg35RoutedDecoder(EdgeWeightedDecoder):
    """Select soft evidence from aligned received pixels alone."""

    def extract_bits(
        self: "Jpeg35RoutedDecoder", suspect: RealArray,
        key: LayoutKey,
    ) -> Reading:
        """Return a keyed reading using the suspect image's lattice test."""
        raw = dct2(split_blocks(suspect, 8), self.basis)
        routed, _, _ = jpeg35_lattice_stats(raw)
        if not routed:
            return super().extract_bits(suspect, key)
        boosted = dct2(split_blocks(high_boost(suspect), 8), self.basis)
        soft_gaps = self.jpeg35_evidence(suspect, raw, boosted)
        return self.read_coefficients(boosted, key, soft_gaps=soft_gaps)

    def jpeg35_evidence(
        self: "Jpeg35RoutedDecoder", suspect: RealArray,
        raw: RealArray, boosted: RealArray,
    ) -> RealArray:
        """Return scores from the suspect image's raw and boosted DCTs."""
        return jpeg35_soft_gaps(raw, boosted, self.settings)


class Jpeg35TailDecoder(Jpeg35RoutedDecoder):
    """Calibrate the positive JPEG 35 soft scores for the carrier residual."""

    def jpeg35_evidence(
        self: "Jpeg35TailDecoder", suspect: RealArray,
        raw: RealArray, boosted: RealArray, weights: BinWeights = BinWeights(),
    ) -> RealArray:
        """Return scores from suspect pixels and both DCTs using weights."""
        (u, v), (p, q) = self.settings.pair
        table = jpeg35_luma_table()
        qa, qb = int(table[u, v]), int(table[p, q])
        a, b = 255 * raw[..., u, v], 255 * raw[..., p, q]
        residual = (255 * boosted[..., u, v]
                    - 255 * boosted[..., p, q] - (a - b))
        prior = jpeg35_soft_gaps(raw, boosted, self.settings, weights.floor)
        logit = prior - 0.05 * residual
        ia, ib = np.rint(a / qa), np.rint(b / qb)
        quant_residual = (a - qa * ia) - (b - qb * ib)
        variation = block_edge_variation(255 * split_blocks(suspect, 8))
        normalized = variation / max(1, np.median(variation))
        return (
            logit + weights.boost * residual
            + weights.residual * quant_residual
            - weights.edge * logit * np.log1p(normalized)
            - weights.occupancy * logit * ((ia != 0) & (ib != 0))
        )


def make_receiver_decoder(
    settings: Settings, receiver_mode: str = STANDARD_RECEIVER,
) -> Decoder:
    """Return a decoder for the public settings and receiver mode."""
    if receiver_mode == STANDARD_RECEIVER:
        return Decoder(settings)
    if receiver_mode == HIGH_BOOST_RECEIVER and settings.soft:
        return HighBoostDecoder(settings)
    if receiver_mode == EDGE_WEIGHTED_RECEIVER and settings.soft:
        return EdgeWeightedDecoder(settings)
    if (settings.soft and settings.size == 8
            and settings.pair == ((2, 3), (3, 2))):
        if receiver_mode == JPEG35_ROUTED_RECEIVER:
            return Jpeg35RoutedDecoder(settings)
        if receiver_mode == JPEG35_TAIL_RECEIVER:
            return Jpeg35TailDecoder(settings)
    raise ValueError(f"Incompatible receiver mode {receiver_mode!r}")


def read_csv(path: Path) -> list[Row]:
    """Return measurement rows read from the UTF-8 CSV at path."""
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def shrink_updates(
    updates: RealArray, index: Bits, pixels: int, rmse8: float,
    pair_target: float = PAIR_TARGET_8,
) -> tuple[RealArray, float, float]:
    """Return adjusted half-gaps, shrinkage factor and slot-sum error.

    Group 8-bit DCT updates by coded index. The pixel count sets the
    energy budget for pair_target. Shrink only when the initial PNG
    error rmse8 exceeds the limit. Each slot keeps its original sum.
    """
    slots = index.ravel()
    totals = np.bincount(slots, weights=updates.ravel())
    counts = np.bincount(slots)
    means = np.divide(totals, counts, out=np.zeros_like(totals),
                      where=counts != 0)[index]
    energy = float(np.sum((updates - means) ** 2))
    alpha = 1.0
    if rmse8 > RMSE_LIMIT_8 and energy > 0:
        budget = pixels * pair_target ** 2 / 2 - np.sum(means ** 2)
        alpha = float(np.sqrt(np.clip(budget / energy, 0, 1)))
    if alpha < 1:
        updates = means + alpha * (updates - means)
    actual = np.bincount(slots, weights=updates.ravel())
    error = float(np.max(np.abs(actual - totals)))
    if error >= 1e-8:
        raise ArithmeticError("Coded-slot update sum changed")
    return updates, alpha, error


def pilot_mask(
    pixels: ByteImage, decoder: Decoder, key: LayoutKey, coded: Bits,
    diagnostics: Row | None = None,
) -> np.ndarray:
    """Return slots misread in any encoder-side JPEG test of a pilot PNG.

    Decode the pilot pixels using the decoder and key. Compare each
    hard decision with the sender's coded bit after extraction. Store
    per-quality counts in diagnostics when supplied.
    """
    protected = np.zeros_like(coded, dtype=bool)
    for quality in PILOT_QUALITIES:
        trial = jpeg_roundtrip(pixels, quality)
        errors = decoder.extract_bits(trial / 255, key).coded != coded
        protected |= errors
        if diagnostics is not None:
            diagnostics[f"pilot_raw_{quality}"] = int(np.count_nonzero(errors))
    return protected


def marked_png(
    host: RealArray, decoder: Decoder, key: LayoutKey, coded: Bits,
    tau8: int, embedding_mode: str = STANDARD_EMBEDDING,
    diagnostics: Row | None = None,
    *, pair_budget: float | None = None,
) -> ByteImage:
    """Return the marked PNG pixels for a host, key, code and margin.

    The decoder supplies the basis and carrier pair. The embedding mode
    selects the updates at margin tau8. A diagnostics row receives the
    measured distortions and slot counts when supplied. For slot and
    protected modes, pair_budget overrides the default pilot pair RMSE
    in 8-bit levels. Other modes do not use this setting.
    """
    adaptive = (SLOT_EMBEDDING, PROTECTED_EMBEDDING)
    protect = embedding_mode == PROTECTED_EMBEDDING
    if embedding_mode not in (STANDARD_EMBEDDING, JPEG75_OFFSET_EMBEDDING,
                              *adaptive):
        raise ValueError(f"Unknown embedding mode {embedding_mode!r}")
    settings = decoder.settings
    pair = settings.pair
    coefficients = dct2(split_blocks(host, settings.size), decoder.basis)
    layout = make_layout(coefficients.shape[:2], settings, key)
    marked, gamma, target = embed_coefficients(
        coefficients, coded, layout, pair, tau8 / 255,
    )
    if embedding_mode != STANDARD_EMBEDDING:
        apply_jpeg75_common_offset(marked, target, pair)
    reconstructed = reconstruct_marked(host, marked, decoder.basis)
    pixels = png_roundtrip(reconstructed)
    if embedding_mode not in adaptive:
        return pixels

    rmse8 = float(np.sqrt(np.mean((pixels - np.rint(host * 255)) ** 2)))
    pair_target = PROTECTED_PAIR_TARGET_8 if protect else PAIR_TARGET_8
    if pair_budget is not None:
        if not np.isfinite(pair_budget) or pair_budget < 0:
            raise ValueError("Expected a finite, nonnegative pair budget")
        pair_target = pair_budget
    original_steps = 255 * gamma
    updates, alpha, error = shrink_updates(
        original_steps, layout.index, host.size, rmse8, pair_target,
    )
    pilot_cost = 2 * float(np.sum(updates ** 2)) / host.size
    (u, v), (p, q) = pair

    def rebuild(steps: RealArray) -> tuple[RealArray, RealArray, ByteImage]:
        """Return DCTs, floating image and PNG for given 8-bit half-gaps."""
        adjusted = coefficients.copy()
        adjusted[..., u, v] += target * steps / 255
        adjusted[..., p, q] -= target * steps / 255
        apply_jpeg75_common_offset(adjusted, target, pair)
        image = reconstruct_marked(host, adjusted, decoder.basis)
        return adjusted, image, png_roundtrip(image)

    protected_count = 0
    if alpha < 1:
        marked, reconstructed, pixels = rebuild(updates)
        if protect:
            mask = pilot_mask(pixels, decoder, key, coded, diagnostics)
            protected_count = int(np.count_nonzero(mask))
            updates = np.where(mask[layout.index], original_steps, updates)
            slots = layout.index.ravel()
            before = np.bincount(slots, weights=original_steps.ravel())
            after = np.bincount(slots, weights=updates.ravel())
            error = float(np.max(np.abs(after - before)))
            if error >= 1e-8:
                raise ArithmeticError("Protection changed the slot sums")
            marked, reconstructed, pixels = rebuild(updates)

    if diagnostics is not None:
        diagnostics.update(
            pair_budget8=pair_target, pilot_pair_mse8=pilot_cost,
        )
        if protect:
            diagnostics["protected_slots"] = protected_count
        a = 255 * (marked[..., u, v] - coefficients[..., u, v])
        b = 255 * (marked[..., p, q] - coefficients[..., p, q])
        if not np.allclose(a - b, 2 * target * updates, rtol=0, atol=1e-9):
            raise ArithmeticError("Common offset changed the carrier gap")
        pair_cost = 2 * float(np.sum(updates ** 2)) / host.size
        offset_cost = 2 * float(np.sum(((a + b) / 2) ** 2)) / host.size
        measured = float(np.mean(((reconstructed - host) * 255) ** 2))
        if abs(pair_cost + offset_cost - measured) >= 1e-9:
            raise ArithmeticError("Floating distortion identity failed")
        gaps = 255 * target * mode_difference(marked, pair)
        original = 255 * target * mode_difference(coefficients, pair)
        bound = float(np.sum(np.maximum(0, -original) ** 2)) / (2 * host.size)
        diagnostics.update(
            shrink_alpha=alpha, pair_mse8=pair_cost, offset_mse8=offset_cost,
            slot_sum_max_abs=error, zero_margin_mse8=bound,
            wrong_float_sign=int(np.count_nonzero(gaps < -1e-9)),
            below_target_gap=int(np.count_nonzero(gaps < tau8 - 1e-9)),
        )
    return pixels


def trial(
    base: Row, attack: Attack, trial_index: int, tag: str, pixels: ByteImage,
    marked: ByteImage, receiver: Receiver, meta: Row, reading: Reading,
) -> Row:
    """Return error counts and channel diagnostics for one decoder reading.

    The base row, attack, trial index and RNG tag identify the trial.
    Pixels and marked hold the attacked and clean images, the receiver
    supplies the reference bit streams, and meta contains channel
    measurements.
    """
    row = trial_row(base, attack.channel, trial_index, reading,
                    receiver.coded, receiver.payload, tag)
    covered = reading.votes > 0
    slots = int(np.count_nonzero(covered))
    signed = (2 * receiver.coded[covered] - 1) * reading.score[covered]
    wrong = int(np.count_nonzero(
        reading.coded[covered] != receiver.coded[covered]
    ))
    if "crop_top" in meta:
        top, left = int(meta["crop_top"]), int(meta["crop_left"])
        height, width = pixels.shape
        reference = marked[top:top + height, left:left + width]
    else:
        reference = marked

    # Only aligned blocks have a paired before/after coefficient difference.
    gap_delta: str | float = ""
    gap_ratio: str | float = ""
    if attack.channel in ("clean", "noise", "jpeg", "blur"):
        clean_gap = receiver.clean.block_gap
        current = reading.block_gap
        gap_delta = float(np.sqrt(np.mean((current - clean_gap)**2)))
        reference_power = float(np.mean(clean_gap**2))
        if reference_power > 0:
            gap_ratio = float(np.sqrt(np.mean(current**2) / reference_power))

    predicted: str | float = ""
    # Boosting also changes the variance and correlation of the noise.
    if (attack.channel == "noise"
            and base.get("receiver_mode", STANDARD_RECEIVER)
            == STANDARD_RECEIVER):
        clean = receiver.clean
        scale = np.sqrt(2) * attack.level / 255
        signs = 2 * receiver.coded - 1
        ideal_score = signs * clean.score * np.sqrt(clean.votes)
        predicted = float(np.mean(ndtr(-ideal_score / scale)))

    return {
        **row, "attack_id": attack.label, "level": attack.level,
        "crop_mode": attack.mode, "out_h": pixels.shape[0],
        "out_w": pixels.shape[1], "coded_blocks": int(reading.votes.sum()),
        "covered_slots": slots, "coverage": slots / receiver.coded.size,
        "zero_score_slots": int(np.count_nonzero(
            covered & (np.abs(reading.score) <= SCORE_ZERO_ATOL)
        )),
        "covered_raw_errors": wrong, "covered_raw_denominator": slots,
        "covered_raw_ber": wrong / slots if slots else "",
        "raw_ber": int(row["raw_errors"]) / receiver.coded.size,
        "final_ber": int(row["final_errors"]) / receiver.payload.size,
        "full_recovery": int(int(row["final_errors"]) == 0),
        "signed_score_mean": float(signed.mean()) if slots else "",
        "gap_delta_rms": gap_delta, "gap_rms_ratio": gap_ratio,
        "noise_ideal_raw_ber": predicted,
        "input_mse": mse(reference / 255, pixels / 255),
        **{name: meta.get(name, "") for name in META_FIELDS},
    }


def block_hard_counts(reading: Reading, settings: Settings, key: LayoutKey,
                      coded: Bits) -> Row:
    """Return block counts and BER for the reading, settings, key and code."""
    gaps = reading.block_gap
    layout = make_layout(gaps.shape, settings, key)
    decisions = layout.sign * gaps >= -SCORE_ZERO_ATOL
    errors = int(np.count_nonzero(decisions != coded[layout.index]))
    return {"block_hard_errors": errors, "block_hard_denominator": gaps.size,
            "block_hard_ber": errors / gaps.size if gaps.size else ""}


def measure_attacks(
    marked: ByteImage, receiver: Receiver, base: Row, image_index: int,
    fields: list[RealArray], attacks: tuple[Attack, ...] = ATTACKS,
    include_block_hard: bool = False,
) -> list[Row]:
    """Return trial rows for selected channels on the marked image.

    The receiver and base fields are shared. The image index labels the
    noise fields reused across settings. Set include_block_hard to count
    individual block decisions before their scores are combined.
    """
    rows = []
    for attack in attacks:
        attempts = fields if attack.channel == "noise" else [None]
        for index, field in enumerate(attempts):
            settings = receiver.decoder.settings
            pixels, meta = degrade(
                marked, attack, settings.pair, field, period=settings.period,
            )
            reading = receiver.decoder.extract_bits(pixels / 255, receiver.key)
            tag = f"2:{image_index}:{index}" if field is not None else ""
            row = trial(base, attack, index, tag, pixels, marked,
                        receiver, meta, reading)
            if include_block_hard:
                row.update(block_hard_counts(
                    reading, receiver.decoder.settings, receiver.key,
                    receiver.coded,
                ))
            rows.append(row)
    return rows


def summarize(rows: list[Row]) -> list[Row]:
    """Return channel summaries from trials, averaging repeats within hosts."""
    groups: dict[tuple[str, str, str], list[Row]] = defaultdict(list)
    for row in rows:
        key = (str(row["partition"]), str(row["config_id"]),
               str(row["attack_id"]))
        groups[key].append(row)
    summaries = []
    for items in groups.values():
        per_image: dict[str, list[Row]] = defaultdict(list)
        for row in items:
            per_image[str(row["image_id"])].append(row)
        item = items[0]
        fields = ("partition", "config_id", "attack_id", "channel",
                  "crop_mode", "level", "payload_bits", "coded_bits",
                  "codec", "tau8", "tau", "mode_a", "mode_b", "host_blocks")
        summary: Row = {key: item[key] for key in fields}
        summary.update({
            "hosts": len(per_image), "trials": len(items),
            "before_psnr_median_db": float(np.median([
                float(v[0]["before_psnr_db"]) for v in per_image.values()
            ])),
            "before_ssim_median": float(np.median([
                float(v[0]["before_ssim"]) for v in per_image.values()
            ])),
            "codewords_ge2": sum(int(r["codewords_ge2"]) for r in items),
            "total_codewords": sum(
                sum(int(r[k]) for k in ("codewords_0", "codewords_1",
                                        "codewords_ge2")) for r in items
            ),
            "fully_correct_trials": sum(int(r["full_recovery"])
                                        for r in items),
        })
        tags = ("raw", "final")
        if "block_hard_ber" in item:
            tags += ("block_hard",)
        for tag in tags:
            repeats = [
                [float(r[f"{tag}_ber"]) for r in group
                 if r[f"{tag}_ber"] != ""]
                for group in per_image.values()
            ]
            values = [np.mean(v) for v in repeats if v]
            lo, hi = np.quantile(values, (0.25, 0.75)) if values else ("", "")
            summary.update({
                f"{tag}_ber": float(np.mean(values)) if values else "",
                f"{tag}_ber_q25": lo, f"{tag}_ber_q75": hi,
                f"{tag}_errors": sum(int(r[f"{tag}_errors"]) for r in items),
                f"{tag}_denominator": sum(
                    int(r[f"{tag}_denominator"]) for r in items
                ),
            })
        for field in MEAN_FIELDS:
            valid = [
                [float(r[field]) for r in group if r[field] != ""]
                for group in per_image.values()
            ]
            means = [float(np.mean(v)) for v in valid if v]
            summary[f"{field}_mean"] = float(np.mean(means)) if means else ""
        coverage = [float(r["coverage"]) for r in items]
        summary["min_coverage"] = min(coverage)
        summary["meets_ber_goal"] = float(summary["final_ber"]) <= BER_GOAL
        summaries.append(summary)
    return summaries


def crossings(summary: list[Row]) -> list[Row]:
    """Return adjacent 1% BER transitions in the channel summary."""
    output = []
    groups: dict[tuple[str, str], list[Row]] = defaultdict(list)
    for row in summary:
        groups[str(row["partition"]), str(row["config_id"])].append(row)
    for (partition, config), rows in groups.items():
        clean = next(r for r in rows if r["channel"] == "clean")
        for channel, mode in (("noise", ""), ("jpeg", ""), ("blur", ""),
                              ("crop", "origin"), ("crop", "block"),
                              ("crop", "pixel")):
            ordered = sorted(
                (r for r in rows if r["channel"] == channel
                 and r["crop_mode"] == mode), key=lambda r: float(r["level"]),
                reverse=channel in ("jpeg", "crop"),
            )
            levels = [clean, *ordered]
            changes = [
                (prev, curr) for prev, curr in zip(levels, levels[1:])
                if prev["meets_ber_goal"] != curr["meets_ber_goal"]
            ]
            if not changes:
                changes = [(levels[0], levels[-1])]
            for start, end in changes:
                start_level = start["level"]
                if start["channel"] == "clean":
                    # Identity is full retention and has no JPEG quality.
                    start_level = {"crop": 1.0, "jpeg": ""}.get(channel, 0)
                start_ok = start["meets_ber_goal"]
                end_ok = end["meets_ber_goal"]
                direction = {(True, False): "fail", (False, True): "recover",
                             (True, True): "all_pass",
                             (False, False): "all_fail"}[start_ok, end_ok]
                output.append({
                    "partition": partition, "config_id": config,
                    "codec": end["codec"], "channel": channel,
                    "crop_mode": mode, "direction": direction,
                    "from_attack": start["attack_id"],
                    "to_attack": end["attack_id"],
                    "from_level": start_level, "to_level": end["level"],
                    "from_final_ber": start["final_ber"],
                    "to_final_ber": end["final_ber"],
                    "to_actual_area_mean": end["crop_actual_area_mean"],
                    "target_ber": BER_GOAL,
                })
    return output


def compare_pilot(rows: list[Row], table: dict[tuple[str, str, str, int], Row]
               ) -> int:
    """Check shared channel rows against the pilot table and return their count."""
    channel_map = {
        "clean": "clean", "noise_4": "noise4", "jpeg_75": "jpeg75",
        "jpeg_50": "jpeg50", "jpeg_25": "jpeg25",
    }
    count = 0
    for row in rows:
        if row["attack_id"] not in channel_map:
            continue
        if row["attack_id"] == "noise_4" and int(row["trial"]) >= 3:
            continue
        key = (str(row["image_id"]), str(row["config_id"]),
               channel_map[row["attack_id"]], int(row["trial"]))
        expected = table[key]
        for field in ("raw_errors", "raw_denominator", "final_errors",
                      "final_denominator", "codewords_0", "codewords_1",
                      "codewords_ge2", "zero_votes"):
            if int(row[field]) != int(expected[field]):
                raise ArithmeticError(f"pilot mismatch for {key} in {field}")
        count += 1
    return count


def measure_host(
    item: tuple[int, Path], *, source: str, hashes: dict[str, str],
    root: int, payload: Bits, key: LayoutKey, wrong: LayoutKey,
    decoders: list[Decoder], tau8: int, fidelity: dict[tuple[str, str], Row],
    selected_id: str, sample_id: str,
) -> tuple[list[Row], list[Row], ByteImage | None]:
    """Return one host's attack trials, controls and optional example.

    Read the indexed path in item using source and check its hash.
    The root seed, payload, key and margin tau8 are shared by both
    decoders. Compare with pilot fidelity. Use wrong for a key control,
    selected_id for the pilot and sample_id for the example.
    """
    image_index, path = item
    rows, controls = [], []
    sample: ByteImage | None = None
    host, metadata = read_host(path, source)
    if metadata["gray_sha256"] != hashes[path.stem]:
        raise ValueError(f"{path.name} fails the transform grayscale hash")
    dev = image_index in DEV_ORDINALS
    partition = "development" if dev else "held_out"
    fields = [
        stream_rng(root, 2, image_index, i).standard_normal(host.shape)
        for i in range(NOISE_TRIALS)
    ]
    for decoder in decoders:
        settings = decoder.settings
        coded = encode_bits(payload, settings)
        base = config_row(settings, tau8, path.stem, partition)
        expected = fidelity[path.stem, base["config_id"]]
        marked = marked_png(host, decoder, key, coded, tau8)
        clean = decoder.extract_bits(marked / 255, key)
        measured_psnr = psnr(mse(host, marked / 255))
        if abs(measured_psnr - float(expected["psnr_db"])) > 1e-10:
            raise ArithmeticError(f"{path.name} differs from pilot fidelity")
        pixel_hash = hashlib.sha256(marked.tobytes()).hexdigest()
        (ua, va), (ub, vb) = settings.pair
        base.update({
            "pilot_config_id": base["config_id"],
            "before_psnr_db": measured_psnr,
            "before_ssim": float(expected["ssim"]),
            "host_blocks": int(clean.votes.sum()),
            "marked_gray_sha256": pixel_hash,
            "mode_a": f"{ua},{va}", "mode_b": f"{ub},{vb}",
        })
        receiver = Receiver(decoder, key, coded, payload, clean)
        current = measure_attacks(marked, receiver, base, image_index,
                                  fields, include_block_hard=True)
        rows.extend(current)
        if base["config_id"] == selected_id:
            for attack, pixels, ctrl_key, tag in (
                (Attack("wrong_key", 0), marked, wrong, "3"),
                (Attack("no_watermark", 0), np.rint(host * 255).astype(
                    np.uint8), key, ""),
            ):
                reading = decoder.extract_bits(pixels / 255, ctrl_key)
                control = trial(base, attack, 0, tag, pixels,
                                marked, receiver, {}, reading)
                control.update(block_hard_counts(reading, settings,
                                                 ctrl_key, coded))
                controls.append(control)
            if path.stem == sample_id:
                sample = marked
    print(f"{image_index}/{len(hashes)} {path.stem}: channel sweep complete",
          flush=True)
    return rows, controls, sample


def run(
    input_dir: Path, source: str, seed_label: str, previous: Path,
    output_dir: Path, workers: int = 1,
) -> None:
    """Write seeded channel trials for verified hosts and return None.

    The input directory and source mode identify the PNGs. Previous
    transform/pilot records fix the hashes and pilot settings. The output
    directory receives measurements in host order for any worker count.
    The experiment seed sets the layout, message and noise fields.
    """
    from watermarking.reference import self_checks
    from watermarking.channel_plots import render

    hashes = read_manifest(previous / "hosts.csv")
    selection = read_csv(previous / "pilot_selected.csv")
    chosen = next(r for r in selection if r["partition"] == "development")
    held = next(r for r in selection if r["partition"] == "held_out")
    k, tau8 = int(chosen["payload_bits"]), int(chosen["tau8"])
    selected_id = str(chosen["config_id"])
    all_fidelity = read_csv(previous / "pilot_fidelity.csv")
    fidelity = {(r["image_id"], r["config_id"]): r for r in all_fidelity}
    previous_trials = read_csv(previous / "pilot_trials.csv")
    prior = {
        (str(r["image_id"]), str(r["config_id"]), str(r["channel"]),
         int(r["trial"])): r for r in previous_trials
    }
    paths = sorted((p for p in input_dir.rglob("*") if p.is_file()
                    and p.suffix.lower() == ".png"), key=lambda p: p.stem)
    if len(paths) != len(hashes) or {p.stem for p in paths} != set(hashes):
        raise ValueError("Input filenames must match the complete transform manifest")

    root = root_seed(seed_label)
    payload = stream_rng(root, 0).integers(0, 2, 128, dtype=np.int64)[:k]
    key = make_layout_key(16, stream_rng(root, 1))
    wrong = make_layout_key(16, stream_rng(root, 3))
    decoders = [Decoder(Settings(k, hamming)) for hamming in (False, True)]
    checks = self_checks()
    median_psnr = float(held["median_psnr_db"])
    sample_id = min(
        (r for r in all_fidelity if r["partition"] == "held_out"
         and r["config_id"] == selected_id),
        key=lambda r: (abs(float(r["psnr_db"]) - median_psnr),
                       str(r["image_id"])),
    )["image_id"]
    measure = partial(
        measure_host, source=source, hashes=hashes, root=root,
        payload=payload, key=key, wrong=wrong, decoders=decoders,
        tau8=tau8, fidelity=fidelity, selected_id=selected_id,
        sample_id=str(sample_id),
    )
    items = list(enumerate(paths, 1))
    if workers == 1:
        blocks = list(map(measure, items))
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(items))) as pool:
            blocks = list(pool.map(measure, items))
    rows = [row for trials, _, _ in blocks for row in trials]
    controls = [row for _, control_rows, _ in blocks for row in control_rows]
    sample = next((png for _, _, png in blocks if png is not None), None)
    n_exact = compare_pilot(rows, prior)
    if sample is None:
        raise ArithmeticError("Missing held-out image for the example")
    summary = summarize(rows)
    ranges = crossings(summary)
    probes = {a.label for a in DESIGN_PROBES}
    expected_overlap = len(paths) * len(decoders) * 7
    if n_exact != expected_overlap:
        raise ArithmeticError("Missing pilot overlap comparisons")
    checks.append({"check": "pilot overlap trial count mismatch",
                   "error": 0, "tolerance": 0, "passed": True})
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "channel_trials.csv", rows)
    write_csv(output_dir / "channel_controls.csv", controls)
    write_csv(output_dir / "channel_summary.csv", summary)
    write_csv(output_dir / "channel_failures.csv", ranges)
    write_csv(output_dir / "channel_probes.csv",
              [r for r in summary if r["attack_id"] in probes])
    write_csv(output_dir / "channel_checks.csv", checks)
    versions = (
        ("Python", platform.python_version()), ("NumPy", np.__version__),
        ("SciPy", scipy.__version__), ("Pillow", pillow_version),
        ("libjpeg", features.version_codec("jpg") or "unknown"),
        ("Matplotlib", matplotlib.__version__),
    )
    write_csv(output_dir / "channel_versions.csv",
              [{"package": k, "version": v} for k, v in versions])
    render(output_dir, summary, ranges, controls, selected_id,
           sample, str(sample_id), len(rows), n_exact)
    print(f"{len(rows)} trials, {len(summary)} summary rows, "
          f"{n_exact} exact pilot comparisons", flush=True)


def main() -> None:
    """Run the channel sweep or its numerical checks."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path)
    parser.add_argument("--source", choices=("public-rgb", "grayscale"),
                        default="public-rgb")
    parser.add_argument("--seed", default="reference")
    parser.add_argument("--pilot-dir", type=Path, default=Path("result"))
    parser.add_argument("--output-dir", type=Path, default=Path("result"))
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--workers", type=int, default=1,
                        help="Parallel hosts to run (default: 1)")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.self_test:
        from watermarking.reference import self_checks
        print(f"{len(self_checks())} channel preflight checks passed")
        return
    if args.input_dir is None:
        parser.error("--input-dir is required")
    run(args.input_dir, args.source, args.seed, args.pilot_dir,
        args.output_dir, args.workers)


if __name__ == "__main__":
    main()
