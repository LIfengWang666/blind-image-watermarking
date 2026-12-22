"""Compare encoders and receivers under blur, JPEG compression and cropping."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from functools import partial
import hashlib
from importlib.metadata import version
from pathlib import Path
import platform

from PIL import features
import numpy as np

from watermarking.hosts import BAND_PAIRS, read_host, write_csv
from watermarking.host_plots import Row
from watermarking.embedding import DEV_ORDINALS, LENGTHS, MARGINS_8, config_row, read_manifest
from watermarking.channels import BinWeights, EDGE_WEIGHTED_RECEIVER, HIGH_BOOST_RECEIVER
from watermarking.channels import JPEG35_ROUTED_RECEIVER, JPEG35_TAIL_RECEIVER
from watermarking.channels import JPEG75_OFFSET_EMBEDDING, Jpeg35TailDecoder, LatticeTest
from watermarking.channels import NOISE_TRIALS, PROTECTED_EMBEDDING, Receiver, SLOT_EMBEDDING
from watermarking.channels import STANDARD_EMBEDDING, STANDARD_RECEIVER, block_edge_variation
from watermarking.channels import high_boost, jpeg35_lattice_stats, jpeg35_luma_table
from watermarking.channels import make_receiver_decoder, marked_png, measure_attacks, read_csv
from watermarking.attacks import Attack, CLEAN, JPEG_LEVELS, DESIGN_PROBES, degrade
from watermarking.transforms import RealArray, dct2, split_blocks
from watermarking.watermark import Bits, ByteImage, Decoder, LayoutKey, Reading
from watermarking.watermark import Settings, SsimReference, encode_bits, make_layout
from watermarking.watermark import make_layout_key, mse, psnr, root_seed, stream_rng

PILOT_PAYLOAD = max(LENGTHS)
CAPACITY_LENGTHS = (*LENGTHS, 192, 256)
BASELINE_PERIOD = 16
OPERATING_PERIOD = 32
OPERATING_PAYLOAD = max(CAPACITY_LENGTHS)
CAPACITY_LAYOUTS = tuple((k, BASELINE_PERIOD) for k in CAPACITY_LENGTHS) + (
    (OPERATING_PAYLOAD, OPERATING_PERIOD),
)
PRIMARY_KEY_DOMAIN = 1
VALIDATION_KEY_DOMAIN = 4
# Compare JPEG routing at fixed embedding, boost and edge weighting.
ROUTER_BASELINE_CONFIG = "k256_hamming74_soft_p32_t4_j75offset_rxboost_edge"
ROUTER_VALIDATION_BASELINE_CONFIG = f"{ROUTER_BASELINE_CONFIG}_key4"
TAIL_BASELINE_CONFIG = f"{ROUTER_BASELINE_CONFIG}_j35route"
TAIL_VALIDATION_BASELINE_CONFIG = f"{TAIL_BASELINE_CONFIG}_key4"
SLOT_BASELINE_CONFIG = f"{TAIL_BASELINE_CONFIG}_tail"
SLOT_VALIDATION_BASELINE_CONFIG = f"{SLOT_BASELINE_CONFIG}_key4"
PROTECTION_BASELINE_CONFIG = f"{SLOT_BASELINE_CONFIG}_slot"
PROTECTION_VALIDATION_BASELINE_CONFIG = f"{PROTECTION_BASELINE_CONFIG}_key4"
OPERATING_CONFIG = f"{PROTECTION_BASELINE_CONFIG}_protect"
VALIDATION_CONFIG = f"{OPERATING_CONFIG}_key4"
WEIGHT_BASELINE_CONFIG = "k256_hamming74_soft_p32_t4_j75offset_rxboost"
WEIGHT_VALIDATION_BASELINE_CONFIG = (
    "k256_hamming74_soft_p32_t4_j75offset_rxboost_key4"
)
RECEIVER_BASELINE_CONFIG = "k256_hamming74_soft_p32_t4_j75offset"
RECEIVER_VALIDATION_BASELINE_CONFIG = (
    "k256_hamming74_soft_p32_t4_j75offset_key4"
)
OFFSET_BASELINE_CONFIG = "k256_hamming74_soft_p32_t4"
OFFSET_VALIDATION_BASELINE_CONFIG = "k256_hamming74_soft_p32_t4_key4"
CODEC_BASELINE_CONFIG = "k256_repeat_p32_t4"
LAYOUT_BASELINE_CONFIG = "k256_repeat_t4"
PAIRS = {band: pair for band, pair, _ in BAND_PAIRS}
EXTENDED_BLURS = (Attack("blur", 0.85), Attack("blur", 1.0))
PROBES = (*DESIGN_PROBES, Attack("jpeg", 35), *EXTENDED_BLURS)
BLUR_CHECKS = ("blur_0.75", *(attack.label for attack in EXTENDED_BLURS))
TARGET = ("noise_4", "jpeg_75", "blur_0.75", "crop_origin_0.75")
OFFSETS = ("crop_block_0.75", "crop_pixel_0.75")
QUALITY_FLOOR = 40.0
BER_LIMIT = 0.01


@dataclass(frozen=True)
class Design:
    """Specify the net payload, channel code, carrier pair and margin."""

    k: int
    hamming: bool
    band: str
    tau8: int
    period: int = BASELINE_PERIOD
    soft: bool = False
    key_domain: int = PRIMARY_KEY_DOMAIN
    embedding_mode: str = STANDARD_EMBEDDING
    receiver_mode: str = STANDARD_RECEIVER

    @property
    def settings(self: "Design") -> Settings:
        """Return the decoder settings defined by this design."""
        return Settings(self.k, self.hamming, PAIRS[self.band],
                        period=self.period, soft=self.soft)


BOOST_DESIGNS = tuple(
    Design(
        OPERATING_PAYLOAD, True, "mid", 4, OPERATING_PERIOD, soft=True,
        key_domain=domain, embedding_mode=JPEG75_OFFSET_EMBEDDING,
        receiver_mode=HIGH_BOOST_RECEIVER,
    )
    for domain in (PRIMARY_KEY_DOMAIN, VALIDATION_KEY_DOMAIN)
)


EDGE_DESIGNS = tuple(
    replace(design, receiver_mode=EDGE_WEIGHTED_RECEIVER)
    for design in BOOST_DESIGNS
)


ROUTED_DESIGNS = tuple(
    replace(design, receiver_mode=JPEG35_ROUTED_RECEIVER)
    for design in EDGE_DESIGNS
)


TAIL_DESIGNS = tuple(
    replace(design, receiver_mode=JPEG35_TAIL_RECEIVER)
    for design in ROUTED_DESIGNS
)


SLOT_DESIGNS = tuple(
    replace(design, embedding_mode=SLOT_EMBEDDING)
    for design in TAIL_DESIGNS
)


PROTECTED_DESIGNS = tuple(
    replace(design, embedding_mode=PROTECTED_EMBEDDING)
    for design in SLOT_DESIGNS
)


def repeat_config(payload: int, period: int, margin: int) -> str:
    """Return the repetition ID for payload, period and 8-bit margin."""
    layout = "" if period == BASELINE_PERIOD else f"_p{period}"
    return f"k{payload}_repeat{layout}_t{margin}"


def soft_config(
    margin: int, domain: int = PRIMARY_KEY_DOMAIN,
    embedding_mode: str = STANDARD_EMBEDDING,
    receiver_mode: str = STANDARD_RECEIVER,
) -> str:
    """Return the P32 soft Hamming ID for margin, key and encoder/reader modes.

    The domain selects the layout stream. The embedding_mode and
    receiver_mode parameters identify the encoder and receiver controls.
    """
    key = "" if domain == PRIMARY_KEY_DOMAIN else f"_key{domain}"
    variants = (SLOT_EMBEDDING, PROTECTED_EMBEDDING)
    offset_modes = (JPEG75_OFFSET_EMBEDDING, *variants)
    offset = "_j75offset" if embedding_mode in offset_modes else ""
    slot = "_slot" if embedding_mode in variants else ""
    if embedding_mode == PROTECTED_EMBEDDING:
        slot += "_protect"
    rx = {
        STANDARD_RECEIVER: "",
        HIGH_BOOST_RECEIVER: "_rxboost",
        EDGE_WEIGHTED_RECEIVER: "_rxboost_edge",
        JPEG35_ROUTED_RECEIVER: "_rxboost_edge_j35route",
        JPEG35_TAIL_RECEIVER: "_rxboost_edge_j35route_tail",
    }[receiver_mode]
    return f"k256_hamming74_soft_p32_t{margin}{offset}{rx}{slot}{key}"


def calibration(
    paths: list[Path],
    source: str,
    hashes: dict[str, str],
    message: Bits,
    key: LayoutKey,
) -> tuple[list[Row], list[int]]:
    """Return PSNR rows and matched margins for the low and high pairs.

    Paths, source mode and hashes identify the development hosts. The
    message and key fix the embedded payload.
    """
    levels = sorted({*range(2, 33, 2), *MARGINS_8})
    quality: dict[tuple[str, int], list[float]] = defaultdict(list)
    for ordinal in DEV_ORDINALS:
        path = paths[ordinal - 1]
        host, meta = read_host(path, source)
        if meta["gray_sha256"] != hashes[path.stem]:
            raise ValueError(f"Grayscale checksum mismatch for {path.name}")
        for band, pair in PAIRS.items():
            decoder = Decoder(Settings(len(message), False, pair))
            for tau8 in (2,) if band == "mid" else levels:
                pixels = marked_png(host, decoder, key, message, tau8)
                quality[band, tau8].append(psnr(mse(host, pixels / 255)))
    target = float(np.median(quality["mid", 2]))
    rows = []
    nearest = []
    for band in ("low", "high"):
        medians = {t: float(np.median(quality[band, t])) for t in levels}
        best = min(levels, key=lambda t: (abs(medians[t] - target), t))
        nearest.append(best)
        for tau8, value in medians.items():
            rows.append(
                {
                    "partition": "development",
                    "hosts": len(DEV_ORDINALS),
                    "band": band,
                    "tau8": tau8,
                    "median_psnr_db": value,
                    "reference_mid_t2_db": target,
                    "delta_db": value - target,
                    "closest_on_grid": tau8 == best,
                    "within_half_db": abs(value - target) <= 0.5,
                }
            )
    return rows, nearest


def measure_host(
    item: tuple[int, Path], *, source: str, hashes: dict[str, str],
    quality: dict[tuple[str, str], Row], seed: int, message: Bits,
    keys: dict[tuple[int, int], LayoutKey], designs: list[Design],
) -> tuple[list[Row], list[Row]]:
    """Return fidelity and attack rows for an indexed image path.

    Read item in source mode and verify it against hashes. Use quality
    for the pilot cross-check, seed for noise, and the same message and
    layout keys across the paired designs.
    """
    ordinal, path = item
    measurements, trials = [], []
    host, meta = read_host(path, source)
    if meta["gray_sha256"] != hashes[path.stem]:
        raise ValueError(f"Grayscale checksum mismatch for {path.name}")
    partition = "development" if ordinal in DEV_ORDINALS else "held_out"
    fields = [
        stream_rng(seed, 2, ordinal, i).standard_normal(host.shape)
        for i in range(NOISE_TRIALS)
    ]
    reference = SsimReference.prepare(host)
    for design in designs:
        settings = design.settings
        decoder = make_receiver_decoder(settings, design.receiver_mode)
        payload = message[: design.k]
        coded = encode_bits(payload, settings)
        base = config_row(settings, design.tau8, path.stem, partition)
        mid = design.band == "mid"
        pilot_key = (path.stem, base["config_id"])
        legacy = settings.period == BASELINE_PERIOD
        pilot_id = (base["config_id"]
                 if legacy and mid and design.k in LENGTHS else "")
        if design.soft:
            base["config_id"] = soft_config(
                design.tau8, design.key_domain, design.embedding_mode,
                design.receiver_mode,
            )
        elif not legacy:
            base["config_id"] = repeat_config(
                design.k, settings.period, design.tau8
            )
        if not mid:
            base["config_id"] = f"{design.band}_{base['config_id']}"
        key = keys[settings.period, design.key_domain]
        diagnostics: Row = dict.fromkeys((
            "shrink_alpha", "pair_mse8", "offset_mse8", "slot_sum_max_abs",
            "zero_margin_mse8", "wrong_float_sign", "below_target_gap",
            "pair_budget8", "pilot_pair_mse8", "protected_slots",
            "pilot_raw_34", "pilot_raw_35", "pilot_raw_36",
        ), "")
        pixels = marked_png(
            host, decoder, key, coded, design.tau8,
            embedding_mode=design.embedding_mode, diagnostics=diagnostics,
        )
        normalized = pixels / 255
        clean = decoder.extract_bits(normalized, key)
        distortion = mse(host, normalized)
        before = psnr(distortion)
        if pilot_id:
            prior = quality[pilot_key]
            if (
                abs(before - float(prior["psnr_db"])) > 1e-10
                or prior["partition"] != partition
                or int(prior["coded_bits"]) != coded.size
            ):
                raise ArithmeticError("pilot fidelity join failed")
            ssim = float(prior["ssim"])
        else:
            ssim = reference.compare(normalized)
        first, second = settings.pair
        base.update(
            {
                "band": design.band,
                "layout_period": settings.period,
                "embedding_mode": design.embedding_mode,
                "receiver_mode": design.receiver_mode,
                "key_domain": design.key_domain,
                "decoder_mode": ("soft" if design.soft else
                                 "hard" if design.hamming else "repeat"),
                "pilot_config_id": pilot_id,
                "mode_a": f"{first[0]},{first[1]}",
                "mode_b": f"{second[0]},{second[1]}",
                "before_psnr_db": before,
                "before_ssim": ssim,
                "host_blocks": int(clean.votes.sum()),
                "marked_gray_sha256": hashlib.sha256(
                    pixels.tobytes()
                ).hexdigest(),
            }
        )
        measurements.append(
            {
                **base,
                "before_mse8": distortion * 255 ** 2,
                "before_rmse8": float(np.sqrt(distortion) * 255),
                **diagnostics,
                "source": source,
                "host_gray_sha256": meta["gray_sha256"],
                "height": host.shape[0],
                "width": host.shape[1],
                "net_bpp": payload.size / host.size,
                "net_bits_per_block": payload.size / clean.votes.sum(),
                "code_rate": payload.size / coded.size,
                "min_votes": int(clean.votes.min()),
                "median_votes": float(np.median(clean.votes)),
                "max_votes": int(clean.votes.max()),
                "coverage": float(np.mean(clean.votes > 0)),
            }
        )
        receiver = Receiver(decoder, key, coded, payload, clean)
        trials.extend(
            measure_attacks(
                pixels, receiver, base, ordinal, fields, attacks=PROBES
            )
        )
    print(f"{path.stem}  {len(designs)} designs", flush=True)
    return measurements, trials


def run_sweep(
    input_dir: Path, source: str, seed_label: str, previous: Path,
    output: Path, workers: int = 1,
) -> None:
    """Write paired attack and fidelity trials for hosts and return None.

    Input directory, source mode and experiment seed fix the hosts and
    streams. Previous identifies earlier measurements and output
    receives the sweep. Workers process independent hosts in order.
    """
    hashes = read_manifest(previous / "hosts.csv")
    paths = sorted(
        (
            p
            for p in input_dir.rglob("*")
            if p.is_file() and p.suffix.lower() == ".png"
        ),
        key=lambda p: p.stem,
    )
    if len(paths) != len(hashes) or {p.stem for p in paths} != set(hashes):
        raise ValueError("Supply the complete set of hosts in the transform manifest")
    fidelity = read_csv(previous / "pilot_fidelity.csv")
    fidelity.extend(read_csv(previous / "pilot_lower_fidelity.csv"))
    quality = {(r["image_id"], r["config_id"]): r for r in fidelity}
    if len(quality) != len(fidelity):
        raise ValueError("Duplicate pilot image and configuration")
    seed = root_seed(seed_label)
    message = stream_rng(seed, 0).integers(
        0, 2, max(CAPACITY_LENGTHS), dtype=np.int64
    )
    keys = {
        (period, domain): make_layout_key(period, stream_rng(seed, domain))
        for period, domain in (
            (BASELINE_PERIOD, PRIMARY_KEY_DOMAIN),
            (OPERATING_PERIOD, PRIMARY_KEY_DOMAIN),
            (OPERATING_PERIOD, VALIDATION_KEY_DOMAIN),
        )
    }
    matching, closest = calibration(
        paths, source, hashes, message[:PILOT_PAYLOAD],
        keys[BASELINE_PERIOD, PRIMARY_KEY_DOMAIN],
    )
    designs = [
        Design(k, False, "mid", t, period)
        for k, period in CAPACITY_LAYOUTS for t in MARGINS_8
    ]
    designs.extend(Design(PILOT_PAYLOAD, False, "mid", t) for t in (0, 1))
    designs.append(Design(PILOT_PAYLOAD, True, "mid", 2))
    for band, best in zip(("low", "high"), closest):
        designs.extend(
            Design(PILOT_PAYLOAD, False, band, t) for t in sorted({2, best})
        )

    designs.extend(
        Design(OPERATING_PAYLOAD, True, "mid", t, OPERATING_PERIOD, soft=True)
        for t in MARGINS_8
    )
    designs.append(Design(
        OPERATING_PAYLOAD, True, "mid", 4, OPERATING_PERIOD, soft=True,
        key_domain=VALIDATION_KEY_DOMAIN,
    ))

    designs.extend(
        Design(
            OPERATING_PAYLOAD, True, "mid", 4, OPERATING_PERIOD, soft=True,
            key_domain=domain, embedding_mode=JPEG75_OFFSET_EMBEDDING,
        )
        for domain in (PRIMARY_KEY_DOMAIN, VALIDATION_KEY_DOMAIN)
    )

    designs.extend((*BOOST_DESIGNS, *EDGE_DESIGNS, *ROUTED_DESIGNS,
                    *TAIL_DESIGNS, *SLOT_DESIGNS, *PROTECTED_DESIGNS))

    measure = partial(
        measure_host, source=source, hashes=hashes, quality=quality,
        seed=seed, message=message, keys=keys, designs=designs,
    )
    items = list(enumerate(paths, 1))
    if workers == 1:
        blocks = list(map(measure, items))
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(items))) as pool:
            blocks = list(pool.map(measure, items))
    measurements = [row for rows, _ in blocks for row in rows]
    trials = [row for _, attack_rows in blocks for row in attack_rows]
    output.mkdir(parents=True, exist_ok=True)
    versions = [
        ("Python", platform.python_version()),
        *(
            (pkg, version(pkg))
            for pkg in ("numpy", "scipy", "pillow", "matplotlib")
        ),
        ("libjpeg", features.version_codec("jpg") or "unknown"),
    ]
    write_csv(
        output / "design_versions.csv",
        [{"package": pkg, "version": v} for pkg, v in versions],
    )
    write_csv(output / "design_band_calibration.csv", matching)
    write_csv(output / "design_fidelity.csv", measurements)
    write_csv(output / "design_trials.csv", trials)


# Reproduce the design blur examples and pre-shrinkage JPEG 35 diagnostics.
Trials = dict[tuple[str, int, str, str], Row]
BLUR_WORDS = {8: 46, 24: 50}  # One-based host and Hamming word numbers.
BLUR_READERS = (STANDARD_RECEIVER, HIGH_BOOST_RECEIVER, EDGE_WEIGHTED_RECEIVER)
JPEG_READERS = (JPEG35_ROUTED_RECEIVER, JPEG35_TAIL_RECEIVER)


def index_trials(path: Path) -> Trials:
    """Return unique evaluation controls from the design trial CSV at path."""
    index = {}
    for row in read_csv(path):
        if (row["partition"] != "held_out"
                or row["embedding_mode"] != JPEG75_OFFSET_EMBEDDING
                or row["attack_id"] not in (
                    "jpeg_35", "clean", "blur_0.75", "blur_0.85")):
            continue
        key = (str(row["image_id"]), int(row["key_domain"]),
               str(row["attack_id"]), str(row["receiver_mode"]))
        if key in index:
            raise ValueError(f"Duplicate design diagnostic trial: {key}")
        index[key] = row
    return index


def check_reading(
    reading: Reading, trial: Row, digest: str, coded: Bits, payload: Bits,
) -> int:
    """Verify a reading against the trial and PNG digest, return word errors.

    The evaluator uses the true coded and payload bits after blind recovery.
    """
    raw = int(np.count_nonzero(reading.coded != coded))
    errors = (reading.payload != payload).reshape(-1, 4)
    if (trial["marked_gray_sha256"] != digest
            or int(trial["raw_errors"]) != raw
            or int(trial["final_errors"]) != int(errors.sum())):
        raise ArithmeticError(f"Diagnostic mismatch for {trial['config_id']}")
    return int(np.count_nonzero(errors.any(axis=1)))


def blur_words(
    pixels: ByteImage, word: int, key: LayoutKey, settings: Settings,
    payload: Bits, coded: Bits, base: Row, trials: Trials,
) -> list[Row]:
    """Return the seven signed scores for a one-based word on a marked PNG.

    Use the key and settings for recovery. Score against payload and coded
    bits, linking the image metadata in base to the reference trials.
    """
    host, domain = str(base["image_id"]), int(base["key_domain"])
    slots = slice(7 * (word - 1), 7 * word)
    data = slice(4 * (word - 1), 4 * word)
    rows = []
    for sigma in (0, 0.75, 0.85):
        attack = Attack("blur", sigma) if sigma else Attack("clean", 0)
        received, _ = degrade(pixels, attack, settings.pair)
        for mode in BLUR_READERS:
            decoder = make_receiver_decoder(settings, mode)
            result = decoder.extract_bits(received / 255, key)
            trial = trials[host, domain, attack.label, mode]
            wrong = check_reading(
                result, trial, str(base["marked_gray_sha256"]), coded, payload,
            )
            signed = 255 * result.score[slots] * (2 * coded[slots] - 1)
            row = {
                **base, "config_id": trial["config_id"], "sigma_px": sigma,
                "receiver_mode": mode, "word_1based": word,
                "data": "".join(map(str, payload[data])),
                "decoded": "".join(map(str, result.payload[data])),
                "first_slot_0based": slots.start, "wrong_words": wrong,
                "raw_errors": trial["raw_errors"],
                "final_errors": trial["final_errors"],
            }
            for j, value in enumerate(signed, 1):
                row[f"signed_score_{j}_gray"] = float(value)
            rows.append(row)
    return rows


def jpeg_diagnostics(
    pixels: ByteImage, key: LayoutKey, decoder: Decoder,
    payload: Bits, coded: Bits, base: Row, trials: Trials,
) -> Row:
    """Return the lattice, edge weights and decoder errors for JPEG 35.

    Decode the marked pixels with the fixed key and decoder settings. Use
    base metadata, reference trials and true bit arrays to check the counts.
    """
    host, domain = str(base["image_id"]), int(base["key_domain"])
    settings = decoder.settings
    received, _ = degrade(pixels, Attack("jpeg", 35), settings.pair)
    blocks = split_blocks(received / 255, settings.size)
    raw = dct2(blocks, decoder.basis)
    routed, active, fraction = jpeg35_lattice_stats(raw)
    table = jpeg35_luma_table()
    centres = []
    for u, v in settings.pair:
        step = table[u, v]
        centres.append(step * np.rint(255 * raw[..., u, v] / step))
    a, b = centres
    both_zero = (a == 0) & (b == 0)
    layout = make_layout(a.shape, settings, key)
    distinct = np.bincount(layout.index[a != b], minlength=coded.size)
    edges = block_edge_variation(255 * blocks)
    ratio = edges / max(1.0, float(np.median(edges)))
    weights = np.clip(1 / (0.5 + ratio), 0.025, 40)
    zero_mass = float(weights[both_zero].sum())
    row = {
        **base, "blocks": a.size, "double_zero_blocks": int(both_zero.sum()),
        "double_zero_share": float(both_zero.mean()),
        "weight_sum": float(weights.sum()), "double_zero_weight": zero_mass,
        "double_zero_weight_share": zero_mass / float(weights.sum()),
        "no_distinct_center_slots": int(np.count_nonzero(distinct == 0)),
        "active_modes": active, "match_fraction": fraction, "routed": routed,
    }
    for mode in JPEG_READERS:
        reader = make_receiver_decoder(settings, mode)
        result = reader.extract_bits(received / 255, key)
        trial = trials[host, domain, "jpeg_35", mode]
        wrong = check_reading(
            result, trial, str(base["marked_gray_sha256"]), coded, payload,
        )
        row[mode + "_config_id"] = trial["config_id"]
        row[mode + "_raw_bits_wrong"] = trial["raw_errors"]
        row[mode + "_net_bits_wrong"] = trial["final_errors"]
        row[mode + "_words_wrong"] = wrong
    return row


def summarize(rows: list[Row]) -> Row:
    """Return block, weight and host statistics from paired JPEG rows."""
    hosts = sorted({str(r["image_id"]) for r in rows})
    shares = [
        np.mean([float(r["double_zero_share"]) for r in rows
                 if r["image_id"] == host])
        for host in hosts
    ]
    blocks = sum(int(r["blocks"]) for r in rows)
    zeros = sum(int(r["double_zero_blocks"]) for r in rows)
    total = sum(float(r["weight_sum"]) for r in rows)
    mass = sum(float(r["double_zero_weight"]) for r in rows)
    smallest = min(rows, key=lambda r: float(r["host_carrier_mean_abs"]))
    return {
        "hosts": len(hosts), "image_key_pairs": len(rows),
        "blocks": blocks, "double_zero_blocks": zeros,
        "double_zero_share": zeros / blocks,
        "pooled_weight_share": mass / total,
        "mean_image_weight_share": float(np.mean([
            float(r["double_zero_weight_share"]) for r in rows
        ])),
        "median_host_share": float(np.median(shares)),
        "routed": sum(int(r["routed"]) for r in rows),
        "minimum_active_modes": min(int(r["active_modes"]) for r in rows),
        "lowest_match": min(float(r["match_fraction"]) for r in rows),
        "min_mean_abs_host": smallest["image_id"],
    }


# Vary one receiver parameter at a time on the same set of images.
GATE_ATTACKS = (
    CLEAN, Attack("noise", 4), Attack("blur", 0.75),
    Attack("crop", 0.75, "origin"),
    *(Attack("jpeg", q) for q in (*JPEG_LEVELS, 34, 36)),
)
GATE_CHANGES = (
    ("tolerance", 1.0), ("tolerance", 2.0),
    ("minimum", 64), ("minimum", 256),
    ("agreement", 0.50), ("agreement", 0.90),
)
SCORE_CHANGES = (
    ("floor", 0.005), ("floor", 0.02),
    ("edge", 0.0), ("edge", 0.1), ("edge", 0.4),
    ("occupancy", 0.0), ("occupancy", 0.0625), ("occupancy", 0.25),
    ("boost", 0.0), ("boost", 0.00625), ("boost", 0.025), ("boost", 0.05),
    ("residual", 0.0), ("residual", -0.04), ("residual", -0.16),
)


def sensitivity_trials(
    pixels: ByteImage, key: LayoutKey, settings: Settings,
    payload: Bits, coded: Bits, reference: Row, field: RealArray,
) -> list[Row]:
    """Return paired routing and score checks for the marked pixels.

    Reuse field for noise. Decode from received pixels, settings and key.
    Only the evaluator compares payload, coded bits and the reference row.
    """
    decoder = Jpeg35TailDecoder(settings)
    tests: list[tuple[str, str | float, LatticeTest]] = [
        ("base", "", LatticeTest())
    ]
    for name, value in GATE_CHANGES:
        tests.append((name, value, replace(LatticeTest(), **{name: value})))
    variants: list[tuple[str, str | float, BinWeights]] = [
        ("base", "", BinWeights())
    ]
    for name, value in SCORE_CHANGES:
        weights = replace(BinWeights(), **{name: value})
        variants.append((name, value, weights))
    for value in (0.0, 0.025, 0.05, 0.1):
        previous = BinWeights(edge=0, occupancy=0, boost=value, residual=0)
        variants.append(("prior_boost", value, previous))

    weighted = make_receiver_decoder(settings, EDGE_WEIGHTED_RECEIVER)
    rows = []
    for attack in GATE_ATTACKS:
        channel, _ = degrade(pixels, attack, settings.pair, field,
                             period=settings.period)
        suspect = channel / 255
        raw = dct2(split_blocks(suspect, settings.size), decoder.basis)
        common = {
            "image_id": reference["image_id"],
            "key_domain": reference["key_domain"],
            "marked_gray_sha256": reference["marked_gray_sha256"],
            "attack_id": attack.label,
            "received_sha256": hashlib.sha256(channel.tobytes()).hexdigest(),
        }
        fallback = weighted.extract_bits(suspect, key)
        boosted = dct2(split_blocks(high_boost(suspect), settings.size),
                       decoder.basis)

        def bin_reading(weights: BinWeights) -> Reading:
            """Return a blind reading of the same pixels using weights."""
            gaps = decoder.jpeg35_evidence(suspect, raw, boosted, weights)
            return decoder.read_coefficients(boosted, key, soft_gaps=gaps)

        default = bin_reading(BinWeights())
        for name, value, test in tests:
            routed, n, fraction = jpeg35_lattice_stats(raw, test)
            reading = default if routed else fallback
            rows.append({
                **common, "stage": "gate", "parameter": name, "value": value,
                "active": n, "match_fraction": fraction, "routed": routed,
                "raw_errors": int(np.count_nonzero(reading.coded != coded)),
                "net_errors": int(np.sum(reading.payload != payload)),
                "net_bits": int(payload.size),
            })
        if attack.label not in ("jpeg_34", "jpeg_35", "jpeg_36"):
            continue

        routed, n, fraction = jpeg35_lattice_stats(raw)
        for name, value, weights in variants:
            reading = bin_reading(weights) if routed else fallback
            raw_errors = int(np.count_nonzero(reading.coded != coded))
            errors = int(np.count_nonzero(reading.payload != payload))
            if attack.label == "jpeg_35" and name == "base" and (
                not routed
                or errors != int(reference["jpeg35_tail_net_bits_wrong"])
                or raw_errors != int(reference["jpeg35_tail_raw_bits_wrong"])
            ):
                raise ArithmeticError("JPEG 35 score differs from the baseline trial")
            rows.append({
                **common, "stage": "score", "parameter": name, "value": value,
                "active": n, "match_fraction": fraction, "routed": routed,
                "raw_errors": raw_errors, "net_errors": errors,
                "net_bits": int(payload.size),
            })
    return rows


def write_sensitivity(results: Path, rows: list[Row]) -> None:
    """Write LaTeX counts from paired rows to results and return None."""
    cells = {}
    for row in rows:
        key = (row["stage"], row["parameter"], row["value"])
        cells.setdefault(key, []).append(row)

    def errors(name: str = "base", value: float | str = "",
               quality: int = 35) -> int:
        """Return wrong net bits for name and value at JPEG quality."""
        trials = [r for r in cells["score", name, value]
                  if r["attack_id"] == f"jpeg_{quality}"]
        bits = sum(int(r["net_bits"]) for r in trials)
        if len(trials) != 36 or bits != 9216:
            raise ValueError("Expected 18 hosts and two keys per setting")
        return sum(int(r["net_errors"]) for r in trials)

    counts = {}
    for name, values in (
        ("edge", (0, 0.1, 0.4)), ("occupancy", (0, 0.0625, 0.25)),
        ("boost", (0, 0.00625, 0.025)), ("residual", (0, -0.04, -0.16)),
    ):
        counts[name.title()] = " & ".join(
            str(errors(name, value)) for value in values
        )
    counts["Default"] = str(errors())
    counts["FloorLow"] = str(errors("floor", 0.005))
    counts["FloorHigh"] = str(errors("floor", 0.02))
    counts["Prior"] = str(errors("prior_boost", 0.05))
    counts["PriorZero"] = str(errors("prior_boost", 0))
    counts["OccFull"] = str(errors(quality=36))
    counts["OccHalf"] = str(errors("occupancy", 0.0625, 36))
    counts["NoResidual"] = str(errors("residual", 0, 36))

    for label, name, value in (
        ("Default", "base", ""), ("Narrow", "tolerance", 1),
        ("Wide", "tolerance", 2), ("Loose", "agreement", 0.5),
        ("Strict", "agreement", 0.9),
    ):
        trials = cells["gate", name, value]
        target = [r for r in trials if r["attack_id"] == "jpeg_35"]
        others = [r for r in trials if r["attack_id"] != "jpeg_35"]
        if len(target) != 36 or len(others) != 720:
            raise ValueError("Incomplete gate tests")
        counts[label + "Hits"] = str(sum(bool(r["routed"]) for r in target))
        counts[label + "Other"] = str(sum(bool(r["routed"]) for r in others))
        counts[label + "Near"] = str(sum(
            int(r["net_errors"]) for r in others
            if r["attack_id"] in ("jpeg_34", "jpeg_36")
        ))
    gate = cells["gate", "base", ""]
    support = min(int(r["active"]) for r in gate
                  if r["attack_id"] == "jpeg_35")
    counts["Support"] = f"{support:,}"
    for limit in (64, 256):
        other = cells["gate", "minimum", limit]
        if [r["routed"] for r in other] != [r["routed"] for r in gate]:
            raise ArithmeticError("Support threshold changed routing")
    lines = [rf"\newcommand{{\DesignCheck{k}}}{{{v}}}"
             for k, v in counts.items()]
    (results / "design_sensitivity.tex").write_text(
        "\n".join(lines) + "\n", encoding="utf-8", newline="\n",
    )


def diagnostics(input_dir: Path, source: str, seed_label: str,
                results: Path, previous: Path) -> None:
    """Write diagnostic CSVs beside the reference results and return None.

    Read the source images in input_dir and seed all keys and the message
    from seed_label. Read transform image hashes from previous.
    """
    hashes = read_manifest(previous / "hosts.csv")
    paths = sorted(
        (p for p in input_dir.rglob("*")
         if p.is_file() and p.suffix.lower() == ".png"),
        key=lambda p: p.stem,
    )
    if len(paths) != len(hashes) or {p.stem for p in paths} != set(hashes):
        raise ValueError("Expected the full transform image set")
    trials = index_trials(results / "design_trials.csv")
    seed = root_seed(seed_label)
    settings = Settings(OPERATING_PAYLOAD, True, period=OPERATING_PERIOD,
                        soft=True)
    decoder = Decoder(settings)
    payload = stream_rng(seed, 0).integers(
        0, 2, settings.payload_length, dtype=np.int64,
    )
    coded = encode_bits(payload, settings)
    jpeg, blur, sensitivity = [], [], []
    for i, path in enumerate(paths, 1):
        if i in DEV_ORDINALS:
            continue
        host, meta = read_host(path, source)
        if meta["gray_sha256"] != hashes[path.stem]:
            raise ValueError(f"Grayscale checksum mismatch for {path.name}")
        blocks = split_blocks(host, settings.size)
        coeff = dct2(blocks, decoder.basis)
        magnitude = np.mean([np.abs(255 * coeff[..., u, v])
                             for u, v in settings.pair])
        for domain in (PRIMARY_KEY_DOMAIN, VALIDATION_KEY_DOMAIN):
            key = make_layout_key(settings.period, stream_rng(seed, domain))
            pixels = marked_png(
                host, decoder, key, coded, 4, JPEG75_OFFSET_EMBEDDING,
            )
            base = {
                "image_id": path.stem, "key_domain": domain,
                "marked_gray_sha256": hashlib.sha256(
                    pixels.tobytes()
                ).hexdigest(),
            }
            row = jpeg_diagnostics(
                pixels, key, decoder, payload, coded, base, trials,
            )
            row["host_carrier_mean_abs"] = float(magnitude)
            jpeg.append(row)
            field = stream_rng(seed, 2, i, 0).standard_normal(host.shape)
            sensitivity.extend(sensitivity_trials(
                pixels, key, settings, payload, coded, row, field,
            ))
            if domain == PRIMARY_KEY_DOMAIN and i in BLUR_WORDS:
                blur.extend(blur_words(
                    pixels, BLUR_WORDS[i], key, settings, payload, coded,
                    base, trials,
                ))
    write_csv(results / "design_blur_words.csv", blur)
    write_csv(results / "design_jpeg35.csv", jpeg)
    write_csv(results / "design_diagnostics.csv", [summarize(jpeg)])
    write_csv(results / "design_sensitivity.csv", sensitivity)
    write_sensitivity(results, sensitivity)
    print(f"design diagnostics: {len(jpeg)} JPEG pairs, {len(blur)} blur rows")


def main() -> None:
    """Run the sweep or rebuild its summaries from the CLI and return None."""
    from watermarking.analysis import analyze

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path)
    parser.add_argument("--seed", default="reference")
    parser.add_argument(
        "--source", choices=("public-rgb", "grayscale"), default="public-rgb"
    )
    parser.add_argument("--previous-dir", type=Path, default=Path("result"))
    parser.add_argument("--output-dir", type=Path, default=Path("result"))
    parser.add_argument("--from-csv", action="store_true")
    parser.add_argument("--workers", type=int, default=1,
                        help="Parallel hosts to run (default: 1)")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if not args.from_csv:
        if args.input_dir is None:
            parser.error("Full runs require --input-dir")
        run_sweep(
            args.input_dir,
            args.source,
            args.seed,
            args.previous_dir,
            args.output_dir,
            args.workers,
        )
    analyze(args.previous_dir, args.output_dir)
    if not args.from_csv:
        diagnostics(args.input_dir, args.source, args.seed,
                    args.output_dir, args.previous_dir)


if __name__ == "__main__":
    main()
