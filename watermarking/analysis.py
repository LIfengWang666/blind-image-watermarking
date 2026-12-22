"""Validate design joins, reduce trials and select on development."""

from collections import defaultdict
from pathlib import Path

import numpy as np

from watermarking.hosts import write_csv
from watermarking.host_plots import Row
from watermarking.embedding import DEV_ORDINALS, MARGINS_8
from watermarking.channels import EDGE_WEIGHTED_RECEIVER, HIGH_BOOST_RECEIVER
from watermarking.channels import JPEG35_ROUTED_RECEIVER, JPEG35_TAIL_RECEIVER
from watermarking.channels import JPEG75_OFFSET_EMBEDDING, NOISE_TRIALS, PAIR_TARGET_8
from watermarking.channels import PROTECTED_EMBEDDING, PROTECTED_PAIR_TARGET_8, RMSE_LIMIT_8
from watermarking.channels import SLOT_EMBEDDING, STANDARD_EMBEDDING, STANDARD_RECEIVER
from watermarking.channels import read_csv, summarize
from watermarking.designs import BASELINE_PERIOD, BER_LIMIT, BLUR_CHECKS, CAPACITY_LAYOUTS
from watermarking.designs import CODEC_BASELINE_CONFIG, LAYOUT_BASELINE_CONFIG, OFFSETS
from watermarking.designs import OFFSET_BASELINE_CONFIG, OFFSET_VALIDATION_BASELINE_CONFIG
from watermarking.designs import OPERATING_CONFIG, OPERATING_PERIOD, PRIMARY_KEY_DOMAIN
from watermarking.designs import PROBES, PROTECTION_BASELINE_CONFIG
from watermarking.designs import PROTECTION_VALIDATION_BASELINE_CONFIG, QUALITY_FLOOR
from watermarking.designs import RECEIVER_BASELINE_CONFIG
from watermarking.designs import RECEIVER_VALIDATION_BASELINE_CONFIG, ROUTER_BASELINE_CONFIG
from watermarking.designs import ROUTER_VALIDATION_BASELINE_CONFIG, SLOT_BASELINE_CONFIG
from watermarking.designs import SLOT_VALIDATION_BASELINE_CONFIG, TAIL_BASELINE_CONFIG
from watermarking.designs import TAIL_VALIDATION_BASELINE_CONFIG, TARGET, VALIDATION_CONFIG
from watermarking.designs import VALIDATION_KEY_DOMAIN, WEIGHT_BASELINE_CONFIG
from watermarking.designs import WEIGHT_VALIDATION_BASELINE_CONFIG, repeat_config
from watermarking.designs import soft_config

Cell = dict[str, Row]
Groups = dict[tuple[str, str], Cell]
SLOT_CONTROLS = {
    PROTECTION_BASELINE_CONFIG: SLOT_BASELINE_CONFIG,
    PROTECTION_VALIDATION_BASELINE_CONFIG: SLOT_VALIDATION_BASELINE_CONFIG,
}
PROTECTION_CONTROLS = {
    OPERATING_CONFIG: PROTECTION_BASELINE_CONFIG,
    VALIDATION_CONFIG: PROTECTION_VALIDATION_BASELINE_CONFIG,
}
COUNTS = (
    "raw_errors",
    "raw_denominator",
    "final_errors",
    "final_denominator",
    "zero_votes",
    "codewords_0",
    "codewords_1",
    "codewords_ge2",
)


def check_shrinkage(point: Row, control: Row) -> None:
    """Check point's slot and 8-bit data against control and return None."""
    if any(point[f] != control[f] for f in (
        "image_id", "partition", "host_gray_sha256", "key_domain",
        "payload_bits", "coded_bits", "layout_period", "tau8",
        "decoder_mode", "receiver_mode", "mode_a", "mode_b",
    )):
        raise ValueError("Slot comparison altered the host or receiver")
    alpha = float(point["shrink_alpha"])
    prior = float(control["before_rmse8"])
    saved = float(point["before_psnr_db"])
    mse8 = float(point["before_mse8"])
    rmse8 = float(point["before_rmse8"])
    pair = float(point["pair_mse8"])
    offset = float(point["offset_mse8"])
    bound = float(point["zero_margin_mse8"])
    wrong = int(point["wrong_float_sign"])
    below = int(point["below_target_gap"])
    protected = point["embedding_mode"] == PROTECTED_EMBEDDING
    budget = PROTECTED_PAIR_TARGET_8 if protected else PAIR_TARGET_8
    pilot = float(point["pilot_pair_mse8"])
    check_protection(point, protected, alpha < 1)
    same = point["marked_gray_sha256"] == control["marked_gray_sha256"]
    expected_db = 20 * np.log10(255 / rmse8) if rmse8 > 0 else np.inf
    unchanged = (
        prior == rmse8 and point["before_ssim"] == control["before_ssim"]
    )
    if (
        not 0 <= alpha <= 1
        or (prior <= RMSE_LIMIT_8 and alpha < 1)
        or (alpha == 1 and not same)
        or (same and not unchanged)
        or not 0 <= rmse8 <= 255
        or abs(rmse8 ** 2 - mse8) > 1e-9
        or not np.isclose(saved, expected_db, rtol=0, atol=1e-9)
        or not np.isfinite(mse8 + pair + offset + bound)
        or min(pair, offset, bound) < 0
        or float(point["pair_budget8"]) != budget
        or not np.isfinite(pilot) or not 0 <= pilot <= pair + 1e-9
        or (0 < alpha < 1 and abs(pilot - budget ** 2) > 1e-9)
        or (wrong == 0 and pair + 1e-9 < bound)
        or not 0 <= float(point["slot_sum_max_abs"]) < 1e-8
        or not 0 <= wrong <= below <= int(point["host_blocks"])
        or (alpha == 1 and below)
    ):
        raise ArithmeticError(
            f"Invalid slot adjustment for {point['config_id']} "
            f"on {point['image_id']}"
        )


def check_protection(point: Row, enabled: bool, triggered: bool) -> None:
    """Check pilot data for point and return None.

    The enabled flag identifies the protected encoder. The triggered flag
    indicates whether shrinkage was applied, even if no slot needed repair.
    """
    fields = ("pilot_raw_34", "pilot_raw_35", "pilot_raw_36")
    count = int(point["protected_slots"]) if enabled else 0
    pair = float(point["pair_mse8"])
    pilot = float(point["pilot_pair_mse8"])
    if not enabled and point["protected_slots"] != "":
        raise ValueError("An unprotected design has a protection count")
    if enabled and triggered:
        errors = [int(point[f]) for f in fields]
        limit = min(sum(errors), int(point["coded_bits"]))
        if min(errors) < 0 or not max(errors) <= count <= limit:
            raise ArithmeticError("Invalid union of JPEG pilot errors")
    elif count or any(point[f] != "" for f in fields):
        raise ValueError("Unexpected JPEG diagnostics for a skipped pilot")
    if not count and abs(pilot - pair) > 1e-9:
        raise ArithmeticError("Pair energy changed without protected slots")


def validate(
    previous: Path, fidelity: list[Row], trials: list[Row]
) -> list[Row]:
    """Return checks on fidelity and trials against the previous results.

    Invalid joins, counts or numerical identities raise errors. Performance
    checks report their measured status without filtering any observations.
    """
    hosts = sorted({str(r["image_id"]) for r in fidelity})
    designs = {str(r["config_id"]) for r in fidelity}
    images = {(r["image_id"], r["config_id"]): r for r in fidelity}
    if len(hosts) != 24 or len(images) != len(fidelity):
        raise ValueError("Incomplete or duplicated image/configuration keys")
    dev_hosts = {hosts[i - 1] for i in DEV_ORDINALS}
    expected = {(h, c) for h in hosts for c in designs}
    if set(images) != expected:
        raise ValueError("Missing paired image and configuration")
    extended = {
        repeat_config(k, period, margin)
        for k, period in CAPACITY_LAYOUTS if period == OPERATING_PERIOD
        for margin in MARGINS_8
    }
    expanded = [r for r in fidelity if r["config_id"] in extended]
    if (
        not extended <= designs
        or any(
            row["layout_period"] != str(OPERATING_PERIOD)
            or row["pilot_config_id"]
            or int(row["min_votes"]) != 24
            or int(row["max_votes"]) != 24
            for row in expanded
        )
    ):
        raise ValueError("Incomplete 32-block periods or incompatible votes")
    protected_designs = set(PROTECTION_CONTROLS)
    slot_designs = set(SLOT_CONTROLS)
    tail_designs = set(SLOT_CONTROLS.values())
    routed_designs = {TAIL_BASELINE_CONFIG, TAIL_VALIDATION_BASELINE_CONFIG}
    weighted_designs = {ROUTER_BASELINE_CONFIG,
                        ROUTER_VALIDATION_BASELINE_CONFIG}
    boost_designs = {WEIGHT_BASELINE_CONFIG, WEIGHT_VALIDATION_BASELINE_CONFIG}
    offset_designs = tail_designs | routed_designs | weighted_designs
    offset_designs |= protected_designs | slot_designs | boost_designs | {
        RECEIVER_BASELINE_CONFIG, RECEIVER_VALIDATION_BASELINE_CONFIG,
    }
    validation_designs = {
        VALIDATION_CONFIG, PROTECTION_VALIDATION_BASELINE_CONFIG,
        SLOT_VALIDATION_BASELINE_CONFIG,
        TAIL_VALIDATION_BASELINE_CONFIG,
        ROUTER_VALIDATION_BASELINE_CONFIG,
        WEIGHT_VALIDATION_BASELINE_CONFIG,
        RECEIVER_VALIDATION_BASELINE_CONFIG, OFFSET_VALIDATION_BASELINE_CONFIG,
    }
    soft_designs = (
        {soft_config(tau8) for tau8 in MARGINS_8}
        | offset_designs | validation_designs
    )
    soft_rows = [r for r in fidelity if r["config_id"] in soft_designs]
    embedding_modes = dict.fromkeys(offset_designs, JPEG75_OFFSET_EMBEDDING)
    embedding_modes.update(dict.fromkeys(slot_designs, SLOT_EMBEDDING))
    embedding_modes.update(
        dict.fromkeys(protected_designs, PROTECTED_EMBEDDING)
    )
    if any(
        r["embedding_mode"] != embedding_modes.get(
            r["config_id"], STANDARD_EMBEDDING
        )
        for r in fidelity
    ):
        raise ValueError("Embedding metadata does not match the configuration")
    receiver_modes = dict.fromkeys(weighted_designs, EDGE_WEIGHTED_RECEIVER)
    receiver_modes.update(dict.fromkeys(boost_designs, HIGH_BOOST_RECEIVER))
    receiver_modes.update(
        dict.fromkeys(routed_designs, JPEG35_ROUTED_RECEIVER)
    )
    receiver_modes.update(
        dict.fromkeys(tail_designs | slot_designs | protected_designs,
                      JPEG35_TAIL_RECEIVER)
    )
    if any(
        r["receiver_mode"] != receiver_modes.get(
            r["config_id"], STANDARD_RECEIVER
        )
        for r in fidelity
    ):
        raise ValueError("Receiver metadata does not match the configuration")
    if (
        not soft_designs <= designs
        or any(
            r["layout_period"] != str(OPERATING_PERIOD)
            or r["decoder_mode"] != "soft"
            or r["codec"] != "hamming74"
            or int(r["key_domain"]) != (
                VALIDATION_KEY_DOMAIN if r["config_id"] in validation_designs
                else PRIMARY_KEY_DOMAIN
            )
            or (r["config_id"] in offset_designs and int(r["tau8"]) != 4)
            or (r["mode_a"], r["mode_b"]) != ("2,3", "3,2")
            or int(r["coded_bits"]) != 448
            or int(r["min_votes"]) != 12
            or int(r["max_votes"]) != 18
            or r["pilot_config_id"]
            for r in soft_rows
        )
    ):
        raise ValueError("Incomplete soft designs or invalid Hamming votes")
    paired_images = 0
    for config, control in (
        (SLOT_BASELINE_CONFIG, TAIL_BASELINE_CONFIG),
        (SLOT_VALIDATION_BASELINE_CONFIG, TAIL_VALIDATION_BASELINE_CONFIG),
        (TAIL_BASELINE_CONFIG, ROUTER_BASELINE_CONFIG),
        (TAIL_VALIDATION_BASELINE_CONFIG, ROUTER_VALIDATION_BASELINE_CONFIG),
        (ROUTER_BASELINE_CONFIG, WEIGHT_BASELINE_CONFIG),
        (ROUTER_VALIDATION_BASELINE_CONFIG,
         WEIGHT_VALIDATION_BASELINE_CONFIG),
        (WEIGHT_BASELINE_CONFIG, RECEIVER_BASELINE_CONFIG),
        (WEIGHT_VALIDATION_BASELINE_CONFIG,
         RECEIVER_VALIDATION_BASELINE_CONFIG),
    ):
        for host in hosts:
            point = images[host, config]
            reference = images[host, control]
            if any(point[f] != reference[f] for f in (
                "marked_gray_sha256", "before_psnr_db", "before_ssim",
                "key_domain", "tau8", "payload_bits", "embedding_mode",
                "layout_period", "decoder_mode", "coded_bits",
            )):
                raise ValueError("Receiver comparison altered the embedding")
            paired_images += 1
    slot_pairs = 0
    quality_pass = True
    for config, middle in PROTECTION_CONTROLS.items():
        for host in hosts:
            control = images[host, SLOT_CONTROLS[middle]]
            for design in (middle, config):
                point = images[host, design]
                check_shrinkage(point, control)
                if float(point["before_psnr_db"]) <= QUALITY_FLOOR:
                    quality_pass = False
                slot_pairs += 1
    pilot = read_csv(previous / "pilot_trials.csv")
    pilot.extend(read_csv(previous / "pilot_lower_trials.csv"))
    archive = read_csv(previous / "channel_trials.csv")
    pilot_index = {
        (r["image_id"], r["config_id"], r["channel"], int(r["trial"])): r
        for r in pilot
    }
    channel_index = {
        (r["image_id"], r["config_id"], r["attack_id"], int(r["trial"])): r
        for r in archive
    }
    if len(pilot_index) != len(pilot) or len(channel_index) != len(archive):
        raise ValueError("Duplicate keys in an earlier experiment")
    tags = {
        (a.label, t)
        for a in PROBES
        for t in range(NOISE_TRIALS if a.channel == "noise" else 1)
    }
    expected_channels = {key for key in channel_index if key[:2] in images and key[2:] in tags}
    channels = {"clean": "clean", "noise_4": "noise4", "jpeg_75": "jpeg75"}
    mid = {key for key, item in images.items() if item["band"] == "mid"}
    expected_pilot = {
        key
        for key in pilot_index
        if key[:2] in mid and key[2] in set(channels.values())
    }
    checked2, checked3, seen = set(), set(), set()
    checked_offset_quantizers = 0
    checked_final_blurs = 0
    quantizers_match = True
    blur_pass = True
    jpeg_designs = protected_designs | slot_designs | tail_designs
    jpeg_errors = {}
    for item in trials:
        h, c = item["image_id"], item["config_id"]
        a, t = str(item["attack_id"]), int(item["trial"])
        key = (h, c, a, t)
        row = images[h, c]
        if key in seen or (a, t) not in tags:
            raise ValueError(f"Invalid or duplicated trial {key}")
        seen.add(key)
        partition = "development" if h in dev_hosts else "held_out"
        if (
            item["partition"] != partition
            or row["partition"] != partition
            or any(
                item[f] != row[f]
                for f in (
                    "marked_gray_sha256",
                    "before_psnr_db",
                    "before_ssim",
                    "band",
                    "layout_period",
                    "key_domain",
                    "decoder_mode",
                    "embedding_mode",
                    "receiver_mode",
                    "coded_bits",
                    "payload_bits",
                    "pilot_config_id",
                )
            )
        ):
            raise ValueError(
                f"Fidelity, payload or partition mismatch at {key}"
            )
        if c in offset_designs and a == "jpeg_75":
            if (int(item["jpeg_q_a"]), int(item["jpeg_q_b"])) != (12, 11):
                quantizers_match = False
            checked_offset_quantizers += 1
        if a == "jpeg_35" and c in jpeg_designs:
            jpeg_errors[h, c] = (
                int(item["raw_errors"]), int(item["final_errors"])
            )
        if c in protected_designs and a in BLUR_CHECKS:
            if int(item["final_errors"]):
                blur_pass = False
            checked_final_blurs += 1
        for tag, size in (("raw", "coded_bits"), ("final", "payload_bits")):
            errors = int(item[f"{tag}_errors"])
            total = int(item[f"{tag}_denominator"])
            if (
                total != int(row[size])
                or not 0 <= errors <= total
                or float(item[f"{tag}_ber"]) != errors / total
            ):
                raise ArithmeticError(f"Invalid {tag} BER at {key}")
        if key in expected_channels:
            prior = channel_index[key]
            if item["marked_gray_sha256"] != prior[
                "marked_gray_sha256"
            ] or any(int(item[f]) != int(prior[f]) for f in COUNTS):
                raise ArithmeticError(f"channel mismatch at {key}")
            checked3.add(key)
        pilot_key = (h, c, channels.get(a, ""), t)
        if pilot_key in expected_pilot:
            if any(int(item[f]) != int(pilot_index[pilot_key][f]) for f in COUNTS):
                raise ArithmeticError(f"pilot mismatch at {key}")
            checked2.add(pilot_key)
        item["before_psnr_db"] = float(item["before_psnr_db"])
        item["before_ssim"] = float(item["before_ssim"])
    if (
        len(seen) != len(images) * len(tags)
        or checked2 != expected_pilot
        or checked3 != expected_channels
        or not checked2
        or not checked3
    ):
        raise ValueError("Missing grid cells or pilot/channel cross-checks")
    comparisons = 0
    jpeg_pass = True
    for config, middle in PROTECTION_CONTROLS.items():
        for host in hosts:
            raw, net = jpeg_errors[host, config]
            for control in (middle, SLOT_CONTROLS[middle]):
                prior_raw, prior_net = jpeg_errors[host, control]
                if raw > prior_raw or net > prior_net:
                    jpeg_pass = False
                comparisons += 1
    checks = (
        ("unique paired host designs", len(images), True),
        ("complete distinct trials", len(seen), True),
        ("32-block layouts with exactly 24 repeat votes", len(expanded), True),
        ("32-block layouts with 12 to 18 Hamming votes", len(soft_rows), True),
        ("JPEG 75 offset carrier quantizers", checked_offset_quantizers,
         quantizers_match),
        ("identical PNGs across matched receiver settings", paired_images,
         True),
        ("slot sums and paired PNG quality above 40 dB", slot_pairs,
         quality_pass),
        ("non-increasing JPEG 35 raw and net errors", comparisons, jpeg_pass),
        ("zero errors at three final blur levels", checked_final_blurs,
         blur_pass),
        ("pilot matching counter records", len(checked2), True),
        ("channel matching hash and counter records", len(checked3), True),
    )
    return [
        {"check": label, "observations": n, "passed": passed}
        for label, n, passed in checks
    ]


def candidates(groups: Groups) -> list[Row]:
    """Return eligibility flags per split and design from channel groups."""
    rows = []
    codes = [
        repeat_config(k, period, tau8)
        for k, period in CAPACITY_LAYOUTS for tau8 in MARGINS_8
    ]
    codes.extend(soft_config(tau8) for tau8 in MARGINS_8)
    codes.extend((
        OFFSET_VALIDATION_BASELINE_CONFIG,
        RECEIVER_BASELINE_CONFIG, RECEIVER_VALIDATION_BASELINE_CONFIG,
        WEIGHT_BASELINE_CONFIG, WEIGHT_VALIDATION_BASELINE_CONFIG,
        ROUTER_BASELINE_CONFIG, ROUTER_VALIDATION_BASELINE_CONFIG,
        TAIL_BASELINE_CONFIG, TAIL_VALIDATION_BASELINE_CONFIG,
        SLOT_BASELINE_CONFIG, SLOT_VALIDATION_BASELINE_CONFIG,
        PROTECTION_BASELINE_CONFIG, PROTECTION_VALIDATION_BASELINE_CONFIG,
        OPERATING_CONFIG, VALIDATION_CONFIG,
    ))
    for partition in ("development", "held_out"):
        for config in codes:
            cell = groups[partition, config]
            clean = cell["clean"]
            worst = max(TARGET, key=lambda a: float(cell[a]["final_ber"]))
            loss = float(cell[worst]["final_ber"])
            quality = float(clean["before_psnr_median_db"])
            exact = int(clean["final_errors"]) == 0
            loss_with_offsets = max(
                loss, *(float(cell[a]["final_ber"]) for a in OFFSETS)
            )
            rows.append(
                {
                    "partition": partition,
                    "config_id": config,
                    "payload_bits": int(clean["payload_bits"]),
                    "coded_bits": int(clean["coded_bits"]),
                    "codec": clean["codec"],
                    "layout_period": int(clean["layout_period"]),
                    "key_domain": int(clean["key_domain"]),
                    "decoder_mode": clean["decoder_mode"],
                    "embedding_mode": clean["embedding_mode"],
                    "receiver_mode": clean["receiver_mode"],
                    "tau8": int(clean["tau8"]),
                    "median_psnr_db": quality,
                    "median_ssim": clean["before_ssim_median"],
                    "clean_all_correct": exact,
                    "worst_target": worst,
                    "worst_target_ber": loss,
                    "worst_with_offsets": loss_with_offsets,
                    "meets_quality": quality >= QUALITY_FLOOR,
                    "eligible": exact
                    and quality >= QUALITY_FLOOR
                    and loss <= BER_LIMIT,
                    "eligible_with_offsets": exact
                    and quality >= QUALITY_FLOOR
                    and loss_with_offsets <= BER_LIMIT,
                }
            )
    return rows


def select(dev: list[Row]) -> Row:
    """Return the best feasible design in dev or its lowest-loss fallback."""
    if not dev or any(r["partition"] != "development" for r in dev):
        raise ValueError("Selection requires development data exclusively")
    feasible = [r for r in dev if r["eligible"]]
    pool = feasible or [
        r for r in dev if r["meets_quality"] and r["clean_all_correct"]
    ]
    if not pool:
        raise ValueError(
            "No tested design preserves the quality and clean controls"
        )
    if not feasible:
        return min(
            pool,
            key=lambda r: (
                float(r["worst_target_ber"]),
                -int(r["payload_bits"]),
                int(r["tau8"]),
            ),
        )
    return min(
        pool,
        key=lambda r: (
            -int(r["payload_bits"]),
            int(r["tau8"]),
            float(r["worst_target_ber"]),
            str(r["config_id"]),
        ),
    )


def hand_check(sample: Row) -> None:
    """Test repeat weighting using sample metadata and return None."""
    rows = []
    for image, attempts, errors, quality in (("A", 3, 0, 40), ("B", 1, 1, 44)):
        for t in range(attempts):
            rows.append(
                {
                    **sample,
                    "image_id": image,
                    "trial": t,
                    "before_psnr_db": quality,
                    "raw_ber": errors / 32,
                    "final_ber": errors / 32,
                    "raw_errors": errors,
                    "final_errors": errors,
                    "raw_denominator": 32,
                    "final_denominator": 32,
                }
            )
    answer = summarize(rows)[0]
    if (
        answer["before_psnr_median_db"] != 42
        or answer["final_ber"] != 1 / 64
        or answer["final_errors"] / answer["final_denominator"] != 1 / 128
    ):
        raise ArithmeticError("Unequal-repeat hand check failed")


def analyze(previous: Path, output: Path) -> None:
    """Check previous results, write design summaries in output and return None."""
    from watermarking.design_plots import render

    fidelity = read_csv(output / "design_fidelity.csv")
    trials = read_csv(output / "design_trials.csv")
    checks = validate(previous, fidelity, trials)
    hand_check(trials[0])
    checks.append(
        {
            "check": "unequal-repeat hand example",
            "observations": 4,
            "passed": True,
        }
    )
    summary = summarize(trials)
    metadata = {
        r["config_id"]: {
            "layout_period": int(r["layout_period"]),
            "key_domain": int(r["key_domain"]),
            "decoder_mode": r["decoder_mode"],
            "embedding_mode": r["embedding_mode"],
            "receiver_mode": r["receiver_mode"],
        }
        for r in fidelity
    }
    image_ber: dict[tuple[str, str, str, str], list[float]] = defaultdict(list)
    for trial in trials:
        key = tuple(
            str(trial[f])
            for f in ("partition", "config_id", "attack_id", "image_id")
        )
        image_ber[key].append(float(trial["final_ber"]))
    host_max: dict[tuple[str, ...], tuple[float, str]] = {}
    for key, repeats in image_ber.items():
        score = float(np.mean(repeats))
        if key[:3] not in host_max or score > host_max[key[:3]][0]:
            host_max[key[:3]] = (score, key[-1])
    groups: Groups = defaultdict(dict)
    for item in summary:
        key = tuple(
            str(item[f]) for f in ("partition", "config_id", "attack_id")
        )
        max_host_ber, max_host_id = host_max[key]
        item["final_ber_max_host"] = max_host_ber
        item["max_ber_host_id"] = max_host_id
        item.update(metadata[item["config_id"]])
        groups[str(item["partition"]), str(item["config_id"])][
            str(item["attack_id"])
        ] = item
    grid = candidates(groups)
    dev = [r for r in grid if r["partition"] == "development"]
    baseline = select([row for row in dev
                       if row["layout_period"] == BASELINE_PERIOD])
    revised, = [row for row in dev if row["config_id"] == OPERATING_CONFIG]
    layout_baseline, = [
        row for row in dev if row["config_id"] == LAYOUT_BASELINE_CONFIG
    ]
    codec_baseline, = [
        row for row in dev if row["config_id"] == CODEC_BASELINE_CONFIG
    ]
    validation, = [
        row for row in dev if row["config_id"] == VALIDATION_CONFIG
    ]
    operating = []
    for row in grid:
        config = str(row["config_id"])
        row["development_pick"] = config == baseline["config_id"]
        row["selected_design"] = config == revised["config_id"]
        row["layout_baseline"] = config == layout_baseline["config_id"]
        row["codec_baseline"] = config == CODEC_BASELINE_CONFIG
        row["validation_design"] = config == VALIDATION_CONFIG
        row["offset_baseline"] = config == OFFSET_BASELINE_CONFIG
        row["offset_validation_baseline"] = config == (
            OFFSET_VALIDATION_BASELINE_CONFIG
        )
        row["receiver_baseline"] = config == RECEIVER_BASELINE_CONFIG
        row["receiver_validation_baseline"] = config == (
            RECEIVER_VALIDATION_BASELINE_CONFIG
        )
        row["weight_baseline"] = config == WEIGHT_BASELINE_CONFIG
        row["weight_validation_baseline"] = config == (
            WEIGHT_VALIDATION_BASELINE_CONFIG
        )
        row["router_baseline"] = config == ROUTER_BASELINE_CONFIG
        row["router_validation_baseline"] = config == (
            ROUTER_VALIDATION_BASELINE_CONFIG
        )
        row["tail_baseline"] = config == TAIL_BASELINE_CONFIG
        row["tail_validation_baseline"] = config == (
            TAIL_VALIDATION_BASELINE_CONFIG
        )
        row["slot_baseline"] = config == SLOT_BASELINE_CONFIG
        row["slot_validation_baseline"] = config == (
            SLOT_VALIDATION_BASELINE_CONFIG
        )
        row["protection_baseline"] = config == PROTECTION_BASELINE_CONFIG
        row["protection_validation_baseline"] = (
            config == PROTECTION_VALIDATION_BASELINE_CONFIG
        )
        if config in (
            PROTECTION_BASELINE_CONFIG, PROTECTION_VALIDATION_BASELINE_CONFIG,
            SLOT_BASELINE_CONFIG, SLOT_VALIDATION_BASELINE_CONFIG,
            TAIL_BASELINE_CONFIG, TAIL_VALIDATION_BASELINE_CONFIG,
            ROUTER_BASELINE_CONFIG, ROUTER_VALIDATION_BASELINE_CONFIG,
            WEIGHT_BASELINE_CONFIG, WEIGHT_VALIDATION_BASELINE_CONFIG,
            RECEIVER_BASELINE_CONFIG, RECEIVER_VALIDATION_BASELINE_CONFIG,
            OPERATING_CONFIG, CODEC_BASELINE_CONFIG, LAYOUT_BASELINE_CONFIG,
            VALIDATION_CONFIG, OFFSET_BASELINE_CONFIG,
            OFFSET_VALIDATION_BASELINE_CONFIG, baseline["config_id"],
        ):
            cell = groups[str(row["partition"]), config]
            for attack, stats in cell.items():
                operating.append(
                    {
                        **stats,
                        "in_target": attack in TARGET,
                        "in_blur_check": attack in BLUR_CHECKS,
                        "meets_quality": row["meets_quality"],
                        "clean_all_correct": row["clean_all_correct"],
                        "design_meets_targets": row["eligible"],
                        "development_pick": row["development_pick"],
                        "selected_design": row["selected_design"],
                        "layout_baseline": row["layout_baseline"],
                        "codec_baseline": row["codec_baseline"],
                        "validation_design": row["validation_design"],
                        "offset_baseline": row["offset_baseline"],
                        "offset_validation_baseline": row[
                            "offset_validation_baseline"
                        ],
                        "receiver_baseline": row["receiver_baseline"],
                        "receiver_validation_baseline": row[
                            "receiver_validation_baseline"
                        ],
                        "weight_baseline": row["weight_baseline"],
                        "weight_validation_baseline": row[
                            "weight_validation_baseline"
                        ],
                        "router_baseline": row["router_baseline"],
                        "router_validation_baseline": row[
                            "router_validation_baseline"
                        ],
                        "tail_baseline": row["tail_baseline"],
                        "tail_validation_baseline": row[
                            "tail_validation_baseline"
                        ],
                        "slot_baseline": row["slot_baseline"],
                        "slot_validation_baseline": row[
                            "slot_validation_baseline"
                        ],
                        "protection_baseline": row["protection_baseline"],
                        "protection_validation_baseline": row[
                            "protection_validation_baseline"
                        ],
                        "net_bpp": float(
                            next(
                                f["net_bpp"]
                                for f in fidelity
                                if f["config_id"] == config
                            )
                        ),
                    }
                )
    for name, table in (
        ("summary", summary),
        ("grid", grid),
        ("operating_point", operating),
        ("checks", checks),
    ):
        write_csv(output / f"design_{name}.csv", table)
    render(output, groups, grid, revised, layout_baseline, baseline,
           codec_baseline, validation, trials)
    print(
        f"{revised['config_id']} (revised), {baseline['config_id']} "
        f"(development pick), {len(fidelity)} marked images, "
        f"{len(trials)} trials, {len(summary)} conditions",
        flush=True,
    )
