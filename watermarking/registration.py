"""Test blind registration and inspect repeated word errors on kodim09."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import partial
import hashlib
from itertools import product
import math
from pathlib import Path

import numpy as np

from watermarking.hosts import read_host, write_csv
from watermarking.host_plots import Row
from watermarking.embedding import DEV_ORDINALS, read_manifest
from watermarking.channels import EDGE_WEIGHTED_RECEIVER, HIGH_BOOST_RECEIVER
from watermarking.channels import JPEG35_ROUTED_RECEIVER, JPEG35_TAIL_RECEIVER
from watermarking.channels import JPEG75_OFFSET_EMBEDDING, PROTECTED_EMBEDDING, SLOT_EMBEDDING
from watermarking.channels import STANDARD_EMBEDDING, STANDARD_RECEIVER, make_receiver_decoder
from watermarking.channels import marked_png, read_csv
from watermarking.attacks import crop_pixels, crop_window
from watermarking.designs import BER_LIMIT, PRIMARY_KEY_DOMAIN, VALIDATION_KEY_DOMAIN
from watermarking.transforms import RealArray, split_blocks
from watermarking.watermark import Bits, Decoder, LayoutKey, SCORE_ZERO_ATOL, Settings
from watermarking.watermark import encode_bits, jpeg_roundtrip, make_layout
from watermarking.watermark import make_layout_key, root_seed, stream_rng

Origin = tuple[int, int]
CANDIDATES = tuple(product(range(10), repeat=2))
GUARDS = ((0, 10), (10, 0), (10, 10))
PATCH = 32
AREA = 0.75
DESIGN_ROLES = (
    "selected", "previous", "reference", "validation",
    "offset_baseline", "offset_validation_baseline",
    "receiver_baseline", "receiver_validation_baseline",
    "weight_baseline", "weight_validation_baseline",
    "router_baseline", "router_validation_baseline",
    "tail_baseline", "tail_validation_baseline",
    "slot_baseline", "slot_validation_baseline",
    "protection_baseline", "protection_validation_baseline",
)
REFERENCE_CONFIG = "k128_repeat_t2"


def rephase(key: LayoutKey, period: int, first: Origin) -> LayoutKey:
    """Return a key shifted to the first block of a periodic tile."""
    shift = (-first[0], -first[1])
    perm = key.permutation.reshape(period, period)
    sign = key.polarity.reshape(period, period)
    return LayoutKey(np.roll(perm, shift, (0, 1)).ravel(),
                     np.roll(sign, shift, (0, 1)).ravel())


def registration(suspect: RealArray, key: LayoutKey,
                 decoder: Decoder) -> tuple[Origin, Bits, float, float]:
    """Return the crop origin, payload and top two scores from pixels.

    Search the raw suspect crop using the key and decoder settings.
    Apply the decoder to the aligned pixels after choosing the layout
    phase. Neither step receives the true origin or message.
    """
    settings = decoder.settings
    size = settings.size
    (u, v), (w, z) = settings.pair
    basis = decoder.basis
    atom = np.outer(basis[u], basis[v]) - np.outer(basis[w], basis[z])
    # Leave up to size-1 leading pixels for each possible block alignment.
    common = tuple((n - size + 1) // size for n in suspect.shape)
    if min(common) < PATCH:
        raise ValueError("The crop must contain the common 32x32 block patch")
    row0, col0 = ((n - PATCH) // 2 for n in common)
    gaps = {}
    templates = {}
    scores = []
    for top, left in CANDIDATES:
        dy, dx = -top % size, -left % size
        if (dy, dx) not in gaps:
            y = dy + row0 * size
            x = dx + col0 * size
            side = PATCH * size
            blocks = split_blocks(suspect[y:y + side, x:x + side], size)
            # Each projection equals the difference of the two DCT modes.
            gap = np.einsum("rcmn,mn->rc", blocks, atom).ravel()
            gaps[dy, dx] = gap, float(np.abs(gap).sum())
        gap, norm = gaps[dy, dx]
        first = ((top + dy) // size + row0, (left + dx) // size + col0)
        if first not in templates:
            local_key = rephase(key, settings.period, first)
            tile = make_layout((PATCH, PATCH), settings, local_key)
            templates[first] = tile.index.ravel(), tile.sign.ravel()
        slots, polarity = templates[first]
        sums = np.bincount(slots, weights=polarity * gap,
                           minlength=settings.coded_length)
        # Use order-independent summation so a slot permutation cannot
        # break an exact tie between candidate origins.
        score = (math.fsum(np.abs(sums)) / norm
                 if norm > gap.size * SCORE_ZERO_ATOL else 0.0)
        scores.append(float(score))

    # np.argmax returns the first row-major candidate on a tie.
    best = int(np.argmax(scores))
    top, left = CANDIDATES[best]
    dy, dx = -top % size, -left % size
    first = ((top + dy) // size, (left + dx) // size)
    local_key = rephase(key, settings.period, first)
    reading = decoder.extract_bits(suspect[dy:, dx:], local_key)
    return (CANDIDATES[best], reading.payload, scores[best],
            float(np.partition(scores, -2)[-2]))


def matched_design(row: Row) -> tuple[Settings, int, int, str, str]:
    """Return settings, margin, key ID and both modes for an design row."""
    config = str(row["config_id"])
    k = int(row["payload_bits"])
    codec = str(row.get("codec", "repeat"))
    mode = str(row.get("decoder_mode", "hard"))
    period = int(row.get("layout_period", 16))
    domain = int(row.get("key_domain", PRIMARY_KEY_DOMAIN))
    embedding = str(row.get("embedding_mode", STANDARD_EMBEDDING))
    receiver = str(row.get("receiver_mode", STANDARD_RECEIVER))
    protected = embedding == PROTECTED_EMBEDDING
    shrink = protected or embedding == SLOT_EMBEDDING
    use_offset = shrink or embedding == JPEG75_OFFSET_EMBEDDING
    routed = receiver in (JPEG35_ROUTED_RECEIVER, JPEG35_TAIL_RECEIVER)
    weighted = routed or receiver == EDGE_WEIGHTED_RECEIVER
    boost = weighted or receiver == HIGH_BOOST_RECEIVER
    stem = config.split("_key", 1)[0].removesuffix("_protect")
    stem = stem.removesuffix("_slot")
    stem = stem.removesuffix("_tail")
    stem = stem.removesuffix("_j35route")
    stem = stem.removesuffix("_edge")
    stem = stem.removesuffix("_rxboost")
    stem = stem.removesuffix("_j75offset")
    tau8 = int(row.get("tau8", stem.rsplit("_t", 1)[-1]))
    hamming, soft = codec == "hamming74", mode == "soft"
    settings = Settings(k, hamming, period=period, soft=soft)
    period_part = "" if period == 16 else f"_p{period}"
    decoder_part = "_soft" if soft else ""
    key_part = "" if domain == PRIMARY_KEY_DOMAIN else f"_key{domain}"
    embedding_part = "_j75offset" if use_offset else ""
    receiver_part = "_rxboost" if boost else ""
    if weighted:
        receiver_part += "_edge"
    if routed:
        receiver_part += "_j35route"
    if receiver == JPEG35_TAIL_RECEIVER:
        receiver_part += "_tail"
    slot_part = "_slot" if shrink else ""
    if protected:
        slot_part += "_protect"
    expected = (
        f"k{k}_{codec}{decoder_part}{period_part}_t{tau8}"
        f"{embedding_part}{receiver_part}{slot_part}{key_part}"
    )
    if (codec not in ("repeat", "hamming74")
            or mode not in ("repeat", "hard", "soft")
            or (soft and not hamming)
            or (mode == "repeat" and hamming)
            or (embedding != STANDARD_EMBEDDING and not use_offset)
            or (shrink and receiver != JPEG35_TAIL_RECEIVER)
            or receiver not in (STANDARD_RECEIVER, HIGH_BOOST_RECEIVER,
                                EDGE_WEIGHTED_RECEIVER,
                                JPEG35_ROUTED_RECEIVER,
                                JPEG35_TAIL_RECEIVER)
            or (boost and not use_offset)
            or (use_offset and (k, tau8, period, soft) != (256, 4, 32, True))
            or int(row.get("coded_bits", settings.coded_length))
            != settings.coded_length or config != expected):
        raise ValueError("registration requires matching design settings and key")
    return settings, tau8, domain, embedding, receiver


def grouped_ber(
    rows: list[Row], group_fields: tuple[str, ...], k: int
) -> dict[tuple[str, ...], float]:
    """Return BER by group_fields for trial rows with k message bits."""
    errors: dict[tuple[str, ...], list[int]] = defaultdict(list)
    for row in rows:
        key = tuple(str(row[f]) for f in group_fields)
        errors[key].append(int(row["registered_errors"]))
    return {key: sum(bits) / (len(bits) * k) for key, bits in errors.items()}


def experiment(input_dir: Path, previous: Path, seed_label: str,
               source: str, point: Row, role: str) -> list[Row]:
    """Return paired trials for an design point, role and seeded hosts.

    Read input_dir in source mode. Derive the message and layout from
    seed_label, reproduce the design point and verify the marked images
    against the previous design digests. The role labels each comparison.
    """
    config = str(point["config_id"])
    quality = read_csv(previous / "design_fidelity.csv")
    fidelity = {r["image_id"]: r for r in quality if r["config_id"] == config}
    old = {(r["image_id"], int(r["crop_top"]), int(r["crop_left"])):
           int(r["final_errors"]) for r in read_csv(previous / "design_trials.csv")
           if r["config_id"] == config and r["channel"] == "crop"}
    manifest = read_manifest(previous / "hosts.csv")
    paths = sorted((p for p in input_dir.rglob("*") if p.is_file()
                    and p.suffix.lower() == ".png"), key=lambda p: p.stem)
    if ([p.stem for p in paths] != sorted(manifest)
            or set(fidelity) != set(manifest) or len(old) != 3 * len(paths)):
        raise ValueError("registration requires every matched transform/design host")
    settings, tau8, domain, embedding, receiver = matched_design(point)
    k, period = settings.payload_length, settings.period
    mode = "soft" if settings.soft else ("hard" if settings.hamming
                                         else "repeat")
    decoder = make_receiver_decoder(settings, receiver)
    seed = root_seed(seed_label)
    payload = stream_rng(seed, 0).integers(0, 2, k, dtype=np.int64)
    coded = encode_bits(payload, settings)
    key = make_layout_key(period, stream_rng(seed, domain))
    rows = []
    for ordinal, path in enumerate(paths, 1):
        host, meta = read_host(path, source)
        partition = "development" if ordinal in DEV_ORDINALS else "held_out"
        expected = fidelity[path.stem]
        pixels = marked_png(host, decoder, key, coded, tau8,
                            embedding_mode=embedding)
        digest = hashlib.sha256(pixels.tobytes()).hexdigest()
        if (meta["gray_sha256"] != manifest[path.stem]
                or matched_design(expected) != (
                    settings, tau8, domain, embedding, receiver
                )
                or digest != expected["marked_gray_sha256"]
                or partition != expected["partition"]):
            raise ValueError(f"design lineage mismatch for {path.stem}")
        _, _, height, width = crop_window(pixels.shape, AREA, "origin")
        jpeg = jpeg_roundtrip(pixels, 75)
        cases = [("crop", pixels, origin) for origin in (*CANDIDATES, *GUARDS)]
        cases.extend(("jpeg75_crop", jpeg, origin) for origin in CANDIDATES)
        for channel, input_pixels, (top, left) in cases:
            suspect = crop_pixels(input_pixels, top, left, height, width) / 255
            fixed = decoder.extract_bits(suspect, key)
            estimate, bits, best, second = registration(suspect, key, decoder)
            fixed_errors = int(np.count_nonzero(fixed.payload != payload))
            registered_errors = int(np.count_nonzero(bits != payload))
            name = (path.stem, top, left)
            if channel == "crop" and name in old and old[name] != fixed_errors:
                raise ArithmeticError(f"design baseline mismatch for {name}")
            rows.append({
                "image_id": path.stem, "partition": partition,
                "config_id": config, "design_role": role,
                "layout_period": period, "tau8": tau8, "key_domain": domain,
                "codec": "hamming74" if settings.hamming else "repeat",
                "decoder_mode": mode, "embedding_mode": embedding,
                "receiver_mode": receiver, "coded_bits": settings.coded_length,
                "marked_gray_sha256": digest,
                "target_area": AREA, "actual_area": suspect.size / host.size,
                "channel": channel, "top": top, "left": left,
                "in_search": (top, left) in CANDIDATES,
                "estimated_top": estimate[0], "estimated_left": estimate[1],
                "best_score": best, "runner_up_score": second,
                "payload_bits": k, "fixed_errors": fixed_errors,
                "registered_errors": registered_errors,
                "fixed_ber": fixed_errors / k,
                "registered_ber": registered_errors / k,
            })
        print(f"{role}: {ordinal:2}/{len(paths)}  {path.stem}", flush=True)
    return rows


def summarize_origins(rows: list[Row], role: str) -> list[Row]:
    """Check trial rows and return origin summaries for the design role."""

    groups = [
        ("origin", [(0, 0)]), ("diagonal_one", [(1, 1)]),
        ("block", [(8, 8)]), ("pixel", [(9, 9)]), ("in_range", CANDIDATES),
        ("outside_x", [GUARDS[0]]), ("outside_y", [GUARDS[1]]),
        ("outside_xy", [GUARDS[2]]),
    ]
    summary = []
    configs = {(str(row["config_id"]), matched_design(row)) for row in rows}
    if len(configs) != 1:
        raise ValueError("Expected trials for one frozen design")
    config, (settings, tau8, domain, embedding, receiver) = configs.pop()
    payload_length, period = settings.payload_length, settings.period
    mode = "soft" if settings.soft else ("hard" if settings.hamming
                                         else "repeat")
    for row in rows:
        origin = (int(row["top"]), int(row["left"]))
        estimate = (int(row["estimated_top"]), int(row["estimated_left"]))
        k = payload_length
        if (row["partition"] not in ("development", "held_out")
                or estimate not in CANDIDATES
                or str(row["in_search"]) != str(origin in CANDIDATES)):
            raise ValueError("Invalid registration partition, payload or origin")
        for method in ("fixed", "registered"):
            errors = int(row[f"{method}_errors"])
            if (not 0 <= errors <= k
                    or float(row[f"{method}_ber"]) != errors / k):
                raise ValueError("Inconsistent BER in registration measurements")
    partitions = (("development", 6), ("held_out", 18))
    for (partition, count), channel in product(partitions,
                                               ("crop", "jpeg75_crop")):
        subset = [r for r in rows if r["partition"] == partition
                  and r["channel"] == channel]
        origins = (*CANDIDATES, *GUARDS) if channel == "crop" else CANDIDATES
        hosts = {r["image_id"] for r in subset}
        expected = {(h, t, c) for h in hosts for t, c in origins}
        actual = [(r["image_id"], int(r["top"]), int(r["left"]))
                  for r in subset]
        if (len(hosts) != count or set(actual) != expected
                or len(actual) != len(expected)):
            raise ValueError("Incomplete or duplicated host-by-origin pairs")
        for name, positions in groups:
            selected = [r for r in subset
                        if (int(r["top"]), int(r["left"])) in positions]
            if not selected:
                continue
            n = len(selected)
            total = sum(int(r["payload_bits"]) for r in selected)
            before = sum(int(r["fixed_errors"]) for r in selected)
            after = sum(int(r["registered_errors"]) for r in selected)
            correct = sum((int(r["estimated_top"]), int(r["estimated_left"]))
                          == (int(r["top"]), int(r["left"])) for r in selected)
            phase = sum(
                (int(r["estimated_top"]) % 8, int(r["estimated_left"]) % 8)
                == (int(r["top"]) % 8, int(r["left"]) % 8)
                for r in selected
            )
            exact = sum(int(r["registered_errors"]) == 0 for r in selected)
            origin_ber = grouped_ber(selected, ("top", "left"), payload_length)
            host_ber = grouped_ber(selected, ("image_id",), payload_length)
            worst_host = max(sorted(host_ber), key=host_ber.__getitem__)
            summary.append({
                "config_id": config, "design_role": role,
                "payload_bits": payload_length, "layout_period": period,
                "tau8": tau8, "key_domain": domain,
                "codec": "hamming74" if settings.hamming else "repeat",
                "decoder_mode": mode, "embedding_mode": embedding,
                "receiver_mode": receiver, "coded_bits": settings.coded_length,
                "partition": partition, "channel": channel,
                "scope": name, "hosts": count,
                "origins": len(positions), "trials": n,
                "bit_decisions": total, "fixed_errors": before,
                "registered_errors": after, "fixed_ber": before / total,
                "registered_ber": after / total, "correct_phases": phase,
                "correct_origins": correct, "exact_payloads": exact,
                "exact_payload_rate": exact / n,
                "worst_origin_ber": max(origin_ber.values()),
                "worst_host_id": worst_host[0],
                "worst_host_ber": host_ber[worst_host],
                "hosts_over_ber_target": sum(ber > BER_LIMIT
                                             for ber in host_ber.values()),
            })
    return summary


def design_roles(embedding: str, receiver: str,
                 validation: bool) -> tuple[str, ...]:
    """Return controls for the embedding, receiver and validation flag."""
    if embedding == PROTECTED_EMBEDDING:
        return DESIGN_ROLES
    if embedding == SLOT_EMBEDDING:
        return DESIGN_ROLES[:16]
    if receiver == JPEG35_TAIL_RECEIVER:
        return DESIGN_ROLES[:14]
    if receiver == JPEG35_ROUTED_RECEIVER:
        return DESIGN_ROLES[:12]
    if receiver == EDGE_WEIGHTED_RECEIVER:
        return DESIGN_ROLES[:10]
    if receiver == HIGH_BOOST_RECEIVER:
        return DESIGN_ROLES[:8]
    if embedding == JPEG75_OFFSET_EMBEDDING:
        return DESIGN_ROLES[:6]
    return DESIGN_ROLES[:4] if validation else DESIGN_ROLES[:3]


def report_values(rows: list[Row], output: Path) -> None:
    """Save summaries and LaTeX from paired rows in output. Return None."""
    recorded = {row["design_role"] for row in rows}
    primary = next((row for row in rows if row["design_role"] == "selected"),
                   None)
    if primary is None:
        raise ValueError("Missing the selected registration design")
    selected = matched_design(primary)
    roles = design_roles(selected[3], selected[4], "validation" in recorded)
    if recorded != set(roles):
        raise ValueError("Missing or unexpected registration design roles")
    by_role = {
        role: [row for row in rows if row["design_role"] == role]
        for role in roles
    }
    if "validation" in by_role:
        validation = matched_design(by_role["validation"][0])
        if (selected[2] != PRIMARY_KEY_DOMAIN
                or validation != (
                    *selected[:2], VALIDATION_KEY_DOMAIN, *selected[3:],
                )):
            raise ValueError("Only the validation layout key may change")
    elif selected[0].soft:
        raise ValueError("Missing the independently fixed validation key")
    controls = (
        ("offset", STANDARD_EMBEDDING, STANDARD_RECEIVER),
        ("receiver", JPEG75_OFFSET_EMBEDDING, STANDARD_RECEIVER),
        ("weight", JPEG75_OFFSET_EMBEDDING, HIGH_BOOST_RECEIVER),
        ("router", JPEG75_OFFSET_EMBEDDING, EDGE_WEIGHTED_RECEIVER),
        ("tail", JPEG75_OFFSET_EMBEDDING, JPEG35_ROUTED_RECEIVER),
        ("slot", JPEG75_OFFSET_EMBEDDING, JPEG35_TAIL_RECEIVER),
        ("protection", SLOT_EMBEDDING, JPEG35_TAIL_RECEIVER),
    )
    for name, embedding, receiver in controls:
        if f"{name}_baseline" not in by_role:
            continue
        for control, domain in (
            (f"{name}_baseline", PRIMARY_KEY_DOMAIN),
            (f"{name}_validation_baseline", VALIDATION_KEY_DOMAIN),
        ):
            expected = (*selected[:2], domain, embedding, receiver)
            if matched_design(by_role[control][0]) != expected:
                raise ValueError(f"registration control mismatch: {control}")
    pair_fields = ("image_id", "partition", "channel", "top", "left")
    pairs = [
        {tuple(row[key] for key in pair_fields) for row in design}
        for design in by_role.values()
    ]
    if any(group != pairs[0] for group in pairs[1:]):
        raise ValueError("Designs must share all host-by-origin pairs")
    grouped = {
        role: summarize_origins(design, role)
        for role, design in by_role.items()
    }
    write_csv(
        output / "registration_summary.csv",
        [row for summary in grouped.values() for row in summary],
    )
    labels = {"origin": "$(0,0)$", "diagonal_one": "$(1,1)$",
              "block": "$(8,8)$", "pixel": "$(9,9)$",
              "in_range": "All 100 origins", "outside_x": "$(0,10)$",
              "outside_y": "$(10,0)$", "outside_xy": "$(10,10)$"}
    held = {(r["channel"], r["scope"]): r for r in grouped["selected"]
            if r["partition"] == "held_out"}
    in_range = {
        (role, row["channel"]): row
        for role, summary in grouped.items() for row in summary
        if row["partition"] == "held_out" and row["scope"] == "in_range"
    }
    comparison_lines = []
    compact_lines = []
    for role in roles:
        for channel, label in (("crop", "Crop"),
                               ("jpeg75_crop", "JPEG 75 then crop")):
            row = in_range[role, channel]
            if row["decoder_mode"] == "soft":
                offset = row["embedding_mode"] == JPEG75_OFFSET_EMBEDDING
                variant = "Offset" if offset else "No offset"
                if row["embedding_mode"] == PROTECTED_EMBEDDING:
                    variant = "Protected"
                elif row["embedding_mode"] == SLOT_EMBEDDING:
                    variant = "Shrink"
                elif row["receiver_mode"] == HIGH_BOOST_RECEIVER:
                    variant = "Boost"
                elif row["receiver_mode"] == EDGE_WEIGHTED_RECEIVER:
                    variant = "Weighted"
                elif row["receiver_mode"] == JPEG35_ROUTED_RECEIVER:
                    variant = "Routed"
                elif row["receiver_mode"] == JPEG35_TAIL_RECEIVER:
                    variant = "Corrected"
                design = f"{variant}, key {row['key_domain']}"
            elif "validation" in grouped:
                design = f"Repeat, {row['payload_bits']} bits"
            else:
                period = row["layout_period"]
                design = rf"{row['payload_bits']} bits, $P={period}$"
            cells = [design, label]
            for metric in ("correct_phases", "correct_origins",
                           "exact_payloads"):
                cells.append(f"{row[metric]:,}/{row['trials']:,}")
            cells.extend([
                f"{100 * row['registered_ber']:.3f}",
                f"{100 * row['worst_host_ber']:.3f}",
            ])
            comparison_lines.append(" & ".join(cells) + r" \\")
        crop = in_range[role, "crop"]
        combined = in_range[role, "jpeg75_crop"]
        counts = [f"{data[metric]:,}" for data in (crop, combined)
                  for metric in ("correct_origins", "exact_payloads")]
        rates = [f"{100 * combined[metric]:.3f}" for metric in (
            "registered_ber", "worst_host_ber"
        )]
        compact_lines.append(" & ".join([design, *counts, *rates]) + r" \\")
    lines = []
    for (channel, scope), row in held.items():
        if channel == "jpeg75_crop" and scope != "in_range":
            continue
        if scope in ("in_range", "outside_x"):
            lines.append(r"\midrule")
        label = labels[scope] if channel == "crop" else "JPEG 75 + all origins"
        cells = [label, f"{row['trials']:,}", f"{100 * row['fixed_ber']:.3f}",
                 f"{100 * row['registered_ber']:.3f}",
                 f"{row['correct_origins']:,}", f"{row['exact_payloads']:,}"]
        lines.append(" & ".join(cells) + r" \\")
    pure = in_range["selected", "crop"]
    combined = in_range["selected", "jpeg75_crop"]
    combined_reference = in_range["reference", "jpeg75_crop"]
    values = {
        "Rows": "\n" + "\n".join(lines) + "\n",
        "ComparisonRows": "\n" + "\n".join(comparison_lines) + "\n",
        "PurePhase": f"{pure['correct_phases']:,}",
        "PureBER": f"{100 * pure['registered_ber']:.3f}",
        "PureExact": f"{pure['exact_payloads']:,}",
        "PureTrials": f"{pure['trials']:,}",
        "PureOrigins": f"{pure['correct_origins']:,}",
        "CombinedTrials": f"{combined['trials']:,}",
        "Period": str(pure["layout_period"]),
        "PureWorst": f"{100 * pure['worst_origin_ber']:.3f}",
        "PureWorstHost": f"{100 * pure['worst_host_ber']:.3f}",
        "PureExactPct": f"{100 * pure['exact_payload_rate']:.2f}",
        "CombinedPhase": f"{combined['correct_phases']:,}",
        "CombinedExact": f"{combined['exact_payloads']:,}",
        "CombinedOrigins": f"{combined['correct_origins']:,}",
        "CombinedBER": f"{100 * combined['registered_ber']:.3f}",
        "CombinedWorst": f"{100 * combined['worst_origin_ber']:.3f}",
        "CombinedWorstHost": f"{100 * combined['worst_host_ber']:.3f}",
        "CombinedWorstHostId": str(combined["worst_host_id"]),
        "CombinedHostsOverTarget": str(combined["hosts_over_ber_target"]),
        "CombinedExactPct": f"{100 * combined['exact_payload_rate']:.2f}",
        "ReferencePureExact": (
            f"{in_range['reference', 'crop']['exact_payloads']:,}"
        ),
        "ReferenceCombinedExact": f"{combined_reference['exact_payloads']:,}",
        "ReferenceCombinedBER": (
            f"{100 * combined_reference['registered_ber']:.3f}"
        ),
        "ReferenceWorst": (
            f"{100 * combined_reference['worst_origin_ber']:.3f}"
        ),
        "TrialCount": f"{len(rows):,}",
    }
    for channel, label in (("crop", "Pure"), ("jpeg75_crop", "Combined")):
        earlier = in_range["previous", channel]
        values.update({
            f"Previous{label}Phase": f"{earlier['correct_phases']:,}",
            f"Previous{label}Origins": f"{earlier['correct_origins']:,}",
            f"Previous{label}Exact": f"{earlier['exact_payloads']:,}",
            f"Previous{label}BER": f"{100 * earlier['registered_ber']:.3f}",
            f"Previous{label}Worst": (
                f"{100 * earlier['worst_origin_ber']:.3f}"
            ),
        })
    if selected[4] == JPEG35_TAIL_RECEIVER:
        values["CompactRows"] = "\n" + "\n".join(compact_lines) + "\n"
    role_prefixes = (
        ("validation", "Validation"),
        ("offset_baseline", "OffsetBaseline"),
        ("offset_validation_baseline", "OffsetValidationBaseline"),
        ("receiver_baseline", "ReceiverBaseline"),
        ("receiver_validation_baseline", "ReceiverValidationBaseline"),
        ("weight_baseline", "WeightBaseline"),
        ("weight_validation_baseline", "WeightValidationBaseline"),
        ("router_baseline", "RouterBaseline"),
        ("router_validation_baseline", "RouterValidationBaseline"),
        ("tail_baseline", "TailBaseline"),
        ("tail_validation_baseline", "TailValidationBaseline"),
        ("slot_baseline", "SlotBaseline"),
        ("slot_validation_baseline", "SlotValidationBaseline"),
        ("protection_baseline", "ProtectionBaseline"),
        ("protection_validation_baseline", "ProtectionValidationBaseline"),
    )
    for role, root in role_prefixes:
        if role not in grouped:
            continue
        for channel, label in (("crop", "Pure"), ("jpeg75_crop", "Combined")):
            row = in_range[role, channel]
            prefix = root + label
            host_bits = row["bit_decisions"] // row["hosts"]
            worst_errors = round(row["worst_host_ber"] * host_bits)
            values.update({
                prefix + "Phase": f"{row['correct_phases']:,}",
                prefix + "Origins": f"{row['correct_origins']:,}",
                prefix + "Exact": f"{row['exact_payloads']:,}",
                prefix + "ExactPct": f"{100 * row['exact_payload_rate']:.2f}",
                prefix + "BER": f"{100 * row['registered_ber']:.3f}",
                prefix + "Errors": f"{row['registered_errors']:,}",
                prefix + "WorstHostErrors": f"{worst_errors:,}",
                prefix + "Worst": f"{100 * row['worst_origin_ber']:.3f}",
                prefix + "WorstHost": f"{100 * row['worst_host_ber']:.3f}",
                prefix + "WorstHostId": str(row["worst_host_id"]),
                prefix + "HostsOverTarget": str(row["hosts_over_ber_target"]),
                prefix + "Trials": f"{row['trials']:,}",
            })
    value = "".join(r"\newcommand{\Registration" + k + "}{" + v + "}\n"
                    for k, v in values.items())
    (output / "registration_results.tex").write_text(value, encoding="utf-8")


def paired_designs(previous: Path) -> dict[str, Row]:
    """Return the paired designs in the order used by the comparison table."""
    grid = [row for row in read_csv(previous / "design_grid.csv")
            if row["partition"] == "development"]
    selected, = [r for r in grid if r["selected_design"] == "True"]
    repeat, = [
        r for r in grid if r.get("codec_baseline", r.get(
            "layout_baseline", r.get("development_pick")
        )) == "True"
    ]
    reference, = [r for r in grid if r["config_id"] == REFERENCE_CONFIG]
    designs = dict(zip(DESIGN_ROLES[:3], (selected, repeat, reference)))
    validation = [r for r in grid if r.get("validation_design") == "True"]
    if len(validation) > 1 or (matched_design(selected)[0].soft
                               and not validation):
        raise ValueError("Expected one fixed validation-key design")
    if validation:
        designs["validation"], = validation
    design = matched_design(selected)
    roles = design_roles(design[3], design[4], bool(validation))
    for flag in roles[4:]:
        designs[flag], = [r for r in grid if r.get(flag) == "True"]
    return designs


# Check registration's repeated Hamming word errors after JPEG 75 and cropping.
IMAGE_ID = "kodim09"
ROLE = "offset_validation_baseline"


def reference_windows(results: Path) -> dict[Origin, Row]:
    """Return the 100 JPEG-crop records by origin from the registration results."""
    path = results / "registration_trials.csv"
    trials: dict[Origin, Row] = {}
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if (row["image_id"] != IMAGE_ID or row["design_role"] != ROLE
                    or row["channel"] != "jpeg75_crop"):
                continue
            origin = int(row["top"]), int(row["left"])
            if origin in trials:
                raise ValueError(f"Duplicate registration origin: {origin}")
            trials[origin] = row
    if set(trials) != set(CANDIDATES):
        raise ValueError("Expected the complete 10-by-10 origin grid")
    return trials


def verify(input_dir: Path, source: str, seed_label: str, results: Path,
           output: Path, previous: Path) -> None:
    """Check the image and registration trials, write bit and word IDs and return None.

    Read input_dir in the specified source mode and derive the layout and
    message from seed_label. Check against the results directory before
    writing the output CSV. Read the transform manifest from previous.
    """
    trials = reference_windows(results)
    design = matched_design(trials[0, 0])
    settings, tau8, domain, embedding, receiver = design
    if not settings.hamming or not settings.soft or domain != 4:
        raise ValueError("Expected the key 4 soft Hamming control")

    # Recreate the sender's image and check both pixel digests.
    path, = input_dir.rglob(f"{IMAGE_ID}.png")
    host, meta = read_host(path, source)
    manifest = read_manifest(previous / "hosts.csv")
    if meta["gray_sha256"] != manifest[IMAGE_ID]:
        raise ValueError("Input pixels differ from transform")
    seed = root_seed(seed_label)
    message = stream_rng(seed, 0).integers(
        0, 2, settings.payload_length, dtype=np.int64,
    )
    coded = encode_bits(message, settings)
    key = make_layout_key(settings.period, stream_rng(seed, domain))
    decoder = make_receiver_decoder(settings, receiver)
    marked = marked_png(host, decoder, key, coded, tau8, embedding)
    digest = hashlib.sha256(marked.tobytes()).hexdigest()
    if any(r["marked_gray_sha256"] != digest or matched_design(r) != design
           for r in trials.values()):
        raise ValueError("Marked pixels or design differ from registration")

    jpeg = jpeg_roundtrip(marked, 75)
    _, _, height, width = crop_window(marked.shape, AREA, "origin")
    rows = []
    counts: Counter[int] = Counter()
    for top, left in CANDIDATES:
        suspect = crop_pixels(jpeg, top, left, height, width) / 255
        estimate, recovered, best, second = registration(suspect, key, decoder)

        # The receiver has finished. Only the evaluator reads the true bits.
        row = trials[top, left]
        wrong = recovered != message
        bits = np.flatnonzero(wrong)
        words = np.flatnonzero(wrong.reshape(-1, 4).any(axis=1))
        expected = int(row["estimated_top"]), int(row["estimated_left"])
        scores = float(row["best_score"]), float(row["runner_up_score"])
        match = np.allclose([best, second], scores, atol=1e-12, rtol=0)
        if (estimate != expected or bits.size != int(row["registered_errors"])
                or not match):
            raise ArithmeticError(f"registration mismatch at origin {(top, left)}")
        counts.update(words.tolist())
        rows.append({
            "image_id": IMAGE_ID, "config_id": row["config_id"],
            "marked_gray_sha256": digest, "channel": row["channel"],
            "top": top, "left": left, "estimated_top": estimate[0],
            "estimated_left": estimate[1], "registered_errors": bits.size,
            "wrong_message_bits_zero_based": " ".join(map(str, bits)),
            "wrong_hamming_words_zero_based": " ".join(map(str, words)),
        })

    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, rows)
    print("Checked windows:", len(rows))
    print("Wrong information bits:", sum(r["registered_errors"] for r in rows))
    print("Windows per word (zero-based):", dict(sorted(counts.items())))


def main() -> None:
    """Run or summarize the crop trials from CLI arguments and return None."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path)
    parser.add_argument("--seed", default="reference")
    parser.add_argument("--source", choices=["public-rgb", "grayscale"],
                        default="public-rgb")
    parser.add_argument("--previous-dir", type=Path, default=Path("result"))
    parser.add_argument("--output-dir", type=Path, default=Path("result"))
    parser.add_argument("--workers", type=int, default=1,
                        help="Parallel designs to run (default: 1)")
    parser.add_argument("--from-csv", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    path = args.output_dir / "registration_trials.csv"
    if args.from_csv:
        rows = read_csv(path)
    else:
        if args.input_dir is None:
            parser.error("Provide --input-dir for the sweep")
        rows = []
        designs = paired_designs(args.previous_dir)
        run = partial(experiment, args.input_dir, args.previous_dir,
                      args.seed, args.source)
        if args.workers == 1:
            for role, design in designs.items():
                print(f"Running registration {role}: {design['config_id']}", flush=True)
                rows.extend(run(design, role))
        else:
            workers = min(args.workers, len(designs))
            with ProcessPoolExecutor(max_workers=workers) as pool:
                # map preserves the same role order as the serial sweep.
                for block in pool.map(run, designs.values(), designs):
                    rows.extend(block)
        path.parent.mkdir(parents=True, exist_ok=True)
        write_csv(path, rows)
    report_values(rows, args.output_dir)
    if not args.from_csv:
        verify(args.input_dir, args.source, args.seed,
               args.output_dir, args.output_dir / "registration_word_errors.csv",
               args.previous_dir)


if __name__ == "__main__":
    main()
