"""Measure performance limits and plot per-image error counts."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import partial
import hashlib
from pathlib import Path
from statistics import median

from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Rectangle
import matplotlib.pyplot as plt
import numpy as np

from watermarking.hosts import read_host, write_csv
from watermarking.host_plots import Row, save_figure
from watermarking.embedding import DEV_ORDINALS, MARGINS_8, read_manifest
from watermarking.embedding_plots import GRID, GUIDE, INK, curve_style
from watermarking.channels import NOISE_TRIALS, PROTECTED_EMBEDDING, PROTECTED_PAIR_TARGET_8
from watermarking.channels import SLOT_EMBEDDING, make_receiver_decoder, marked_png, read_csv
from watermarking.attacks import ATTACKS, Attack, degrade
from watermarking.designs import BER_LIMIT, OFFSETS, PROBES, PROTECTED_DESIGNS, QUALITY_FLOOR
from watermarking.designs import TARGET
from watermarking.design_plots import BROWN, GOLD, STYLES, table_row
from watermarking.transforms import RealArray
from watermarking.watermark import Bits, Decoder, LayoutKey, decode_bits, encode_bits
from watermarking.watermark import make_layout_key, mse, psnr, root_seed, stream_rng

# channel includes the full strength grid. Keep the extra design blur probe too.
FULL_GRID = tuple(dict.fromkeys((*ATTACKS, *PROBES)))


def measure(host: RealArray, decoder: Decoder, key: LayoutKey, message: Bits,
            fields: list[RealArray], base: Row, attacks: tuple[Attack, ...],
            protect: bool) -> list[Row]:
    """Return trials for one host, layout key and message at a fixed budget.

    Base identifies the host, key and margin. Apply attacks with paired
    noise fields. Protect toggles slot restoration. Only received pixels
    and the key enter the decoder. Compare decisions with the message here.
    """
    settings = decoder.settings
    code = encode_bits(message, settings)
    mode = PROTECTED_EMBEDDING if protect else SLOT_EMBEDDING
    details: Row = {}
    pixels = marked_png(
        host, decoder, key, code, int(base["tau8"]), mode, details,
        pair_budget=PROTECTED_PAIR_TARGET_8,
    )
    common = {
        **base, "embedding_mode": mode,
        "pair_budget8": details["pair_budget8"],
        "shrink_alpha": details["shrink_alpha"],
        "protected_slots": details.get("protected_slots", 0),
        "before_psnr_db": psnr(mse(host, pixels / 255)),
        "marked_gray_sha256": hashlib.sha256(pixels.tobytes()).hexdigest(),
    }
    rows = []
    for attack in attacks:
        repeats = len(fields) if attack.channel == "noise" else 1
        for trial in range(repeats):
            field = fields[trial] if attack.channel == "noise" else None
            received, info = degrade(pixels, attack, settings.pair, field,
                                     period=settings.period)
            reading = decoder.extract_bits(received / 255, key)
            hard = decode_bits(reading.coded, settings)
            raw = int(np.count_nonzero(reading.coded != code))
            final = int(np.count_nonzero(reading.payload != message))
            rows.append({
                **common, "channel": attack.channel, "level": attack.level,
                "attack_id": attack.label, "crop_mode": attack.mode,
                "crop_actual_area": info.get("crop_actual_area", ""),
                "trial": trial, "covered_slots": int(sum(reading.votes > 0)),
                "raw_errors": raw, "raw_denominator": code.size,
                "hard_errors": int(np.count_nonzero(hard != message)),
                "final_errors": final, "final_denominator": message.size,
                "raw_ber": raw / code.size, "final_ber": final / message.size,
            })
    return rows


def sweep(item: tuple[int, Path, str], source: str, seed: int) -> list[Row]:
    """Return paired trials for an indexed path and hash, source and seed."""
    number, path, digest = item
    host, meta = read_host(path, source)
    if meta["gray_sha256"] != digest:
        raise ValueError(f"Unexpected grayscale input: {path.name}")
    fields = [stream_rng(seed, 2, number, i).standard_normal(host.shape)
              for i in range(NOISE_TRIALS)]
    rows = []
    for design in PROTECTED_DESIGNS:
        decoder = make_receiver_decoder(design.settings, design.receiver_mode)
        message = stream_rng(seed, 0).integers(0, 2, design.k, dtype=np.int64)
        key = make_layout_key(design.period,
                              stream_rng(seed, design.key_domain))
        for margin in MARGINS_8:
            base = {
                "image_id": path.stem,
                "partition": ("development" if number in DEV_ORDINALS
                              else "held_out"),
                "key_domain": design.key_domain, "tau8": margin,
                "layout_period": design.period, "payload_bits": design.k,
                "receiver_mode": design.receiver_mode,
            }
            operating = margin == design.tau8
            attacks = FULL_GRID if operating else PROBES
            records = measure(host, decoder, key, message, fields, base,
                              attacks, True)
            rows.extend(records)
            # Without shrinkage there are no steps to restore.
            if operating and float(records[0]["shrink_alpha"]) < 1:
                rows.extend(measure(host, decoder, key, message, fields,
                                    base, PROBES, False))
    print(f"{path.stem}: {len(rows)} final trials", flush=True)
    return rows


def verify(rows: list[Row], original: Path) -> None:
    """Check trial rows against the original design CSV and return None."""
    index = {}
    for row in rows:
        if row["embedding_mode"] != PROTECTED_EMBEDDING:
            continue
        key = (row["image_id"], int(row["key_domain"]), int(row["tau8"]),
               row["attack_id"], int(row["trial"]))
        if key in index:
            raise ValueError(f"Duplicate trial: {key}")
        index[key] = row
    count = 0
    with original.open(encoding="utf-8", newline="") as stream:
        for old in csv.DictReader(stream):
            if old["embedding_mode"] != PROTECTED_EMBEDDING:
                continue
            key = (old["image_id"], int(old["key_domain"]), int(old["tau8"]),
                   old["attack_id"], int(old["trial"]))
            new = index[key]
            for field in ("marked_gray_sha256", "raw_errors", "final_errors",
                          "raw_denominator", "final_denominator"):
                if str(new[field]) != old[field]:
                    raise ArithmeticError(f"{field} mismatch at {key}")
            count += 1
    expected = len(PROTECTED_DESIGNS) * len({r["image_id"] for r in rows})
    repeats = sum(NOISE_TRIALS if a.channel == "noise" else 1 for a in PROBES)
    if count != expected * repeats:
        raise ValueError("Incomplete overlap with the original design trials")
    print(f"Matched {count} design trials.", flush=True)


# Summarize final-receiver trials and draw the PSNR versus BER curves.
Cell = tuple[str, int, int, str, str]
Summary = dict[Cell, Row]
KEYS = tuple(d.key_domain for d in PROTECTED_DESIGNS)
MARGIN = PROTECTED_DESIGNS[0].tau8
CHANNELS = (("noise", ""), ("jpeg", ""), ("blur", ""),
            ("crop", "origin"), ("crop", "block"), ("crop", "pixel"))
LABELS = ("Noise", "JPEG", "Blur", "Crop (0,0)", "Crop (8,8)", "Crop (9,9)")
PANELS = (("noise_4", "clean"), ("jpeg_35",), OFFSETS)
CURVE_LABELS = {
    "clean": "PNG, JPEG 75,\nblur, crop (0, 0)",
    "noise_4": r"Noise, $\sigma_8 = 4$",
    "jpeg_35": "JPEG 35",
    "crop_block_0.75": "Offset (8, 8)",
    "crop_pixel_0.75": "Offset (9, 9)",
}


def summarize(trials: list[Row]) -> Summary:
    """Return equal-host BER and quality for each setting in trials."""
    groups: dict[Cell, list[Row]] = defaultdict(list)
    for row in trials:
        cell = (str(row["partition"]), int(row["key_domain"]),
                int(row["tau8"]), str(row["embedding_mode"]),
                str(row["attack_id"]))
        groups[cell].append(row)

    summary = {}
    for cell, rows in groups.items():
        first = rows[0]
        seen = {(r["image_id"], int(r["trial"])) for r in rows}
        quality = {r["image_id"]: float(r["before_psnr_db"]) for r in rows}
        count = NOISE_TRIALS if first["channel"] == "noise" else 1
        expected = {(host, i) for host in quality for i in range(count)}
        if len(rows) != len(seen) or expected != seen:
            raise ValueError(f"Missing or repeated trials at {cell}")
        # Every host has the same number of trials for this channel and
        # every trial has the same bit budget. Pooling gives Eq. (20).
        raw = sum(int(r["raw_errors"]) for r in rows)
        hard = sum(int(r["hard_errors"]) for r in rows)
        net = sum(int(r["final_errors"]) for r in rows)
        coded = sum(int(r["raw_denominator"]) for r in rows)
        bits = sum(int(r["final_denominator"]) for r in rows)
        summary[cell] = {
            "partition": cell[0], "key_domain": cell[1], "tau8": cell[2],
            "embedding_mode": cell[3], "attack_id": cell[4],
            "channel": first["channel"], "level": first["level"],
            "crop_mode": first["crop_mode"], "hosts": len(quality),
            "trials": len(rows), "pair_budget8": first["pair_budget8"],
            "before_psnr_median_db": float(np.median(list(quality.values()))),
            "before_psnr_min_db": min(quality.values()),
            "shrink_hosts": sum(float(r["shrink_alpha"]) < 1
                                for r in rows) // count,
            "raw_errors": raw, "raw_denominator": coded,
            "raw_ber": raw / coded,
            "hard_errors": hard, "hard_ber": hard / bits,
            "final_errors": net, "final_denominator": bits,
            "final_ber": net / bits,
            "exact_trials": sum(int(r["final_errors"]) == 0 for r in rows),
        }
    return summary


def first_failures(summary: Summary) -> list[Row]:
    """Return adjacent sampled BER crossings from the final summary."""
    rows = []
    for part in ("development", "held_out"):
        for key in KEYS:
            for channel, mode in CHANNELS:
                before = "clean"
                after = ""
                for attack in ATTACKS:
                    if (attack.channel, attack.mode) != (channel, mode):
                        continue
                    rec = summary[part, key, MARGIN, PROTECTED_EMBEDDING,
                                  attack.label]
                    if float(rec["final_ber"]) > BER_LIMIT:
                        after = attack.label
                        break
                    before = attack.label
                row = {"partition": part, "key_domain": key, "tau8": MARGIN,
                       "channel": channel, "crop_mode": mode,
                       "target_ber": BER_LIMIT}
                for prefix, name in (("from", before), ("to", after)):
                    entry = summary.get(
                        (part, key, MARGIN, PROTECTED_EMBEDDING, name), {}
                    )
                    row[prefix + "_attack"] = name
                    for field in ("level", "raw_ber", "final_ber"):
                        row[prefix + "_" + field] = entry.get(field, "")
                rows.append(row)
    return rows


def design_key(ax: Axes, row: int) -> None:
    """Put the series key beside its own pair of charts. Return None."""
    ax.set_axis_off()
    title = ("(a)  Target tests", "(b)  Compression", "(c)  Shifted crops")
    ax.text(0, .94, title[row], fontsize=9.9, weight="bold", va="top",
            transform=ax.transAxes)
    keys = []
    for item in PANELS[row]:
        _, color, marker, style = STYLES[item]
        label = CURVE_LABELS[item]
        keys.append(Line2D([], [], marker=marker, color=color, ls=style,
                           lw=1.3, ms=3.9, mfc="white", label=label))
    if row == 1:
        keys.append(Line2D([], [], color=GUIDE, ls="--", lw=.9,
                           label=f"{BER_LIMIT:.0%} BER"))
    ax.legend(handles=keys, loc="upper left", bbox_to_anchor=(0, .704),
              frameon=False, handlelength=1.88, handletextpad=.52,
              borderpad=0, borderaxespad=0, fontsize=8.1, labelspacing=.55)


def plot_panel(ax: Axes, summary: Summary, key: int, row: int) -> None:
    """Plot mean net BER (%) against median PSNR (dB) on ax and return None.

    Use key to select a layout from summary and connect points in margin
    order. The zero-based row selects targets, JPEG 35 or shifted crops.
    """
    x = [float(summary["held_out", key, t, PROTECTED_EMBEDDING,
                       "clean"]["before_psnr_median_db"]) for t in MARGINS_8]
    point = MARGINS_8.index(MARGIN)
    limits = ((-.043, .244), (-.57, 4.44), (50.5, 55.55))
    ticks = ((0, .1, .2), (0, 1, 2, 3, 4), (51, 52, 53, 54, 55))
    ax.set(xlim=(32.36, 45.5), ylim=limits[row], yticks=ticks[row])
    ax.set_yticklabels([f"{t:g}%" for t in ticks[row]])
    ax.set_xticks([33, 35, 37, 39, 41, 43, 45])
    ax.tick_params(labelsize=8.1, pad=2.8, labelbottom=row == 2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, lw=.53)
    ax.axvline(QUALITY_FLOOR, color=GUIDE, lw=1.05, ls=":", zorder=1)
    ax.axvline(x[point], color=BROWN, lw=.81, ls=(0, (3.6, 2.7)), zorder=1)
    if row == 1:
        ax.axhline(100 * BER_LIMIT, color=GUIDE, lw=.92,
                   ls=(0, (4.5, 2.5)))
    for i, attack in enumerate(PANELS[row]):
        _, color, marker, style = STYLES[attack]
        y = [100 * float(summary["held_out", key, t, PROTECTED_EMBEDDING,
                                 attack]["final_ber"]) for t in MARGINS_8]
        ax.plot(x, y, marker=marker, color=color, ls=style,
                linewidth=1.38 if i == 0 else 1.17,
                markersize=4.3 if i == 0 else 3.55,
                markeredgecolor=color, markeredgewidth=.92,
                markerfacecolor="white", zorder=3 + i)
        if row != 0 or i == 0:
            edge = color if row == 2 else INK
            ax.scatter(x[point], y[point], marker="*", s=85, color=GOLD,
                       edgecolor=edge, lw=.76, zorder=7)
        if row == 0 and i == 0:
            for t, px, py in zip(MARGINS_8, x, y):
                if t == MARGIN:
                    continue
                dx = {2: -9, 8: -4, 24: 3}.get(t, 0)
                dy = -3 if t == 2 else 5
                ax.annotate(str(t), (px, py), xytext=(dx, dy),
                            textcoords="offset points", ha="center",
                            fontsize=7.7, color=INK, zorder=6)


@plt.rc_context()
def plot_curves(path: Path, summary: Summary) -> None:
    """Plot the two layout keys with shared scales by row. Return None."""
    # Use one line for the four target curves only when they coincide.
    for key in KEYS:
        for t in MARGINS_8:
            rates = {float(summary["held_out", key, t, PROTECTED_EMBEDDING,
                                   attack]["final_ber"])
                     for attack in ("clean", *TARGET[1:])}
            if len(rates) != 1:
                raise ValueError("Separate the four target curves")
    curve_style()
    width = 164 / 25.4
    fig = plt.figure(figsize=(width, width * 4.65 / 7.1))
    axes = fig.add_gridspec(3, 3, width_ratios=(.543, 1, 1),
                            left=.011, right=.989, top=.894, bottom=.122,
                            wspace=.205, hspace=.175)
    for i in range(3):
        design_key(fig.add_subplot(axes[i, 0]), i)
        for col, key in enumerate(KEYS, 1):
            ax = fig.add_subplot(axes[i, col])
            plot_panel(ax, summary, key, i)
            if i == 0:
                ax.set_title(f"Final BER, key {key}", loc="left", size=10.45,
                             weight="bold", pad=9)
    handles = [Line2D([], [], color=INK, marker="*", markerfacecolor=GOLD,
                      markeredgewidth=.7, linestyle="none", markersize=9.5,
                      label=rf"$\tau_8 = {MARGIN}$"),
               Line2D([], [], color=GUIDE, ls=":", lw=1.05,
                      label=f"{QUALITY_FLOOR:g} dB")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.009, .949),
               frameon=False, borderaxespad=0, borderpad=0, fontsize=8.2,
               handlelength=1.33, handletextpad=.36, ncols=2,
               columnspacing=.8)
    fig.text(.623, .016, "Median pre-attack PSNR (dB)", ha="center",
             fontsize=9.3)
    save_figure(fig, path)


def crossing_text(row: Row, prefix: str) -> str:
    """Return the requested endpoint of a crossing row for a LaTeX table."""
    name = row[prefix + "_attack"]
    if not name:
        return "--"
    if name == "clean":
        return "PNG"
    level = float(row[prefix + "_level"])
    if row["channel"] == "crop":
        return f"{100 * level:g}"+r"\%"
    return f"{level:g}"


def frontier_table(crossings: list[Row], pilot: list[Row]) -> str:
    """Return paired final and pilot crossing rows formatted for LaTeX."""
    lines = []
    for (ch, mode), label in zip(CHANNELS, LABELS):
        cells = [label]
        for data, key in ((pilot, None), (crossings, KEYS[0]),
                          (crossings, KEYS[1])):
            row, = [r for r in data if r["partition"] == "held_out"
                    and r["channel"] == ch and r["crop_mode"] == mode
                    and (r.get("config_id") == "k128_repeat_t2" if key is None
                         else r["key_domain"] == key)]
            start, stop = [crossing_text(row, p) for p in ("from", "to")]
            cells.append(start + r" $\to$ " + stop)
            if key is not None:
                rates = [f"{100 * float(row[p + '_final_ber']):.4f}"
                         if row[p + "_attack"] else "--"
                         for p in ("from", "to")]
                cells.append(r" $\to$ ".join(rates))
        lines.append(table_row(cells))
    return "\n".join(lines)


def render(output: Path, trials: list[Row]) -> None:
    """Write summaries, curves and TeX for trials to output and return None."""
    summary = summarize(trials)
    crossings = first_failures(summary)
    write_csv(output / "frontier_summary.csv", list(summary.values()))
    write_csv(output / "failure_thresholds.csv", crossings)
    plot_curves(output / "design_final.pdf", summary)
    values = {
        "TrialCount": f"{len(trials):,}",
        "Frontier": frontier_table(crossings,
                                   read_csv(output / "channel_failures.csv")),
    }
    for key, suffix in zip(KEYS, ("One", "Four")):
        for t, label in ((2, "Low"), (MARGIN, "Chosen"), (16, "High"),
                         (24, "Strong")):
            series = {name: summary["held_out", key, t, PROTECTED_EMBEDDING,
                                    name] for name in ("clean", *TARGET,
                                                       "jpeg_35")}
            row = series["clean"]
            values[label + "Median" + suffix] = (
                f"{float(row['before_psnr_median_db']):.3f}"
            )
            values[label + "Min" + suffix] = (
                f"{float(row['before_psnr_min_db']):.3f}"
            )
            worst = max(float(series[a]["final_ber"]) for a in TARGET)
            values[label + "Worst" + suffix] = f"{100 * worst:.3f}"
            values[label + "Stress" + suffix] = (
                f"{100 * float(series['jpeg_35']['final_ber']):.3f}"
            )
        for attack, label in (("jpeg_35", "Jpeg"), ("noise_4", "Noise"),
                              ("jpeg_40", "Forty")):
            row = summary["held_out", key, MARGIN, PROTECTED_EMBEDDING, attack]
            if attack != "jpeg_40":
                values[label + "Hard" + suffix] = str(row["hard_errors"])
                values[label + "Soft" + suffix] = str(row["final_errors"])
            values[label + "Rate" + suffix] = (
                f"{100 * float(row['final_ber']):.3f}"
            )
        for mode, label in ((SLOT_EMBEDDING, "Off"),
                            (PROTECTED_EMBEDDING, "On")):
            paired = [r for r in trials if r["embedding_mode"] == mode
                      and int(r["key_domain"]) == key
                      and int(r["tau8"]) == MARGIN
                      and float(r["shrink_alpha"]) < 1
                      and r["attack_id"] == "jpeg_35"]
            values[label + "Raw" + suffix] = str(
                sum(int(r["raw_errors"]) for r in paired)
            )
            values[label + "Min" + suffix] = (
                f"{min(float(r['before_psnr_db']) for r in paired):.3f}"
                if paired else "--"
            )
    macros = "".join(r"\newcommand{\Final" + k + "}{" + v + "}\n"
                     for k, v in values.items())
    (output / "design_final.tex").write_text(macros, encoding="utf-8")
    render_per_image(output, trials)


# Generate the per-image JPEG 35 figure and table.
Index = tuple[int, int, str]
Rows = dict[Index, Row]


def index_rows(rows: list[Row], trials: bool) -> Rows:
    """Return protected rows by key, margin and host for either input.

    For trials keep only JPEG 35. For fidelity keep the selected margin.
    """
    result: Rows = {}
    design = PROTECTED_DESIGNS[0]
    for row in rows:
        if (row["partition"] != "held_out"
                or row["embedding_mode"] != PROTECTED_EMBEDDING
                or row["receiver_mode"] != design.receiver_mode
                or int(row["payload_bits"]) != design.k
                or int(row["layout_period"]) != design.period):
            continue
        margin = int(row["tau8"])
        if trials and row["attack_id"] != "jpeg_35":
            continue
        if not trials and margin != MARGIN:
            continue
        cell = (int(row["key_domain"]), margin, str(row["image_id"]))
        if cell in result:
            raise ValueError(f"Duplicate per-image measurement at {cell}")
        result[cell] = row.copy()
    return result


def measurements(trials: list[Row],
                 fidelity: list[Row]) -> tuple[Rows, list[str]]:
    """Return trials and host IDs after matching SSIM from fidelity."""
    data = index_rows(trials, True)
    quality = index_rows(fidelity, False)
    hosts = sorted({host for key, margin, host in data})
    expected = {(key, margin, host) for key in KEYS
                for margin in MARGINS_8 for host in hosts}
    if len(hosts) != 18 or set(data) != expected:
        raise ValueError("Incomplete per-image JPEG 35 sweep")
    if set(quality) != {cell for cell in expected if cell[1] == MARGIN}:
        raise ValueError(
            "Missing or extra fidelity records at the selected margin"
        )
    for cell, row in data.items():
        for mode, size in (("raw", 448), ("final", 256)):
            errors = int(row[mode + "_errors"])
            if (int(row[mode + "_denominator"]) != size
                    or not 0 <= errors <= size):
                raise ValueError(f"Invalid {mode} counts at {cell}")
            if abs(errors / size - float(row[mode + "_ber"])) > 1e-12:
                raise ValueError(f"Invalid {mode} BER at {cell}")
        if cell in quality:
            reference = quality[cell]
            psnr = float(reference["before_psnr_db"])
            if (reference["marked_gray_sha256"] != row["marked_gray_sha256"]
                    or psnr != float(row["before_psnr_db"])):
                raise ValueError(f"Pre-attack image mismatch at {cell}")
            row["before_ssim"] = reference["before_ssim"]
    return data, hosts


def mark(ax: Axes, x: float, y: float, errors: int, scale: int) -> None:
    """Draw errors at (x, y) on ax relative to scale and return None."""
    if errors:
        radius = 4.45 * (errors / scale) ** .5
        ax.add_patch(Circle((x, y), radius, facecolor="black", linewidth=0))
        ax.text(x + 5.3, y, str(errors), fontsize=7.65, va="center", ha="left")


def draw_panel(ax: Axes, data: Rows, hosts: list[str],
               key: int, scale: int) -> None:
    """Plot host data for key on ax at scale and return None."""
    ax.set_xlim(0, 472)
    ax.set_ylim(97, 0)
    ax.axis("off")
    x0, y0, dx, dy = 28, 14, 20, 13.2
    ax.text(0, 5.4, f"Key {key}", size=9.3, weight="bold", va="center")
    for j, host in enumerate(hosts):
        ax.text(x0 + dx * (j + .5), 5.4, host[-2:], ha="center", va="center",
                size=8.2, weight="bold")
    ax.text(407, 5.4, "Total", size=8.5, weight="bold",
            va="center", ha="center")
    ax.text(450, 5.4, "Min PSNR", size=8.2, weight="bold",
            va="center", ha="center")
    ax.plot([.45, 471.55], [11.7, 11.7], color="black", lw=.48)
    for i, margin in enumerate(MARGINS_8[:6]):
        top = y0 + dy * i
        sample = [data[key, margin, h] for h in hosts]
        values = [int(r["final_errors"]) for r in sample]
        low = min(float(r["before_psnr_db"]) for r in sample)
        y = top + dy / 2
        weight = "bold" if margin == MARGIN else "normal"
        ax.text(x0 - 10, y, str(margin), weight=weight, ha="right",
                va="center", size=8.6)
        for j, n in enumerate(values):
            mark(ax, x0 + j * dx + 5.25, y, n, scale)
        if margin == MARGIN:
            ax.add_patch(Rectangle((.55, top), 470.9, dy, facecolor="none",
                                   edgecolor="black", linewidth=.72))
        ax.text(407, y, str(sum(values)), size=8.5, ha="center",
                va="center", weight=weight)
        ax.text(450, y, f"{low:.2f}", size=8.5, ha="center",
                va="center", weight=weight)
        if low < QUALITY_FLOOR:
            ax.plot([439, 461], [y+4.55, y+4.55], color="black", linewidth=.5)
    ax.plot([.45, 471.55], [94.8, 94.8], color="black", lw=.48)


def plot_errors(path: Path, data: Rows, hosts: list[str]) -> None:
    """Plot JPEG 35 errors from data in hosts order at path. Return None."""
    scale = max(40, max(int(row["final_errors"]) for row in data.values()))
    with plt.rc_context({"font.family": "Arial", "text.color": "black",
                         "pdf.fonttype": 42, "savefig.facecolor": "white",
                         "mathtext.fontset": "stix"}):
        fig = plt.figure(figsize=(472 / 72, 220 / 72))
        top = fig.add_axes((0, 201 / 220, 1, 19 / 220))
        top.set_xlim(0, 472)
        top.set_ylim(0, 19)
        top.axis("off")
        top.text(0, 11.2, r"Margin $\tau_8$  /  Kodak image ID",
                 size=9.3, weight="bold", va="center")
        top.add_patch(Rectangle((161, 7.2), 13, 8, facecolor="none",
                                edgecolor="black", lw=.72))
        top.text(179, 11.2, "Selected margin", size=8.2, va="center")
        top.text(291, 11.2, "Bit errors", va="center", size=8.6, weight="bold")
        for j, n in enumerate((1, 10, 20, scale)):
            mark(top, 347 + 36 * j, 11.2, n, scale)
        for key, bottom in ((1, 102), (4, 0)):
            axis = fig.add_axes((0, bottom / 220, 1, 97 / 220))
            draw_panel(axis, data, hosts, key, scale)
        save_figure(fig, path)


def table_rows(data: Rows, hosts: list[str]) -> str:
    """Return LaTeX rows from data for both keys in the order of hosts."""
    lines = []
    for host in hosts:
        fields = [r"\texttt{" + host + "}"]
        for key in KEYS:
            row = data[key, MARGIN, host]
            fields.extend([
                f'{float(row["before_psnr_db"]):.2f}',
                f'{float(row["before_ssim"]):.4f}',
                f'{100 * float(row["raw_ber"]):.3f}',
                f'{100 * float(row["final_ber"]):.3f}',
            ])
        lines.append(" & ".join(fields) + r"\\")
    total = [r"\SummaryLabel{}"]
    for key in KEYS:
        sample = [data[key, MARGIN, host] for host in hosts]
        for metric, places in (("before_psnr_db", 2), ("before_ssim", 4)):
            value = median(float(row[metric]) for row in sample)
            total.append(f"{value:.{places}f}")
        for mode in ("raw", "final"):
            errors = sum(int(row[mode + "_errors"]) for row in sample)
            bits = sum(int(row[mode + "_denominator"]) for row in sample)
            total.append(f"{100 * errors / bits:.3f}")
    lines.extend([r"\midrule", " & ".join(total) + r"\\"])
    return "\n".join(lines)


def render_per_image(output: Path, trials: list[Row]) -> None:
    """Write the per-image analysis from trials to output and return None."""
    data, hosts = measurements(trials, read_csv(output / "design_fidelity.csv"))
    plot_errors(output / "per_image_errors.pdf", data, hosts)
    errors = {
        host: sum(int(data[key, MARGIN, host]["final_errors"])
                  for key in KEYS)
        for host in hosts
    }
    count = sum(errors.values())
    pair = errors["kodim23"] + errors["kodim12"]
    values = {
        "BExact": sum(value == 0 for value in errors.values()),
        "BAll": count,
        "BPair": pair,
        "BShare": f"{100 * pair / count:.1f}" if count else "0.0",
        "BTwelveOne": data[KEYS[0], MARGIN, "kodim12"]["final_errors"],
        "BTwelveFour": data[KEYS[1], MARGIN, "kodim12"]["final_errors"],
    }
    macros = "".join(r"\newcommand{" + "\\" + name + "}{" + str(value) + "}\n"
                     for name, value in values.items())
    macros += (r"\newcommand{\HostRows}{%" + "\n"
               + table_rows(data, hosts) + "\n}\n")
    (output / "per_image_rows.tex").write_text(macros, encoding="utf-8")


def main() -> None:
    """Run or summarize final trials from CLI arguments and return None."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path)
    parser.add_argument("--source", choices=("public-rgb", "grayscale"),
                        default="public-rgb")
    parser.add_argument("--seed", default="reference")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--results", type=Path, default=Path("result"))
    parser.add_argument("--from-csv", action="store_true")
    args = parser.parse_args()
    target = args.results / "frontier_trials.csv"
    if args.workers < 1:
        parser.error("Use at least one worker")
    if not args.from_csv:
        if args.input_dir is None:
            parser.error("Provide --input-dir")
        hashes = read_manifest(args.results / "hosts.csv")
        paths = sorted((p for p in args.input_dir.rglob("*") if p.is_file()
                        and p.suffix.lower() == ".png"), key=lambda p: p.stem)
        if [p.stem for p in paths] != sorted(hashes):
            raise ValueError("Supply the complete set of transform hosts")
        items = [(i, p, hashes[p.stem]) for i, p in enumerate(paths, 1)]
        run = partial(sweep, source=args.source,
                      seed=root_seed(args.seed))
        if args.workers == 1:
            batches = list(map(run, items))
        else:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                batches = list(pool.map(run, items))
        write_csv(target, [r for batch in batches for r in batch])
    rows = read_csv(target)
    verify(rows, args.results / "design_trials.csv")
    render(args.results, rows)


if __name__ == "__main__":
    main()
