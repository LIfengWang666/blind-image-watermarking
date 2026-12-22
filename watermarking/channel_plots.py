"""Generate the channel figures and LaTeX macros from measured results."""

from pathlib import Path

from matplotlib import patheffects
from matplotlib.axes import Axes
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator, PercentFormatter
import numpy as np

from watermarking.host_plots import Row, save_figure
from watermarking.attacks import Attack, degrade
from watermarking.watermark import ByteImage, Settings

INK, GUIDE, GRID = "#192B34", "#607F89", "#D8E2E5"
REPEAT, HAM_RAW, HAM_FINAL = "#0A607B", "#BD5527", "#14806C"
GEOMETRIES = (("origin", "Origin (0, 0)", REPEAT),
              ("block", "Shift (8, 8)", "#BD5527"),
              ("pixel", "Shift (9, 9)", "#73568F"))
CHANNEL_LABELS = {
    ("noise", ""): "Gaussian noise",
    ("jpeg", ""): "JPEG re-encoding",
    ("blur", ""): "Gaussian blur",
    ("crop", "origin"): "Crop, origin (0, 0)",
    ("crop", "block"): "Crop, shift (8,8)",
    ("crop", "pixel"): "Crop, shift (9,9)",
    ("crop", "period"): "Crop, shift (128,128)",
}
CHANNELS = ("noise", "jpeg", "blur", "crop")
TITLES = ("(a)  Gaussian noise", "(b)  JPEG re-encoding",
          "(c)  Gaussian blur", "(d)  Crop at origin (0, 0)")
AXES = {
    "noise": r"Noise $\sigma_8$ (gray levels)",
    "jpeg": "JPEG quality (Pillow)",
    "blur": r"Blur $\sigma_b$ (pixels)",
    "crop": "Actual retained area (%)",
}


def number(row: Row, field: str) -> float:
    """Return the given field of a measurement row as a float."""
    return float(row[field])


def pct(value: float) -> str:
    """Return the fractional value as a percentage string for LaTeX."""
    return rf"{100 * value:.2f}\%"


def curve(rows: list[Row], channel: str, codec: str, mode: str = ""
          ) -> list[Row]:
    """Return input rows for channel, codec and mode in strength order."""
    values = [r for r in rows if r["channel"] == channel
              and r["codec"] == codec and r["crop_mode"] == mode]
    return sorted(values, key=lambda r: number(r, "level"),
                  reverse=channel in ("crop", "jpeg"))


def coordinate(row: Row, channel: str) -> float:
    """Return the row's channel strength or mean retained area for cropping."""
    if channel == "crop":
        return 100 if row["channel"] == "clean" else (
            100 * number(row, "crop_actual_area_mean")
        )
    return number(row, "level")


def curve_style() -> None:
    """Set the shared Vivid basic.line style for channel and return None."""
    plt.rcParams.update({
        "font.family": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": 8.5, "text.color": INK, "axes.labelsize": 9.0,
        "axes.labelcolor": INK, "axes.edgecolor": GUIDE,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": .65, "xtick.color": INK, "ytick.color": INK,
        "xtick.major.width": .6, "ytick.major.width": .6,
        "xtick.major.size": 2.6, "ytick.major.size": 2.6,
        "pdf.fonttype": 42, "savefig.facecolor": "white",
    })


def attack_axis(axis: Axes, channel: str) -> None:
    """Show native units with increasing damage to the right. Return None."""
    if channel == "noise":
        axis.set_xscale("symlog", base=2, linthresh=2., linscale=.52)
        axis.set_xlim(-.28, 155)
        ticks = [0, 2, 4, 8, 16, 32, 64, 128]
    elif channel == "blur":
        axis.set_xscale("symlog", base=2, linthresh=.25, linscale=.48)
        axis.set_xlim(-.03, 6.8)
        ticks = [0, .25, .5, 1, 2, 3, 6]
    elif channel == "jpeg":
        axis.set_xlim(98, -2)
        ticks = [95, 75, 50, 25, 1]
    else:
        axis.set_xscale("log")
        axis.set_xlim(116, .425)
        ticks = [100, 50, 25, 10, 5, 2, 1, .5]
    axis.set_xticks(ticks, [f"{v:g}" for v in ticks])
    axis.xaxis.set_minor_locator(NullLocator())
    axis.set_xlabel(AXES[channel], fontsize=8.85)
    axis.set(ylim=(-2.25, 54.25), yticks=np.arange(0, 51, 10))
    axis.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    axis.set_axisbelow(True)
    axis.grid(axis="y", color=GRID, linewidth=.54)
    axis.tick_params(pad=2.5)
    axis.axhline(1, color="#485F69", lw=.88, ls=(0, (1.5, 1.8)), zorder=2)


def band(axis: Axes, x: list[float], rows: list[Row], color: str) -> None:
    """Shade row quartiles at x on axis in the given color and return None."""
    lo = [100 * number(r, "final_ber_q25") for r in rows]
    hi = [100 * number(r, "final_ber_q75") for r in rows]
    axis.fill_between(x, lo, hi, alpha=.17, color=color,
                      linewidth=0, zorder=1.6)


def mark_limit(axis: Axes, channel: str, x: list[float],
               y: list[float]) -> None:
    """Mark the first repetition BER above 1% on axis and return None.

    Pair attack levels x in the native units of channel with mean decoded
    BER values y in percent, ordered from mildest to strongest attack.
    """
    failed = [j for j, value in enumerate(y) if value > 1]
    if not failed:
        return
    j = failed[0]
    positions = {"noise": (.383, .335), "jpeg": (.537, .35),
                 "blur": (.456, .289), "crop": (.19, .121)}
    axis.scatter(x[j], y[j], marker="o", facecolor=REPEAT,
                 edgecolor="white", s=33, linewidth=.8, zorder=9)
    axis.annotate(f"{y[j]:.2f}%", (x[j], y[j]),
                  xytext=positions[channel], textcoords="axes fraction",
                  ha="center", va="center", color=REPEAT,
                  fontsize=8.25, fontweight="bold",
                  arrowprops=dict(arrowstyle="-", color=REPEAT,
                                  lw=.7, shrinkA=0, shrinkB=4.1),
                  bbox=dict(boxstyle="round,pad=0.13", facecolor="white",
                            edgecolor=REPEAT, lw=.58), zorder=8)


def robustness_plot(path: Path, rows: list[Row]) -> None:
    """Plot raw and decoded BER from channel rows at path and return None."""
    width = 155.8 / 25.4
    fig, axes = plt.subplots(2, 2, figsize=(width, width * 5.35 / 7.15))
    fig.subplots_adjust(left=.104, bottom=.097, right=.985, top=.846,
                        wspace=.234, hspace=.56)
    series = (
        ("repeat", "block_hard", "Repeat, single block", "#4B5762",
         "-", "o", 2.75, 1.28),
        ("hamming74", "block_hard", "Hamming, single block", "#73568F",
         (0, (2.3, 1.95)), "s", 3.7, 1.22),
        ("hamming74", "raw", "Hamming, before syndrome", HAM_RAW,
         (0, (3.6, 2)), "s", 3.55, 1.18),
        ("hamming74", "final", "Hamming, decoded", HAM_FINAL,
         (0, (4.1, 1.7, 1, 1.7)), "D", 3.1, 1.24),
        ("repeat", "final", "Repeat, decoded", REPEAT,
         "-", "o", 3.28, 1.72),
    )
    for ax, channel, title in zip(axes.flat, CHANNELS, TITLES):
        mode = "origin" if channel == "crop" else ""
        attack_axis(ax, channel)
        ax.set_title(title, loc="left", fontsize=10, pad=4, fontweight="bold")
        for i, item in enumerate(series):
            codec, measure, name, color, style, mark, size, lw = item
            data = curve(rows, channel, codec, mode)
            if channel != "jpeg":
                data.insert(0, curve(rows, "clean", codec)[0])
            x = [coordinate(r, channel) for r in data]
            y = [100 * number(r, f"{measure}_ber") for r in data]
            if codec == "repeat" and measure == "final":
                band(ax, x, data, color)
                mark_limit(ax, channel, x, y)
            filled = codec == "repeat"
            ax.plot(x, y, label=name, color=color, ls=style, marker=mark,
                    markersize=size, linewidth=lw, zorder=i + 3,
                    markerfacecolor=color if filled else "none",
                    markeredgecolor="white" if filled else color,
                    markeredgewidth=.46 if filled else .76)
    for ax in axes[:, 0]:
        ax.set_ylabel("Mean BER", fontsize=8.85)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    handles.append(Patch(facecolor=REPEAT, alpha=.17, edgecolor="none"))
    labels.append("Repeat, decoded IQR")
    order = (0, 4, 1, 2, 3, 5)
    fig.legend([handles[i] for i in order], [labels[i] for i in order],
               loc="upper center", bbox_to_anchor=(.51, .998), frameon=False,
               fontsize=8.05, ncol=3, handlelength=2.1, handletextpad=.55,
               columnspacing=1.6, labelspacing=.55, borderaxespad=0)
    save_figure(fig, path)


def crop_axis(axis: Axes, index: int) -> None:
    """Format the crop area and the percentage axis. Return None."""
    ticks = [100, 50, 25, 10, 5, 2, 1, .5]
    axis.set_xscale("log")
    axis.set(xlim=(126, .41), xlabel="Actual retained area (%, log scale)")
    axis.set_xticks(ticks, [f"{t:g}" for t in ticks])
    axis.xaxis.set_minor_locator(NullLocator())
    axis.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    axis.set_axisbelow(True)
    axis.grid(axis="y", color=GRID, lw=.55)
    if index == 0:
        axis.set(ylim=(-3, 56), yticks=range(0, 51, 10))
        axis.axhline(1, color=GUIDE, lw=.98, ls=":", zorder=1)
    else:
        axis.set(ylim=(0, 108), yticks=range(0, 101, 20))
    axis.axhspan(*axis.get_ylim(), alpha=.02, color=REPEAT, zorder=0)


def crop_plot(path: Path, rows: list[Row], codec: str) -> None:
    """Plot aligned and offset crop curves for codec at path. Return None."""
    width = 164 / 25.4
    fig, axes = plt.subplots(1, 2, figsize=(width, width * 2.83 / 7.15))
    fig.subplots_adjust(left=.061, right=.989, top=.776,
                        bottom=.175, wspace=.225)
    titles = ("(a)  Mean decoded BER", "(b)  Mean slot coverage")
    fields = ("final_ber", "coverage_mean")
    for i, (axis, title) in enumerate(zip(axes, titles)):
        crop_axis(axis, i)
        axis.set_title(title, loc="left", fontsize=10.2, pad=7,
                       fontweight="bold")
    styles = ("-", (0, (3.5, 2.25)), (0, (4.7, 1.9, 1.1, 1.9)))
    markers = ("o", "s", "D")
    for i, (mode, label, color) in enumerate(GEOMETRIES):
        data = curve(rows, "crop", codec, mode)
        if mode == "origin":
            data.insert(0, curve(rows, "clean", codec)[0])
        x = [coordinate(r, "crop") for r in data]
        for axis, field in zip(axes, fields):
            y = [100 * number(r, field) for r in data]
            axis.plot(x, y, label=label, color=color, marker=markers[i],
                      ls=styles[i], lw=1.73 if i == 0 else 1.29,
                      ms=(3.55, 6.1, 4.04)[i], zorder=(5, 3, 4)[i],
                      mfc=color if i == 0 else "none",
                      mec="white" if i == 0 else color,
                      mew=.53 if i == 0 else .91)
    period = curve(rows, "crop", codec, "period")[0]
    one_pixel = curve(rows, "crop", codec, "one_pixel")[0]
    x = coordinate(one_pixel, "crop")
    for axis, field in zip(axes, fields):
        axis.plot(coordinate(period, "crop"), 100 * number(period, field),
                  color=INK, marker="*", ls="", ms=10, zorder=6,
                  mec="white", mew=.52, label="Shift (128, 128)")
        cross, = axis.plot(x, 100 * number(one_pixel, field),
                           color=INK, marker="x", ls="", ms=7.2, mew=1.52,
                           zorder=6, label="Shift (1, 1)")
        cross.set_path_effects([
            patheffects.withStroke(linewidth=2.42, foreground="white")
        ])
    ber = number(one_pixel, "final_ber")
    coverage = number(one_pixel, "coverage_mean")
    notes = ((ber, f"{ber:.2%} BER", 29.5, 4),
             (coverage, f"{coverage:.0%} coverage", 67, 5.5))
    for axis, (value, label, height, gap) in zip(axes, notes):
        axis.annotate(label, xy=(x, 100 * value), xytext=(40, height),
                      color=INK, va="center", fontsize=8.45, fontweight="bold",
                      arrowprops=dict(arrowstyle="->", color=GUIDE,
                                      lw=.82, shrinkA=2, shrinkB=gap),
                      bbox=dict(boxstyle="round,pad=.25", fc="white",
                                ec=GUIDE, lw=.63))
    fig.legend(*axes[0].get_legend_handles_labels(),
               loc="upper center", bbox_to_anchor=(.5, .993),
               ncols=5, fontsize=8.05, handlelength=1.96, labelspacing=.3,
               columnspacing=1.57, handletextpad=.54, frameon=False)
    save_figure(fig, path)


def diagnostic_panel(axis: Axes, data: list[Row], channel: str) -> None:
    """Draw the paired series for channel on axis and return None.

    Noise and blur use log axes for their positive measured levels.
    JPEG quality decreases from left to right as in the sweep.
    """
    x = [number(r, "level") for r in data]
    if channel == "noise":
        y = [100 * number(r, "raw_ber") for r in data]
        model = [100 * number(r, "noise_ideal_raw_ber_mean")
                 for r in data]
        labels = ("Measured", "Ideal AWGN")
        ticks = [1, 4, 16, 64, 128]
        axis.set_xscale("log", base=2)
        axis.set(xlim=(.8, 155), ylim=(-2, 43.8),
                 yticks=[0, 10, 20, 30, 40],
                 xlabel=r"Noise $\sigma_8$ (gray levels)")
        axis.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    elif channel == "jpeg":
        y = [number(r, "gap_delta_rms_mean") for r in data]
        # Each quantizer contributes at most half its step to the gap.
        model = [(number(r, "jpeg_q_a_mean")
                  + number(r, "jpeg_q_b_mean"))
                 / (2 * 255) for r in data]
        labels = ("Measured RMS", "Ideal gap bound")
        ticks = [95, 75, 50, 25, 1]
        axis.set(xlim=(100, -3), ylim=(-.045, 1.05),
                 yticks=np.linspace(0, 1, 6), xlabel="Pillow JPEG quality")
    else:
        y = [number(r, "gap_rms_ratio_mean") for r in data]
        model = [number(r, "blur_gain_a_mean") for r in data]
        other = [number(r, "blur_gain_b_mean") for r in data]
        if not np.allclose(model, other, rtol=0, atol=1e-12):
            raise ValueError("The two target modes have different gains")
        labels = ("Measured RMS ratio", "Kernel gain")
        ticks = [.25, .5, 1, 3, 6]
        axis.set_xscale("log")
        axis.set(xlim=(.189, 7.23), ylim=(-.045, 1.05),
                 yticks=np.linspace(0, 1, 6),
                 xlabel=r"Blur $\sigma_b$ (pixels)")
    axis.set_xticks(ticks, [f"{v:g}" for v in ticks])
    axis.xaxis.set_minor_locator(NullLocator())
    axis.set_axisbelow(True)
    axis.grid(axis="y", color=GRID, lw=.55)
    axis.axhspan(*axis.get_ylim(), alpha=.02, color=REPEAT, zorder=0)
    axis.plot(x, y, color=REPEAT, marker="o", label=labels[0],
              lw=1.82, ms=3.9, mec="white", mew=.54, zorder=3)
    axis.plot(x, model, color="#BD5527", ls=(0, (3.7, 2.5)), label=labels[1],
              lw=1.25, zorder=4)
    axis.scatter(x, y, s=14, color=REPEAT, edgecolors="white",
                 linewidths=.56, zorder=5)
    axis.legend(loc="lower left", bbox_to_anchor=(0, 1.027),
                borderaxespad=0, borderpad=0, handletextpad=.54,
                handlelength=2.06, labelspacing=.29, fontsize=8.2,
                frameon=False)


def diagnostic_plot(path: Path, rows: list[Row], codec: str) -> None:
    """Plot diagnostic rows for the given codec at path and return None."""
    width = 164 / 25.4
    fig, axes = plt.subplots(1, 3, figsize=(width, width * 2.73 / 7.25))
    fig.subplots_adjust(left=.053, right=.989, top=.751,
                        bottom=.19, wspace=.261)
    titles = ("(a)  Raw BER", "(b)  Gap perturbation", "(c)  Amplitude ratio")
    for axis, channel, title in zip(axes, ("noise", "jpeg", "blur"), titles):
        data = curve(rows, channel, codec)
        diagnostic_panel(axis, data, channel)
        axis.set_title(title, loc="left", fontsize=10.15, pad=28,
                       fontweight="bold")
    save_figure(fig, path)


def example_plot(path: Path, marked: ByteImage) -> None:
    """Save JPEG, blur and crop examples of marked pixels and return None.

    The path names the output PDF.
    """
    pair = Settings(1, False).pair
    fig, axes = plt.subplots(1, 5, figsize=(7.15, 1.86), layout="constrained")
    samples = (
        (Attack("clean", 0), "Marked PNG"),
        (Attack("jpeg", 20), "JPEG 20"),
        (Attack("blur", 1.5), r"Blur $\sigma_b=1.5$"),
        (Attack("crop", .5, "origin"), "Crop (0, 0)"),
        (Attack("crop", .5, "pixel"), "Crop (9, 9)"),
    )
    for ax, (attack, name) in zip(axes, samples):
        image, _ = degrade(marked, attack, pair)
        ax.imshow(image, cmap="gray", vmin=0, vmax=255,
                  interpolation="nearest")
        ax.set_title(name, fontsize=8)
        ax.set_axis_off()
    save_figure(fig, path)


def range_end(row: Row, kind: str) -> str:
    """Return the endpoint of the given kind with BER from the supplied row."""
    if row[f"{kind}_attack"] == "clean":
        label = "PNG"
    elif row["channel"] == "crop":
        label = f"{100 * number(row, f'{kind}_level'):g}\\%"
    else:
        label = f"{number(row, f'{kind}_level'):g}"
    return f"{label} ({pct(number(row, f'{kind}_final_ber'))})"


def measured_macros(
    path: Path, summary: list[Row], ranges: list[Row], controls: list[Row],
    selected: str, sample_id: str, trials: int, overlap: int,
) -> None:
    """Write the measured channel results to the given TeX path and return None.

    Summary rows, failure ranges and controls supply the figures for the
    selected codec. The sample ID, trial count and pilot overlap link the
    TeX values to their records.
    """
    chosen = [r for r in summary if r["config_id"] == selected
              and r["partition"] == "held_out"]
    held = [r for r in summary if r["partition"] == "held_out"]
    clean = next(r for r in chosen if r["channel"] == "clean")
    chosen_by = {r["attack_id"]: r for r in chosen}
    other = {r["attack_id"]: r for r in held if r["config_id"] != selected}
    noise_eight = chosen_by["noise_8"]
    one_pixel = chosen_by["crop_one_pixel_0.968"]
    worst_jpeg = chosen_by["jpeg_1"]
    jpeg_ties = number(worst_jpeg, "zero_score_slots_mean")
    numbers = {
        "ChannelBlockJpeg": pct(number(other["jpeg_75"], "block_hard_ber")),
        "ChannelCodedJpeg": pct(number(other["jpeg_75"], "raw_ber")),
        "ChannelNetJpeg": pct(number(other["jpeg_75"], "final_ber")),
        "ChannelSevereJpegTies": f"{jpeg_ties:.1f}",
        "ChannelSevereJpegBER": pct(number(worst_jpeg, "final_ber")),
        "ChannelNearArea": pct(number(one_pixel, "crop_actual_area_mean")),
        "ChannelNearOrigin": pct(number(chosen_by["crop_origin_0.968"],
                                       "final_ber")),
        "ChannelNearOne": pct(number(one_pixel, "final_ber")),
        "ChannelNearCoverage": pct(number(one_pixel, "coverage_mean")),
        "ChannelNoiseEightBER": pct(number(noise_eight, "final_ber")),
        "ChannelNoiseEightBlock": pct(number(noise_eight, "block_hard_ber")),
        "ChannelNoiseEightExact": str(noise_eight["fully_correct_trials"]),
        "ChannelNoiseEightTrials": str(noise_eight["trials"]),
        "ChannelK": str(clean["payload_bits"]), "ChannelTau": str(clean["tau8"]),
        "ChannelExample": sample_id.replace("_", r"\_"),
        "ChannelTrialCount": f"{trials:,}", "ChannelOverlap": str(overlap),
        "ChannelCleanErrors": str(clean["final_errors"]),
        "ChannelCleanDenominator": f"{int(clean['final_denominator']):,}",
    }
    for label, attack_id in (("WrongKey", "wrong_key_0"),
                             ("Unmarked", "no_watermark_0")):
        values = [number(r, "final_ber") for r in controls
                  if r["attack_id"] == attack_id]
        numbers[f"Channel{label}"] = pct(float(np.mean(values)))
    range_lines = []
    for channel, mode in CHANNEL_LABELS:
        if mode == "period":
            continue
        first = []
        for partition in ("development", "held_out"):
            candidates = [r for r in ranges if r["partition"] == partition
                          and r["channel"] == channel
                          and r["crop_mode"] == mode
                          and r["config_id"] == selected]
            faults = (r for r in candidates if r["direction"] == "fail")
            crossing = next(faults, candidates[0])
            first.append(crossing)
        dev, hold = first
        end = range_end(hold, "to")
        if hold["direction"] == "all_pass":
            end += " (pass)"
        range_lines.append(" & ".join([
            CHANNEL_LABELS[channel, mode], range_end(dev, "to"),
            range_end(hold, "from"), end,
        ]) + r"\\")
    numbers["ChannelRanges"] = "\n" + "\n".join(range_lines) + "\n"

    probes = (
        ("PNG", "clean"), ("Noise 4", "noise_4"), ("Noise 16", "noise_16"),
        ("JPEG 75", "jpeg_75"), ("JPEG 25", "jpeg_25"),
        ("Blur 0.75", "blur_0.75"), ("Blur 1.5", "blur_1.5"),
        ("Crop 75\\%, origin", "crop_origin_0.75"),
        ("Crop 75\\%, shift (8,8)", "crop_block_0.75"),
        ("Crop 75\\%, shift (9,9)", "crop_pixel_0.75"),
    )
    lines = []
    for label, key in probes:
        selected_row, alternate = chosen_by[key], other[key]
        repeat, hamming = (selected_row, alternate)
        if repeat["codec"] != "repeat":
            repeat, hamming = hamming, repeat
        denominator = int(repeat["final_denominator"])
        error_count = f"{repeat['final_errors']}/{denominator:,}"
        lines.append(" & ".join([
            label, pct(number(repeat, "final_ber")), error_count,
            pct(number(hamming, "raw_ber")), pct(number(hamming, "final_ber")),
            f"{hamming['codewords_ge2']}/{int(hamming['total_codewords']):,}",
        ]) + r"\\")
    numbers["ChannelProbes"] = "\n" + "\n".join(lines) + "\n"

    crop_metrics = (
        ("OriginHalf", "crop_origin_0.5", (
            ("BER", "final_ber"), ("Area", "crop_actual_area_mean"),
        )),
        ("BlockHalf", "crop_block_0.5", (("BER", "final_ber"),)),
        ("PixelHalf", "crop_pixel_0.5", (("BER", "final_ber"),)),
        ("PeriodHalf", "crop_period_0.5", (("BER", "final_ber"),)),
        ("OriginTiny", "crop_origin_0.025", (
            ("BER", "final_ber"), ("Coverage", "coverage_mean"),
            ("Area", "crop_actual_area_mean"),
        )),
    )
    for name, key, fields in crop_metrics:
        for metric, field in fields:
            numbers[f"Channel{name}{metric}"] = pct(
                number(chosen_by[key], field)
            )
    noise = chosen_by["noise_16"]
    numbers["ChannelNoiseSixteenBER"] = pct(number(noise, "final_ber"))
    numbers["ChannelNoiseSixteenIdeal"] = pct(
        number(noise, "noise_ideal_raw_ber_mean")
    )
    numbers["ChannelNoiseSixteenClip"] = pct(
        number(noise, "noise_clip_fraction_mean")
    )
    for name, key in (("JpegSeventyFive", "jpeg_75"),
                      ("JpegTwentyFive", "jpeg_25")):
        row = chosen_by[key]
        a, b = (int(number(row, f"jpeg_q_{p}_mean")) for p in ("a", "b"))
        numbers[f"Channel{name}Steps"] = f"({a},{b})"
    blur = chosen_by["blur_1.5"]
    numbers["ChannelBlurOneHalfBER"] = pct(number(blur, "final_ber"))
    numbers["ChannelBlurOneHalfGain"] = (
        f"{number(blur, 'blur_gain_a_mean'):.3f}"
    )
    numbers["ChannelBlurOneHalfRatio"] = (
        f"{number(blur, 'gap_rms_ratio_mean'):.3f}"
    )
    entries = [rf"\newcommand{{\{k}}}{{{v}}}" for k, v in numbers.items()]
    path.write_text("\n".join(entries) + "\n", encoding="utf-8")


def render(
    out: Path, summary: list[Row], ranges: list[Row], controls: list[Row],
    selected: str, sample: ByteImage, sample_id: str,
    trials: int, overlap: int,
) -> None:
    """Write channel plots and TeX from channel summaries and return None.

    Output goes to out. Ranges and controls qualify the selected codec's
    curve, while sample and sample_id identify the marked example.
    Trials and overlap give counts for the attacked and matched cases.
    """
    plt.switch_backend("Agg")
    plt.rcParams.update({"font.size": 8.6, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42})
    held = [r for r in summary if r["partition"] == "held_out"]
    codec = str(next(r["codec"] for r in held if r["config_id"] == selected))
    with plt.rc_context():
        curve_style()
        robustness_plot(out / "channel_robustness.pdf", held)
        crop_plot(out / "channel_crop_sync.pdf", held, codec)
        diagnostic_plot(out / "channel_diagnostics.pdf", held, codec)
    example_plot(out / "channel_examples.pdf", sample)
    measured_macros(out / "channel_results.tex", summary, ranges, controls,
                    selected, sample_id, trials, overlap)
