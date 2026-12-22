"""Export pilot figures and LaTeX tables directly from measured data."""

from pathlib import Path

from matplotlib import patheffects
from matplotlib.axes import Axes
from matplotlib.patches import Rectangle
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, NullLocator
import numpy as np

from watermarking.host_plots import Row, save_figure, sci
from watermarking.transforms import RealArray
from watermarking.watermark import SsimReference, mse, psnr

PALETTE = ("#0A607B", "#BD5527", "#14806C")
INK, GUIDE, GRID = "#192B34", "#607F89", "#D8E2E5"
CODECS = ("repeat", "hamming74")
LABELS = ("Repeat", "Hamming")
SERIES = (("repeat", "final", "Repeat"),
          ("hamming74", "raw", "Hamming raw"),
          ("hamming74", "final", "Hamming decoded"))
CHANNEL_LABELS = {
    "clean": "PNG, unaltered",
    "noise4": "AWGN, 4 gray levels",
    "jpeg75": "JPEG, quality 75",
    "jpeg50": "JPEG, quality 50",
    "jpeg25": "JPEG, quality 25",
}


def pct(value: float) -> str:
    """Return a fractional BER value as a LaTeX percent."""
    return f"{100 * value:.2f}" + r"\%"


def curve_style() -> None:
    """Set the shared Vivid basic.line style for pilot and return None."""
    plt.rcParams.update({
        "font.family": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": 8.7, "text.color": INK, "axes.labelsize": 9.2,
        "axes.labelcolor": INK, "axes.edgecolor": GUIDE,
        "axes.linewidth": .65, "xtick.color": INK, "ytick.color": INK,
        "xtick.major.width": .6, "ytick.major.width": .6,
        "xtick.major.size": 2.6, "ytick.major.size": 2.6,
        "pdf.fonttype": 42, "savefig.facecolor": "white",
    })


def quality_panel(ax: Axes, data: list[Row], field: str, k: int,
                  selected: int) -> None:
    """Draw host medians for field and payload k. Return None.

    Annotate repetition at the margin chosen on the development set.
    Mark both codecs at their original measured coordinates.
    """
    levels = {int(r["tau8"]) for r in data if r["payload_bits"] == k
              and r["partition"] == "held_out"}
    x = np.array(sorted(levels))
    series: dict[str, RealArray] = {}
    groups: dict[str, RealArray] = {}
    hosts = {r["image_id"] for r in data if r["partition"] == "held_out"}
    for codec, name in zip(CODECS, LABELS):
        rows = [r for r in data if r["codec"] == codec
                and r["payload_bits"] == k and r["partition"] == "held_out"]
        sample = [[r for r in rows if r["tau8"] == level] for level in x]
        if len(hosts) != 18 or len(rows) != len(x) * len(hosts):
            raise ValueError("Expected 18 held-out images per margin")
        if any(len(g) != len(hosts) or {r["image_id"] for r in g} != hosts
               for g in sample):
            raise ValueError("The two codec series must use the same hosts")
        values = np.array([[float(r[field]) for r in g] for g in sample])
        if not np.isfinite(values).all():
            raise ValueError(f"Missing values for {field}")
        groups[name] = values
        series[name] = np.median(values, axis=1)
    markers = ("o", "s")
    psnr = field == "psnr_db"
    limits = (31.4, 48.7) if psnr else (.75, 1.014)
    ticks = [32, 36, 40, 44, 48] if psnr else [.75, .80, .85, .90, .95, 1]
    ax.set(xlim=(0, 66), ylim=limits, yticks=ticks)
    ax.axhspan(*limits, alpha=.02, color=PALETTE[0], zorder=0)
    ax.axvline(selected, color=GUIDE, ls=(0, (1.5, 2.1)), lw=.95, zorder=1)
    if psnr:
        ax.axhline(40, color=GUIDE, ls=(0, (4, 2.4)), lw=.96, zorder=1)
        ax.annotate("40 dB target", (65, 40), xytext=(0, 3),
                    textcoords="offset points", ha="right", color="#425F68",
                    fontsize=8.05)
    else:
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))

    for i, (name, y) in enumerate(series.items()):
        primary = name == "Repeat"
        # Outer edges are the measured quartiles. Subtle inner layers
        # follow the central 40% and 30% of the same host sample.
        for layer, alpha in enumerate([0.15, 0.08, 0.03]):
            q = 25 + 5 * layer
            lo, hi = np.percentile(groups[name], [q, 100 - q], axis=1)
            ax.fill_between(x, lo, hi, alpha=alpha, color=PALETTE[i],
                            linewidth=0, zorder=1.2)
        # An open square keeps the underlying circle visible on overlap.
        ax.plot(x, y, marker=markers[i], color=PALETTE[i],
                ls="-" if primary else (0, (3.7, 2.55)),
                linewidth=1.95 if primary else 1.13,
                markersize=3.82 if primary else 5.26,
                markerfacecolor=PALETTE[i] if primary else "none",
                markeredgecolor="white" if primary else PALETTE[i],
                markeredgewidth=.56 if primary else .89, label=name,
                zorder=3 + i)
        if primary:
            idx = int(np.flatnonzero(x == selected)[0])
            value = f"{y[idx]:.2f} dB" if psnr else f"{y[idx]:.4f}"
            ax.annotate(value, xy=(x[idx], y[idx]),
                        xytext=(7.5, 38 if psnr else .875),
                        ha="left", va="center", fontsize=8.65,
                        fontweight="bold", color=PALETTE[i],
                        arrowprops=dict(arrowstyle="->", color=PALETTE[i],
                                        lw=.8, shrinkA=2, shrinkB=4.2,
                                        relpos=(.13, 1),
                                        connectionstyle="arc3,rad=-.12"),
                        bbox=dict(boxstyle="round,pad=0.24", facecolor="white",
                                  edgecolor=PALETTE[i], lw=.58, alpha=.96),
                        zorder=5)
    ax.set_xlabel(r"Target margin $\tau_8$ (coefficient gray levels)")
    # Use a short tick at 4, only six printer's points from the tick at 2.
    ax.set_xticks([2, 8, 16, 24, 32, 48, 64])
    ax.set_xticks([4], minor=True)
    ax.tick_params(which="minor", length=1.75, width=.55)
    for tick, label in zip(ax.get_xticks(), ax.get_xticklabels()):
        if tick == selected:
            label.set(color=PALETTE[0], fontweight="bold")
    ax.set_axisbelow(True)
    ax.grid(axis="y", linewidth=.55, color=GRID)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def quality_curves(path: Path, data: list[Row], k: int,
                   selected: int) -> None:
    """Plot PNG quality data for k and the selected margin. Return None."""
    width = 164 / 25.4
    fig, axes = plt.subplots(1, 2, figsize=(width, width * 2.74 / 7.25))
    fig.subplots_adjust(left=.044, bottom=.187, right=.987,
                        top=.792, wspace=.192)
    for ax, field, title in zip(axes, ("psnr_db", "ssim"),
                                ("(a)  PNG PSNR (dB)", "(b)  PNG SSIM")):
        quality_panel(ax, data, field, k, selected)
        ax.set_title(title, loc="left", fontsize=10.25, pad=19,
                     fontweight="bold")
    axes[0].text(0, 1.048, "Median and IQR, 18 held-out images",
                 transform=axes[0].transAxes, fontsize=8.4)
    axes[1].legend(loc="lower left", bbox_to_anchor=(0, 1.018),
                   ncol=2, fontsize=8.35, frameon=False, borderaxespad=0,
                   borderpad=0, handlelength=2.12, handletextpad=.54,
                   columnspacing=1.6)
    save_figure(fig, path)


def comparison_panel(ax: Axes, summary: list[Row], channel: str,
                     k: int, selected: int) -> None:
    """Plot the three measured BER series for one JPEG channel. Return None.

    Use the same set of held-out images and the original eight margins.
    Each codec has its own raw denominator. Final BER uses payload bits.
    """
    rows = [r for r in summary if r["partition"] == "held_out"
            and r["payload_bits"] == k]
    levels = sorted({int(r["tau8"]) for r in rows})
    hosts = {int(r["hosts"]) for r in rows}
    if len(rows) != 2 * len(levels) or hosts != {18}:
        raise ValueError("Check the two codec sweeps and held-out images")
    x = np.array(levels, dtype=float)
    series: dict[str, RealArray] = {}
    for codec, kind, name in SERIES:
        sample = sorted((r for r in rows if r["codec"] == codec),
                        key=lambda r: int(r["tau8"]))
        if [int(r["tau8"]) for r in sample] != levels:
            raise ValueError("The two codecs need the same tested margins")
        series[name] = np.array([100 * float(r[f"{channel}_{kind}_ber"])
                                 for r in sample])
    markers = ("o", "s", "D")
    styles = ("-", (0, (3.5, 2.3)), (0, (4.7, 1.9, 1.1, 1.9)))
    highlight_index = 0
    moderate = channel == "jpeg75"
    step = .05 if moderate else 2
    ticks = np.arange(7) * step
    labels = ["0%"] + [f"{t:.2f}%" if moderate else f"{t:.0f}%"
                       for t in ticks[1:]]
    ax.set_xscale("log", base=2)
    ax.set(xlim=(x[0] / 1.14, x[-1] * 1.14), ylim=(-.35 * step, 6.49 * step),
           yticks=ticks, yticklabels=labels)
    ax.axhspan(0, 6.49 * step, alpha=.02, color=PALETTE[0], zorder=0)
    ax.axvline(selected, color=GUIDE, ls=(0, (1.5, 2.1)), lw=.95, zorder=1)
    # No modelled bands. Each point is the equally weighted mean host BER.
    for i, (name, y) in enumerate(series.items()):
        primary = i == highlight_index
        ax.plot(x, y, marker=markers[i], color=PALETTE[i], ls=styles[i],
                linewidth=1.77 if primary else 1.32,
                markersize=(3.55, 6.55, 4.28)[i],
                markerfacecolor=PALETTE[i] if primary else "none",
                markeredgecolor="white" if primary else PALETTE[i],
                markeredgewidth=.6 if primary else .98,
                label=name, zorder=(5, 3, 4)[i])
    # Identify the first tested margin at which all three BERs are zero.
    joint = np.all(np.array(list(series.values())) == 0, axis=0)
    if np.any(joint):
        first = x[np.flatnonzero(joint)[0]]
        ax.annotate(rf"0% at $\tau_8 = {first:g}$", xy=(first, 0),
                    xytext=(15.7, .09) if moderate else (33, 8.08),
                    fontsize=8.35, ha="center", va="center",
                    fontweight="bold", color=INK,
                    arrowprops=dict(arrowstyle="->", color=GUIDE, lw=.84,
                                    shrinkA=2, shrinkB=5),
                    bbox=dict(boxstyle="round,pad=0.26", facecolor="white",
                              edgecolor=GUIDE, lw=.62, alpha=.96),
                    zorder=6)
    ax.set_xlabel(r"Target margin $\tau_8$ (log scale)")
    ax.set_ylabel("Mean BER")
    ax.set_xticks(x, [str(m) for m in levels])
    ax.xaxis.set_minor_locator(NullLocator())
    for tick, label in zip(levels, ax.get_xticklabels()):
        if tick == selected:
            label.set(color=PALETTE[0], fontweight="bold")
    ax.set_axisbelow(True)
    ax.grid(axis="y", linewidth=.55, color=GRID)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def comparison_curves(path: Path, summary: list[Row], k: int,
                      selected: int) -> None:
    """Save the paired BER plot at path for k and selected. Return None."""
    width = 164 / 25.4
    fig, axes = plt.subplots(1, 2, figsize=(width, width * 2.72 / 7.25))
    fig.subplots_adjust(left=.101, bottom=.19, right=.988,
                        top=.874, wspace=.253)
    for ax, channel, title in zip(axes, ("jpeg75", "jpeg25"),
                                  ("(a)  JPEG quality 75",
                                   "(b)  JPEG quality 25")):
        comparison_panel(ax, summary, channel, k, selected)
        ax.set_title(title, loc="left", fontsize=10.25, pad=6.8,
                     fontweight="bold")
    axes[0].legend(loc="upper right", fontsize=8.3, handlelength=2.45,
                   handletextpad=.64, labelspacing=.46, frameon=True,
                   edgecolor="none", facecolor="white", framealpha=.98,
                   borderpad=.54, borderaxespad=.22)
    save_figure(fig, path)


def example_figure(path: Path, host: RealArray, marked: RealArray) -> None:
    """Save host, marked and difference views to path and return None."""
    difference = (np.rint(marked * 255).astype(np.int16)
                  - np.rint(host * 255).astype(np.int16))
    row, col = np.unravel_index(abs(difference).argmax(), difference.shape)
    row = max(0, min(row - 32, host.shape[0] - 64))
    col = max(0, min(col - 32, host.shape[1] - 64))
    crop = np.s_[row:row + 64, col:col + 64]
    limit = max(1, int(abs(difference).max()))
    fig, axes = plt.subplots(2, 3, figsize=(7.25, 4.2),
                             layout="constrained")
    for i, (a, b, d) in enumerate(((host, marked, difference),
                                   (host[crop], marked[crop],
                                    difference[crop]))):
        axes[i, 0].imshow(a, cmap="gray", vmin=0, vmax=1)
        axes[i, 1].imshow(b, cmap="gray", vmin=0, vmax=1)
        im = axes[i, 2].imshow(d, cmap="RdBu_r", vmin=-limit, vmax=limit,
                               interpolation="nearest")
        for axis in axes[i]:
            axis.set_axis_off()
    for axis in axes[0]:
        region = Rectangle((col - .5, row - .5), 64, 64, fill=False,
                           edgecolor="white", linewidth=.7)
        region.set_path_effects([
            patheffects.withStroke(linewidth=1.7, foreground="#253441")
        ])
        axis.add_patch(region)
    for axis, label in zip(axes[0], ("Host", "Marked PNG", "Marked − host")):
        axis.set_title(label)
    for axis in axes[1]:
        axis.set_title(f"64 × 64 crop ({row}, {col})", fontsize=8)
    fig.colorbar(im, ax=axes[:, 2], label="Difference (gray levels)",
                 shrink=.85, pad=.04)
    save_figure(fig, path)


def named_summary(summary: list[Row], partition: str, k: int,
                  codec: str, tau: int) -> Row:
    """Return the summary row matching partition, k, codec and margin."""
    return next(r for r in summary if r["partition"] == partition
                and r["payload_bits"] == k and r["codec"] == codec
                and r["tau8"] == tau)


def dev_capacity_rows(summary: list[Row]) -> str:
    """Return TeX rows for each capacity from feasible summary entries."""
    rows = []
    for k in (32, 64, 128):
        candidates = [r for r in summary if r["partition"] == "development"
                      and r["payload_bits"] == k and r["meets_target"]]
        if not candidates:
            rows.append(f"{k} & " + " & ".join(["--"] * 7) + r"\\")
            continue
        dev = min(candidates, key=lambda r: (int(r["tau8"]),
                  float(r["worst_probe_ber"]), r["codec"] != "repeat"))
        hold = named_summary(summary, "held_out", k, str(dev["codec"]),
                             int(dev["tau8"]))
        codec = "Hamming" if dev["codec"] == "hamming74" else "Repeat"
        rows.append(" & ".join([
            str(k), codec, str(dev["tau8"]), f"{dev['median_psnr_db']:.2f}",
            pct(float(dev["worst_probe_ber"])),
            f"{hold['median_psnr_db']:.2f}",
            pct(float(hold["worst_probe_ber"])),
            pct(float(hold["jpeg25_final_ber"])),
        ]) + r"\\")
    return "\n" + "\n".join(rows) + "\n"


def write_tex(
    path: Path, fidelity: list[Row], trials: list[Row], summary: list[Row],
    chosen: Row, pictures: tuple[RealArray, RealArray, str],
) -> None:
    """Export measured pilot metrics as TeX tables.

    Write to path using fidelity and trial rows, their summary, the
    chosen settings and the example pictures.
    """
    k = int(chosen["payload_bits"])
    t = int(chosen["tau8"])
    mode = str(chosen["codec"])
    cid = chosen["config_id"]
    dev = chosen
    hold = named_summary(summary, "held_out", k, mode, t)
    host, marked, image = pictures
    example_ssim = SsimReference.prepare(host).compare(marked)
    selected = [r for r in fidelity if r["config_id"] == cid]
    held_out = [row for row in selected if row["partition"] == "held_out"]
    worst = min(held_out, key=lambda row: float(row["psnr_db"]))
    min_gap = min(float(r["min_png_margin"]) for r in selected)
    max_round = max(float(r["max_rounding_gap_change"]) for r in selected)
    numbers = {
        "PilotK": str(k), "PilotTau": str(t),
        "PilotBpp": f"{float(selected[0]['payload_bpp']):.6f}",
        "PilotHoldQ": f"{float(hold['median_psnr_db']):.2f}",
        "PilotHoldQMin": f"{float(hold['min_psnr_db']):.2f}",
        "PilotWorstHost": str(worst["image_id"]).replace("_", r"\_"),
        "PilotWorstHostSSIM": f"{float(worst['ssim']):.4f}",
        "PilotBelowForty": str(sum(float(r["psnr_db"]) < 40
                                  for r in held_out)),
        "PilotHoldSSIM": f"{float(hold['median_ssim']):.4f}",
        "PilotDevWorst": pct(float(dev["worst_probe_ber"])),
        "PilotHoldWorst": pct(float(hold["worst_probe_ber"])),
        "PilotResidual": sci(max(float(r["parseval_residual"])
                                for r in fidelity)),
        "PilotMarginResidual": sci(max(float(r["max_margin_residual"])
                                      for r in fidelity)),
        "PilotMinPNG": f"{min_gap:.5f}",
        "PilotBlocksTotal": f"{sum(int(r['blocks']) for r in selected):,}",
        "PilotRoundBound": f"{float(selected[0]['rounding_gap_bound']):.5f}",
        "PilotRoundMax": f"{max_round:.5f}",
        "PilotExample": image.replace("_", r"\_"),
        "PilotExampleQ": f"{psnr(mse(host, marked)):.2f}",
        "PilotExampleSSIM": f"{example_ssim:.4f}",
        "PilotMaxDelta": str(int(np.rint(np.max(abs(marked - host)) * 255))),
        "PilotCapacityRows": dev_capacity_rows(summary),
    }
    for field, macro in (("png_negative", "Negative"), ("png_tie", "Tie"),
                         ("png_positive", "Positive"),
                         ("clip_negative", "ClipNegative")):
        numbers[f"Pilot{macro}"] = f"{sum(int(r[field]) for r in selected):,}"
    rtc = named_summary(summary, "held_out", k, "repeat", t)
    hmc = named_summary(summary, "held_out", k, "hamming74", t)
    numbers["PilotModeDeltaQ"] = f"{rt_delta(rtc, hmc):.3f}"
    numbers["PilotRepeatVotes"] = votes_text(rtc)
    numbers["PilotHammingVotes"] = votes_text(hmc)
    numbers["PilotRepeatModerateErrors"] = str(rtc["jpeg75_final_errors"])
    numbers["PilotHammingModerateErrors"] = str(hmc["jpeg75_final_errors"])
    numbers["PilotRepeatStrong"] = pct(float(rtc["jpeg25_final_ber"]))
    numbers["PilotHammingRawStrong"] = pct(float(hmc["jpeg25_raw_ber"]))
    numbers["PilotHammingFinalStrong"] = pct(float(hmc["jpeg25_final_ber"]))
    rows = []
    for channel in CHANNEL_LABELS:
        coded_rows = [r for r in trials if r["partition"] == "held_out" and
                      r["config_id"] == hmc["config_id"] and
                      r["channel"] == channel]
        word_count = sum(sum(int(r[field]) for field in (
            "codewords_0", "codewords_1", "codewords_ge2"
        )) for r in coded_rows)
        multi = sum(int(r["codewords_ge2"]) for r in coded_rows)
        if channel == "jpeg25":
            numbers["PilotSevereWords"] = str(multi)
            numbers["PilotSevereTotal"] = str(word_count)
        rows.append(" & ".join([
            CHANNEL_LABELS[channel], pct(float(rtc[f"{channel}_final_ber"])),
            pct(float(hmc[f"{channel}_raw_ber"])),
            pct(float(hmc[f"{channel}_final_ber"])),
            f"{multi}/{word_count}",
        ]) + r"\\")
    paired = {}
    for row in trials:
        if row["partition"] == "held_out" and row["channel"] == "jpeg25":
            paired[row["config_id"], row["image_id"]] = int(
                row["final_errors"]
            )
    differences = [
        paired[hmc["config_id"], r["image_id"]]
        - paired[rtc["config_id"], r["image_id"]] for r in held_out
    ]
    numbers["PilotRepeatWins"] = str(sum(delta > 0 for delta in differences))
    numbers["PilotRepeatTies"] = str(sum(delta == 0 for delta in differences))
    numbers["PilotHammingWins"] = str(sum(delta < 0 for delta in differences))
    numbers["PilotRepeatDevWorst"] = pct(float(named_summary(
        summary, "development", k, "repeat", t
    )["worst_probe_ber"]))
    numbers["PilotHammingDevWorst"] = pct(float(named_summary(
        summary, "development", k, "hamming74", t
    )["worst_probe_ber"]))
    numbers["PilotPilotRows"] = "\n" + "\n".join(rows) + "\n"
    records = [
        r"\PilotMettrue" if dev["meets_target"] else r"\PilotMetfalse",
    ]
    records.extend(rf"\newcommand{{\{name}}}{{{val}}}"
                   for name, val in numbers.items())
    path.write_text("\n".join(records) + "\n", encoding="utf-8")


def rt_delta(repeat: Row, hamming: Row) -> float:
    """Return the median PSNR gap between repeat and Hamming rows in dB."""
    return abs(float(repeat["median_psnr_db"])
               - float(hamming["median_psnr_db"]))


def votes_text(row: Row) -> str:
    """Return the common vote count or range from a summary row as text."""
    lo, hi = int(row["min_votes"]), int(row["max_votes"])
    return str(lo) if lo == hi else f"{lo}--{hi}"


def render_results(
    output: Path, fidelity: list[Row], trials: list[Row], summary: list[Row],
    chosen: Row, pictures: tuple[RealArray, RealArray, str],
) -> None:
    """Write pilot figures and tables to output and return None.

    Fidelity, trials and summary describe the chosen pilot.
    Pictures supply the example image pair and host ID.
    """
    plt.switch_backend("Agg")
    plt.rcParams.update({"font.size": 8.6, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42})
    k, tau = int(chosen["payload_bits"]), int(chosen["tau8"])
    with plt.rc_context():
        curve_style()
        quality_curves(output / "pilot_fidelity.pdf", fidelity, k, tau)
        comparison_curves(output / "pilot_comparison.pdf", summary, k, tau)
    example_figure(output / "pilot_example.pdf", pictures[0], pictures[1])
    write_tex(output / "pilot_results.tex", fidelity, trials, summary,
              chosen, pictures)
