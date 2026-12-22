"""Draw vector plots of the design sweep and typeset tables directly from measured records."""

from pathlib import Path

from matplotlib.axes import Axes
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from watermarking.hosts import write_csv
from watermarking.host_plots import Row, save_figure
from watermarking.embedding import MARGINS_8
from watermarking.embedding_plots import GRID, GUIDE, INK, curve_style
from watermarking.channels import read_csv
from watermarking.designs import BASELINE_PERIOD, BER_LIMIT, BLUR_CHECKS, CAPACITY_LAYOUTS
from watermarking.designs import CAPACITY_LENGTHS, OFFSETS, OFFSET_BASELINE_CONFIG
from watermarking.designs import OFFSET_VALIDATION_BASELINE_CONFIG, OPERATING_CONFIG
from watermarking.designs import OPERATING_PAYLOAD, OPERATING_PERIOD, PILOT_PAYLOAD
from watermarking.designs import PRIMARY_KEY_DOMAIN, PROTECTION_BASELINE_CONFIG
from watermarking.designs import QUALITY_FLOOR, RECEIVER_BASELINE_CONFIG
from watermarking.designs import RECEIVER_VALIDATION_BASELINE_CONFIG, ROUTER_BASELINE_CONFIG
from watermarking.designs import ROUTER_VALIDATION_BASELINE_CONFIG, SLOT_BASELINE_CONFIG
from watermarking.designs import SLOT_VALIDATION_BASELINE_CONFIG, TAIL_BASELINE_CONFIG
from watermarking.designs import TAIL_VALIDATION_BASELINE_CONFIG, TARGET
from watermarking.designs import WEIGHT_BASELINE_CONFIG, WEIGHT_VALIDATION_BASELINE_CONFIG
from watermarking.designs import repeat_config, soft_config
from watermarking.analysis import Groups, PROTECTION_CONTROLS, SLOT_CONTROLS, select
from watermarking.watermark import psnr

GOLD, BROWN = "#E5A72B", "#936128"
STYLES = {
    "clean": ("Clean PNG", "#344854", "o", "-"),
    "noise_4": ("Noise, 4 gray levels", "#0A607B", "s", "--"),
    "jpeg_75": ("JPEG quality 75", "#BD5527", "^", "-."),
    "blur_0.75": ("Blur, 0.75 px", "#14806C", "D", "-"),
    "crop_origin_0.75": ("Crop (0, 0)", "#73568F", "+", ":"),
    "jpeg_35": ("JPEG quality 35", "#BD5527", "s", "-"),
    "crop_block_0.75": ("Crop (8, 8)", "#0A607B", "s", "-"),
    "crop_pixel_0.75": ("Crop (9, 9)", "#73568F", "D", "--"),
}
PANELS = (
    ("(a)  Target conditions", ("clean", *TARGET)),
    ("(b)  JPEG stress test", ("jpeg_35",)),
    ("(c)  Crop displacement", OFFSETS),
)


def panel_key(axis: Axes, title: str) -> None:
    """Align the condition labels alongside their curves and return None."""
    axis.legend(loc="center left", bbox_to_anchor=(1.04, .51),
                alignment="left", frameon=False, fontsize=8.25, title=title,
                title_fontproperties={"weight": "bold", "size": 9.7},
                borderaxespad=0, borderpad=0, handlelength=2.5,
                handletextpad=.67, labelspacing=.32)


@plt.rc_context()
def central_plot(path: Path, groups: Groups, chosen: Row) -> None:
    """Save the grouped measurements and chosen point to path. Return None.

    Use groups for the original curves and chosen for the protected design.
    """
    curve_style()
    plt.rcParams.update({"font.size": 8.5, "axes.labelsize": 9.15,
                         "axes.spines.top": False, "axes.spines.right": False})
    cells = [groups["held_out", soft_config(m)] for m in MARGINS_8]
    x = [float(c["clean"]["before_psnr_median_db"]) for c in cells]
    index = MARGINS_8.index(int(chosen["tau8"]))
    offset = groups["held_out", str(chosen["config_id"])]
    offset_psnr = float(offset["clean"]["before_psnr_median_db"])
    selection_style = {"color": BROWN, "ls": (0, (4.4, 2.5)), "lw": 1.04}
    floor_style = {"color": GUIDE, "ls": (0, (1.1, 2)), "lw": 1.05}
    star = {"marker": "*", "ms": 9.55, "ls": "none", "color": GOLD,
            "mec": INK, "mew": .66}
    width = 164 / 25.4
    fig, axes = plt.subplots(3, sharex=True,
                             figsize=(width, width * 4.46 / 7.1))
    fig.subplots_adjust(left=.104, right=.728, bottom=.112,
                        top=.822, hspace=.295)
    for axis, (title, attacks) in zip(axes, PANELS):
        axis.set_axisbelow(True)
        axis.set_facecolor("#FAFBFC")
        axis.grid(axis="y", lw=.55, color=GRID)
        axis.axvline(QUALITY_FLOOR, zorder=1, **floor_style)
        axis.axvline(x[index], zorder=1, **selection_style)
        for attack in attacks:
            label, color, marker, style = STYLES[attack]
            y = [100 * float(c[attack]["final_ber"]) for c in cells]
            axis.plot(x, y, color=color, marker=marker, ls=style, label=label,
                      mfc="white", ms=4.05, mew=1, lw=1.44, zorder=3)
            point = 100 * float(offset[attack]["final_ber"])
            axis.plot(offset_psnr, point, **star, zorder=5)
            if attack in OFFSETS:
                # The protected design has two distinct shifted-crop BERs.
                block = attack == OFFSETS[0]
                axis.annotate(label.removeprefix("Crop "),
                              xy=(offset_psnr, point),
                              xytext=(-6, 0) if block else (6, 8),
                              textcoords="offset points",
                              ha="right" if block else "left", va="center",
                              color=color, fontsize=7.95, fontweight="bold",
                              bbox={"fc": "white", "ec": "none", "pad": .42},
                              zorder=6)
        panel_key(axis, title)
    axes[0].set(ylim=(-.092, .72), yticks=[0, .2, .4, .6])
    axes[1].set(ylim=(-.76, 7.15), yticks=[0, 2, 4, 6])
    axes[2].set(ylim=(53, 54.73), yticks=[53, 53.5, 54, 54.5])
    for axis, digits in zip(axes, (1, 0, 1)):
        axis.yaxis.set_major_formatter(PercentFormatter(100, decimals=digits))
        axis.tick_params(axis="y", pad=2.5)
    axes[1].axhline(100 * BER_LIMIT, color=GUIDE, ls="--", lw=.82, zorder=1)
    axes[1].annotate(f"{BER_LIMIT:.0%} reference",
                     xy=(32.46, 100 * BER_LIMIT),
                     xytext=(0, 2.8), textcoords="offset points", fontsize=8,
                     color="#425F68")
    axes[2].set(xlim=(32.05, 46.52), xticks=range(34, 47, 2),
                xlabel="Median pre-attack PSNR (dB)")
    top = axes[0].secondary_xaxis("top")
    top.set_xticks(x, [str(t) for t in MARGINS_8])
    top.tick_params(labelsize=8.3, length=2.6)
    top.get_xticklabels()[index].set(weight="bold", color=BROWN)
    top.set_xlabel(r"Embedding margin  $\tau_8 = 255\tau$", labelpad=3)
    fig.text(.015, .468, "Mean decoded BER", rotation=90,
             ha="center", va="center", fontsize=9.15)
    handles = [
        Line2D([], [], label=f"{QUALITY_FLOOR:g} dB floor", **floor_style),
        Line2D([], [], label=rf"Standard  $\tau_8 = {chosen['tau8']}$",
               **selection_style),
        Line2D([], [], label=rf"Protected  $\tau_8 = {chosen['tau8']}$",
               **star),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=3,
               bbox_to_anchor=(.5, .995), borderaxespad=0, frameon=False,
               fontsize=8.55, handlelength=2.45, handletextpad=.55,
               columnspacing=2.9)
    save_figure(fig, path)


def capacity_panel(ax: Axes, groups: Groups, index: int) -> None:
    """Draw the JPEG 35 comparison from groups on ax and return None.

    Index 0 compares payloads at period 16. Index 1 fixes 256 bits.
    """
    # The P=16, 256-bit repetition baseline appears in both panels.
    curves = [(k, period, False) for k, period in CAPACITY_LAYOUTS]
    curves.append((OPERATING_PAYLOAD, OPERATING_PERIOD, True))
    colors = ("#485C68", "#14806C", "#BD5527", "#73568F", "#0A607B",
              "#BD5527", "#73568F")
    markers = ("o", "D", "^", "s", "o", "v", "s")
    styles = ("-", "--", "-", "-.", "-", "--", "-.")
    ax.set(xlim=(32, 47.05), ylim=(-.42, 7.56),
           xticks=[33, 35, 37, 39, 41, 43, 45, 47], yticks=[0, 2, 4, 6])
    ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.tick_params(labelsize=8.2, pad=2.65)
    titles = (f"(a)  Repetition, P = {BASELINE_PERIOD}",
              f"(b)  Fixed payload, {OPERATING_PAYLOAD} bits")
    ax.set_title(titles[index], loc="left", fontsize=10.25,
                 fontweight="bold", pad=6.6)
    ax.set_xlabel("Median pre-attack PSNR (dB)", labelpad=4)
    ax.set_axisbelow(True)
    ax.axhspan(0, 7.56, alpha=.02, color="#0A607B", zorder=0)
    ax.grid(axis="y", color=GRID, lw=.54)
    ax.spines[["top", "right"]].set_visible(False)
    ax.axvline(QUALITY_FLOOR, color=GUIDE, lw=1.05, ls=":", zorder=1)
    ax.axhline(100 * BER_LIMIT, color=GUIDE, lw=.9,
               ls=(0, (4.2, 2.6)), zorder=1)
    for (k, period, soft), color, marker, style in zip(
        curves, colors, markers, styles
    ):
        if index == 0 and period != BASELINE_PERIOD:
            continue
        if index == 1 and k != OPERATING_PAYLOAD:
            continue
        primary = k == OPERATING_PAYLOAD and period == BASELINE_PERIOD
        label = f"{k} bits"
        if index == 1:
            codec = "Soft Hamming" if soft else "Repeat"
            label = f"{codec}, P={period}"
        ids = [soft_config(t) if soft else repeat_config(k, period, t)
               for t in MARGINS_8]
        cells = [groups["held_out", cid]["jpeg_35"] for cid in ids]
        x = [float(c["before_psnr_median_db"]) for c in cells]
        y = [100 * float(c["final_ber"]) for c in cells]
        ax.plot(x, y, ls=style, color=color, marker=marker, label=label,
                markerfacecolor=color if primary else "white",
                markeredgecolor="white" if primary else color,
                markeredgewidth=.63 if primary else 1,
                linewidth=1.57 if primary else 1.25,
                markersize=4.4 if primary else 3.94, zorder=3)
    if index == 1:
        chosen = groups["held_out", OPERATING_CONFIG]["jpeg_35"]
        ax.scatter(float(chosen["before_psnr_median_db"]),
                   100 * float(chosen["final_ber"]), marker="*", color=GOLD,
                   s=104, edgecolor=INK, lw=.7, zorder=6, label="Protected")
    ax.legend(loc="upper left", frameon=False, fontsize=8.05,
              borderaxespad=.28, handlelength=1.83, handletextpad=.52,
              labelspacing=.36, borderpad=.15)


@plt.rc_context()
def capacity_plot(path: Path, groups: Groups) -> None:
    """Draw the two matched comparisons, save the figure and return None."""
    curve_style()
    width = 164 / 25.4
    fig, axes = plt.subplots(1, 2, figsize=(width, width * 2.25 / 7.1))
    fig.subplots_adjust(left=.076, bottom=.215, right=.984,
                        top=.872, wspace=.156)
    axes[0].set_ylabel("JPEG 35 BER")
    for i, ax in enumerate(axes):
        capacity_panel(ax, groups, i)
    save_figure(fig, path)


def percent(row: Row, field: str = "final_ber") -> str:
    """Return the row's selected fraction field as a three-decimal percent."""
    return f"{100 * float(row[field]):.3f}"


def table_row(values: list[str]) -> str:
    """Return a terminated LaTeX table row joining the supplied values."""
    return " & ".join(values) + r" \\"


def operating_row(label: str, row: Row) -> str:
    """Return a table line with the channel label and error counts in row."""
    return table_row(
        [
            label,
            f"{row['final_errors']:,}/{row['final_denominator']:,}",
            percent(row),
            percent(row, "final_ber_max_host"),
            f"{row['fully_correct_trials']}/{row['trials']}",
        ]
    )


def host_floor_summary(
    grid: list[Row], fidelity: list[Row], partition: str
) -> tuple[int, float, str]:
    """Return the feasible count, best minimum PSNR and its limiting host.

    Join the configuration grid to per-host fidelity within partition.
    """
    minima = []
    feasible = 0
    for point in grid:
        if point["partition"] != partition:
            continue
        minimum, image = min(
            (float(row["before_psnr_db"]), str(row["image_id"]))
            for row in fidelity
            if row["partition"] == partition
            and row["config_id"] == point["config_id"]
        )
        minima.append((minimum, image))
        if point["eligible"] and minimum >= QUALITY_FLOOR:
            feasible += 1
    best_minimum, limiting_host = max(minima)
    return feasible, best_minimum, limiting_host


def shrinkage_values(
    quality: list[Row], groups: Groups, trials: list[Row],
) -> dict[str, str]:
    """Return LaTeX values from quality, grouped BER and JPEG trial rows."""
    raw = {
        (r["image_id"], r["config_id"]): str(r["raw_errors"])
        for r in trials if r["attack_id"] == "jpeg_35"
    }
    indexed = {(r["image_id"], r["config_id"]): r for r in quality}
    final = [r for r in quality if r["config_id"] in PROTECTION_CONTROLS]
    scores = [float(r["before_psnr_db"]) for r in final]
    rmse = [float(r["before_rmse8"]) for r in final]
    values = {
        "ShrinkMaxRMSE": f"{max(rmse):.4f}",
        "ShrinkMinPSNR": f"{min(scores):.4f}",
    }
    for config, middle in PROTECTION_CONTROLS.items():
        control = SLOT_CONTROLS[middle]
        suffix = "One" if config == OPERATING_CONFIG else "Four"
        stress = groups["held_out", config]["jpeg_35"]
        values["ShrinkJpegMean" + suffix] = percent(stress)
        values["ShrinkJpegWorst" + suffix] = percent(
            stress, "final_ber_max_host"
        )
        dev = groups["development", config]["jpeg_35"]
        values["ShrinkDevBits" + suffix] = str(dev["final_errors"])
        for stem, cid in (("Shrink", config), ("ShrinkMiddle", middle),
                          ("ShrinkPrior", control)):
            development = groups["development", cid]["jpeg_35"]
            values[stem + "DevRaw" + suffix] = str(development["raw_errors"])
            cell = groups["held_out", cid]["jpeg_35"]
            values[stem + "Raw" + suffix] = str(cell["raw_errors"])
            values[stem + "Net" + suffix] = str(cell["final_errors"])
    rows = []
    protection = []
    bounds = []
    wrong = []
    changed = [r for r in final if float(r["shrink_alpha"]) < 1]
    changed.sort(key=lambda r: (str(r["image_id"]), int(r["key_domain"])))
    for point in changed:
        host = str(point["image_id"])
        config = str(point["config_id"])
        middle = PROTECTION_CONTROLS[config]
        control = SLOT_CONTROLS[middle]
        prior = indexed[host, control]
        prior_db = float(prior["before_psnr_db"])
        protection.append(table_row([
            host, str(point["key_domain"]), str(point["protected_slots"]),
            raw[host, control], raw[host, middle], raw[host, config],
        ]))
        bounds.append(psnr(float(point["zero_margin_mse8"]) / 255 ** 2))
        wrong.append(int(point["wrong_float_sign"]))
        rows.append(table_row([
            host, str(point["key_domain"]),
            f"{float(point['shrink_alpha']):.4f}",
            str(point["protected_slots"]),
            f"{float(point['before_rmse8']):.3f}",
            f"{prior_db:.3f}", f"{float(point['before_psnr_db']):.3f}",
            f"{float(prior['before_ssim']):.4f}",
            f"{float(point['before_ssim']):.4f}",
        ]))
    values["ShrinkRows"] = "\n".join(rows)
    values["ProtectionRows"] = "\n".join(protection)
    for prefix, extreme in (("Min", min), ("Max", max)):
        values["Shrink" + prefix + "Bound"] = (
            f"{extreme(bounds):.3f}" if bounds else "--"
        )
        values["Shrink" + prefix + "Wrong"] = (
            f"{extreme(wrong):,}" if wrong else "--"
        )
    return values


def render(
    output: Path, groups: Groups, grid: list[Row], chosen: Row,
    layout_baseline: Row, baseline: Row, codec_baseline: Row, validation: Row,
    trials: list[Row],
) -> None:
    """Write the figures and tables under output and return None.

    Read channel groups, selection grid and individual trials. Compare
    the chosen and validation keys with baseline, layout_baseline and
    codec_baseline to separate the period and coding changes.
    """
    config = str(chosen["config_id"])
    held = groups["held_out", config]
    baseline_config = str(baseline["config_id"])
    baseline_held = next(
        row for row in grid if row["partition"] == "held_out"
        and row["config_id"] == baseline_config
    )
    baseline_blur = groups["held_out", baseline_config]["blur_0.75"]
    layout_config = str(layout_baseline["config_id"])
    layout_held, = [r for r in grid if r["partition"] == "held_out"
                    and r["config_id"] == layout_config]
    layout_blur = groups["held_out", layout_config]["blur_0.75"]
    codec_config = str(codec_baseline["config_id"])
    codec_held, = [r for r in grid if r["partition"] == "held_out"
                   and r["config_id"] == codec_config]
    validation_config = str(validation["config_id"])
    validation_cell = groups["held_out", validation_config]
    chosen_blur = held["blur_0.75"]
    chosen_k = int(chosen["payload_bits"])
    primary = [r for r in grid if r["key_domain"] == PRIMARY_KEY_DOMAIN]
    dev = [r for r in primary if r["partition"] == "development"]
    original_dev = [r for r in dev if r["layout_period"] == BASELINE_PERIOD]
    selected_tau = int(chosen["tau8"])
    central_plot(output / "design_tradeoff.pdf", groups, chosen)
    capacity_plot(output / "design_capacity.pdf", groups)
    quality = read_csv(output / "design_fidelity.csv")
    h = [
        r
        for r in quality
        if r["partition"] == "held_out" and r["config_id"] == config
    ]
    calibration = read_csv(output / "design_band_calibration.csv")
    high = next(
        r
        for r in calibration
        if r["band"] == "high" and r["closest_on_grid"] == "True"
    )
    high_id = f"high_k128_repeat_t{high['tau8']}"
    high_q = float(
        groups["held_out", high_id]["clean"]["before_psnr_median_db"]
    )
    mid_q = float(
        groups["held_out", "k128_repeat_t2"]["clean"]["before_psnr_median_db"]
    )
    old_margin_cost = (
        float(baseline_held["median_psnr_db"])
        - float(layout_held["median_psnr_db"])
    )
    layout_cost = (
        float(layout_held["median_psnr_db"])
        - float(codec_held["median_psnr_db"])
    )
    low_votes = min(int(row["min_votes"]) for row in h)
    high_votes = max(int(row["max_votes"]) for row in h)
    trial_count = sum(row["trials"] for cell in groups.values()
                      for row in cell.values())
    values = {
        "K": str(chosen_k),
        "CodedBits": str(h[0]["coded_bits"]),
        "Period": str(chosen["layout_period"]),
        "Votes": str(low_votes) if low_votes == high_votes
        else f"{low_votes}--{high_votes}",
        "Bpp": f"{float(h[0]['net_bpp']):.7f}",
        "BitPerBlockDen": str(round(1 / float(h[0]["net_bits_per_block"]))),
        "TrialCount": f"{trial_count:,}",
        "Tau": str(selected_tau),
        "DevQuality": f"{float(chosen['median_psnr_db']):.2f}",
        "BaselineTau": str(baseline["tau8"]),
        "BaselineDevQuality": f"{float(baseline['median_psnr_db']):.2f}",
        "BaselineDevWorst": percent(baseline, "worst_target_ber"),
        "BaselineHoldQuality": f"{float(baseline_held['median_psnr_db']):.2f}",
        "BaselineHoldWorst": percent(baseline_held, "worst_target_ber"),
        "BaselineBlurErrors": f"{baseline_blur['final_errors']:,}",
        "LayoutBaselinePeriod": str(layout_baseline["layout_period"]),
        "LayoutBaselineTau": str(layout_baseline["tau8"]),
        "LayoutBaselineHoldQuality": f"{layout_held['median_psnr_db']:.2f}",
        "LayoutBaselineHoldWorst": percent(layout_held, "worst_target_ber"),
        "LayoutBaselineBlurErrors": f"{layout_blur['final_errors']:,}",
        "LayoutPSNRCost": f"{layout_cost:.2f}",
        "BelowFloor": str(sum(float(r["before_psnr_db"]) < QUALITY_FLOOR
                              for r in h)),
        "ValidationKeyDomain": str(validation["key_domain"]),
        "RevisedBlurErrors": f"{chosen_blur['final_errors']:,}",
        "BlurExact": str(chosen_blur["fully_correct_trials"]),
        "BlurWorst": percent(chosen_blur),
        "BlurWorstHost": percent(chosen_blur, "final_ber_max_host"),
        "BlurDecisions": f"{chosen_blur['final_denominator']:,}",
        "MarginPSNRCost": f"{old_margin_cost:.2f}",
        "HoldQuality": f"{float(held['clean']['before_psnr_median_db']):.2f}",
        "SSIM": f"{float(held['clean']['before_ssim_median']):.4f}",
        "MinimumQ": f"{min(float(r['before_psnr_db']) for r in h):.2f}",
        "Feasible": str(sum(bool(r["eligible"]) for r in dev)),
        "Tested": str(len(dev)),
        "OriginalTested": str(len(original_dev)),
        "OriginalFeasible": str(
            sum(bool(r["eligible"]) for r in original_dev)
        ),
        "ShiftFeasible": str(
            sum(bool(r["eligible_with_offsets"]) for r in dev)
        ),
        "DevWorst": f"{100 * float(chosen['worst_target_ber']):.3f}",
        "Area": percent(held["crop_origin_0.75"], "crop_actual_area_mean"),
        "DevBandGap": f"{abs(float(high['delta_db'])):.2f}",
        "HoldBandGap": f"{abs(high_q - mid_q):.2f}",
    }
    values.update(shrinkage_values(quality, groups, trials))
    for split, prefix in (("development", "Dev"), ("held_out", "Hold")):
        count, minimum, image = host_floor_summary(primary, quality, split)
        values[prefix + "EveryHostPass"] = str(count)
        values[prefix + "BestMinimum"] = f"{minimum:.2f}"
        values[prefix + "LimitingHost"] = image
    for prefix, ref_config in (
        ("CodecBaseline", codec_config),
        ("Validation", validation_config),
        ("OffsetBaseline", OFFSET_BASELINE_CONFIG),
        ("OffsetValidationBaseline", OFFSET_VALIDATION_BASELINE_CONFIG),
        ("ReceiverBaseline", RECEIVER_BASELINE_CONFIG),
        ("ReceiverValidationBaseline", RECEIVER_VALIDATION_BASELINE_CONFIG),
        ("WeightBaseline", WEIGHT_BASELINE_CONFIG),
        ("WeightValidationBaseline", WEIGHT_VALIDATION_BASELINE_CONFIG),
    ):
        row, = [r for r in grid if r["partition"] == "held_out"
                and r["config_id"] == ref_config]
        cell = groups["held_out", ref_config]
        target_hosts = [cell[channel] for channel in TARGET]
        host_worst = max(target_hosts, key=lambda r: r["final_ber_max_host"])
        values[prefix + "HoldQuality"] = f"{row['median_psnr_db']:.2f}"
        values[prefix + "HoldWorst"] = percent(row, "worst_target_ber")
        values[prefix + "HoldSSIM"] = f"{row['median_ssim']:.4f}"
        values[prefix + "HostWorst"] = percent(
            host_worst, "final_ber_max_host"
        )
        values[prefix + "HostWorstId"] = str(host_worst["max_ber_host_id"])
        blur = cell["blur_0.75"]
        values[prefix + "BlurErrors"] = f"{blur['final_errors']:,}"
        values[prefix + "BlurExact"] = str(blur["fully_correct_trials"])
        values[prefix + "BlurWorst"] = percent(blur)
        values[prefix + "BlurWorstHost"] = percent(blur, "final_ber_max_host")
        psnr = [
            float(f["before_psnr_db"]) for f in quality
            if f["partition"] == "held_out"
            and f["config_id"] == row["config_id"]
        ]
        values[prefix + "MinimumQ"] = f"{min(psnr):.2f}"
        values[prefix + "BelowFloor"] = str(
            sum(q < QUALITY_FLOOR for q in psnr)
        )
        values[prefix + "JpegBER"] = percent(cell["jpeg_75"])
        values[prefix + "JpegExact"] = str(
            cell["jpeg_75"]["fully_correct_trials"]
        )
    blur_rows = []
    for key, previous, current in (
        (chosen["key_domain"], WEIGHT_BASELINE_CONFIG, ROUTER_BASELINE_CONFIG),
        (validation["key_domain"], WEIGHT_VALIDATION_BASELINE_CONFIG,
         ROUTER_VALIDATION_BASELINE_CONFIG),
    ):
        for attack in BLUR_CHECKS:
            old = groups["held_out", previous][attack]
            new = groups["held_out", current][attack]
            blur_rows.append(table_row([
                str(key), f"{float(old['level']):.2f}",
                percent(old, "final_ber_max_host"),
                percent(new, "final_ber_max_host"),
                f"{old['fully_correct_trials']}/{old['trials']}",
                f"{new['fully_correct_trials']}/{new['trials']}",
            ]))
    values["EdgeBlurRows"] = "\n".join(blur_rows)
    router_rows, tail_rows = [], []
    for suffix, key, boost_id, edge_id, routed_id, latest_id in (
        ("One", chosen["key_domain"], WEIGHT_BASELINE_CONFIG,
         ROUTER_BASELINE_CONFIG, TAIL_BASELINE_CONFIG, SLOT_BASELINE_CONFIG),
        ("Four", validation["key_domain"], WEIGHT_VALIDATION_BASELINE_CONFIG,
         ROUTER_VALIDATION_BASELINE_CONFIG,
         TAIL_VALIDATION_BASELINE_CONFIG, SLOT_VALIDATION_BASELINE_CONFIG),
    ):
        boost, edge, routed, latest = (
            groups["held_out", cid]["jpeg_35"]
            for cid in (boost_id, edge_id, routed_id, latest_id)
        )
        router_rows.append(table_row([
            str(key), percent(edge), percent(latest),
            percent(edge, "final_ber_max_host"),
            percent(latest, "final_ber_max_host"),
            f"{edge['fully_correct_trials']}/{edge['trials']}",
            f"{latest['fully_correct_trials']}/{latest['trials']}",
        ]))
        tail_rows.append(table_row([
            str(key), percent(routed), percent(latest),
            percent(routed, "final_ber_max_host"),
            percent(latest, "final_ber_max_host"),
            f"{routed['fully_correct_trials']}/{routed['trials']}",
            f"{latest['fully_correct_trials']}/{latest['trials']}",
        ]))
        values["TailDevPriorBits" + suffix] = str(
            groups["development", routed_id]["jpeg_35"]["final_errors"]
        )
        values["TailDevBits" + suffix] = str(
            groups["development", latest_id]["jpeg_35"]["final_errors"]
        )
        values["BoostJpegMean" + suffix] = percent(boost)
        values["BoostJpegWorst" + suffix] = percent(
            boost, "final_ber_max_host"
        )
    values["RouterRows"] = "\n".join(router_rows)
    values["TailRows"] = "\n".join(tail_rows)
    worst = max(TARGET, key=lambda name: float(held[name]["final_ber"]))
    worst_host = max(TARGET, key=lambda name: held[name]["final_ber_max_host"])
    values.update({
        "HoldWorst": percent(held[worst]),
        "HostWorst": percent(held[worst_host], "final_ber_max_host"),
        "HostWorstId": str(held[worst_host]["max_ber_host_id"]),
        "ShiftBER": percent(held[OFFSETS[0]]),
        "CropBER": percent(held["crop_origin_0.75"]),
        "CropExact": str(held["crop_origin_0.75"]["fully_correct_trials"]),
        "ShiftExact": str(held[OFFSETS[0]]["fully_correct_trials"]),
        "NoiseDen": f"{held['noise_4']['final_denominator']:,}",
        "NoiseErr": str(held["noise_4"]["final_errors"]),
        "NoisePct": f"{100 * float(held['noise_4']['final_ber']):.5f}",
    })
    hamming_stress = groups["held_out", "k128_hamming74_t2"]["jpeg_35"]
    values["HammingStressRaw"] = percent(hamming_stress, "raw_ber")
    values["HammingStressNet"] = percent(hamming_stress)
    values["RepeatStressNet"] = percent(
        groups["held_out", "k128_repeat_t2"]["jpeg_35"]
    )
    for k, tag in ((128, "Pilot"), (192, "Extended"), (256, "Limit")):
        cell = groups["held_out", f"k{k}_repeat_t2"]
        values[f"Fixed{tag}Stress"] = percent(cell["jpeg_35"])
    for k, tag in ((192, "Extended"), (256, "Limit")):
        stronger = next(
            row for row in grid if row["partition"] == "held_out"
            and row["config_id"] == f"k{k}_repeat_t4"
        )
        values[f"Strong{tag}Quality"] = f"{stronger['median_psnr_db']:.2f}"
        values[f"Strong{tag}BER"] = percent(stronger, "worst_target_ber")
    stress_2, stress_8, stress_24 = (
        groups["held_out", f"k128_repeat_t{margin}"]["jpeg_35"]
        for margin in (2, 8, 24)
    )
    quality_cost = (
        float(stress_2["before_psnr_median_db"])
        - float(stress_8["before_psnr_median_db"])
    )
    strong_quality = float(stress_24["before_psnr_median_db"])
    values.update({
        "StressTwoBER": percent(stress_2),
        "StressEightBER": percent(stress_8),
        "StressQualityCost": f"{quality_cost:.2f}",
        "StressStrongErrors": str(stress_24["final_errors"]),
        "StressStrongTotal": f"{stress_24['final_denominator']:,}",
        "StressStrongQuality": f"{strong_quality:.2f}",
    })
    margin_rows = []
    for t in (0, 1, 2):
        cid = f"k{PILOT_PAYLOAD}_repeat_t{t}"
        cells = [groups[split, cid] for split in ("development", "held_out")]
        row = [str(t)]
        for cell in cells:
            worst_ber = max(cell[a]["final_ber"] for a in TARGET)
            row.extend([f"{cell['clean']['before_psnr_median_db']:.2f}",
                        f"{100 * worst_ber:.3f}"])
        row.append(percent(cells[1]["jpeg_35"]))
        margin_rows.append(table_row(row))
    values["MarginRows"] = "\n".join(margin_rows)
    op_rows = []
    names = (
        "Clean PNG",
        "Noise, 4 gray levels",
        "JPEG 75",
        "Blur, 0.75 px",
        "Crop $(0,0)$",
        "Crop $(8,8)$",
        "Crop $(9,9)$",
        "JPEG 35",
    )
    for attack, label in zip(("clean", *TARGET, *OFFSETS, "jpeg_35"), names):
        if attack == OFFSETS[0]:
            op_rows.append(r"\midrule")
        op_rows.append(operating_row(label, held[attack]))
    values["OperatingRows"] = "\n".join(op_rows)
    values["ValidationRows"] = "\n".join(
        operating_row(label, validation_cell[attack])
        for attack, label in zip(TARGET, names[1:])
    )
    cap_rows, capacity = [], []
    choices = [
        select([row for row in original_dev if row["payload_bits"] == k])
        for k in CAPACITY_LENGTHS
    ]
    comparisons = [(point, "development_pick") for point in choices]
    if not any(point is layout_baseline for point in choices):
        comparisons.append((layout_baseline, "layout_baseline"))
    comparisons.append((codec_baseline, "codec_baseline"))
    offset_baseline, = [r for r in dev
                        if r["config_id"] == OFFSET_BASELINE_CONFIG]
    comparisons.append((offset_baseline, "offset_baseline"))
    receiver_baseline, = [r for r in dev
                          if r["config_id"] == RECEIVER_BASELINE_CONFIG]
    comparisons.append((receiver_baseline, "receiver_baseline"))
    weighted_control, = [r for r in dev
                         if r["config_id"] == WEIGHT_BASELINE_CONFIG]
    comparisons.append((weighted_control, "weight_baseline"))
    routing_control, = [r for r in dev
                        if r["config_id"] == ROUTER_BASELINE_CONFIG]
    comparisons.append((routing_control, "router_baseline"))
    tail_control, = [r for r in dev if r["config_id"] == TAIL_BASELINE_CONFIG]
    comparisons.append((tail_control, "tail_baseline"))
    slot_control, = [r for r in dev if r["config_id"] == SLOT_BASELINE_CONFIG]
    comparisons.append((slot_control, "slot_baseline"))
    protection_control, = [
        r for r in dev if r["config_id"] == PROTECTION_BASELINE_CONFIG
    ]
    comparisons.append((protection_control, "protection_baseline"))
    comparisons.append((chosen, "revised"))
    for point, role in comparisons:
        k = int(point["payload_bits"])
        cid = str(point["config_id"])
        hold = next(
            r
            for r in grid
            if r["partition"] == "held_out" and r["config_id"] == cid
        )
        record = groups["held_out", cid]
        matching = [
            row for row in quality
            if row["partition"] == "held_out" and row["config_id"] == cid
        ]
        min_votes = min(int(row["min_votes"]) for row in matching)
        max_votes = max(int(row["max_votes"]) for row in matching)
        votes = (str(min_votes) if min_votes == max_votes
                 else f"{min_votes}--{max_votes}")
        capacity.append(
            {
                **point,
                "min_votes": min_votes,
                "max_votes": max_votes,
                "held_median_psnr": hold["median_psnr_db"],
                "held_worst_target_ber": hold["worst_target_ber"],
                "held_jpeg35_final_ber": record["jpeg_35"]["final_ber"],
                "held_all_targets_pass": hold["eligible"],
                "comparison_role": role,
            }
        )
        name = {
            "revised": f"{k} (protected)",
            "protection_baseline": f"{k} (shrink)",
            "slot_baseline": f"{k} (corrected)",
            "tail_baseline": f"{k} (routed)",
            "router_baseline": f"{k} (weighted)",
            "weight_baseline": f"{k} (boost)",
            "receiver_baseline": f"{k} (offset)",
            "offset_baseline": f"{k} (soft)",
        }.get(role, str(k))
        cap_rows.append(
            table_row(
                [
                    name,
                    str(point["layout_period"]),
                    votes,
                    str(point["tau8"]),
                    f"{float(point['median_psnr_db']):.2f}",
                    f"{float(hold['median_psnr_db']):.2f}",
                    percent(hold, "worst_target_ber"),
                    percent(record["jpeg_35"]),
                    "Yes" if hold["eligible"] else "No",
                ]
            )
        )
    write_csv(output / "design_capacity.csv", capacity)
    values["CapacityRows"] = "\n".join(cap_rows)
    bands = [
        ("Low, repeat", "low_k128_repeat_t2"),
        ("Mid, repeat", "k128_repeat_t2"),
        ("High, repeat", "high_k128_repeat_t2"),
    ]
    if high_id != bands[-1][1]:
        bands.append(("High, calibrated", high_id))
    bands.append(("Mid, Hamming", "k128_hamming74_t2"))
    design_rows = []
    for name, cid in bands:
        cell = groups["held_out", cid]
        clean = cell["clean"]
        design_rows.append(
            table_row(
                [
                    name,
                    str(clean["tau8"]),
                    f"{float(clean['before_psnr_median_db']):.2f}",
                    percent(cell["jpeg_75"]),
                    percent(cell["blur_0.75"]),
                    percent(cell["jpeg_35"], "raw_ber"),
                    percent(cell["jpeg_35"]),
                ]
            )
        )
    values["DesignRows"] = "\n".join(design_rows)
    tex = "\n".join(
        r"\newcommand{\Design" + key + "}{" + value + "}"
        for key, value in values.items()
    )
    (output / "design_results.tex").write_text(tex + "\n", encoding="utf-8")
