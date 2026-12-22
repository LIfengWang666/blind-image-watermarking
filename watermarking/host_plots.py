"""Draw publication figures and export LaTeX values from transform measurements."""

from dataclasses import dataclass
from pathlib import Path

from matplotlib import patheffects
from matplotlib.axes import Axes
from matplotlib.colors import LogNorm
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator, PercentFormatter
import numpy as np

from watermarking.transforms import RealArray

Row = dict[str, str | int | float | bool]
Budget = dict[tuple[str, int, int], tuple[int, float]]
NAMES = ("low", "mid", "high")
COLORS = ("#225D80", "#B65323", "#147F71")
MARKERS = ("s", "o", "D")
INK, GRID, EDGE, PAPER = "#192B34", "#D8E2E5", "#6A8590", "#FFFFFF"


@dataclass(frozen=True)
class Example:
    """Store an illustrative block with its origin and DCT coefficients."""

    image_id: str
    row: int
    col: int
    block: RealArray
    coefficients: RealArray


def save_figure(figure: plt.Figure, target: Path) -> None:
    """Save the figure at the target PDF, close it and return None."""
    figure.savefig(target, metadata={"CreationDate": None, "ModDate": None})
    plt.close(figure)


def draw_compaction(path: Path, rows: list[Row], points: Budget) -> None:
    """Write AC energy curves and DCT bars to path and return None.

    The rows provide image quartiles and curves. The points give the
    integer budgets and host medians used in the block-size comparison.
    """
    # Visual references: Vivid basic.line and basic.grouped_bar.
    colors = {
        "DCT": "#0A607B", "DFT": "#BD5527", "ink": "#192B34",
        "guide": "#6A8590", "grid": "#D8E2E5", "wash": "#E8F3F5",
        "bar": "#71B2BF", "shade": "#EDF2F3", "paper": "#FFFFFF",
    }
    plt.rcParams.update({
        "font.family": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": 8.7, "text.color": colors["ink"],
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.labelcolor": colors["ink"], "axes.edgecolor": colors["guide"],
        "axes.linewidth": .65, "axes.labelsize": 9.2,
        "xtick.color": colors["ink"], "ytick.color": colors["ink"],
        "xtick.major.width": .6, "ytick.major.width": .6,
        "xtick.major.size": 2.6, "ytick.major.size": 2.6,
        "pdf.fonttype": 42, "savefig.facecolor": colors["paper"],
    })
    width = 164 / 25.4
    figure, (left, right) = plt.subplots(
        1, 2, figsize=(width, width * 2.95 / 7.5),
        gridspec_kw={"width_ratios": (1.23, 1), "wspace": .215},
    )
    figure.subplots_adjust(left=.097, bottom=.183, right=.99, top=.797)
    for axis, title in ((left, "(a)  DCT and DFT, 8 × 8 blocks"),
                        (right, "(b)  DCT by block size")):
        axis.set_title(title, loc="left", fontsize=10.25, pad=19,
                       fontweight="bold")
        axis.set_ylim(0, 1.105)
        axis.set_yticks(np.arange(0, 1.01, .2))
        axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        axis.grid(axis="y", lw=.55, color=colors["grid"])
        axis.set_axisbelow(True)
    left.text(0, 1.048, "Median and interquartile range, 24 images",
              transform=left.transAxes, fontsize=8.4)
    for transform, style in (("DCT", "-"), ("DFT", "--")):
        color = colors[transform]
        sample = [r for r in rows
                  if r["transform"] == transform and r["size"] == 8]
        budgets = sorted({int(row["k"]) for row in sample})
        curves = np.array([[
            float(row["retained_fraction"]) for row in sample if row["k"] == k
        ] for k in budgets])
        x = np.asarray(budgets) / int(sample[0]["ac_count"])
        q1, middle, q3 = np.percentile(curves, [25, 50, 75], axis=1)
        left.fill_between(x, q1, q3, color=color, alpha=.17, linewidth=0)
        left.plot(x, middle, color=color, ls=style,
                  lw=1.68 if transform == "DCT" else 1.34, label=transform)
    left.set(xlim=(0, .5), xlabel=r"Real AC budget, $k/63$",
             ylabel="Retained AC energy")
    left.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    left.legend(loc="lower right", fontsize=7.7, handlelength=2.1,
                handletextpad=.62, labelspacing=.35, borderaxespad=.45,
                facecolor=colors["paper"], edgecolor="none", framealpha=1)
    x = np.arange(3)
    for index, part in enumerate((10, 25)):
        values = [points["DCT", size, part][1] for size in (4, 8, 16)]
        limits = np.array([
            np.percentile([float(r["retained_fraction"]) for r in rows
                           if r["transform"] == "DCT" and r["size"] == size
                           and r["k"] == points["DCT", size, part][0]],
                          [25, 75])
            for size in (4, 8, 16)
        ])
        mid = x + .409 * (index - .5)
        right.bar(mid + .022, values, width=.367, color=colors["shade"])
        bars = right.bar(mid, values, width=.367,
                         label=f"{part}% budget", edgecolor=colors["DCT"],
                         color=colors["wash" if index == 0 else "bar"],
                         linewidth=.9, zorder=2)
        right.errorbar(mid, values, yerr=np.abs(limits.T - values), fmt="none",
                       ecolor=colors["ink"], capsize=2, capthick=.78,
                       elinewidth=.78, zorder=4)
        for rect, value, (_, upper) in zip(bars, values, limits):
            right.text(rect.get_x() + rect.get_width() / 2, upper + .032,
                       f"{value:.1%}", ha="center", va="bottom", fontsize=8,
                       bbox={"fc": colors["paper"], "ec": "none", "pad": .2})
    right.set(xlim=(-.52, 2.52), xticks=x, xlabel="DCT block size",
              xticklabels=["4 × 4", "8 × 8", "16 × 16"])
    right.legend(loc="lower left", bbox_to_anchor=(0, 1.018),
                 ncol=2, fontsize=8.35, frameon=False, borderaxespad=0,
                 borderpad=0, handlelength=1.4, handletextpad=.5,
                 columnspacing=1.55)
    save_figure(figure, path)


def draw_examples(path: Path, examples: tuple[Example, Example]) -> None:
    """Plot the two block examples and spectra at path and return None."""
    figure, axes = plt.subplots(2, 2, figsize=(4.50, 3.56),
                                layout="constrained")
    ceiling = max(float(np.log1p(np.abs(e.coefficients.ravel()[1:])).max())
                  for e in examples) or 1
    for rank, ax, example in zip((10, 90), axes, examples):
        ax[0].imshow(example.block, cmap="gray", vmin=0, vmax=1,
                     interpolation="nearest")
        ax[0].set(title=f"P{rank} · ({example.row}, {example.col})",
                  ylabel="Pixel row", xlabel="Pixel column")
        magnitude = np.log1p(np.abs(example.coefficients))
        magnitude[0, 0] = np.nan
        spectrum = ax[1].imshow(magnitude,
                                vmin=0, vmax=ceiling, cmap="magma",
                                interpolation="nearest")
        ax[1].plot([-.4, .4], [.4, -.4], color="#70777d", lw=.75,
                   solid_capstyle="butt")
        ax[1].set(title="AC spectrum", ylabel="Frequency u",
                  xlabel="Frequency v")
        for axis in ax:
            axis.set(xticks=[0, 2, 4, 6], yticks=[0, 2, 4, 6])
    figure.colorbar(spectrum, ax=axes[:, 1], pad=.055, aspect=28, shrink=.92,
                    label=r"$\log(1+|T|)$")
    save_figure(figure, path)


def offsets(heights: RealArray, gap: float) -> RealArray:
    """Return centred x offsets for sorted point heights at minimum gap.

    Both inputs are in display points. Move each symbol sideways only as
    far as needed to clear earlier neighbours. Keep every measured height.
    """
    x = np.zeros(len(heights))
    for j, y in enumerate(heights):
        near = y - heights[:j] < gap
        earlier = x[:j][near]
        dy = y - heights[:j][near]
        dx = np.sqrt(gap**2 - dy**2)
        candidates = np.r_[0., earlier + dx, earlier - dx]
        for place in candidates[np.argsort(abs(candidates), kind="stable")]:
            if np.all((place - earlier)**2 + dy**2 >= gap**2 - 1e-8):
                x[j] = place
                break
    return x - (x.max() + x.min()) / 2


def share_group(axis: Axes, values: RealArray, index: int) -> None:
    """Plot image values and a box for band index on axis. Return None."""
    # Vivid basic.raincloud, with quartiles and individual host values.
    color = COLORS[index]
    low, q1, centre, q3, high = np.percentile(values, [0, 25, 50, 75, 100])
    # Log scaling affects display positions only. All quantiles above are
    # calculated on the original percentages for consistency with the band summaries.
    display = axis.transData.transform(np.c_[np.zeros(len(values)), values])
    to_points = 72 / axis.figure.dpi
    y = display[:, 1] * to_points
    scale = axis.bbox.width * to_points / np.ptp(axis.get_xlim())
    swarm = offsets(y, (3.65, 3.8, 3.95)[index]) / scale
    axis.scatter(index - .154 + swarm, values, marker=MARKERS[index],
                 s=(7.2, 10.6, 6.8)[index], c=color, alpha=.84,
                 linewidths=.24, edgecolors=PAPER, zorder=4)
    at = index + .278
    axis.vlines([at, at], [low, q3], [q1, high], color=color,
                linewidth=.98, zorder=2)
    axis.hlines([low, high], at - .065, at + .065, color=color,
                linewidth=.98, zorder=3)
    axis.bar(at, q3 - q1, bottom=q1, width=.197, align="center",
             facecolor=color + "40", edgecolor=color, linewidth=1.07,
             zorder=3)
    axis.hlines(centre, at - .112, at + .112, color=INK, linewidth=1.56,
                zorder=5)


def distribution_key(figure: plt.Figure) -> None:
    """Draw the shared observation and quartile key in figure. Return None."""
    key = figure.add_axes((.335, .015, .662, .126))
    key.set(xlim=(0, 391), ylim=(0, 28))
    key.set_axis_off()
    key.plot([0, 391], [26, 26], color=GRID, lw=.75)
    for x, color, marker in zip((7, 14, 21), COLORS, MARKERS):
        key.scatter(x, 12, color=color, marker=marker, s=14, linewidths=0)
    key.bar(134, 10, bottom=7, width=10, edgecolor=EDGE,
            facecolor=EDGE + "40", linewidth=.98)
    key.hlines(12, 240, 254, color=INK, linewidth=1.56)
    key.vlines(334, 5, 19, color=EDGE, linewidth=1)
    key.hlines([5, 19], 330, 338, color=EDGE, linewidth=1)
    for x, label in ((29, "One image"), (146, "Middle 50%"),
                     (260, "Median"), (345, "Range")):
        key.text(x, 12, label, va="center", fontsize=10, color=INK)


def draw_bands(path: Path, frequencies: list[Row], bands: list[Row]) -> None:
    """Plot frequencies and band shares at path. Return None."""
    figure = plt.figure(figsize=(8.25, 3.12))
    # Fix the heatmap and colour scale beside the two distributions.
    heat_ax = figure.add_axes((.05783693919, .32023976674,
                               .22811106700, .60317830217))
    colour_ax = figure.add_axes((.05879378113, .14181741838,
                                 .22619738312, .01993726935))
    whole = figure.add_axes((.382, .240, .271, .68341806891))
    pair = figure.add_axes((.725, .240, .271, .68341806891))
    heat = np.zeros((8, 8))
    for u, v in np.ndindex(8, 8):
        values = [float(r["fraction"]) for r in frequencies
                  if r["u"] == u and r["v"] == v and r["fraction"] != ""]
        if values:
            heat[u, v] = 100 * np.mean(values)
    heat[0, 0] = np.nan
    positive = heat[np.isfinite(heat) & (heat > 0)]
    low = max(1e-5, float(positive.min()))
    high = max(2 * low, float(positive.max()))
    picture = heat_ax.imshow(np.ma.masked_invalid(np.maximum(heat, low)),
                             cmap="cividis", norm=LogNorm(low, high),
                             interpolation="nearest")
    heat_ax.text(0, 0, "DC", ha="center", va="center", fontsize=6.5)
    index = np.arange(8)
    heat_ax.contour(index, index, np.hypot(index[:, None], index),
                    levels=(2, 5), colors="#f1f5f9", linewidths=.75,
                    linestyles="dashed")
    figure.colorbar(picture, cax=colour_ax, orientation="horizontal",
                    label="Mean share of AC energy (%)")
    heat_ax.set(title="(a) DCT energy and pairs", xlabel="Frequency v",
                ylabel="Frequency u", xticks=range(8), yticks=range(8))
    for i, name in enumerate(NAMES):
        picked = [row for row in bands if row["band"] == name]
        row = picked[0]
        pair_markers = heat_ax.scatter(
            [row["pair_v_a"], row["pair_v_b"]],
            [row["pair_u_a"], row["pair_u_b"]],
            marker=MARKERS[i], s=28, facecolors="none",
            edgecolors="white", linewidths=1.1)
        pair_markers.set_path_effects([
            patheffects.withStroke(linewidth=2.5, foreground="#243440")
        ])
    # A zero pair share needs a linear region near the origin.
    zero = any(r["pair_fraction"] != "" and float(r["pair_fraction"]) == 0
               for r in bands)
    scale = "symlog" if zero else "log scale"
    title_c = f"(c) Pair share ({scale})"
    for axis, title in ((whole, "(b) Whole-band share"), (pair, title_c)):
        axis.set(xlim=(-.53, 2.53), xticks=range(3),
                 xticklabels=[s.title() for s in NAMES])
        axis.set_title(title)
        axis.set_axisbelow(True)
        axis.grid(axis="y", linewidth=.66, color=GRID)
        axis.tick_params(axis="both", labelsize=10, colors=INK,
                         width=.65, length=2.8, pad=3.3)
        for side in ("left", "bottom"):
            axis.spines[side].set(color=EDGE, linewidth=.76)
    peak = max(float(r["band_fraction"]) for r in bands
               if r["band_fraction"] != "")
    top = 80 if peak < .79 else 100
    whole.set(ylim=(0, top), yticks=range(0, top + 1, 20))
    whole.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    smallest = min(100 * float(r["pair_fraction"]) for r in bands
                   if r["pair_fraction"] != "")
    if zero:
        pair.set_yscale("symlog", linthresh=.01, linscale=.55)
        pair.set(ylim=(0, 100), yticks=[0, .01, .1, 1, 10, 100],
                 yticklabels=["0%", "0.01%", "0.1%", "1%", "10%", "100%"])
    else:
        pair.set_yscale("log")
        pair.set(ylim=(min(.062, .8 * smallest), 100),
                 yticks=[.1, 1, 10, 100],
                 yticklabels=["0.1%", "1%", "10%", "100%"])
    pair.yaxis.set_minor_locator(NullLocator())
    for axis, field in ((whole, "band_fraction"), (pair, "pair_fraction")):
        for i, name in enumerate(NAMES):
            values = np.sort([100 * float(r[field]) for r in bands
                              if r["band"] == name and r[field] != ""])
            share_group(axis, values, i)
    distribution_key(figure)
    save_figure(figure, path)


def score_at_budgets(compaction: list[Row]) -> Budget:
    """Return 10% and 25% coefficient counts and medians from energy rows."""
    result: Budget = {}
    for transform in ("DCT", "DFT"):
        for size in (4, 8, 16):
            samples = [r for r in compaction
                       if r["transform"] == transform and r["size"] == size]
            for part in (10, 25):
                k = ((size**2 - 1) * part + 50) // 100
                values = [float(r["retained_fraction"]) for r in samples
                          if r["k"] == k]
                result[transform, size, part] = (k, float(np.median(values)))
    return result


def pct(value: float) -> str:
    """Return the fractional value as a LaTeX percent with one decimal."""
    return f"{100 * value:.1f}" + r"\%"


def sci(value: float) -> str:
    """Return the residual value in LaTeX scientific notation."""
    if value == 0:
        return "0"
    mantissa, exponent = f"{value:.2e}".split("e")
    return rf"{mantissa}\times 10^{{{int(exponent)}}}"


def write_tex(path: Path, source: str, hosts: list[Row], bands: list[Row],
              compaction: list[Row], points: Budget,
              examples: tuple[Example, Example]) -> None:
    """Write source-specific host, band and energy tables and return None.

    The path names the TeX output. Compaction rows and budget points
    summarize retained energy. The two example blocks identify the
    illustrated positions.
    """
    chosen = [r for r in hosts if r["block_size"] == 8]
    valid = [r for r in compaction
             if r["size"] == 8 and r["transform"] == "DCT" and r["k"] == 0]
    dimensions = sorted({(int(r["height"]), int(r["width"])) for r in chosen})
    baseline = chosen[0]
    k_at_ten = points["DCT", 8, 10][0]
    matched = {(r["image_id"], r["transform"]): float(r["retained_fraction"])
               for r in compaction if r["size"] == 8 and r["k"] == k_at_ten}
    differences = [matched[img["image_id"], "DCT"]
                   - matched[img["image_id"], "DFT"] for img in valid]
    numbers = {
        "TransformCount": str(len(chosen)),
        "TransformValidCount": str(len(valid)),
        "TransformDims": ", ".join(rf"\({h}\times{w}\)" for h, w in dimensions),
        "TransformMinimum": str(min(int(r["gray_min"]) for r in chosen)),
        "TransformMaximum": str(max(int(r["gray_max"]) for r in chosen)),
        "TransformGrayMean": f"{float(baseline['gray_mean']):.2f}",
        "TransformNormalizedMean": f"{float(baseline['normalized_mean']):.4f}",
        "TransformCoverage": pct(min(float(r["coverage"]) for r in chosen)),
        "TransformExample": examples[0].image_id.replace("_", r"\_"),
        "TransformLowStd": f"{examples[0].block.std():.4f}",
        "TransformHighStd": f"{examples[1].block.std():.4f}",
        "TransformDCTTen": pct(points["DCT", 8, 10][1]),
        "TransformDFTTen": pct(points["DFT", 8, 10][1]),
        "TransformDCTWins": str(sum(value > 0.0 for value in differences)),
        "TransformMedianDifference": f"{100 * np.median(differences):.2f}",
        "TransformKTen": str(points["DCT", 8, 10][0]),
        "TransformDCTQuarter": pct(points["DCT", 8, 25][1]),
        "TransformDFTQuarter": pct(points["DFT", 8, 25][1]),
        "TransformKQuarter": str(points["DCT", 8, 25][0]),
    }
    for macro, field in (("TransformResidual", "roundtrip_max_abs"),
                         ("TransformDCResidual", "dc_shift_max_error"),
                         ("TransformACResidual", "ac_shift_max_abs")):
        numbers[macro] = sci(max(float(r[field]) for r in chosen))
    size_rows = []
    for size in (4, 8, 16):
        subset = [r for r in hosts if r["block_size"] == size]
        blocks = [int(r["blocks"]) for r in subset]
        block_range = str(min(blocks))
        if min(blocks) != max(blocks):
            block_range += f"--{max(blocks)}"
        k1, e1 = points["DCT", size, 10]
        k2, e2 = points["DCT", size, 25]
        k3 = (size**2 - 1) // 3
        exact_third = [
            float(r["retained_fraction"]) for r in compaction
            if r["size"] == size and r["transform"] == "DCT" and r["k"] == k3
        ]
        e3 = float(np.median(exact_third))
        size_rows.append(" & ".join([
            str(size), block_range,
            pct(float(np.median([float(r["coverage"]) for r in subset]))),
            f"{k1} ({pct(e1)})", f"{k2} ({pct(e2)})",
            f"{k3} ({pct(e3)})",
        ]) + r"\\")
    band_rows = []
    for name in NAMES:
        subset = [r for r in bands if r["band"] == name]
        sample = [r for r in subset if r["band_fraction"] != ""]
        fields = ("band_fraction", "pair_fraction", "mean_per_mode")
        amounts = {field: float(np.median([float(r[field]) for r in sample]))
                   for field in fields}
        proxy = float(np.median([float(r["near_zero_proxy"]) for r in subset]))
        r = sample[0]
        band = name.title()
        first = f"({r['pair_u_a']},{r['pair_v_a']})"
        second = f"({r['pair_u_b']},{r['pair_v_b']})"
        pair = rf"\({first},{second}\)"
        pair_share = f"{100 * amounts['pair_fraction']:.3g}" + r"\%"
        # Avoid rounding the high pair's near-zero fraction to 100%.
        proxy_text = pct(proxy)
        if name == "high":
            proxy_text = f"{100 * proxy:.3f}" + r"\%"
        band_rows.append(" & ".join([
            band, str(r["mode_count"]), pct(amounts["band_fraction"]),
            f"{100 * amounts['mean_per_mode']:.3g}" + r"\%", pair,
            pair_share, f"{r['q8_a']}, {r['q8_b']}", proxy_text,
        ]) + r"\\")
        for partition, tag in (("development", "Dev"), ("held_out", "Hold")):
            pairs = [float(row["pair_fraction"]) for row in sample
                     if row["partition"] == partition]
            if pairs:
                numbers[f"Transform{tag}{band}Pair"] = pct(np.median(pairs))
        numbers[f"Transform{band}PairShare"] = pair_share
        if name != "low":
            numbers[f"Transform{band}Proxy"] = proxy_text
    numbers["TransformSizeRows"] = "\n" + "\n".join(size_rows) + "\n"
    numbers["TransformBandRows"] = "\n" + "\n".join(band_rows) + "\n"
    public = "true" if source == "public-rgb" else "false"
    out = ["% Generated by hosts.py from measured results.",
           rf"\TransformPublic{public}"]
    out.extend(rf"\newcommand{{\{key}}}{{{value}}}"
               for key, value in numbers.items())
    path.write_text("\n".join(out) + "\n", encoding="utf-8")


def render_results(path: Path, source: str, hosts: list[Row],
                   frequencies: list[Row], bands: list[Row],
                   compaction: list[Row], examples: tuple[Example, Example]
                   ) -> None:
    """Write figures and TeX from host measurements and return None.

    The path names the output directory. The source mode labels the
    hosts. Frequency, band and compaction rows feed the spectra and
    curves, and examples identify the two illustrated blocks.
    """
    if not compaction or not any(r["fraction"] != "" for r in frequencies):
        raise ValueError("No image contains measurable AC energy")
    plt.switch_backend("Agg")
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.labelsize": 9,
                         "axes.titleweight": "bold", "pdf.fonttype": 42})
    points = score_at_budgets(compaction)
    with plt.rc_context():
        draw_compaction(path / "transform_compaction.pdf", compaction, points)
    draw_examples(path / "transform_examples.pdf", examples)
    draw_bands(path / "transform_bands.pdf", frequencies, bands)
    write_tex(path / "transform_results.tex", source, hosts, bands, compaction,
              points, examples)
