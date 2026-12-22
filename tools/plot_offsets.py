"""Draw matched bit error maps for the JPEG + crop experiment using the standard library."""

import argparse
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRIALS = ROOT / "benchmarks" / "data" / "registration_trials.csv"
CHART = ROOT / "docs" / "offsets.svg"
SELECT = {
    "design_role": "selected", "key_domain": "1", "partition": "held_out",
    "channel": "jpeg75_crop", "in_search": "True",
}
OFFSETS = range(10)
HOSTS = 18
BITS = 256
ORIGINS = {(y, x) for y in OFFSETS for x in OFFSETS}
SCALE = ("#e2f4ef", "#9fd6c9", "#459b97", "#236173", "#132e4a")
INK = "#173853"
TEXT = "#36546b"
TEAL = "#0b7069"


def aggregate(path: Path) -> dict[tuple[int, int], tuple[int, int]]:
    """Pool paired errors at each origin, requiring the same images in every cell."""
    seen = {pos: set() for pos in ORIGINS}
    counts = {pos: (0, 0) for pos in ORIGINS}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for line, row in enumerate(csv.DictReader(stream), 2):
            if any(row[key] != value for key, value in SELECT.items()):
                continue
            pos = int(row["top"]), int(row["left"])
            image = row["image_id"]
            if pos not in seen or not image or image in seen[pos]:
                raise ValueError(f"Invalid or duplicate image at row {line}: {image}, {pos}")
            if int(row["payload_bits"]) != BITS or float(row["target_area"]) != 0.75:
                raise ValueError(f"Unexpected payload length or crop area at row {line}")
            fixed, aligned = int(row["fixed_errors"]), int(row["registered_errors"])
            if not (0 <= fixed <= BITS and 0 <= aligned <= BITS):
                raise ValueError(f"Bit errors outside [0, {BITS}] at row {line}")
            seen[pos].add(image)
            f, a = counts[pos]
            counts[pos] = f + fixed, a + aligned

    expected = seen[0, 0]
    if len(expected) != HOSTS or any(ids != expected for ids in seen.values()):
        raise ValueError(f"Expected the same {HOSTS} images at all {len(ORIGINS)} origins")
    return counts


def shade(rate: float) -> str:
    """Interpolate the same evenly spaced sRGB stops as the SVG legend."""
    value = rate * (len(SCALE) - 1)
    k = min(int(value), len(SCALE) - 2)
    lo, hi = (bytes.fromhex(c[1:]) for c in SCALE[k:k + 2])
    rgb = bytes(round(a + (b - a) * (value - k)) for a, b in zip(lo, hi))
    return "#" + rgb.hex()


def draw(counts: dict[tuple[int, int], tuple[int, int]]) -> str:
    cell, top = 42, 166
    side = cell * len(OFFSETS)
    trials = HOSTS * len(ORIGINS)
    totals = [sum(pair[i] for pair in counts.values()) for i in (0, 1)]
    bits = trials * BITS
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1240" height="718" '
        'viewBox="0 0 1240 718" role="img" aria-labelledby="title desc">',
        '<title id="title">Bit error rate by crop origin</title>',
        f'<desc id="desc">JPEG quality 75, then a crop retaining about 75% of the area. '
        f'With key 1, the fixed grid produced {totals[0]:,} errors in {bits:,} bits. '
        f'Blind registration produced {totals[1]:,} errors on the same {trials:,} crops. '
        'Rows are top offsets and columns are left offsets, both in pixels.</desc>',
        '<defs><linearGradient id="ber" x1="0" y1="1" x2="0" y2="0">',
    ]
    for i, color in enumerate(SCALE):
        parts.append(f'<stop offset="{i / (len(SCALE) - 1):.0%}" stop-color="{color}"/>')
    parts.extend([
        '</linearGradient></defs>',
        '<rect width="1240" height="718" fill="#f7fafc"/>',
        '<g font-family="Arial, Helvetica, sans-serif">',
        '<path stroke="#bfd1db" stroke-width="1.5" d="M32 67H1208 M32 665H1208"/>',
    ])

    def text(x, y, label, size=19, color=TEXT, anchor="middle", bold=False):
        weight = "bold" if bold else "normal"
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
                     f'text-anchor="{anchor}" font-weight="{weight}">{label}</text>')

    text(32, 44, "Bit error rate by crop origin", 29, INK, "start", True)
    text(1208, 43, "JPEG quality 75   ·   ~75% area retained   ·   Key 1", 21, TEXT, "end")
    for index, (left, title) in enumerate([(96, "Fixed grid"), (674, "Blind registration")]):
        total = totals[index]
        text(left, 109, title, 25, INK, "start", True)
        text(left + side, 109, f"{total / bits:.2%}", 29, TEAL, "end", True)
        text(left, 140, f"{total:,} errors in {bits:,} bits", 19, TEXT, "start")
        parts.append(f'<g transform="translate({left - 56} {top + side // 2}) rotate(-90)">')
        text(0, 0, "Top offset (px)", 20, INK)
        parts.append('</g>')
        text(left + side // 2, 644, "Left offset (px)", 20, INK)
        for t in OFFSETS:
            offset = cell * t + cell // 2
            text(left - 20, top + offset + 6, t)
            text(left + offset, top + side + 26, t)

        for y, x in sorted(ORIGINS):
            errors = counts[y, x][index]
            rate = errors / (HOSTS * BITS)
            px, py = left + x * cell, top + y * cell
            parts.append(f'<g><title>Top {y}, left {x}: {errors:,} / {HOSTS * BITS:,} '
                         f'bit errors ({rate:.3%})</title>')
            parts.append(f'<rect x="{px}" y="{py}" width="{cell - 2}" height="{cell - 2}" '
                         f'fill="{shade(rate)}" rx="2"/>')
            label_color = "#ffffff" if rate >= 0.61 else "#000000"
            text(px + 20, py + 26, f"{100 * rate:.0f}", 18,
                 label_color if errors else "#47736e")
            parts.append('</g>')

    text(1155, 138, "BER", 18, INK, bold=True)
    parts.append(f'<rect x="1143" y="{top}" width="24" height="{side - 2}" fill="url(#ber)"/>')
    for tick in range(5):
        text(1177, top + 6 + round((side - 2) * (1 - tick / 4)), f"{tick * 25}%", 18, TEXT, "start")
    text(32, 698, f"n = {trials:,} crops   ·   {HOSTS} images per origin   ·   {BITS} bits per image",
         19, TEXT, "start")
    text(1208, 698, "Cells show BER rounded to the nearest percent.", 19, TEXT, "end")
    parts.append('</g></svg>')
    return "\n".join(parts) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=TRIALS, help="Registration trials CSV")
    parser.add_argument("--output", type=Path, default=CHART, help="Output SVG path")
    args = parser.parse_args()
    if args.output.resolve() == args.input.resolve():
        parser.error("Use a separate output path")
    svg = draw(aggregate(args.input))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(svg, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
