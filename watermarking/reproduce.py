"""Rebuild the published Kodak experiment and verify the numerical results."""

import argparse
import csv
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys

from watermarking.hosts import read_host


def checksum(path: Path) -> bytes:
    """Return the SHA-256 digest of the bytes in path."""
    return hashlib.sha256(path.read_bytes()).digest()


def records(path: Path) -> list[dict[str, str]]:
    """Read the UTF-8 table at path as records indexed by column name."""
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def verify_inputs(data: Path, reference: Path, source: str) -> None:
    """Check data in source mode against reference hashes and return None."""
    expected = {r["image_id"]: r for r in records(reference / "hosts.csv")
                if r["block_size"] == "8"}
    paths = sorted(p for p in data.rglob("*") if p.suffix.lower() == ".png")
    if sorted(p.stem for p in paths) != sorted(expected):
        raise ValueError("Supply exactly the 24 Kodak PNGs in the manifest.")
    bad = []
    changed_files = []
    for path in paths:
        image, row = read_host(path, source)
        ref = expected[path.stem]
        if (source == "public-rgb" and
                row["source_sha256"] != ref["source_sha256"]):
            changed_files.append(path.name)
        if (row["gray_sha256"] != ref["gray_sha256"] or image.shape !=
                (int(ref["height"]), int(ref["width"]))):
            bad.append(path.name)
    if bad:
        raise ValueError("Pixels differ from the published run: "
                         + ", ".join(bad))
    if source == "public-rgb":
        if changed_files:
            print("RGB file hashes differ for " + ", ".join(changed_files))
            print("Use the original PNGs for an exact --compare run.")
        else:
            print(f"All {len(paths)} RGB file hashes match.")
    print(f"All {len(paths)} input luminance arrays match.", flush=True)


REFERENCE = Path(__file__).resolve().parents[1] / "benchmarks"


def verify_tables(actual: Path, *, gray: bool = False, full: bool = False) -> None:
    """Check measurement CSVs independently of fonts or plotting backends."""
    expected = {v["file"]: v["sha256"] for v in records(REFERENCE / "checksums.csv")}
    files = {f.name: f for f in actual.glob("*.csv")}
    if full and set(files) != set(expected):
        raise ValueError(f"Unexpected table set: {sorted(set(files) ^ set(expected))}")
    exclude = {"hosts.csv": {"source", "source_sha256", "input_mode"},
               "design_fidelity.csv": {"source"}}
    failed = []
    count = 0
    for name, path in files.items():
        if name.endswith("_versions.csv") and actual != REFERENCE / "data":
            continue
        count += 1
        if checksum(path).hex() == expected.get(name):
            continue
        if gray and name in exclude:
            before = records(REFERENCE / "data" / name)
            after = records(path)
            for row in before + after:
                for field in exclude[name]:
                    del row[field]
            if before == after:
                continue
        failed.append(name)
    if failed or not count:
        raise ValueError(f"Measurement differences: {failed or 'no tables found'}")
    print(f"Verified {count} CSV tables in {actual}", flush=True)


def rebuild(data: Path, seed_label: str, build: Path, mode: str,
            compare: bool, workers: int = 1) -> None:
    """Rebuild seeded results in the build directory and return None.

    Read data in the requested mode. Use seed_label for the streams and
    build for fresh outputs. Set compare to check measurement tables
    against the benchmark. Workers limit parallel hosts or designs.
    """
    source = Path(__file__).resolve().parents[1]
    data, build = data.resolve(), build.resolve()
    if not data.is_dir() or build == data or build.is_relative_to(data):
        raise ValueError("Use separate input-image and build directories.")
    if build.exists() and (not build.is_dir() or any(build.iterdir())):
        raise ValueError("Choose an empty build directory.")
    build.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "MPLBACKEND": "Agg", "OPENBLAS_NUM_THREADS": "1"}
    results = build / "result"
    stages = [
        ("watermarking.hosts", ["--output-dir", str(results)]),
        ("watermarking.embedding", ["--manifest", str(results / "hosts.csv"),
                    "--output-dir", str(results)]),
        ("watermarking.channels", ["--pilot-dir", str(results), "--output-dir", str(results)]),
        ("watermarking.reference", ["--results", str(results)]),
        ("watermarking.designs", [
            "--previous-dir", str(results), "--output-dir", str(results)
        ]),
        ("watermarking.frontier", ["--results", str(results)]),
        ("watermarking.loop_check", ["--results", str(results)]),
        ("watermarking.registration", [
            "--previous-dir", str(results), "--output-dir", str(results)
        ]),
    ]
    image_args = ["--input-dir", str(data), "--source", mode]
    for module, stage_args in stages:
        args = [sys.executable, "-B", "-m", module, *image_args, *stage_args]
        if module != "watermarking.hosts":
            args.extend(["--seed", seed_label])
        if module in {"watermarking.embedding", "watermarking.channels", "watermarking.designs", "watermarking.frontier",
                      "watermarking.registration"}:
            args.extend(["--workers", str(workers)])
        print(f"Running {module}", flush=True)
        subprocess.run(args, cwd=source, env=env, check=True)
    if compare:
        verify_tables(results, gray=mode == "grayscale", full=True)
    print(f"Experiment files: {results}", flush=True)


def summary_only(build: Path, compare: bool) -> None:
    """Rebuild key design and registration outputs in build and return None.

    Read the archived trials. If compare is set, check each regenerated
    file and the original measurements against the reference digests.
    """
    source = Path(__file__).resolve().parents[1]
    reference = REFERENCE / "data"
    target = build.resolve() / "result"
    target.mkdir(parents=True, exist_ok=False)
    inputs = (
        "design_fidelity.csv", "design_trials.csv", "design_band_calibration.csv",
        "registration_trials.csv", "frontier_trials.csv", "channel_failures.csv",
    )
    for name in inputs:
        shutil.copy2(reference / name, target / name)
    stages = (
        ("watermarking.designs", "--previous-dir", str(reference), "--output-dir"),
        ("watermarking.frontier", "--results"),
        ("watermarking.registration", "--output-dir"),
    )
    env = {**os.environ, "MPLBACKEND": "Agg", "OPENBLAS_NUM_THREADS": "1"}
    for stage in stages:
        args = [sys.executable, "-B", "-m", *stage, str(target), "--from-csv"]
        subprocess.run(args, cwd=source, env=env, check=True)
    if compare:
        if len(list(target.iterdir())) != 22:
            raise ValueError("Expected six inputs and sixteen new outputs.")
        verify_tables(target)
    print(f"Summary files: {target}")


def diagnostics_only(data: Path, seed_label: str, build: Path, source: str,
                     compare: bool) -> None:
    """Rebuild design diagnostics from data and seed_label and return None.

    Read images in source mode. Write to a new result folder in build.
    With compare, check the CSV digests.
    """
    from watermarking.designs import diagnostics

    reference = REFERENCE / "data"
    output = build.resolve() / "result"
    if output.is_relative_to(data.resolve()):
        raise ValueError("Keep the image folder separate from the results.")
    output.mkdir(parents=True, exist_ok=False)
    shutil.copy2(reference / "design_trials.csv", output / "design_trials.csv")
    diagnostics(data, source, seed_label, output, reference)
    if compare:
        verify_tables(output)
    print(f"Diagnostic files: {output}")


def main() -> None:
    """Check inputs or rebuild from command-line options and return None."""
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--input-dir", type=Path)
    task.add_argument("--summary-only", action="store_true",
                      help="Rebuild design and registration summaries without the images")
    parser.add_argument("--seed", default="reference")
    parser.add_argument(
        "--source", choices=("public-rgb", "grayscale"), default="public-rgb",
        help="Use public-rgb for the Kodak RGB files "
             "(default). Use grayscale for preconverted PNGs.",
    )
    parser.add_argument("--build-dir", type=Path)
    short = parser.add_mutually_exclusive_group()
    short.add_argument("--check-inputs-only", action="store_true")
    short.add_argument("--diagnostics-only", action="store_true",
                       help="Repeat the design receiver tests on the input images")
    parser.add_argument("--compare", action="store_true", help="Compare numerical CSV files to the published benchmark")
    parser.add_argument("--workers", type=int, default=1,
                        help="Number of parallel workers (default: 1)")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.compare:
        if args.seed != "reference":
            parser.error("--compare requires the reference seed")
        verify_tables(REFERENCE / "data", full=True)
    if args.summary_only:
        if args.check_inputs_only or args.diagnostics_only:
            parser.error("The selected check requires --input-dir.")
        summary_only(args.build_dir or Path("summary"), args.compare)
        return
    reference = REFERENCE / "data"
    verify_inputs(args.input_dir, reference, args.source)
    if not args.check_inputs_only:
        if args.diagnostics_only:
            diagnostics_only(args.input_dir, args.seed,
                             args.build_dir or Path("diagnostics"),
                             args.source, args.compare)
            return
        rebuild(args.input_dir, args.seed,
                args.build_dir or Path("replay"),
                args.source, args.compare, args.workers)


if __name__ == "__main__":
    main()
