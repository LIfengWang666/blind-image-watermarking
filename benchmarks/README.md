# Reproducing the benchmark

[Project overview](../README.md) · [Design notes](../docs/design.md) · [CSV checksums](checksums.csv)

## Choose a run

From the repository root, install the dependencies in [requirements.txt](../requirements.txt). The reference environment was 64-bit Windows, Python 3.13.5, NumPy 2.1.3, SciPy 1.15.3, Pillow 11.1.0 with libjpeg 9.0, and Matplotlib 3.10.0. The scripts use a noninteractive plotting backend for the sweeps.

| Command | What it does |
|---|---|
| `python -m watermarking.demo` | Generates a synthetic image and compares fixed and registered decoding. |
| `python -m unittest discover -s tests -v` | Runs five offline tests, including a JPEG and crop round trip. |
| `python -m watermarking.reproduce --summary-only --compare` | Verifies the included tables and rebuilds the main summaries and plots without the PNGs. |
| `python -m watermarking.reproduce --input-dir kodak --check-inputs-only` | Checks the 24 source files and their grayscale pixel hashes. |
| `python -m watermarking.reproduce --input-dir kodak --diagnostics-only --compare` | Repeats the paired receiver tests using the original PNGs and saved trial records. |
| `python -m watermarking.reproduce --input-dir kodak --workers 4 --compare` | Runs all eight processing and validation steps from the PNGs. |

For the full run, get the original 24 RGB PNG images from the [Kodak Lossless True Color Image Suite](https://r0k.us/graphics/kodak/). Put only those images in `kodak/`. Each stem must appear exactly once, from `kodim01` to `kodim24`. Each image is 768 × 512 pixels or transposed. The input conversion is

```python
gray = (299 * red + 587 * green + 114 * blue + 500) // 1000
```

The code promotes the color channels to integers before multiplying. A separate check computes the same conversion relative to green. If you have exact grayscale copies, use `--source grayscale`. The pixel hashes must still match.

### Reading the checks

The full run produces 44 CSVs, 14 PDF plots and eight TeX fragments under `replay/result/`. No TeX installation is needed. The shorter runs write to `summary/result/` and `diagnostics/result/`. Supply a fresh `--build-dir` to keep alternative runs separate.

`--compare` first verifies all 44 stored CSVs against the manifest. For a full rebuild it checks the exact file set and the 40 numerical CSVs. Four environment tables are excluded from the numerical comparison. Plots and TeX fragments can vary with fonts and platforms. The grayscale mode permits differences only in source provenance for the host and design fidelity tables.

Exact hashes are sensitive to JPEG implementations, numerical libraries and rounding. If a comparison fails, the generated files stay in the output directory for inspection. The reference seed is fixed in [watermark.py](../watermarking/watermark.py). For an alternative layout use the demo's `--seed` option.

## Measurement guide

The six development image IDs were 01, 04, 07, 13, 18 and 22. The remaining 18 are called `held_out` in the tables. The initial payload selection used only development images. Band selection and subsequent design decisions used both groups, so the 18-image results are descriptive.

| File | What one row represents |
|---|---|
| [hosts.csv](data/hosts.csv) | One image and block size. There are 72 rows for 24 images at sizes 4, 8 and 16. |
| [transform_compaction.csv](data/transform_compaction.csv) | One point on an image's ranked AC energy curve for a transform and block size. |
| [pilot_fidelity.csv](data/pilot_fidelity.csv) | One of 1,152 image and encoder combinations, with PSNR, SSIM and distortion diagnostics. |
| [pilot_trials.csv](data/pilot_trials.csv) | One channel realization. There are 8,064 main trials plus 48 wrong-key and unmarked controls. |
| [channel_trials.csv](data/channel_trials.csv) | One of 6,192 clean or distorted inputs. [Independent readout](data/channel_reference.csv) covers 1,344 of them. |
| [design_summary.csv](data/design_summary.csv) | One of 1,540 conditions across the 77 configurations in [design_trials.csv](data/design_trials.csv). |
| [design_sensitivity.csv](data/design_sensitivity.csv) | One parameter setting on a fixed input. The 7,452 rows cover 5,292 routing and 2,160 scoring tests. |
| [frontier_trials.csv](data/frontier_trials.csv) | One trial of the final encoder or a paired control. These 11,000 records overlap 672 of the 25,872 design trials. |
| [failure_thresholds.csv](data/failure_thresholds.csv) | Adjacent tested conditions around an error-rate boundary. |
| [registration_trials.csv](data/registration_trials.csv) | One image, design, channel and offset evaluated with both receivers. The 87,696 trials span 18 designs. |
| [registration_summary.csv](data/registration_summary.csv) | One aggregated condition. Use the `in_range` scope for the 100-origin comparison. |

GitHub may omit previews of large files. A normal Git clone includes every table.

## A few results worth checking

**Image quality.** In `frontier_trials.csv`, filter on `embedding_mode=jpeg75_protected` and `tau8=4`. Take the minimum of `before_psnr_db` across both keys and all 24 images. This is the pre-attack image quality. Repeated rows describe different channel realizations on the same marked image.

**JPEG 35.** Add `partition=held_out` and `attack_id=jpeg_35`. For each key, divide the sum of `final_errors` by the sum of `final_denominator`. The two counts are 99 and 114 out of 4,608 bits. Both keys recovered the same eight images perfectly.

**Unknown crop origin.** In `registration_trials.csv`, select `partition=held_out`, `in_search=True` and `channel=jpeg75_crop`. The roles `selected` and `validation` are the final encoder with layout keys 1 and 4. Each has 1,800 trials. The role `previous` is the 256-bit repetition control. It missed 2,674 out of 460,800 bits, with exactly one wrong bit in 350 of the 800 failed messages. The 100 windows of each image overlap, so the 1,800 windows are not independent images.

Run `python tools/plot_offsets.py` to regenerate the [paired heatmaps](../docs/offsets.svg) from the trial table.
