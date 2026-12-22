# Blind image watermarking

**Can I recover a 32-byte message from a JPEG if I don't know where the crop started?**

I built a Python watermarking system to find out. My first receiver could read a message from the top-left corner of a cropped image. Moving that corner by just one 8 × 8 block broke recovery, even though every coded bit was still represented in the image. The receiver was combining the right measurements under the wrong bit labels.

The fix was to estimate the crop origin from the repeated watermark itself. The decoder needs the layout key and the received pixels. It never sees the clean image, original message, or true crop coordinates.

![From Hamming encoding to keyed DCT embedding, JPEG compression, crop registration and soft decoding](docs/pipeline.svg)

[Run the demo](#run-the-demo) · [Measured results](#measured-results) · [Reproduce the experiments](#reproduce-the-experiments) · [Design notes](docs/design.md)

## Run the demo

Use Python 3.11–3.13 in a virtual environment. The demo draws its own grayscale landscape, so the first run needs no image downloads.

```bash
git clone https://github.com/LIfengWang666/blind-image-watermarking.git
cd blind-image-watermarking
python -m pip install -r requirements.txt
python -m watermarking.demo
```

| Original | Marked | Absolute change ×16 | JPEG 75 + crop |
|:--:|:--:|:--:|:--:|
| ![Original landscape](docs/examples/host.png) | ![Landscape with the embedded message](docs/examples/marked.png) | ![Amplified pixel differences](docs/examples/difference.png) | ![Received crop](docs/examples/received.png) |

On my reference run, the marked image had a PSNR of **47.3690 dB**. Both decoders got exactly the same crop.

```text
Crop origin: (8, 8) | estimated: (8, 8)
Fixed-grid errors: 118/256 bits
Registered errors: 0/256 bits
Recovered message: 'blind watermark / alignment demo'
```

Try a different crop and message with your own RGB or grayscale PNG. Use at least 304 pixels per side. Offsets are in pixels, top first, then left. The message can contain up to 32 UTF-8 bytes.

```bash
python -m watermarking.demo --input photo.png --origin 9 3 --message "image 042" --output-dir my-demo
```

## What I changed

1. **Choose where to embed.** I compared DCT and DFT energy concentration at three block sizes. An 8 × 8 DCT let me work directly with JPEG's frequency grid. I used the difference between coefficients at zero-based positions (2, 3) and (3, 2).
2. **Protect the message.** I encoded 256 bits as 448 Hamming (7, 4) bits, spread them across a keyed tile of 32 × 32 blocks, and combined their signed votes before decoding. I also shifted both coefficients together to reduce destructive rounding at JPEG quality 75.
3. **Recover alignment.** I tested all 100 integer crop origins from 0 to 9 pixels on each axis. The receiver scores how well repeated observations agree within each coded bit, aligns the grid, then decodes the full crop.

## Measured results

I used 24 images from the [Kodak Lossless True Color Image Suite](https://r0k.us/graphics/kodak/). For the paired crop test, I evaluated 18 images at 100 offsets per image and repeated the experiment with two layout keys. Each crop retained about 75% of the image area.

![Bit error rates by crop origin on identical JPEG 75 crops, before and after registration](docs/offsets.svg)

| Experiment | Layout key 1 | Layout key 4 |
|---|---:|---:|
| Crop only · exact messages after registration | 1,800 / 1,800 | 1,800 / 1,800 |
| JPEG 75 then crop · exact messages after registration | 1,800 / 1,800 | 1,800 / 1,800 |
| JPEG 35 without cropping · exact messages | 8 / 18 | 8 / 18 |
| JPEG 35 without cropping · mean bit error rate | 2.148% | 2.474% |

The **minimum pre-attack PSNR was 40.6541 dB** across all 24 images and both keys. The final design used information from both image groups and both keys during development. These are measurements on a known benchmark. Generalization to unseen images, arbitrary crop offsets, rescaling and rotation remains untested.

### Why I count intact messages

A repetition-only control recovered all 1,800 crop origins after JPEG 75. Its bit error rate was just **0.580%**, yet **800 messages** contained at least one wrong bit. On one image every crop had exactly one wrong bit. For an identifier, a single incorrect bit can make the whole result unusable.

[Inspect the paired trials](benchmarks/data/registration_summary.csv) · [See the JPEG stress results](benchmarks/data/frontier_summary.csv) · [Explore the benchmark tables](benchmarks/README.md)

## Reproduce the experiments

Run the five offline tests, then rebuild the main comparison tables and plots from the included measurements.

```bash
python -m unittest discover -s tests -v
python -m watermarking.reproduce --summary-only --compare
python tools/plot_offsets.py
```

For a full run, put the original 24 RGB PNGs (`kodim01.png` through `kodim24.png`) in `kodak/`. The input check verifies the files and their converted grayscale pixels. The repository contains the measurements and the synthetic demo images. The original Kodak images stay on your machine.

```bash
python -m watermarking.reproduce --input-dir kodak --check-inputs-only
python -m watermarking.reproduce --input-dir kodak --workers 4 --compare
```

The default output directories are `summary/result/` and `replay/result/`. For a repeat run, pass a fresh `--build-dir`. The [benchmark guide](benchmarks/README.md) explains numerical checks, platform differences, and how to rerun the receiver diagnostics alone.

## Code map

| Start here | What it does |
|---|---|
| [Demo](watermarking/demo.py) | Connects the encoder, JPEG channel, crop and decoder in one example |
| [Transforms](watermarking/transforms.py) · [Image analysis](watermarking/hosts.py) | Splits blocks and measures the transform energy distribution |
| [Watermark](watermarking/watermark.py) · [Embedding](watermarking/embedding.py) | Defines the coding, layout, coefficient updates and fidelity measurements |
| [Attacks](watermarking/attacks.py) · [Channels](watermarking/channels.py) | Generates distortions and implements the receiver variants |
| [Design sweep](watermarking/designs.py) · [Analysis](watermarking/analysis.py) · [Operating limits](watermarking/frontier.py) | Compares configurations, checks paired records and measures failure thresholds |
| [Registration](watermarking/registration.py) | Estimates the crop origin and decodes aligned blocks |
| [Reference decoder](watermarking/reference.py) · [Loop checks](watermarking/loop_check.py) | Checks the vectorized implementation against independent calculations |

The published seed makes the layout reproducible. It provides no secrecy or proof of ownership.
