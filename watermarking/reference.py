"""Check the channel pipeline with an independent receiver and hand tests."""

import argparse
from collections import defaultdict
import hashlib
from itertools import product
from pathlib import Path

import numpy as np
from scipy.ndimage import convolve1d
from scipy.signal import convolve2d, correlate

from watermarking.hosts import read_host, write_csv
from watermarking.host_plots import Row
from watermarking.embedding import check
from watermarking.channels import block_hard_counts, read_csv
from watermarking.attacks import Attack, blur_float, blur_gain, crop_pixels
from watermarking.attacks import crop_window, degrade, gaussian_kernel, jpeg_channel
from watermarking.attacks import noise_channel
from watermarking.transforms import RealArray, dct2, dct_basis
from watermarking.watermark import Bits, ByteImage, Decoder, LayoutKey, SCORE_ZERO_ATOL
from watermarking.watermark import Settings, jpeg_roundtrip, mode_difference, root_seed
from watermarking.watermark import stream_rng


def blocks(image: RealArray) -> RealArray:
    """Return the complete 8-by-8 blocks of a normalized image."""
    rows, cols = (size // 8 for size in image.shape)
    return image[:8*rows, :8*cols].reshape(rows, 8, cols, 8).swapaxes(1, 2)


def layout(shape: tuple[int, int], key: Bits, signs: Bits,
           length: int) -> tuple[Bits, Bits]:
    """Return slots and signs from grid shape, key, signs and code length."""
    r, c = np.indices(shape)
    tile = 16 * (r % 16) + c % 16
    return key[tile] % length, signs[tile]


def quantize(image: RealArray) -> ByteImage:
    """Return clipped, rounded 8-bit samples from a unit-scale image."""
    return np.rint(np.clip(image * 255, 0, 255)).astype(np.uint8)


def mark(image: RealArray, atom: RealArray, code: Bits, key: Bits,
         signs: Bits, tau8: int) -> ByteImage:
    """Return host bytes marked with the cosine atom, code, key and margin.

    The signs array holds the keyed polarities. The margin is measured
    in 8-bit intensity units.
    """
    grid = blocks(image)
    slots, polarities = layout(grid.shape[:2], key, signs, len(code))
    target = polarities * (2 * code[slots] - 1)
    gaps = np.einsum("ijmn,mn->ij", grid, atom)
    step = target * np.maximum(0, tau8 / 255 - target * gaps) / 2
    output = image.copy()
    blocks(output)[:] = grid + step[:, :, None, None] * atom
    return quantize(output)


def channel(marked: ByteImage, row: Row, noise: list[RealArray]
            ) -> ByteImage | None:
    """Return attacked bytes or None for a trial outside the reference set.

    Use the marked image, channel parameters in the trial row and the
    paired unit-normal fields for noise trials.
    """
    name = row["channel"]
    level = float(row["level"])
    if name == "clean":
        return marked
    if name == "jpeg" and level in (75, 35, 1):
        return jpeg_roundtrip(marked, int(level))
    if name == "noise" and level in (8, 12):
        return quantize(marked / 255 + level / 255 * noise[int(row["trial"])])
    if name == "blur" and level in (0.75, 1, 6):
        radius = int(4 * level + 0.5)
        axis = np.arange(-radius, radius + 1)
        kernel = np.exp(-0.5 * (axis / level)**2)
        kernel /= kernel.sum()
        filtered = convolve1d(marked / 255, kernel, axis=0, mode="reflect")
        return quantize(convolve1d(filtered, kernel, axis=1, mode="reflect"))
    if name == "crop" and level in (0.968, 0.5, 0.005):
        top, left, h, w = (int(row[k]) for k in
                           ("crop_top", "crop_left", "crop_h", "crop_w"))
        return marked[top:top+h, left:left+w]
    return None


def recover(pixels: ByteImage, atom: RealArray, key: Bits, signs: Bits,
            k: int, ecc: bool, words: Bits) -> tuple[Bits, Bits, int]:
    """Return coded bits, payload and empty-slot count from suspect pixels.

    The atom, key and signs give the projection and slot layout. The
    payload length k, ECC flag and valid codewords determine decoding.
    """
    grid = blocks(pixels / 255)
    j = 7 * ((k + 3) // 4) if ecc else k
    slots, polarities = layout(grid.shape[:2], key, signs, j)
    gaps = np.einsum("ijmn,mn->ij", grid, atom)
    sums = np.zeros(j)
    np.add.at(sums, slots.ravel(), (gaps * polarities).ravel())
    votes = np.bincount(slots.ravel(), minlength=j)
    hard = ((votes > 0) & (sums >= -1e-13 * votes)).astype(np.int64)
    if ecc:
        distance = (hard.reshape(-1, 1, 7) != words).sum(axis=2)
        decoded = words[distance.argmin(axis=1), :4].ravel()[:k]
    else:
        decoded = hard.copy()
    return hard, decoded, int(np.count_nonzero(votes == 0))


def verify(data: Path, results: Path, seed_label: str, source: str) -> None:
    """Write independent checks for source-mode hosts and ID and return None.

    Data supplies the images. Results identifies the published trial
    tables and receives the reference checks.
    """
    seed = root_seed(seed_label)
    stream = stream_rng(seed, 1)
    key = stream.permutation(256)
    signs = 2 * stream.integers(0, 2, 256) - 1
    message = stream_rng(seed, 0).integers(0, 2, 128, dtype=np.int64)
    x = np.pi * (np.arange(8) + 0.5) / 8
    atom = (np.outer(np.cos(2*x), np.cos(3*x))
            - np.outer(np.cos(3*x), np.cos(2*x))) / 4
    words = np.array([(a, b, c, d, a ^ b ^ d, a ^ c ^ d, b ^ c ^ d)
                      for a, b, c, d in product((0, 1), repeat=4)])
    grouped = defaultdict(list)
    for row in read_csv(results / "channel_trials.csv"):
        grouped[row["image_id"], row["codec"]].append(row)
    output = []
    paths = sorted((p for p in data.rglob("*") if p.is_file()
                    and p.suffix.lower() == ".png"), key=lambda p: p.stem)
    for ordinal, path in enumerate(paths, 1):
        host, _ = read_host(path, source)
        noise = [stream_rng(seed, 2, ordinal, r).standard_normal(host.shape)
                 for r in range(5)]
        for mode in ("repeat", "hamming74"):
            trials = grouped.pop((path.stem, mode))
            k = int(trials[0]["payload_bits"])
            payload = message[:k]
            ecc = mode == "hamming74"
            if ecc:
                padded = np.pad(payload, (0, -k % 4)).reshape(-1, 4)
                code = words[padded @ np.array([8, 4, 2, 1])].ravel()
            else:
                code = payload
            pixels = mark(host, atom, code, key, signs, int(trials[0]["tau8"]))
            if hashlib.sha256(pixels.tobytes()).hexdigest() != (
                trials[0]["marked_gray_sha256"]
            ):
                raise ArithmeticError(f"Marked pixel mismatch: {path.stem}")
            for trial in trials:
                suspect = channel(pixels, trial, noise)
                if suspect is None:
                    continue
                hard, decoded, empty = recover(
                    suspect, atom, key, signs, k, ecc, words
                )
                errors = hard != code
                counts = {"raw_errors": int(errors.sum()),
                          "final_errors": int((decoded != payload).sum()),
                          "zero_votes": empty}
                hist = np.zeros(3, dtype=int)
                if ecc:
                    nerr = errors.reshape(-1, 7).sum(axis=1)
                    hist = np.bincount(np.minimum(nerr, 2), minlength=3)
                counts.update(zip(("codewords_0", "codewords_1",
                                   "codewords_ge2"), map(int, hist)))
                if any(v != int(trial[n]) for n, v in counts.items()):
                    raise ArithmeticError(f"Counter mismatch: {trial}")
                fields = ("image_id", "config_id", "attack_id", "trial")
                output.append({**{n: trial[n] for n in fields}, **counts})
    if grouped or len(output) != 1344:
        raise ValueError("Incomplete independent trial comparison")
    write_csv(results / "channel_reference.csv", output)
    print(f"Verified {len(output)} independent trial counts.")


# Hand checks for channel attacks, extraction and indexing.
def error(actual: RealArray, expected: RealArray) -> float:
    """Return the largest absolute deviation for the two test arrays."""
    return float(np.max(abs(actual.astype(float) - expected.astype(float))))


def self_checks() -> list[Row]:
    """Return residuals for channel, projection and decoder controls."""
    basis = dct_basis(8)
    pair = Settings(1, False).pair
    axis = np.arange(64, dtype=np.uint8).reshape(8, 8)
    gray = np.tile(axis * 4, (3, 4))
    clean, _ = degrade(gray, Attack("clean", 0), pair)
    blur0, _ = degrade(gray, Attack("blur", 0), pair)
    off0, _ = degrade(gray, Attack("crop", 1, "origin"), pair)
    noise0, _ = noise_channel(gray, 0, np.ones(gray.shape))
    checks = [
        check("Identity: clean/noise zero", max(error(clean, gray),
                                                error(noise0, gray))),
        check("Identity: blur zero/crop full", max(error(blur0, gray),
                                                   error(off0, gray))),
    ]
    host = np.array([[0, 32, 253, 255]], dtype=np.uint8)
    noise, meta = noise_channel(host, 4, np.array([[-1, 1, 1, 1.0]]))
    checks.append(check(
        "Noise clipping and gray-level scale",
        max(error(noise, np.array([[0, 36, 255, 255]])),
            abs(float(meta["noise_clip_fraction"]) - 0.75)), 1e-13,
    ))
    # Uniform signed basis impulses have exactly identity sample covariance.
    impulses = (8 * np.eye(64)).reshape(64, 8, 8)
    signed = np.concatenate((impulses, -impulses))
    values = mode_difference(dct2(signed, basis), pair)
    checks.append(check("DCT noise gap variance per unit pixel variance",
                        abs(float(np.var(values)) - 2), 1e-13))
    kernel = gaussian_kernel(0.75)
    checks.append(check("Gaussian unit DC gain and symmetry",
                        max(abs(float(kernel.sum()) - 1),
                            error(kernel, kernel[::-1])), 1e-14))
    constant = np.full((11, 21), 0.625)
    checks.append(check("Reflect convolution preserves constant brightness",
                        error(blur_float(constant, 0.75), constant), 1e-14))
    pulse = np.zeros((31, 31))
    pulse[15, 15] = 1
    radius = kernel.size // 2
    region = slice(15 - radius, 16 + radius)
    expected = np.zeros_like(pulse)
    expected[region, region] = kernel[:, None] * kernel[None, :]
    checks.append(check("Gaussian impulse produces the outer-product kernel",
                        error(blur_float(pulse, 0.75), expected), 1e-14))
    edge = gaussian_kernel(0.25)[0]
    reflect = blur_float(np.array([[0., 1., 2.]]), 0.25)
    checks.append(check("Half-sample reflect maps minus one onto zero",
                        error(reflect, np.array([[edge, 1., 2. - edge]])),
                        1e-14))
    patch = gray[:11, :13] / 255
    for sigma in (0.25, 0.75, 1.5, 6):
        g = gaussian_kernel(sigma)
        hand = convolve2d(patch, np.outer(g, g), mode="same", boundary="symm")
        checks.append(check(
            f"Direct convolution equals separable Gaussian blur at {sigma:g}",
            error(blur_float(patch, sigma), hand),
            1e-14,
        ))
    m, n = np.indices((32, 40))
    tone = np.cos(np.pi * 2 * m / 8) * np.cos(np.pi * 3 * n / 8)
    interior = np.s_[radius:-radius, radius:-radius]
    attenuated = tone * blur_gain(kernel, 2, 3)
    checks.append(check("Blur frequency gain on a two-axis sinusoid",
                        error(blur_float(tone, 0.75)[interior],
                              attenuated[interior]), 1e-14))
    readback, q75, stream = jpeg_channel(gray, 75)
    _, q25, _ = jpeg_channel(gray, 25)
    checks.append(check("JPEG pixels equal the pilot real encode/decode",
                        error(readback, jpeg_roundtrip(gray, 75))))
    marker = stream.index(b"\xff\xdb")
    if stream[marker + 4] != 0:
        raise ArithmeticError("Expected the 8-bit luminance DQT marker")
    serialized = stream[marker + 5: marker + 69]
    # Verify row-major indexing against Annex B's transmitted zigzag order.
    coordinates = []
    for diagonal in range(15):
        band = [(u, diagonal - u) for u in range(8) if 0 <= diagonal - u < 8]
        coordinates.extend(band if diagonal % 2 else band[::-1])
    in_zigzag = bytes(q75[u * 8 + v] for u, v in coordinates)
    checks.append(check("JPEG table order matches the actual zigzag DQT",
                        float(in_zigzag != serialized)))
    checks.append(check("JPEG quality changes distinct target steps",
                        float(q75[19] == q75[26] or q25[19] <= q75[19]
                              or q25[26] <= q75[26])))
    checks.append(check("Crop gives exactly the specified pixel subarray",
                        error(crop_pixels(gray, 8, 9, 10, 12),
                              gray[8:18, 9:21])))
    origins = [crop_window((512, 768), 0.75, mode)
               for mode in ("origin", "block", "pixel")]
    checks.append(check("Matched crop shapes with three distinct origins",
                        float(len({box[2:] for box in origins}) != 1
                              or len({box[:2] for box in origins}) != 3)))
    key = LayoutKey(np.arange(256), np.ones(256, dtype=np.int64))
    coefficients = np.zeros((1, 2, 8, 8))
    coefficients[..., 2, 3] = [-0.02, 0.08]
    read = Decoder(Settings(1, False)).read_coefficients(coefficients, key)
    single = block_hard_counts(read, Settings(1, False), key, np.array([1]))
    checks.append(check("Zero-lag hand example sums soft scores, not votes",
                        max(abs(float(read.score[0]) - 0.03),
                            abs(int(read.coded[0]) - 1),
                            abs(int(read.votes[0]) - 2),
                            abs(int(single["block_hard_errors"]) - 1),
                            abs(float(single["block_hard_ber"]) - 0.5)),
                        1e-14))
    modes = np.array([0.125, 0.375])
    expected_score = correlate(modes, np.array([-1, 1]), mode="valid")[0]
    coefficients[0, 0, 2, 3], coefficients[0, 0, 3, 2] = modes
    reversed_key = LayoutKey(key.permutation, -key.polarity)
    read = Decoder(Settings(1, False)).read_coefficients(
        coefficients[:, :1], reversed_key,
    )
    checks.append(check(
        "Keyed inner product equals zero-lag cross-correlation",
        abs(float(read.score[0]) - expected_score), 1e-14,
    ))
    coefficients[0, 0, 2, 3] = coefficients[0, 0, 3, 2]
    tied = Decoder(Settings(1, False)).read_coefficients(
        coefficients[:, :1], key,
    )
    checks.append(check("Exact zero with a received vote decodes to one",
                        abs(int(tied.coded[0]) - 1) + abs(tied.score[0])))
    almost_equal = np.zeros((1, 2, 8, 8))
    almost_equal[0, 0, 3, 2] = 0.25 * SCORE_ZERO_ATOL
    almost_equal[0, 1, 3, 2] = 10 * SCORE_ZERO_ATOL
    decision = Decoder(Settings(2, False)).read_coefficients(
        almost_equal, key,
    )
    checks.append(check("Roundoff tie becomes one; negative score stays zero",
                        error(decision.coded, np.array([1, 0]))))
    tiny = np.zeros((2, 7))
    missing = Decoder(Settings(128, False)).extract_bits(tiny, key)
    checks.append(check("No-block input: fixed length and zero-vote flags",
                        abs(missing.payload.size - 128)
                        + float(np.any(missing.votes) or np.any(missing.coded)
                                or not np.all(np.isnan(missing.score)))))
    return checks


def main() -> None:
    """Run reference checks from CLI paths, source and ID and return None."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--seed", default="reference")
    parser.add_argument("--source", choices=("public-rgb", "grayscale"),
                        default="public-rgb")
    parser.add_argument("--results", type=Path, default=Path("result"))
    args = parser.parse_args()
    verify(args.input_dir, args.results, args.seed, args.source)


if __name__ == "__main__":
    main()
