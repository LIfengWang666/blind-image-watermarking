"""Keyed embedding, decoding, PNG and JPEG readback and image quality."""

from dataclasses import dataclass
import io
from itertools import product

from PIL import Image
import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import convolve1d

from watermarking.hosts import to_u8
from watermarking.transforms import RealArray, dct2, dct_basis, idct2, restore_blocks
from watermarking.transforms import split_blocks

Bits = NDArray[np.int64]
Coord = tuple[int, int]
Pair = tuple[Coord, Coord]
SCORE_ZERO_ATOL = 1e-13
P_H = np.array([[1, 1, 0], [1, 0, 1], [0, 1, 1], [1, 1, 1]])
G_H = np.column_stack((np.eye(4, dtype=np.int64), P_H))
H_C = np.column_stack((P_H.T, np.eye(3, dtype=np.int64)))
HAMMING_MESSAGES = np.array(list(product((0, 1), repeat=4)), dtype=np.int64)
HAMMING_SIGNS = 2 * ((HAMMING_MESSAGES @ G_H) % 2) - 1
SYNDROME_POSITIONS = {
    tuple(col.tolist()): index for index, col in enumerate(H_C.T)
}


@dataclass(frozen=True)
class Settings:
    """Public settings fixed before an image is passed to the decoder."""

    payload_length: int
    hamming: bool
    pair: Pair = ((2, 3), (3, 2))
    size: int = 8
    period: int = 16
    soft: bool = False

    @property
    def coded_length(self: "Settings") -> int:
        """Return the coded length implied by the payload and codec."""
        if self.hamming:
            return 7 * ((self.payload_length + 3) // 4)
        return self.payload_length


@dataclass(frozen=True)
class LayoutKey:
    """Store only the permutation and polarities required by the extractor."""

    permutation: Bits
    polarity: Bits


@dataclass(frozen=True)
class Layout:
    """Map every full block to one code position and a signed template."""

    index: Bits
    sign: Bits


@dataclass(frozen=True)
class Reading:
    """Store blind code and payload decisions, soft scores and vote counts."""

    coded: Bits
    payload: Bits
    score: RealArray
    votes: Bits
    block_gap: RealArray


REFERENCE_SEED = 0x7DD913CA1D63CE7BBAD51D57689E04D6


def root_seed(seed: str = "reference") -> int:
    """Resolve the published benchmark seed or a custom unsigned integer."""
    value = seed.strip()
    if value == "reference":
        return REFERENCE_SEED
    if not (value.isascii() and value.isdecimal()):
        raise ValueError("Use 'reference' or a nonnegative integer as the seed")
    return int(value)


def stream_rng(root: int, domain: int, *index: int) -> np.random.Generator:
    """Return the PCG64 stream for a root seed, domain and index tuple."""
    seed = np.random.SeedSequence([root, domain, *index])
    return np.random.Generator(np.random.PCG64(seed))


def make_layout_key(period: int, rng: np.random.Generator) -> LayoutKey:
    """Use rng to return a period-square permutation and its polarities."""
    count = period**2
    return LayoutKey(rng.permutation(count), 2 * rng.integers(0, 2, count) - 1)


def make_layout(shape: tuple[int, int], settings: Settings,
                key: LayoutKey) -> Layout:
    """Return code slots and signs for the grid shape, settings and key."""
    count = settings.period**2
    length = settings.coded_length
    if not 1 <= length <= count or key.permutation.size != count:
        raise ValueError("Incompatible coded length, period or layout key")
    rows, cols = np.indices(shape)
    tile = (rows % settings.period) * settings.period + cols % settings.period
    return Layout(key.permutation[tile] % length, key.polarity[tile])


def encode_bits(payload: Bits, settings: Settings) -> Bits:
    """Return payload bits encoded with the given settings and tail padding."""
    if payload.shape != (settings.payload_length,) or np.any(
        (payload != 0) & (payload != 1)
    ):
        raise ValueError("Payload must match the fixed binary message length")
    if not settings.hamming:
        return payload.copy()
    messages = np.pad(payload, (0, -payload.size % 4)).reshape(-1, 4)
    return ((messages @ G_H) % 2).ravel()


def decode_bits(hard_bits: Bits, settings: Settings) -> Bits:
    """Return the net payload from hard bits and the given codec settings."""
    if hard_bits.shape != (settings.coded_length,):
        raise ValueError("Hard-decision stream length does not match codec")
    if not settings.hamming:
        return hard_bits.copy()
    words = hard_bits.reshape(-1, 7).copy()
    syndromes = (words @ H_C.T) % 2
    for row, syndrome in enumerate(syndromes):
        position = SYNDROME_POSITIONS.get(tuple(syndrome.tolist()))
        if position is not None:
            words[row, position] ^= 1
    return words[:, :4].ravel()[:settings.payload_length]


def decode_soft(scores: RealArray, settings: Settings) -> Bits:
    """Return payload bits for Hamming settings and seven scores per word.

    Missing slots have NaN scores and supply no evidence. For ties,
    use the first of the lexicographically ordered four-bit messages.
    """
    if not settings.hamming or scores.shape != (settings.coded_length,):
        raise ValueError("Soft scores must match a Hamming code")
    words = np.nan_to_num(scores, nan=0.0).reshape(-1, 7)
    best = np.argmax(words @ HAMMING_SIGNS.T, axis=1)
    return HAMMING_MESSAGES[best].ravel()[:settings.payload_length]


def mode_difference(coefficients: RealArray, pair: Pair) -> RealArray:
    """Return the first minus the second coefficient of the given pair."""
    (u_a, v_a), (u_b, v_b) = pair
    return coefficients[..., u_a, v_a] - coefficients[..., u_b, v_b]


def embed_coefficients(
    coefficients: RealArray, coded_bits: Bits, layout: Layout,
    pair: Pair, margin: float,
) -> tuple[RealArray, RealArray, Bits]:
    """Return marked DCTs, half-gap updates and target signs for coded bits.

    The layout maps coded bits to blocks in the original coefficients.
    The pair gives the two mode coordinates. Margin sets the required
    signed gap in normalized coefficient units.
    """
    if not np.isfinite(margin) or margin < 0:
        raise ValueError("Embedding margin must be finite and nonnegative")
    target = layout.sign * (2 * coded_bits[layout.index].astype(np.int64) - 1)
    gap = mode_difference(coefficients, pair)
    gamma = np.maximum(0, margin - target * gap) / 2
    (u_a, v_a), (u_b, v_b) = pair
    marked = coefficients.copy()
    marked[..., u_a, v_a] += target * gamma
    marked[..., u_b, v_b] -= target * gamma
    return marked, gamma, target


def apply_jpeg75_common_offset(
    coefficients: RealArray, target: Bits, pair: Pair,
) -> None:
    """Shift the DCT pair in place for each target sign and return None.

    The coefficients hold the marked 8x8 blocks. For the JPEG 75
    luminance table, choose the smallest half-unit displacement that
    keeps both carriers at least one unit from their nearest quantization
    boundary and predicts a signed quantized gap of at least three.
    Prefer the positive displacement on ties and retain zero when no
    candidate qualifies. The two floating-point carriers keep their gap.
    """
    if pair != ((2, 3), (3, 2)) or coefficients.shape[-2:] != (8, 8):
        raise ValueError("The JPEG 75 offset requires the 8x8 midband pair")
    (u, v), (w, z) = pair
    a = 255 * coefficients[..., u, v]
    b = 255 * coefficients[..., w, z]
    q_a, q_b = 12, 11
    displacements = (
        0.0, *(sign * step / 2 for step in range(1, 17) for sign in (1, -1))
    )
    pending = np.ones(target.shape, dtype=bool)
    delta = np.zeros(target.shape)
    for displacement in displacements:
        x, y = a + displacement, b + displacement
        quant_a = q_a * np.rint(x / q_a)
        quant_b = q_b * np.rint(y / q_b)
        chosen = (
            pending
            & (target * (quant_a - quant_b) >= 3)
            & (np.abs(x - quant_a) <= q_a / 2 - 1)
            & (np.abs(y - quant_b) <= q_b / 2 - 1)
        )
        delta[chosen] = displacement
        pending[chosen] = False
    delta /= 255
    coefficients[..., u, v] += delta
    coefficients[..., w, z] += delta


def reconstruct_marked(
    host: RealArray, coefficients: RealArray, basis: RealArray,
) -> RealArray:
    """Return the host with its complete blocks rebuilt from DCTs and basis."""
    return restore_blocks(host, idct2(coefficients, basis))


class Decoder:
    """Recover bits from pixels and a key with fixed settings."""

    def __init__(self: "Decoder", settings: Settings) -> None:
        """Store the settings and their DCT basis and return None."""
        if settings.soft and not settings.hamming:
            raise ValueError("Soft decoding requires the Hamming codec")
        self.settings = settings
        self.basis = dct_basis(settings.size)

    def extract_bits(self: "Decoder", suspect: RealArray,
                     key: LayoutKey) -> Reading:
        """Return a blind reading of suspect pixels using the layout key."""
        blocks = split_blocks(suspect, self.settings.size)
        coefficients = dct2(blocks, self.basis)
        return self.read_coefficients(coefficients, key)

    def read_coefficients(
        self: "Decoder", coefficients: RealArray, key: LayoutKey,
        weights: RealArray | None = None,
        *, soft_gaps: RealArray | None = None,
    ) -> Reading:
        """Return a blind reading from received DCT coefficients and key.

        Use the keyed layout to average the carrier gaps by slot.
        Optional soft_gaps replace the measured differences. Optional
        weights scale the block contributions and the normalizer.
        The reading includes the original gaps, vote counts, signed
        scores, hard slot decisions and decoded information bits.
        """
        settings = self.settings
        rows, cols = coefficients.shape[:2]
        layout = make_layout((rows, cols), settings, key)
        gap = mode_difference(coefficients, settings.pair)
        code_length = settings.coded_length
        indices = layout.index.ravel()
        votes = np.bincount(indices, minlength=code_length)
        if soft_gaps is not None and soft_gaps.shape != gap.shape:
            raise ValueError("Soft evidence must match the block grid")
        signed_gap = gap if soft_gaps is None else soft_gaps
        evidence = (layout.sign * signed_gap).ravel()
        totals = votes
        if weights is not None:
            if weights.shape != gap.shape:
                raise ValueError("Weights must match the complete block grid")
            flat = weights.ravel()
            totals = np.bincount(indices, weights=flat, minlength=code_length)
            evidence = evidence * flat
        sums = np.bincount(indices, weights=evidence, minlength=code_length)
        # Leave missing slots undefined until the decoder handles them.
        scores = np.divide(sums, totals, out=np.full(code_length, np.nan),
                           where=totals > 0)
        # Apply the zero-score rule consistently at float64 precision.
        hard = ((votes > 0) & (scores >= -SCORE_ZERO_ATOL)).astype(np.int64)
        payload = (decode_soft(scores, settings) if settings.soft
                   else decode_bits(hard, settings))
        return Reading(hard, payload, scores, votes, gap)


# Quality measurements and the fixed pilot channel probes.
ByteImage = NDArray[np.uint8]
_WINDOW = np.arange(-5, 6, dtype=float)
_WINDOW = np.exp(-(_WINDOW / 1.5) ** 2 / 2)
_WINDOW /= _WINDOW.sum()


def png_roundtrip(float_image: RealArray) -> ByteImage:
    """Return 8-bit PNG readback samples from a normalized grayscale image."""
    with io.BytesIO() as buffer:
        Image.fromarray(to_u8(float_image)).save(buffer, format="PNG",
                                                 compress_level=1)
        buffer.seek(0)
        with Image.open(buffer) as image:
            return np.array(image)


def jpeg_roundtrip(image_u8: ByteImage, quality: int) -> ByteImage:
    """Return decoded grayscale pixels from a JPEG at the given quality."""
    with io.BytesIO() as buffer:
        Image.fromarray(image_u8).save(buffer, format="JPEG", quality=quality)
        buffer.seek(0)
        with Image.open(buffer) as decoded:
            if decoded.mode != "L" or decoded.format != "JPEG":
                raise ArithmeticError("Expected a grayscale JPEG bitstream")
            return np.array(decoded)


def awgn_roundtrip(image: RealArray, standard_noise: RealArray,
                   sigma8: float) -> ByteImage:
    """Return 8-bit pixels after adding sigma8-scaled noise to the image."""
    return to_u8(image + (sigma8 / 255.0) * standard_noise)


def rounding_gap_bound(basis: RealArray, pair: Pair) -> float:
    """Return the 8-bit rounding bound for a pair of DCT basis modes."""
    (u_a, v_a), (u_b, v_b) = pair
    first = np.outer(basis[u_a], basis[v_a])
    second = np.outer(basis[u_b], basis[v_b])
    return float(np.sum(np.abs(first - second)) / (2 * 255))


def mse(reference: RealArray, candidate: RealArray) -> float:
    """Return mean squared pixel error for two equal-shape images."""
    if reference.shape != candidate.shape:
        raise ValueError("MSE requires equal image shapes")
    return float(np.mean((reference - candidate) ** 2))


def psnr(error: float) -> float:
    """Return PSNR in dB for a normalized MSE with unit peak intensity."""
    return float("inf") if error == 0 else float(-10 * np.log10(error))


def local_mean(values: RealArray) -> RealArray:
    """Return valid 11-by-11 Gaussian means of the input image values."""
    if values.ndim != 2 or min(values.shape) < 11:
        raise ValueError("SSIM requires at least one complete 11x11 window")
    # Cropping the 5-pixel border keeps only complete Gaussian windows.
    work = convolve1d(values, _WINDOW, axis=0, mode="constant")
    work = convolve1d(work, _WINDOW, axis=1, mode="constant")
    return work[5:-5, 5:-5]


@dataclass(frozen=True)
class SsimReference:
    """Reusable local means and variances of one normalized grayscale host."""

    image: RealArray
    mean: RealArray
    variance: RealArray

    @classmethod
    def prepare(cls: type["SsimReference"],
                image: RealArray) -> "SsimReference":
        """Return cached Gaussian moments for a normalized reference image."""
        mean = local_mean(image)
        return cls(image, mean, np.maximum(0, local_mean(image**2) - mean**2))

    def compare(self: "SsimReference", candidate: RealArray) -> float:
        """Return valid-window SSIM of the candidate against this reference."""
        if self.image.shape != candidate.shape:
            raise ValueError("SSIM requires equal image shapes")
        mean = local_mean(candidate)
        variance = np.maximum(0, local_mean(candidate**2) - mean**2)
        covariance = local_mean(self.image * candidate) - self.mean * mean
        c1, c2 = 0.01**2, 0.03**2
        numerator = (2 * self.mean * mean + c1) * (2 * covariance + c2)
        denominator = (self.mean**2 + mean**2 + c1) * (
            self.variance + variance + c2
        )
        return float(np.mean(numerator / denominator))
