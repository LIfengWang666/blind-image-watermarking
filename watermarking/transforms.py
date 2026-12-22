"""NumPy transforms and block coordinates shared by the processing stages."""

import numpy as np
from numpy.typing import NDArray

RealArray = NDArray[np.float64]
ComplexArray = NDArray[np.complex128]


def dct_basis(size: int) -> RealArray:
    """Return the size-by-size orthonormal DCT-II basis with frequency rows."""
    u = np.arange(size)[:, None]
    m = np.arange(size)
    basis = np.sqrt(2.0 / size) * np.cos(np.pi * u * (m + 0.5) / size)
    basis[0] = 1.0 / np.sqrt(size)
    return basis


def dft_basis(size: int) -> ComplexArray:
    """Return the unitary size-by-size negative-exponent DFT basis."""
    index = np.arange(size)
    return np.exp(-2j * np.pi * index[:, None] * index / size) / np.sqrt(size)


def dct2(blocks: RealArray, basis: RealArray) -> RealArray:
    """Return the 2D DCT of each block using the given cosine basis."""
    return basis @ blocks @ basis.T


def idct2(coefficients: RealArray, basis: RealArray) -> RealArray:
    """Return real blocks reconstructed from DCT coefficients and basis."""
    return basis.T @ coefficients @ basis


def dft2(blocks: RealArray, basis: ComplexArray) -> ComplexArray:
    """Return complex DFTs of real blocks using the given Fourier basis."""
    return basis @ blocks @ basis.T


def idft2(coefficients: ComplexArray, basis: ComplexArray) -> ComplexArray:
    """Return complex blocks from coefficients in the given Fourier basis."""
    return basis.conj().T @ coefficients @ basis.conj()


def dft_real_ac(coefficients: ComplexArray) -> RealArray:
    """Return real AC coordinates from conjugate-paired DFT coefficients."""
    size = coefficients.shape[-1]
    components = []
    for u in range(size):
        for v in range(size):
            if (u, v) == (0, 0):
                continue
            partner = (-u % size, -v % size)
            mode = coefficients[..., u, v]
            if (u, v) == partner:
                components.append(mode.real)
            elif (u, v) < partner:
                components.extend((np.sqrt(2.0) * mode.real,
                                   -np.sqrt(2.0) * mode.imag))
    return np.stack(components, axis=-1)


def split_blocks(image: RealArray, size: int) -> RealArray:
    """Return the image's complete origin-aligned blocks of the given size."""
    rows, cols = (length // size for length in image.shape)
    core = image[: rows * size, : cols * size]
    return core.reshape(rows, size, cols, size).swapaxes(1, 2)


def restore_blocks(reference: RealArray, blocks: RealArray) -> RealArray:
    """Return a copy of the reference with its complete blocks replaced."""
    rows, cols, size, _ = blocks.shape
    height, width = rows * size, cols * size
    result = reference.copy()
    result[:height, :width] = blocks.swapaxes(1, 2).reshape(height, width)
    return result
