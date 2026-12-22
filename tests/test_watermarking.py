"""Small offline checks for the transforms, code, layout and blind receiver."""

import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.fft import dctn

from watermarking import transforms as tf
from watermarking.attacks import crop_pixels, crop_window
from watermarking.channels import JPEG35_TAIL_RECEIVER, PROTECTED_EMBEDDING
from watermarking.channels import make_receiver_decoder, marked_png
from watermarking.demo import landscape
from watermarking.registration import registration
from watermarking.watermark import Settings, decode_bits, decode_soft, encode_bits
from watermarking.watermark import jpeg_roundtrip, make_layout, make_layout_key
from watermarking.watermark import root_seed, stream_rng


class WatermarkTests(unittest.TestCase):
    def test_block_transforms_and_partial_edges(self):
        image = np.random.default_rng(3).random((19, 25))
        blocks = tf.split_blocks(image, 8)
        self.assertEqual(blocks.shape, (2, 3, 8, 8))
        basis = tf.dct_basis(8)
        coeffs = tf.dct2(blocks, basis)
        reference = dctn(blocks, axes=(-2, -1), norm="ortho")
        assert_allclose(coeffs, reference, atol=1e-13)
        result = tf.restore_blocks(image, tf.idct2(coeffs, basis))
        assert_allclose(result, image, atol=1e-13)
        assert_array_equal(result[16:], image[16:])
        assert_array_equal(result[:, 24:], image[:, 24:])

        fourier = tf.dft2(blocks, tf.dft_basis(8))
        ac = tf.dft_real_ac(fourier)
        self.assertEqual(ac.shape, (2, 3, 63))
        centered = blocks - blocks.mean(axis=(-2, -1), keepdims=True)
        assert_allclose((ac**2).sum(-1), (centered**2).sum((-2, -1)))

    def test_key_domains_and_tile_votes(self):
        settings = Settings(256, hamming=True, period=32, soft=True)
        seed = root_seed("42")
        key = make_layout_key(32, stream_rng(seed, 1))
        repeated = make_layout_key(32, stream_rng(seed, 1))
        other = make_layout_key(32, stream_rng(seed, 4))
        assert_array_equal(key.permutation, repeated.permutation)
        assert_array_equal(key.polarity, repeated.polarity)
        self.assertFalse(np.array_equal(key.permutation, other.permutation))
        layout = make_layout((64, 96), settings, key)
        assert_array_equal(layout.index[:32], layout.index[32:])
        assert_array_equal(layout.sign[:, :-32], layout.sign[:, 32:])
        # Six tiles, with each of 448 slots appearing twice or three times.
        votes = np.bincount(layout.index.ravel())
        assert_array_equal(votes, [18] * 128 + [12] * 320)

    def test_hamming_corrects_one_error_per_word(self):
        messages = np.arange(16, dtype=np.uint8)[:, None]
        bits = np.unpackbits(messages, axis=1)[:, -4:].astype(np.int64).ravel()
        settings = Settings(len(bits), hamming=True)
        encoded = encode_bits(bits, settings)
        for position in range(7):
            with self.subTest(position=position):
                damaged = encoded.copy()
                damaged[position::7] ^= 1
                assert_array_equal(decode_bits(damaged, settings), bits)

        # A missing vote and a weak wrong sign leave enough evidence.
        scores = 2.0 * encoded - 1.0
        scores[0::7] = np.nan
        scores[1::7] *= -0.1
        assert_array_equal(decode_soft(scores, settings), bits)

    def test_blind_registration_after_jpeg_and_asymmetric_crop(self):
        settings = Settings(256, hamming=True, period=32, soft=True)
        key = make_layout_key(32, stream_rng(root_seed(), 1))
        decoder = make_receiver_decoder(settings, JPEG35_TAIL_RECEIVER)
        message = np.arange(32, dtype=np.uint8)
        bits = np.unpackbits(message).astype(np.int64)
        coded = encode_bits(bits, settings)
        marked = marked_png(landscape() / 255.0, decoder, key, coded,
                            tau8=4, embedding_mode=PROTECTED_EMBEDDING)
        jpeg = jpeg_roundtrip(marked, 75)
        _, _, h, w = crop_window(jpeg.shape, 0.75, "origin")
        suspect = crop_pixels(jpeg, 9, 3, h, w) / 255.0
        origin, recovered, best, second = registration(suspect, key, decoder)
        self.assertEqual(origin, (9, 3))
        self.assertGreater(best, second)
        assert_array_equal(np.packbits(recovered), message)

    def test_crop_too_small_for_phase_search(self):
        settings = Settings(256, hamming=True, period=32, soft=True)
        key = make_layout_key(32, stream_rng(root_seed(), 1))
        decoder = make_receiver_decoder(settings, JPEG35_TAIL_RECEIVER)
        # A 256-pixel patch plus up to seven leading pixels is required.
        with self.assertRaises(ValueError):
            registration(np.zeros((262, 320)), key, decoder)


if __name__ == "__main__":
    unittest.main()
