"""Correctness of the LSI core: every fast implementation must match the
literal nested-loop definition, and the system must actually be linear and
shift-invariant."""

import unittest

import numpy as np

from lsi import conv
from lsi.data import shift

RNG = np.random.default_rng(1234)
ATOL = 1e-9


def rand(*shape):
    return RNG.standard_normal(shape)


class TestShapes(unittest.TestCase):
    def test_output_shapes(self):
        x, h = rand(10, 12), rand(3, 4)
        self.assertEqual(conv.correlate2d(x, h, "valid").shape, (8, 9))
        self.assertEqual(conv.correlate2d(x, h, "full").shape, (12, 15))
        self.assertEqual(conv.correlate2d(x, h, "same").shape, (10, 12))

    def test_batch_and_bank_axes(self):
        x, h = rand(5, 9, 9), rand(3, 4, 4)
        self.assertEqual(conv.correlate2d(x, h).shape, (5, 3, 6, 6))
        self.assertEqual(conv.correlate2d(x[0], h).shape, (3, 6, 6))
        self.assertEqual(conv.correlate2d(x, h[0]).shape, (5, 6, 6))
        self.assertEqual(conv.correlate2d_fft(x, h).shape, (5, 3, 6, 6))

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            conv.correlate2d(rand(5, 5), rand(3, 3), "bogus")
        with self.assertRaises(ValueError):
            conv.correlate2d(rand(3, 3), rand(5, 5), "valid")
        with self.assertRaises(ValueError):
            conv.correlate2d(rand(2, 2, 2, 2), rand(3, 3))


class TestAgainstDirectLoop(unittest.TestCase):
    """im2col and FFT versions vs. the literal definition, all modes,
    odd and even and non-square kernels."""

    KERNELS = [(1, 1), (3, 3), (4, 4), (2, 5), (5, 2), (7, 7)]

    def test_im2col_matches_direct(self):
        x = rand(2, 11, 9)
        for kh, kw in self.KERNELS:
            h = rand(3, kh, kw)
            for mode in conv.MODES:
                with self.subTest(k=(kh, kw), mode=mode):
                    np.testing.assert_allclose(
                        conv.correlate2d(x, h, mode), conv.correlate2d_direct(x, h, mode), atol=ATOL)

    def test_fft_matches_direct(self):
        x = rand(2, 11, 9)
        for kh, kw in self.KERNELS:
            h = rand(3, kh, kw)
            for mode in conv.MODES:
                with self.subTest(k=(kh, kw), mode=mode):
                    np.testing.assert_allclose(
                        conv.correlate2d_fft(x, h, mode), conv.correlate2d_direct(x, h, mode), atol=ATOL)

    def test_kernel_same_size_as_input(self):
        # Full-size template + valid mode = a single inner product <x, h>.
        x, h = rand(4, 8, 8), rand(3, 8, 8)
        y = conv.correlate2d(x, h, "valid")
        self.assertEqual(y.shape, (4, 3, 1, 1))
        np.testing.assert_allclose(y[:, :, 0, 0], x.reshape(4, -1) @ h.reshape(3, -1).T, atol=ATOL)

    def test_chunking_does_not_change_result(self):
        x, h = rand(7, 10, 10), rand(2, 3, 3)
        full = conv.correlate2d(x, h, "same")
        chunked = conv.correlate2d(x, h, "same", max_chunk_bytes=1)  # one example per chunk
        np.testing.assert_allclose(full, chunked, atol=ATOL)

    def test_float32_preserved(self):
        x, h = rand(6, 6).astype(np.float32), rand(3, 3).astype(np.float32)
        self.assertEqual(conv.correlate2d(x, h).dtype, np.float32)
        self.assertEqual(conv.correlate2d_fft(x, h).dtype, np.float32)


class TestCircular(unittest.TestCase):
    def test_fft_circular_matches_direct(self):
        x = rand(2, 9, 10)
        for kh, kw in [(1, 1), (3, 3), (4, 2), (9, 10)]:
            h = rand(3, kh, kw)
            with self.subTest(k=(kh, kw)):
                np.testing.assert_allclose(
                    conv.correlate2d_fft(x, h, circular=True),
                    conv.correlate2d_circular_direct(x, h), atol=ATOL)

    def test_circular_equals_linear_in_interior(self):
        # Away from the edges no wrap-around happens, so circular == linear "valid".
        x, h = rand(12, 12), rand(3, 3)
        circ = conv.correlate2d_fft(x, h, circular=True)
        np.testing.assert_allclose(circ[:10, :10], conv.correlate2d(x, h, "valid"), atol=ATOL)

    def test_circular_wraps_around(self):
        # An impulse at the bottom-right corner shows up at the top-left of the
        # circular output (wrap-around) but not in the linear one.
        x = np.zeros((8, 8))
        x[0, 0] = 1.0
        h = np.ones((3, 3))
        circ = conv.correlate2d_fft(x, h, circular=True)
        lin = conv.correlate2d(x, h, "same")
        self.assertAlmostEqual(circ[-1, -1], 1.0)  # x[0,0] reached from (7,7) via wrap
        self.assertAlmostEqual(lin[-1, -1], 0.0)

    def test_zero_padding_removes_wraparound(self):
        # Circular correlation on a canvas padded with >= kh-1 zeros = linear correlation.
        x, h = rand(6, 6), rand(3, 3)
        xp = np.pad(x, ((0, 2), (0, 2)))
        circ = conv.correlate2d_fft(xp, h, circular=True)
        lin_full = conv.correlate2d(x, h, "full")  # (8, 8), index offset by kh-1
        np.testing.assert_allclose(np.roll(circ, (2, 2), axis=(0, 1)), lin_full, atol=ATOL)


class TestLSIProperties(unittest.TestCase):
    def test_linearity(self):
        x1, x2, h = rand(10, 10), rand(10, 10), rand(2, 4, 4)
        a, b = 2.5, -0.7
        for f in (conv.correlate2d, conv.correlate2d_fft):
            np.testing.assert_allclose(
                f(a * x1 + b * x2, h, "same"),
                a * f(x1, h, "same") + b * f(x2, h, "same"), atol=1e-8)

    def test_shift_equivariance(self):
        # A small blob inside a large zero canvas: shift the input and the output
        # shifts by exactly the same amount (as long as nothing touches the edge).
        x = np.zeros((30, 30))
        x[12:18, 11:17] = rand(6, 6)
        h = rand(2, 5, 5)
        y = conv.correlate2d(x, h, "same")
        for dy, dx in [(0, 3), (-4, 0), (2, -5), (6, 6)]:
            with self.subTest(shift=(dy, dx)):
                y_shifted_input = conv.correlate2d(shift(x, dy, dx), h, "same")
                np.testing.assert_allclose(y_shifted_input, shift(y, dy, dx), atol=ATOL)

    def test_convolution_is_flipped_correlation(self):
        x, h = rand(7, 7), rand(3, 3)
        # True convolution of an impulse returns the kernel itself (impulse response).
        delta = np.zeros((5, 5))
        delta[2, 2] = 1.0
        np.testing.assert_allclose(conv.convolve2d(delta, h, "same"), np.pad(h, 1), atol=ATOL)
        # And the two methods agree.
        np.testing.assert_allclose(
            conv.convolve2d(x, h, "full"), conv.convolve2d(x, h, "full", method="fft"), atol=ATOL)

    def test_convolution_commutes(self):
        a, b = rand(6, 6), rand(4, 4)
        np.testing.assert_allclose(conv.convolve2d(a, b, "full"), conv.convolve2d(b, a, "full"), atol=ATOL)


class TestPatches(unittest.TestCase):
    def test_patches_are_gradient_of_output(self):
        # y[m,n] = <patch[m,n], h>, so patch[m,n] = d y[m,n] / d h.
        x, h = rand(9, 9), rand(3, 3)
        P = conv.extract_patches(x, 3, 3, "same")
        y = conv.correlate2d(x, h, "same")
        self.assertEqual(P.shape, (9, 9, 3, 3))
        np.testing.assert_allclose(np.einsum("mnij,ij->mn", P, h), y, atol=ATOL)


if __name__ == "__main__":
    unittest.main()
