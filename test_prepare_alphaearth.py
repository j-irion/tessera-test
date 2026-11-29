import unittest

import numpy as np

from prepare_alphaearth import dequantize, normalize_vectors


class AlphaEarthTest(unittest.TestCase):
    def test_dequantize_masks_spatial_missing_pixels(self):
        raw = np.ones((64, 3, 5), dtype=np.int8)
        raw[:, 1, 2] = -128
        raw[:, 0, 0] = 127
        raw[:, 0, 1] = -127
        result = dequantize(raw)
        self.assertEqual(result.shape, (3, 5, 64))
        self.assertTrue(np.isnan(result[1, 2]).all())
        self.assertTrue(np.isfinite(result[0, 2]).all())
        np.testing.assert_allclose(result[0, 0, 0], (127 / 127.5) ** 2)
        np.testing.assert_allclose(result[0, 1, 0], -(127 / 127.5) ** 2)

    def test_unit_vector_normalization_and_invalid_mask(self):
        values = np.array([[[3., 1.], [1., 0.]], [[4., 0.], [1., 0.]]], dtype=np.float32)
        result, valid = normalize_vectors(values, np.array([[True, True], [True, False]]))
        np.testing.assert_allclose(result[:, 0, 0], [0.6, 0.8])
        np.testing.assert_allclose(result[:, 1, 0], [1 / np.sqrt(2), 1 / np.sqrt(2)])
        self.assertTrue(valid.tolist() == [[True, True], [True, False]])
        np.testing.assert_array_equal(result[:, 1, 1], [0, 0])


if __name__ == "__main__":
    unittest.main()
