import unittest

from pca_tool.pca import covariance, dominant_eigenvector, normalize, pca


class PCATests(unittest.TestCase):
    def test_normalize(self):
        result = normalize([3, 4])
        self.assertAlmostEqual(result[0], 0.6)
        self.assertAlmostEqual(result[1], 0.8)

    def test_covariance_diagonal(self):
        matrix = [[-1, -1], [0, 0], [1, 1]]
        cov = covariance(matrix)
        self.assertAlmostEqual(cov[0][0], 1.0)
        self.assertAlmostEqual(cov[0][1], 1.0)

    def test_dominant_eigenvector(self):
        vector, value = dominant_eigenvector([[2, 0], [0, 1]])
        self.assertAlmostEqual(abs(vector[0]), 1.0, places=3)
        self.assertAlmostEqual(value, 2.0, places=3)

    def test_pca_returns_projection(self):
        result = pca([[1, 2], [2, 4], [3, 6]], components=1)
        self.assertEqual(len(result["projected"]), 3)
        self.assertGreater(result["explained_variance_ratio"][0], 0.99)

    def test_invalid_components(self):
        with self.assertRaises(ValueError):
            pca([[1, 2], [2, 3]], components=3)


if __name__ == "__main__":
    unittest.main()
