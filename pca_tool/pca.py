"""A small PCA implementation using only the Python standard library."""
from __future__ import annotations

import csv
import math
from pathlib import Path


def load_matrix(path: str | Path) -> tuple[list[list[float]], list[str]]:
    with Path(path).open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError("The dataset is empty")
    names = [name for name in rows[0] if name != "id"]
    if not names:
        raise ValueError("At least one feature column is required")
    return [[float(row[name]) for name in names] for row in rows], names


def column_means(matrix: list[list[float]]) -> list[float]:
    if not matrix:
        raise ValueError("matrix must not be empty")
    width = len(matrix[0])
    return [sum(row[i] for row in matrix) / len(matrix) for i in range(width)]


def center(matrix: list[list[float]]) -> tuple[list[list[float]], list[float]]:
    means = column_means(matrix)
    return [[value - means[i] for i, value in enumerate(row)] for row in matrix], means


def covariance(centered: list[list[float]]) -> list[list[float]]:
    if len(centered) < 2:
        raise ValueError("at least two rows are required")
    width = len(centered[0])
    return [[sum(row[i] * row[j] for row in centered) / (len(centered) - 1) for j in range(width)] for i in range(width)]


def mat_vec(matrix: list[list[float]], vector: list[float]) -> list[float]:
    return [sum(value * component for value, component in zip(row, vector)) for row in matrix]


def normalize(vector: list[float]) -> list[float]:
    length = math.sqrt(sum(value * value for value in vector))
    if length == 0:
        raise ValueError("cannot normalize a zero vector")
    return [value / length for value in vector]


def dominant_eigenvector(matrix: list[list[float]], iterations: int = 100) -> tuple[list[float], float]:
    vector = normalize([1.0] * len(matrix))
    for _ in range(iterations):
        vector = normalize(mat_vec(matrix, vector))
    eigenvalue = sum(a * b for a, b in zip(vector, mat_vec(matrix, vector)))
    return vector, eigenvalue


def pca(matrix: list[list[float]], components: int = 2) -> dict[str, object]:
    if components < 1 or components > len(matrix[0]):
        raise ValueError("components must be between 1 and the number of features")
    centered, means = center(matrix)
    covariance_matrix = covariance(centered)
    vectors, values = [], []
    working = [row[:] for row in covariance_matrix]
    for _ in range(components):
        vector, value = dominant_eigenvector(working)
        vectors.append(vector); values.append(value)
        for i in range(len(working)):
            for j in range(len(working)):
                working[i][j] -= value * vector[i] * vector[j]
    projected = [[sum(row[i] * vector[i] for i in range(len(vector))) for vector in vectors] for row in centered]
    total_variance = sum(covariance_matrix[i][i] for i in range(len(covariance_matrix)))
    explained = [value / total_variance if total_variance else 0.0 for value in values]
    return {"means": means, "components": vectors, "eigenvalues": values, "explained_variance_ratio": explained, "projected": projected}
