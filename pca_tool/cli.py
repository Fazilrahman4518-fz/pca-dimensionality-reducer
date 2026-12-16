from __future__ import annotations

import argparse
from pathlib import Path

from .pca import load_matrix, pca


def main() -> None:
    parser = argparse.ArgumentParser(description="Reduce numeric data with principal component analysis")
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parent.parent / "data" / "measurements.csv")
    parser.add_argument("--components", type=int, default=2)
    args = parser.parse_args()
    matrix, names = load_matrix(args.data)
    result = pca(matrix, args.components)
    print(f"Rows analyzed: {len(matrix)}")
    print(f"Features: {', '.join(names)}")
    for index, ratio in enumerate(result["explained_variance_ratio"], start=1):
        print(f"PC{index} explained variance: {ratio:.3f}")
    print("Projected data:")
    for row in result["projected"]:
        print(", ".join(f"{value:.3f}" for value in row))


if __name__ == "__main__":
    main()
