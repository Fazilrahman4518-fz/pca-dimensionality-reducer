# PCA dimensionality reducer

A dependency-free Python implementation of Principal Component Analysis (PCA). It transforms correlated numeric features into a smaller set of components that preserve as much variance as possible.

## Problem statement

Datasets can contain many related features, making analysis harder to visualize and increasing storage or modeling cost. PCA creates compact features that summarize the strongest directions of variation.

## Objectives

- Center data before analysis.
- Calculate a covariance matrix.
- Find dominant eigenvectors with power iteration.
- Project observations onto principal components.
- Report explained-variance ratios.

## Domain and difficulty

- **Domain:** Data science and unsupervised machine learning
- **Difficulty:** Intermediate
- **Learning focus:** Dimensionality reduction, covariance, eigenvectors, variance, matrix operations, and numerical iteration

## Features

- Loads numeric CSV features.
- Centers observations by subtracting feature means.
- Builds a covariance matrix.
- Extracts components with power iteration and deflation.
- Projects rows into a lower-dimensional space.
- Reports explained variance.
- Uses only Python's standard library.
- Includes five unit tests.

## Technology stack

- Python 3.10 or newer
- Python standard library only
- `unittest`

## Mathematical intuition

PCA first centers every feature around zero. The covariance matrix records how features vary together:

```text
Cov(X, Y) = sum((Xi - mean(X)) * (Yi - mean(Y))) / (n - 1)
```

An eigenvector of the covariance matrix gives a direction in feature space. Its eigenvalue indicates the variance along that direction. PCA selects the direction with the largest eigenvalue as the first principal component.

The implementation uses power iteration. It repeatedly multiplies a vector by the covariance matrix and normalizes it. The vector converges toward the dominant eigenvector. Deflation removes the found component before searching for the next one.

The explained-variance ratio is:

```text
component eigenvalue / total covariance-matrix diagonal
```

## Project structure

```text
.
├── data/
│   └── measurements.csv
├── pca_tool/
│   ├── __init__.py
│   ├── cli.py
│   └── pca.py
├── tests/
│   └── test_pca.py
├── .gitignore
├── README.md
└── requirements.txt
```

## Installation

```bash
git clone https://github.com/Fazilrahman4518-fz/pca-dimensionality-reducer.git
cd pca-dimensionality-reducer
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
```

No third-party packages are required.

## Run the project

```bash
python -m pca_tool.cli --data data/measurements.csv --components 2
```

Example output:

```text
Rows analyzed: 8
Features: height, weight, arm_span
PC1 explained variance: 0.999
PC2 explained variance: 0.001
```

The input CSV must contain an optional `id` column and one or more numeric feature columns.

## Test the project

```bash
python -m unittest discover -s tests -v
```

## Limitations

- Power iteration is a teaching implementation and may need more numerical safeguards.
- The project supports numeric features only.
- Feature scaling is not automatic, so different units can affect PCA.
- The sample dataset is small and highly correlated.
- PCA components can be harder to interpret than the original features.

## Future improvements

- Add standardization and missing-value handling.
- Add convergence tolerance and component-sign stabilization.
- Add CSV export for projected data.
- Compare results with a trusted numerical library.
- Add a visualization of the projected observations.

## License

This project is provided for educational use. The sample data is synthetic.
