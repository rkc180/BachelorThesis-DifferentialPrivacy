# Dithered Quantization for Reducing Cryptographically Secure Pseudorandom Number Generation Overhead in Differential Privacy

A research project investigating the use of dithered quantization to reduce the overhead of cryptographically secure random number generation in differentially private machine learning.

## Overview

This repository contains the source code developed for our bachelor's thesis, *Dithered Quantization for Reducing Cryptographically Secure Pseudorandom Number Generation Overhead in Differential Privacy*.

The project investigates whether the runtime overhead of cryptographically secure pseudorandom number generation (CSPRNG) in differentially private machine learning can be reduced using the Dithered Gaussian mechanism. Generating secure randomness for noise sampling can be computationally expensive at the scale required by modern machine learning. The Dithered Gaussian mechanism uses dithered quantization to reduce random-bit consumption, allowing a configurable trade-off between approximation accuracy and randomness consumption.

The repository includes Python and Cython/C++ implementations of the mechanism, integration with Opacus for differentially private training, correctness tests, and performance benchmarks. Experiments on MNIST compare the Dithered Gaussian mechanism with the standard Gaussian mechanism and investigate the effects of different sampling configurations.

## Table of Contents

- [Features](#features)
- [Tech Stack](#tech-stack)
- [Architecture](#architecture)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Usage](#usage)
- [Implementation](#implementation)
- [Testing](#testing)
- [Results & Performance](#results--performance)

## Features

- **Mechanism Implementation** – Python and Cython implementations of the Dithered Gaussian mechanism to investigate computational performance.
- **DP-SGD Integration** – Integration of the Dithered Gaussian mechanism into Opacus' implementation of differentially private stochastic gradient descent (DP-SGD).
- **Secure Randomness Generation** – Cryptographically secure pseudorandom number generation using torchcsprng.
- **Comparative Evaluation** – Comparison of the Dithered Gaussian and standard Gaussian mechanisms in terms of runtime, randomness consumption, and model accuracy.
- **Parameter Analysis** – Investigation of the impact of the quantization parameter alpha on randomness consumption and model accuracy.
- **Performance Benchmarking** – Evaluation of sampling performance, bit-buffer sizes, and sampling worker configurations.
- **MNIST Experiments** – End-to-end evaluation of both mechanisms during differentially private neural network training.
- **Correctness Testing** – Automated tests for the core algorithms using pytest.
- **Reproducibility** – Scripts for reproducing experiments, benchmarks, and figures.

## Tech Stack

| Category | Technologies |
| --- | --- |
| Languages | Python, Cython |
| Python Libraries | NumPy, SciPy, PyTorch, Opacus, torchcsprng, Matplotlib, pytest |
| Build Tools | setuptools, Cython |
| Package Management | pip |
| Version Control | Git |

## Architecture

The project separates noise generation, integration with Opacus, machine learning experiments, and performance evaluation. The Python and Cython/C++ implementations provide alternative implementations of the Dithered Gaussian mechanism, while the standard Gaussian mechanism provides a reference for comparison.

The following diagram illustrates the high-level experimental workflow:

```mermaid
flowchart TD
    A[Cryptographically secure randomness] --> B[Standard Gaussian mechanism]
    A --> C[Dithered Gaussian mechanism]
    C --> D[Python implementation]
    C --> E[Cython/C++ implementation]
    D --> F[Opacus integration]
    E --> F
    B --> G[Differentially private training]
    F --> G
    H[MNIST dataset] --> G
    G --> I[Model evaluation]
    I --> J[Experimental results and plots]
    D --> K[Sampling benchmarks]
    E --> K
    K --> J
```

## Project Structure

```text
.
├── pythonImp/                   # Python implementation of the mechanism
├── cythonImp/                   # Cython/C++ implementation of the mechanism
│   └── opacusCYTHON.pyx         # Cython implementation used with Opacus
├── Testing/                     # Correctness tests and microbenchmarks
│   ├── automatic/               # Automated correctness tests
│   └── speedTests/              # Sampling and bit-buffer performance benchmarks
│       └── runAllSpeedTests.py  # Aggregate speed benchmark runner
├── results/                     # Generated benchmark results and plot data
├── data/                        # MNIST data, downloaded when needed
├── networkCommon.py             # Shared MNIST model, data loading, and evaluation helpers
├── OpacusConnect.py             # Integration of the mechanism with Opacus
├── opacusPYTHON.py              # Python implementation used with Opacus
├── final_runs.py                # Main comparison of Gaussian mechanisms on MNIST
├── compareSpeedParameters.py    # Sampling worker and buffer-size benchmarks
├── final_alpha_plot.py          # Alpha and accuracy experiments and plots
├── testExampleReport.py         # Example figures used in the thesis
└── README.md                    # Project documentation
```

## Getting Started

### Prerequisites

- Python and pip.
- Git (for cloning the repository and installing `torchcsprng` from source).
- A C/C++ build toolchain compatible with the local Python and PyTorch installation.
- Internet access for downloading dependencies and the MNIST dataset.

### Installation

#### 1. Clone the Repository

Replace `REPOSITORY_URL` with the URL of this GitHub repository:

```bash
git clone REPOSITORY_URL
cd REPOSITORY_DIRECTORY
```

Replace `REPOSITORY_DIRECTORY` with the name of the cloned directory.

#### 2. Install Dependencies

Install the regular Python dependencies:

```bash
pip install numpy scipy matplotlib torch torchvision opacus cython setuptools pytest
```

#### 3. Install torchcsprng

The project requires `torchcsprng` version 0.3.0 or later. Install it from source because the required version is not available through the regular PyPI release used for the project:

```bash
pip install git+https://github.com/pytorch/torchcsprng.git
```

Verify that the package can be imported:

```bash
python -c "import torchcsprng; print('torchcsprng imported successfully')"
```

#### 4. Build the Cython Extension

Build the Cython extension in place from the project root:

```bash
cd cythonImp
python setup.py build_ext --inplace
cd ..
```

### Data Preparation

The experiments use the MNIST dataset, which is automatically downloaded when the training script is executed for the first time. No manual dataset preparation is required.

## Usage

Run the following commands from the project root. Experimental results are saved in the `results/` directory or printed to the console.

### Select the Implementation

To switch between the Python and Cython implementations used with Opacus, change the function call in `OpacusConnect.py` (line 310 in the original implementation) according to the accompanying comments.

### Main Experiments

Run the main benchmark comparing the Dithered Gaussian mechanism with the standard Gaussian mechanism on MNIST:

```bash
python final_runs.py
```

### Alpha and Accuracy Experiments

Run the experiments investigating the effect of alpha on accuracy and generate the corresponding plots:

```bash
python final_alpha_plot.py
```

### Sampling Configuration Benchmarks

Compare the performance of different sampling worker and bit-buffer size configurations:

```bash
python compareSpeedParameters.py
```

### Reproduce Example Figures

Generate the example figures used in the thesis:

```bash
python testExampleReport.py
```

### Individual Speed Benchmarks

Run the aggregate speed benchmark suite:

```bash
python -m Testing.speedTests.runAllSpeedTests
```

The individual benchmark scripts in `Testing/speedTests/` can also be executed separately.

## Implementation

### Dithered Gaussian Mechanism

Differentially private machine learning uses calibrated noise to protect individual training examples. The project implements the Dithered Gaussian mechanism as an alternative to standard Gaussian noise generation, investigating whether quantization can reduce the amount of cryptographically secure randomness required.

The parameter alpha provides a way to investigate the trade-off between approximation accuracy and random-bit consumption.

### Python and Cython Implementations

The project provides two implementations of the mechanism: a Python implementation and a Cython/C++ implementation. This allows the computational performance of the implementations to be compared and the effects of implementation overhead to be investigated.

### Opacus Integration

`OpacusConnect.py` integrates the Dithered Gaussian mechanism into the differentially private training workflow. The Python and Cython implementations can be selected for experiments, while `networkCommon.py` contains shared model, data loading, and evaluation utilities for the MNIST experiments.

### Sampling and Bit-Buffer Configuration

The project includes microbenchmarks and experiments investigating the performance of noise sampling and the effect of different sampling worker counts and bit-buffer sizes.

## Testing

### Correctness Tests

Run the automated correctness tests for the core algorithms from the project root:

```bash
python -m pytest Testing/automatic/
```

### Performance Benchmarks

The benchmark suite in `Testing/speedTests/` evaluates sampling and bit-buffer performance. Run the entire suite using:

```bash
python -m Testing.speedTests.runAllSpeedTests
```

## Results & Performance

The experimental evaluation compares the Dithered Gaussian mechanism with the standard Gaussian mechanism in terms of performance in differentially private MNIST training. Additional experiments investigate the alpha/accuracy trade-off and the effect of sampling worker and bit-buffer configurations on sampling performance.

| Experiment | Evaluation focus | Reproduction script |
| --- | --- | --- |
| Gaussian mechanism comparison | Training performance and model accuracy on MNIST | `final_runs.py` |
| Alpha experiments | Effect of alpha on accuracy | `final_alpha_plot.py` |
| Sampling configuration | Effect of worker and buffer-size parameters on performance | `compareSpeedParameters.py` |
| Microbenchmarks | Sampling and bit-buffer performance | `Testing/speedTests/runAllSpeedTests.py` |

Generated benchmark data and plots are saved in the `results/` directory or printed to the console. The numerical findings and interpretation are presented in the bachelor's thesis.
