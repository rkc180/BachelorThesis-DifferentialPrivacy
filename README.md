# Dithered Quantization for Reducing Cryptographically Secure Pseudorandom Number Generation Overhead in Differential Privacy

A research project investigating the use of dithered quantization to reduce the overhead of cryptographically secure random number generation in differentially private machine learning.

## Overview

This repository contains the source code developed for our bachelor's thesis at the Department of Computer Science (DIKU), University of Copenhagen, completed in June 2026 under the supervision of Professor Rasmus Pagh.

The project investigates whether the Dithered Gaussian mechanism can reduce the runtime overhead of cryptographically secure pseudorandom number generation (CSPRNG) in differentially private machine learning. Standard Gaussian noise generation consumes substantial amounts of secure randomness. Dithered quantization instead produces discrete outputs with low private entropy, enabling direct sampling using fewer random bits at the cost of quantization error.

We implement the mechanism in Python and Cython/C++, develop an improved Knuth–Yao sampling algorithm using a compressed probability matrix, and integrate the mechanism into Opacus' implementation of differentially private stochastic gradient descent (DP-SGD). Experiments on MNIST evaluate runtime, random-bit consumption, and model accuracy against the standard Gaussian mechanism.

The Cython implementation reduced the measured training-step overhead relative to the standard Gaussian mechanism with a non-cryptographic PRNG from 59% to 3% on CPU and from 39% to 19% on GPU. However, the probability approximations used in the implementation weaken the privacy guarantee; this repository is a research prototype, not a production-ready privacy mechanism.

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
- [Authors](#authors)

## Features

- **Mechanism Implementation** – Python and Cython/C++ implementations of the Dithered Gaussian mechanism, sampling directly from its induced integer distribution.
- **Randomness-Efficient Sampling** – Knuth–Yao sampling using a custom compressed probability matrix to reduce sampling time without increasing the random-bit requirements of the sampling procedure.
- **Secure Randomness Generation** – Buffered cryptographically secure pseudorandom bits using `torchcsprng`.
- **Distribution Caching** – Discretization and caching of probability distributions and compressed probability matrices to avoid repeated construction.
- **Parallel Sampling** – Multiprocessing in Python and multithreading with shared caches in Cython.
- **DP-SGD Integration** – Replacement of the standard Gaussian perturbation step in Opacus with the Dithered Gaussian mechanism.
- **CPU–GPU Data Transfer** – Contiguous buffers, pinned memory, and shared-memory tensor/array views to reduce transfer and copying overhead.
- **Comparative Evaluation** – CPU and GPU training benchmarks on MNIST comparing the mechanisms in terms of runtime, random-bit consumption, and model accuracy.
- **Parameter Analysis** – Experiments investigating quantization spacing, lot size, sampling worker counts, and bit-buffer sizes.
- **Correctness Testing** – Automated tests for the core algorithms using pytest.
- **Reproducibility** – Scripts for reproducing experiments, benchmarks, and figures.

## Tech Stack

| Category | Technologies |
| --- | --- |
| Languages | Python, Cython, C++ |
| Python Libraries | NumPy, SciPy, PyTorch, torchvision, Opacus, torchcsprng, Matplotlib, pytest |
| Build Tools | setuptools, Cython, C/C++ toolchain |
| Parallel Execution | Python multiprocessing, native threads in Cython |
| Compute | CPU, GPU (PyTorch) |
| Package Management | pip |
| Version Control | Git |

## Architecture

The implementation integrates the Dithered Gaussian mechanism at the gradient perturbation step of Opacus' DP-SGD optimizer. The standard Gaussian mechanism serves as a reference, with both ordinary and cryptographically secure PRNG configurations. The Dithered Gaussian implementations perform sampling on the CPU, even when the neural network is trained on the GPU.

```mermaid
flowchart TD
    A[MNIST dataset] --> B[PyTorch model: forward and backward passes]
    B --> C[Opacus: clip and aggregate per-example gradients]
    C --> D{Mechanism selection}
    D --> E[Standard Gaussian mechanism]
    R[PRNG or CSPRNG] --> E
    D --> F[Flatten gradients into contiguous buffer]
    F --> G[Compute dither and fractional offsets]
    G --> H[Cached integer distributions and probability matrices]
    H --> I[Parallel Knuth-Yao sampling]
    J[CSPRNG bit buffer] --> I
    I --> K[Reconstruct dithered output and restore tensor shapes]
    E --> L[Scale gradients and update model parameters]
    K --> L
    L --> M[Training metrics and test accuracy]
```

The Python and Cython/C++ backends implement the same mechanism using different parallel execution and memory-management strategies.

## Project Structure

```text
.
├── pythonImp/                   # Python implementation of the mechanism
├── cythonImp/                   # Cython/C++ implementation of the mechanism
│   ├── opacusCYTHON.pyx          # Cython implementation used with Opacus
│   └── setup.py                  # Extension build configuration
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
├── final_alpha_plot.py          # Quantization spacing and accuracy experiments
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

The original project requires `torchcsprng` version 0.3.0 or later, installed from source:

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

The dependency versions and build compatibility have not been pinned in these instructions. A compatible Python, PyTorch, compiler, and `torchcsprng` combination is required.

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

Run the experiments investigating the effect of quantization spacing (alpha) and lot size on test accuracy:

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

Conceptually, the mechanism adds Gaussian noise and then rounds the result onto a randomly shifted grid with spacing $\alpha$. The rounding is a post-processing operation on the ideal Gaussian mechanism. Rather than generating a continuous Gaussian value and then rounding it, the implementation derives the integer distribution of the number of grid steps and samples directly from that distribution.

Increasing $\alpha$ reduces private entropy and therefore the number of secure random bits needed, but increases quantization error. The implementation uses a finite set of likely integer outcomes with tail sentinels representing the remaining probability mass. If a tail is selected, sampling continues from the corresponding conditional tail distribution.

### Optimized Knuth–Yao Sampling

The Knuth–Yao algorithm samples discrete distributions efficiently in terms of random-bit consumption. We introduce a compressed probability matrix that stores the outcome indices corresponding to nonzero bits in each column of the original probability matrix. This replaces the inner scan over outcomes with constant-time indexing and length checks.

For $n$ outcomes and $v$ probability bits, the sampling traversal changes from $O(nv)$ to $O(v)$ per attempt, excluding matrix construction and resampling. With a fixed precision of 64 bits, the traversal is constant time with respect to the number of outcomes. Finite-precision truncation is handled by restarting sampling when the traversal reaches unassigned probability mass.

### Bit Buffers and Caching

Random words are generated in batches and stored in a bit buffer, amortizing calls to the secure random number generator. Both lazy bit extraction and eager unpacking are investigated.

The fractional offsets used to construct the integer distributions are discretized on a grid of 512 cells. Distributions and their compressed probability matrices can therefore be precomputed and reused, avoiding repeated probability calculations. Tail distributions are expanded when needed and cached. Discretization and finite-precision probabilities introduce approximation errors that must be accounted for in the privacy analysis.

### Parallel Python and Cython Implementations

The gradient array is partitioned into chunks processed by separate workers. The Python backend uses processes with separate address spaces and prebuilt caches. The Cython backend releases the GIL to use native threads with shared caches, protecting writes to the lazily constructed tail cache using a mutex.

### Opacus Integration

`OpacusConnect.py` overrides the Gaussian perturbation function in Opacus' DP-SGD optimizer. Aggregated clipped gradients are flattened, passed to the selected Dithered Gaussian backend, and restored to their original tensor shapes. The remaining optimizer operations and privacy accountant are left unchanged.

For GPU training, the gradients are transferred to the CPU in a single contiguous buffer rather than many individual transfers. Pinned memory and shared-memory NumPy/PyTorch views reduce unnecessary copying. The resulting perturbed gradients are transferred back to the GPU before the parameter update.

The unchanged accountant reports the privacy parameters of the ideal mechanism; it does not account for the additional approximation errors introduced by this implementation.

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

### Experimental Setup

The mechanisms were evaluated on MNIST using a feedforward neural network with one hidden layer of 1,000 units. The main runtime experiments ran for 100 epochs (24,400 training steps per configuration).

| Parameter | Value |
| --- | --- |
| Dataset | MNIST (60,000 training examples) |
| Noise multiplier ($z$) | 2 |
| Gradient clipping norm ($C$) | 4 |
| Lot size ($L$) | 245 |
| Quantization spacing ($\alpha$) | 13 |
| Target $\delta$ | $10^{-7}$ |
| Initial learning rate | 0.1, decreasing linearly to 0.052 over the first 10 epochs |

### Training Runtime and Accuracy

The following results are reported in Tables 4.2 and 4.3 of the thesis. Runtime values are mean milliseconds per training step ± standard deviation. Runtime factors are relative to the standard Gaussian mechanism with an ordinary PRNG on the same device.

| Mechanism | CPU step time (ms) | CPU factor | CPU test accuracy | GPU step time (ms) | GPU factor | GPU test accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gaussian (PRNG) | 111.72 ± 9.18 | 1.00× | 91.22% | 16.79 ± 2.64 | 1.00× | 91.33% |
| Gaussian (CSPRNG) | 177.90 ± 14.22 | 1.59× | 91.13% | 23.32 ± 2.93 | 1.39× | 90.92% |
| Dithered Gaussian (Python, CSPRNG) | 166.19 ± 9.60 | 1.49× | 89.32% | 76.02 ± 4.71 | 4.53× | 89.30% |
| Dithered Gaussian (Cython, CSPRNG) | **115.31 ± 9.10** | **1.03×** | 89.33% | **20.01 ± 2.92** | **1.19×** | 89.19% |

The Cython implementation reduced average training-step time by approximately 35% on CPU and 14% on GPU compared with the standard Gaussian mechanism using a CSPRNG. The Python implementation improved CPU runtime but was slower on GPU, where CPU-bound sampling and transfer overhead outweighed its reduced randomness consumption.

### Gradient Perturbation Runtime

| Mechanism | CPU perturbation time (ms) | GPU-training perturbation time (ms) |
| --- | ---: | ---: |
| Gaussian (PRNG) | 2.39 | 0.24 |
| Gaussian (CSPRNG) | 65.71 | 5.48 |
| Dithered Gaussian (Python, CSPRNG) | 55.74 | 52.04 |
| Dithered Gaussian (Cython, CSPRNG) | **4.97** | **2.76** |

### Randomness Consumption

| Mechanism | Secure random bits per computed value |
| --- | ---: |
| Gaussian (Opacus CSPRNG configuration studied) | 640 |
| Dithered Gaussian (Python) | 2.46 (mean) |
| Dithered Gaussian (Cython) | 2.46 (mean) |

At $\alpha = 13$, both implementations consumed an average of 2.46 random bits per computed value, compared with the thesis's reference consumption of 640 bits per Gaussian value in the tested Opacus CSPRNG configuration. This corresponds to approximately 260 times fewer bits for this configuration, not a universal bound on Gaussian sampling.

### Sampling and Caching Benchmarks

| Optimization | Python speedup | Cython speedup |
| --- | ---: | ---: |
| Compressed probability matrix sampling vs. original Knuth–Yao traversal | ~5× | ~10.4× |
| Prebuilding a cache and reusing distributions vs. recomputing on each call | ~99× | ~41× |

These microbenchmark speedups measure individual components, not the overall training runtime (Sections 3.3 and 3.5 of the thesis).

### Quantization and Accuracy Trade-off

A sweep of 39 quantization spacings in the range [1, 768], with lot sizes of 60, 120, and 245, was used to investigate model accuracy. Larger lot sizes tolerated coarser quantization because averaging the aggregated gradients reduces the effective grid spacing. Based on the sweep, $\alpha = 13$ was selected for the runtime experiments with $L = 245$.

### Key Findings

- **Reduced CSPRNG Overhead** – The Cython implementation reduced the training-step overhead from 59% to 3% on CPU and from 39% to 19% on GPU relative to the ordinary-PRNG Gaussian baseline.
- **Randomness Efficiency** – Both implementations consumed an average of 2.46 bits per computed value in the main experiments.
- **Faster Sampling** – The compressed probability matrix substantially accelerated Knuth–Yao sampling, with a measured 10.4× speedup in Cython.
- **Accuracy Trade-off** – The Dithered Gaussian implementations reduced test accuracy by approximately two percentage points compared with the standard Gaussian mechanism.
- **Device-Dependent Performance** – Sampling is CPU-bound, including during GPU training. Cython improves runtime on both devices, whereas the Python backend does not improve GPU training runtime.

### Limitations and Privacy Guarantee

The ideal Dithered Gaussian mechanism preserves the Gaussian mechanism's differential privacy guarantee through post-processing. The practical implementation, however, samples from an approximation of the intended distribution because of floating-point errors, truncation of probability representations, resampling, and discretization for caching. These errors require an additional contribution to $\delta$ to establish a valid privacy guarantee.

The unchanged Opacus accountant reported $\varepsilon \approx 1.67$ at $\delta = 10^{-7}$ for the main runs, but this is the nominal accounting result and does not establish an equivalent guarantee for the approximate sampler. The thesis also discusses the additional privacy cost of tuning $\alpha$ when performed on private data. The implementation is intended for research and benchmarking, not deployment with sensitive data without further privacy analysis.

The runtime and accuracy values above are the original thesis measurements; they may vary with hardware, software versions, and randomness during training.

## Authors

- Christoffer H. Andersen
- Andreas V. Welsch Zacchi

**Supervisor:** Professor Rasmus Pagh, Department of Computer Science, University of Copenhagen.
