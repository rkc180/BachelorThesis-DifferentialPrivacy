import numpy as np
import torch
import torchcsprng as csprng

from cy.BitStream import BitBuffer
from cy.buildDiscreteGaussian import build_discrete_gaussian_symmetrical
from cy.snapToGrid import fill_snapped_points_affine_gamma

from pythonTorch.knuthYao import get_rows_by_col, knuth_yao_redraw_fast_inlined
from pythonTorch.BitBuffer import UnpackedBitBuffer

use_gpu = torch.cuda.is_available()
num_simulations=1_000_000
r=0.0
sigma=1.0
mass_threshold=0.99
max_bits=64
words_per_batch=1 << 16

def _format_outcome(value):
    if np.isneginf(value):
        return "-inf"
    if np.isposinf(value):
        return "+inf"
    if float(value).is_integer():
        return str(int(value))
    return f"{value:.6f}"


def _add_sample_count(counts, finite_outcomes, neg_tail_idx, pos_tail_idx, sampled_k):
    if np.isneginf(sampled_k):
        if neg_tail_idx is not None:
            counts[neg_tail_idx] += 1
            return
    elif np.isposinf(sampled_k):
        if pos_tail_idx is not None:
            counts[pos_tail_idx] += 1
            return
    else:
        mapped_idx = finite_outcomes.get(int(sampled_k))
        if mapped_idx is not None:
            counts[mapped_idx] += 1
            return

        if sampled_k < 0 and neg_tail_idx is not None:
            counts[neg_tail_idx] += 1
            return
        if sampled_k > 0 and pos_tail_idx is not None:
            counts[pos_tail_idx] += 1
            return

    raise RuntimeError(f"Sample {sampled_k} did not fit the probability table")


def run_simulation_py(
    probabilities,
    outcomes,
    num_simulations,
    words_per_batch,
    use_gpu,
):
    generator = csprng.create_random_device_generator("/dev/random")
    bitbuf = UnpackedBitBuffer(generator=generator, words_per_batch=words_per_batch)

    rows_by_col = get_rows_by_col(probabilities)
    
    finite_outcomes = {
        int(outcome): idx
        for idx, outcome in enumerate(outcomes)
        if np.isfinite(outcome)
    }
    neg_tail_idx = next((idx for idx, outcome in enumerate(outcomes) if np.isneginf(outcome)), None)
    pos_tail_idx = next((idx for idx, outcome in enumerate(outcomes) if np.isposinf(outcome)), None)

    counts = {idx: 0 for idx in range(len(outcomes))}
    
    for i in range(num_simulations):
        idx = knuth_yao_redraw_fast_inlined(bitbuf, rows_by_col)
        sampled_k = outcomes[idx]
        _add_sample_count(counts, finite_outcomes, neg_tail_idx, pos_tail_idx, sampled_k)

    observed = np.array(
        [counts[idx] / num_simulations for idx in range(len(outcomes))],
        dtype=np.float64,
    )
    differences = observed - probabilities

    return {
        "outcomes": outcomes,
        "probabilities": probabilities,
        "observed": observed,
        "differences": differences,
        "bits_per_draw": bitbuf.bits_used / num_simulations,
        "bitbuf": bitbuf,
    }

def _run_simulation(
    probabilities,
    outcomes,
    num_simulations,
    r,
    sigma,
    words_per_batch,
    use_gpu,
):
    generator = csprng.create_random_device_generator("/dev/random")
    bitbuf = BitBuffer(
        generator,
        use_gpu=use_gpu,
        words_per_batch=words_per_batch,
    )

    alpha = sigma
    noise_std = 1.0
    m = np.floor(r + 0.5)
    fx_values = np.full(num_simulations, r * alpha, dtype=np.float64)
    snapped_out = np.empty(num_simulations, dtype=np.float64)

    fill_snapped_points_affine_gamma(
        fx_values,
        snapped_out,
        alpha=alpha,
        sigma=noise_std,
        bitbuf=bitbuf,
        gamma_a=0.0,
        gamma_b=0.0,
        start_index=0,
        symmetric=True,
    )

    # Bulk sampling produces snapped values so we convert back to k value.
    sampled_ks = np.rint(snapped_out / alpha - m)
    finite_outcomes = {
        int(outcome): idx
        for idx, outcome in enumerate(outcomes)
        if np.isfinite(outcome)
    }
    neg_tail_idx = next((idx for idx, outcome in enumerate(outcomes) if np.isneginf(outcome)), None)
    pos_tail_idx = next((idx for idx, outcome in enumerate(outcomes) if np.isposinf(outcome)), None)

    counts = {idx: 0 for idx in range(len(outcomes))}
    for sampled_k in sampled_ks:
        _add_sample_count(counts, finite_outcomes, neg_tail_idx, pos_tail_idx, sampled_k)

    observed = np.array(
        [counts[idx] / num_simulations for idx in range(len(outcomes))],
        dtype=np.float64,
    )
    differences = observed - probabilities

    return {
        "outcomes": outcomes,
        "probabilities": probabilities,
        "observed": observed,
        "differences": differences,
        "bits_per_draw": bitbuf.bits_used / num_simulations,
        "bitbuf": bitbuf,
    }


def _print_report(results, num_simulations, r, sigma, mass_threshold, max_bits, use_gpu):
    outcomes = results["outcomes"]
    probabilities = results["probabilities"]
    observed = results["observed"]
    differences = results["differences"]
    print("Knuth-Yao probability comparison")
    print("================================")
    print(f"simulations      : {num_simulations:,}")
    print(f"r                : {r}")
    print(f"distribution_scale: {sigma}")
    print(f"mass_threshold   : {mass_threshold}")
    print(f"max_bits         : {max_bits}")
    print(f"use_gpu_bitbuffer: {use_gpu}")
    print(f"bits/draw        : {results['bits_per_draw']:.4f}")
    print()
    print("Outcome   Expected     Observed      Diff")
    print("----------------------------------------------")

    for outcome, expected, actual, diff in zip(outcomes, probabilities, observed, differences):
        print(
            f"{_format_outcome(outcome):>7}  "
            f"{expected * 100:>9.4f}%  "
            f"{actual * 100:>9.4f}%  "
            f"{diff * 100:>+9.4f}%"
        )

    total_variation = 0.5 * np.abs(differences).sum()
    max_abs_diff = np.abs(differences).max()

    print()
    print(f"total_variation_distance: {total_variation:.6f}")
    print(f"max_absolute_difference : {max_abs_diff:.6f}")



outcomes, probabilities, last_k = build_discrete_gaussian_symmetrical(
    r=r,
    mass_threshold=mass_threshold,
    start_k=0,
    direction="both",
    distribution_scale=sigma,
)

results_cy = _run_simulation(
    probabilities=probabilities,
    outcomes=outcomes,
    num_simulations=num_simulations,
    r=r,
    sigma=sigma,
    words_per_batch=words_per_batch,
    use_gpu=use_gpu,
)
results_py = run_simulation_py(
    probabilities=probabilities,
    outcomes=outcomes,
    num_simulations=num_simulations,
    words_per_batch=words_per_batch,
    use_gpu=use_gpu,
)
_print_report(
    results=results_cy,
    num_simulations=num_simulations,
    r=r,
    sigma=sigma,
    mass_threshold=mass_threshold,
    max_bits=max_bits,
    use_gpu=use_gpu,
)

_print_report(
    results=results_py,
    num_simulations=num_simulations,
    r=r,
    sigma=sigma,
    mass_threshold=mass_threshold,
    max_bits=max_bits,
    use_gpu=use_gpu,
)
