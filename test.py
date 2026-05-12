import argparse
import torch
import torchcsprng as csprng
import math

from pythonTorch.BitBuffer import BitBuffer
from pythonTorch.buildDiscreteGaussian import build_discrete_gaussian_symmetrical
from pythonTorch.snapToGrid import print_timing_report, sample_snapped_points_affine_gamma


def _format_outcome(value):
    if torch.isposinf(value):
        return "-inf"
    if torch.isposinf(value):
        return "+inf"
    if float(value).is_integer():
        return str(int(value))
    return f"{value:.6f}"


def _run_simulation(
    num_simulations,
    r,
    sigma,
    mass_threshold,
    max_bits,
    words_per_batch,
    use_gpu,
):
    if max_bits != 64:
        raise ValueError("bulk snapped sampling currently uses a fixed 64-bit probability matrix")

    outcomes, probabilities, last_k = build_discrete_gaussian_symmetrical(
        r=r,
        mass_threshold=mass_threshold,
        start_k=0,
        direction="both",
        distribution_scale=sigma,
    )

    generator = csprng.create_random_device_generator("/dev/random")
    bitbuf = BitBuffer(
        generator,
        use_gpu=use_gpu,
        words_per_batch=words_per_batch,
        trace=True,
    )

    alpha = sigma
    noise_std = 1.0
    m = math.floor(r + 0.5)
    fx_values = torch.full((num_simulations,), r * alpha, dtype=torch.float64)

    snapped_out, timings = sample_snapped_points_affine_gamma(
        fx_values,
        alpha=alpha,
        sigma=noise_std,
        bitbuf=bitbuf,
        gamma_a=0.0,
        gamma_b=0.0,
        start_index=0,
        timings=True,
    )

    # Bulk sampling produces snapped values so we convert back to k value.
    sampled_ks = torch.round(snapped_out / alpha - m)
    finite_outcomes = {
        int(outcome): idx
        for idx, outcome in enumerate(outcomes)
        if not torch.isinf(outcome)
    }
    neg_tail_idx = next((idx for idx, outcome in enumerate(outcomes) if torch.isneginf(outcome)), None)
    pos_tail_idx = next((idx for idx, outcome in enumerate(outcomes) if torch.isposinf(outcome)), None)

    counts = {idx: 0 for idx in range(len(outcomes))}
    for sampled_k in sampled_ks.to(torch.int64):
        idx = finite_outcomes.get(int(sampled_k))
        if idx is not None:
            counts[idx] += 1
        elif sampled_k < 0 and neg_tail_idx is not None:
            counts[neg_tail_idx] += 1
        elif sampled_k > 0 and pos_tail_idx is not None:
            counts[pos_tail_idx] += 1
        else:
            raise RuntimeError(f"Sample {sampled_k} did not fit the probability table")

    observed = torch.tensor(
        [counts[idx] / num_simulations for idx in range(len(outcomes))],
        dtype=torch.float64,
    )
    differences = observed - probabilities

    return {
        "outcomes": outcomes,
        "probabilities": probabilities,
        "observed": observed,
        "differences": differences,
        "last_k": last_k,
        "bits_per_draw": bitbuf.bits_used / num_simulations,
        "bitbuf": bitbuf,
        "timings": timings,
    }


def _print_report(results, num_simulations, r, sigma, mass_threshold, max_bits, use_gpu):
    outcomes = results["outcomes"]
    probabilities = results["probabilities"]
    observed = results["observed"]
    differences = results["differences"]
    bitbuf = results["bitbuf"]

    print("Knuth-Yao probability comparison")
    print("================================")
    print(f"simulations      : {num_simulations:,}")
    print(f"r                : {r}")
    print(f"distribution_scale: {sigma}")
    print(f"mass_threshold   : {mass_threshold}")
    print(f"max_bits         : {max_bits}")
    print(f"use_gpu_bitbuffer: {use_gpu}")
    print(f"last_k           : {results['last_k']}")
    print(f"bits/draw        : {results['bits_per_draw']:.4f}")
    print(f"bitbuf_refills   : {bitbuf.refill_count}")
    print(f"bitbuf_refill_s  : {bitbuf.refill_time_seconds:.6f}")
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

    total_variation = 0.5 * torch.abs(differences).sum()
    max_abs_diff = torch.abs(differences).max()

    print()
    print(f"total_variation_distance: {total_variation:.6f}")
    print(f"max_absolute_difference : {max_abs_diff:.6f}")
    print()
    print_timing_report(results["timings"])


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Compare the discrete Gaussian probabilities against the empirical "
            "Knuth-Yao draw distribution using the Cython implementations."
        )
    )
    parser.add_argument(
        "simulations",
        nargs="?",
        type=int,
        help="Optional positional alias for --num-simulations.",
    )
    parser.add_argument(
        "-n",
        "--num-simulations",
        type=int,
        default=None,
        help="Number of Knuth-Yao draws to simulate.",
    )
    parser.add_argument(
        "--r",
        type=float,
        default=0.0,
        help="Offset parameter for the discrete Gaussian.",
    )
    parser.add_argument(
        "--sigma",
        type=float,
        default=1.0,
        help="Distribution scale passed to build_discrete_gaussian_symmetrical.",
    )
    parser.add_argument(
        "--mass-threshold",
        type=float,
        default=0.99,
        help="Probability mass captured before adding tail outcomes.",
    )
    parser.add_argument(
        "--max-bits",
        type=int,
        default=64,
        help="Number of bits used to build the Knuth-Yao probability matrix.",
    )
    parser.add_argument(
        "--words-per-batch",
        type=int,
        default=1 << 16,
        help="BitBuffer batch size in 64-bit words.",
    )
    parser.add_argument(
        "--use-gpu",
        action="store_true",
        help="Use CUDA to generate random words for the BitBuffer.",
    )
    args = parser.parse_args()

    num_simulations = (
        args.num_simulations
        if args.num_simulations is not None
        else args.simulations
        if args.simulations is not None
        else 100000
    )
    if num_simulations <= 0:
        raise ValueError("num_simulations must be positive")

    use_gpu = args.use_gpu and torch.cuda.is_available()
    results = _run_simulation(
        num_simulations=num_simulations,
        r=args.r,
        sigma=args.sigma,
        mass_threshold=args.mass_threshold,
        max_bits=args.max_bits,
        words_per_batch=args.words_per_batch,
        use_gpu=use_gpu,
    )
    _print_report(
        results=results,
        num_simulations=num_simulations,
        r=args.r,
        sigma=args.sigma,
        mass_threshold=args.mass_threshold,
        max_bits=args.max_bits,
        use_gpu=use_gpu,
    )


if __name__ == "__main__":
    main()
