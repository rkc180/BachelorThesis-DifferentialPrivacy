from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm

from cythonImp.buildDiscreteGaussian import build_discrete_gaussian_symmetrical

FONT_CONFIG = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 12,
    "axes.titlesize": 14,
    "axes.labelsize": 13,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 10.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 600,
}

plt.rcParams.update(FONT_CONFIG)

# Configuration
R_GRID = 512
R_MIN = -0.5
R_MAX = 0.5
R_NUM = 2001

NOISE_MULTIPLIER = 2.0
CLIPPING_NORM = 2.0
NOISE_STD = NOISE_MULTIPLIER * CLIPPING_NORM
NOISE_VARIANCE = NOISE_STD ** 2
NUM_ERRORS = 20

ALPHA = 16
OUTPUT_DIR = Path("results/testR")
OUTPUT_BASENAME = "worst_case_cdfs"
OUTPUT_PDF_PATH = OUTPUT_DIR / f"{OUTPUT_BASENAME}.pdf"
OUTPUT_PNG_PATH = OUTPUT_DIR / f"{OUTPUT_BASENAME}.png"
FIGURE_SIZE = (6.7, 4.27)


# Helpers
def quantize_r(r: float, grid: int = R_GRID) -> float:
    if r < 0:
        return np.ceil(r * grid) / grid
    return np.floor(r * grid) / grid


def build_sum_cdf(alpha: float, r: float, num_errors: int, support_r=None):
    if support_r is None:
        support_r = r

    outcomes, probs, _ = build_discrete_gaussian_symmetrical(
        r=r,
        mass_threshold=0.999,
        start_k=0,
        direction=0,
        distribution_scale=alpha / NOISE_STD,
    )

    finite = np.isfinite(outcomes)
    ks = outcomes[finite].astype(int)
    probs = probs[finite]

    order = np.argsort(ks)
    ks = ks[order]
    probs = probs[order]
    probs = probs / probs.sum()

    sum_probs = probs.copy()
    for _ in range(num_errors - 1):
        sum_probs = np.convolve(sum_probs, probs)

    sum_ks = np.arange(ks[0] * num_errors, ks[-1] * num_errors + 1)
    sum_values = (sum_ks - num_errors * support_r) * alpha
    sum_cdf = np.cumsum(sum_probs)

    return sum_values, sum_probs, sum_cdf


def step_cdf(values: np.ndarray, cdf: np.ndarray, xs: np.ndarray) -> np.ndarray:
    """Evaluate a step CDF at arbitrary x values."""
    idx = np.searchsorted(values, xs, side="right")
    out = np.zeros_like(xs, dtype=float)
    mask = idx > 0
    out[mask] = cdf[idx[mask] - 1]
    return out


def compare_cdfs(values_a, cdf_a, values_b, cdf_b):
    """Return max and mean absolute deviation between two step CDFs."""
    xs = np.union1d(values_a, values_b)

    a = step_cdf(values_a, cdf_a, xs)
    b = step_cdf(values_b, cdf_b, xs)

    dev = np.abs(a - b)
    return dev.max()


def discretization_error(values, cdf, noise_variance, num_errors):
    sum_std = np.sqrt(num_errors * noise_variance)
    gaussian_cdf = norm.cdf(values, loc=0, scale=sum_std)

    cdf_before = np.concatenate(([0.0], cdf[:-1]))

    diff_after = np.abs(cdf - gaussian_cdf)
    diff_before = np.abs(cdf_before - gaussian_cdf)

    return max(diff_after.max(), diff_before.max())


def analyze_r(alpha, r, noise_variance, num_errors):
    rq = quantize_r(r)

    values_true, _, cdf_true = build_sum_cdf(alpha, r, num_errors)
    values_quant, _, cdf_quant = build_sum_cdf(alpha, rq, num_errors, support_r=r)

    max_dev = compare_cdfs(values_true, cdf_true, values_quant, cdf_quant)
    disc_err = discretization_error(values_true, cdf_true, noise_variance, num_errors)
    disc_err_quant = discretization_error(values_quant, cdf_quant, noise_variance, num_errors)

    return {
        "r": r,
        "rq": rq,
        "values_true": values_true,
        "cdf_true": cdf_true,
        "values_quant": values_quant,
        "cdf_quant": cdf_quant,
        "max_dev": max_dev,
        "disc_err": disc_err,
        "disc_err_quant": disc_err_quant,
    }
rs = np.linspace(R_MIN, R_MAX, R_NUM)

results = [analyze_r(ALPHA, r, NOISE_VARIANCE, NUM_ERRORS) for r in rs]

max_devs = np.array([x["max_dev"] for x in results])
disc_errors = np.array([x["disc_err"] for x in results])
disc_errors_quant = np.array([x["disc_err_quant"] for x in results])

worst_idx = np.argmax(max_devs)
r_star = rs[worst_idx]
rq_star = quantize_r(r_star)

# Plot
values_true, _, cdf_true = build_sum_cdf(ALPHA, r_star, NUM_ERRORS)
values_quant, _, cdf_quant = build_sum_cdf(ALPHA, rq_star, NUM_ERRORS, support_r=r_star)

x = np.linspace(-50, 50, 1000)
sum_std = np.sqrt(NUM_ERRORS * NOISE_VARIANCE)
gaussian_cdf = norm.cdf(x, loc=0, scale=sum_std)

fig, ax = plt.subplots(figsize=FIGURE_SIZE)

ax.step(values_true, cdf_true, where="post", color="#2563eb", linewidth=2.4, label=rf"Sum of 20 $\mathcal{{M()}} r={r_star:.6f}$")
ax.step(values_quant, cdf_quant, where="post", color="#901a1e", linewidth=2.4, label=rf"Quantized $\tilde{{r}}={rq_star:.6f}$")
ax.plot(x, gaussian_cdf, color="#111827", linestyle="--", linewidth=2.2, label=rf"Sum of 20 $\mathcal{{N}}(0,(\sigma \cdot C)^2)$")

ax.set_xlabel("Summed error")
ax.set_xlim(-50, 50)
ax.set_ylabel("Cumulative probability")
ax.set_title(r"Maximum deviation from quantizing $r$")
ax.grid(alpha=0.24)

legend = ax.legend(loc="upper left", framealpha=0.94, fancybox=True)
legend.get_frame().set_facecolor("#ffffff")
legend.get_frame().set_edgecolor("#d1d5db")
legend.get_frame().set_linewidth(0.9)

details = (
    rf"$\alpha = {ALPHA:g}$" "\n"
    rf"$R = {R_GRID}$" "\n"
    rf"$\sigma = {NOISE_STD:g}$" "\n"
    rf"$C = {CLIPPING_NORM}$" "\n"
)
ax.text(
    0.965,
    0.035,
    details,
    transform=ax.transAxes,
    va="bottom",
    ha="right",
    multialignment="left",
    fontsize=10.5,
    linespacing=1.35,
    bbox={
        "boxstyle": "round,pad=0.5",
        "facecolor": "#ffffff",
        "edgecolor": "#d1d5db",
        "linewidth": 0.9,
        "alpha": 0.94,
    },
)

fig.tight_layout()
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
fig.savefig(OUTPUT_PDF_PATH, bbox_inches="tight", pad_inches=0.03)
fig.savefig(OUTPUT_PNG_PATH, dpi=600, bbox_inches="tight", pad_inches=0.03)
plt.close(fig)

# Final comparison
print(f"Saved PDF plot to {OUTPUT_PDF_PATH.resolve()}")
print(f"Saved PNG plot to {OUTPUT_PNG_PATH.resolve()}")
print("Worst discretization error from continuous r in mechanism to real gaussian:", disc_errors.max())
print("Worst quantization error from discrete r to continuous r :", max_devs.max())
print("Worst-case quantization error from discrete r to continous Gaussian:", disc_errors_quant.max())
print("Worst-case ratio:", np.max(max_devs / disc_errors))
