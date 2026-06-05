from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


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


BASE_DATASET = [
    ("Emma", 7),
    ("Sara", 16),
    ("Andreas", 22),
    ("Christoffer", 23),
    ("Eva", 42),
    ("Lucas", 55),
    ("Sophie", 68),
    ("Lars", 74),
    ("Mia", 89),
    ("Simon", 100),
]

EPSILON = 4.0
DELTA = 1e-5
AGE_MIN = 0
AGE_MAX = 100
NUM_PEOPLE = 100
OUTPUT_DIR = Path("images")
OUTPUT_BASENAME = "GAUSSexample"
OUTPUT_PDF_PATH = OUTPUT_DIR / f"{OUTPUT_BASENAME}.pdf"
OUTPUT_PNG_PATH = OUTPUT_DIR / f"{OUTPUT_BASENAME}.png"
SNAPPED_OUTPUT_BASENAME = "GAUSSexample_postprocessed"
SNAPPED_OUTPUT_PDF_PATH = OUTPUT_DIR / f"{SNAPPED_OUTPUT_BASENAME}.pdf"
SNAPPED_OUTPUT_PNG_PATH = OUTPUT_DIR / f"{SNAPPED_OUTPUT_BASENAME}.png"
X_AXIS_MIN = 45.5
X_AXIS_MAX = 54.5
SNAPPED_X_AXIS_MIN = 44.6
SNAPPED_X_AXIS_MAX = 56.6
FIGURE_SIZE = (6.7, 4.27)
SNAPPED_ALPHA = 2.0
SNAPPED_GAMMA_A = 0.2016536442
SNAPPED_GAMMA_B = 0.1091931601
SNAPPED_COORDINATE = 1


def build_dataset(num_people: int = NUM_PEOPLE) -> list[tuple[str, int]]:
    if num_people < len(BASE_DATASET):
        raise ValueError("num_people must include the original example dataset")

    extra_people = num_people - len(BASE_DATASET)
    generated_people = [
        (f"Person {index:04d}", AGE_MIN + ((index * 37) % (AGE_MAX - AGE_MIN + 1)))
        for index in range(1, extra_people + 1)
    ]
    return BASE_DATASET + generated_people


def gaussian_noise_multiplier(epsilon: float, delta: float) -> float:
    """Classic Gaussian mechanism noise multiplier for (epsilon, delta)-DP."""
    return np.sqrt(2 * np.log(1.25 / delta)) / epsilon


def gaussian_pdf(x: np.ndarray, mean: float, sigma: float) -> np.ndarray:
    return np.exp(-0.5 * ((x - mean) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))


def gaussian_cdf(x: float, mean: float, sigma: float) -> float:
    z = (x - mean) / (sigma * math.sqrt(2.0))
    return 0.5 * (1.0 + math.erf(z))


def snapped_gamma(index: int) -> float:
    return (SNAPPED_GAMMA_A * index + SNAPPED_GAMMA_B) % 1.0


def post_processed_pmf(
    f_value: float,
    sigma: float,
    alpha: float,
    gamma: float,
    x_min: float,
    x_max: float,
) -> tuple[np.ndarray, np.ndarray]:
    shifted = f_value / alpha - gamma
    m_i = math.floor(shifted + 0.5)
    r_i = shifted - m_i

    k_min = math.ceil(x_min / alpha - gamma - m_i)
    k_max = math.floor(x_max / alpha - gamma - m_i)
    ks = np.arange(k_min, k_max + 1, dtype=float)
    centers = alpha * (m_i + ks + gamma)

    lower_bounds = alpha * (ks - r_i - 0.5)
    upper_bounds = alpha * (ks - r_i + 0.5)
    masses = np.array(
        [
            gaussian_cdf(upper, 0.0, sigma) - gaussian_cdf(lower, 0.0, sigma)
            for lower, upper in zip(lower_bounds, upper_bounds)
        ]
    )

    return centers, masses


def style_legend(legend) -> None:
    legend.get_frame().set_facecolor("#ffffff")
    legend.get_frame().set_edgecolor("#d1d5db")
    legend.get_frame().set_linewidth(0.9)


def save_figure(fig, pdf_path: Path, png_path: Path) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(png_path, dpi=600, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def plot_gaussian_mechanism(
    full_average: float,
    neighbor_average: float,
    bounded_mean_sensitivity: float,
    noise_std: float,
    noise_variance: float,
    full_count: int,
    neighbor_count: int,
) -> None:
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)

    x = np.linspace(X_AXIS_MIN, X_AXIS_MAX, 1_000)

    full_density = gaussian_pdf(x, full_average, noise_std)
    neighbor_density = gaussian_pdf(x, neighbor_average, noise_std)

    ax.plot(x, full_density, color="#2563eb", linewidth=2.8, label=rf"Density of $\mathcal{{M}}(X)$ ($n={full_count}$)")
    ax.fill_between(x, full_density, color="#2563eb", alpha=0.16)

    ax.plot(x, neighbor_density, color="#901a1e", linewidth=2.8, label=rf"Density of $\mathcal{{M}}(X')$  ($n={neighbor_count}$)")
    ax.fill_between(x, neighbor_density, color="#901a1e", alpha=0.16)

    full_average_peak = gaussian_pdf(np.array([full_average]), full_average, noise_std)[0]
    neighbor_average_peak = gaussian_pdf(np.array([neighbor_average]), neighbor_average, noise_std)[0]

    ax.vlines(x=full_average, ymin=0, ymax=full_average_peak, color="#2563eb", linestyle=":", linewidth=2.4, label=rf"$f(X)={full_average:.2f}$")
    ax.vlines(x=neighbor_average, ymin=0, ymax=neighbor_average_peak, color="#901a1e", linestyle=":", linewidth=2.4, label=rf"$f(X')={neighbor_average:.2f}$")
    ax.set_title("Gaussian Mechanism Density for Neighboring Datasets")
    ax.set_xlabel("Age")
    ax.set_ylabel("Output probability density")
    ax.set_xlim(X_AXIS_MIN, X_AXIS_MAX)
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.24)

    legend = ax.legend(loc="upper left", framealpha=0.94, fancybox=True)
    style_legend(legend)

    details = (
        rf"$\varepsilon = {EPSILON:g}$" "\n"
        r"$\delta = 10^{-5}$" "\n"
        rf"$\Delta_2(f) = {bounded_mean_sensitivity:g}$" "\n"
        rf"$(\sigma \cdot \Delta_2(f))^2 = {noise_variance:.2f}$"
    )
    ax.text(
        0.965,
        0.965,
        details,
        transform=ax.transAxes,
        va="top",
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

    save_figure(fig, OUTPUT_PDF_PATH, OUTPUT_PNG_PATH)


def plot_post_processed_mechanism(
    full_average: float,
    neighbor_average: float,
    bounded_mean_sensitivity: float,
    noise_std: float,
    noise_variance: float,
) -> None:
    gamma_i = snapped_gamma(SNAPPED_COORDINATE)
    full_snapped_x, full_snapped_mass = post_processed_pmf(
        full_average,
        noise_std,
        SNAPPED_ALPHA,
        gamma_i,
        SNAPPED_X_AXIS_MIN,
        SNAPPED_X_AXIS_MAX,
    )
    neighbor_snapped_x, neighbor_snapped_mass = post_processed_pmf(
        neighbor_average,
        noise_std,
        SNAPPED_ALPHA,
        gamma_i,
        SNAPPED_X_AXIS_MIN,
        SNAPPED_X_AXIS_MAX,
    )

    snapped_fig, snapped_ax = plt.subplots(figsize=FIGURE_SIZE)
    snapped_ax.vlines(full_snapped_x, ymin=0, ymax=full_snapped_mass, color="#2563eb", linewidth=2.4, alpha=0.9, label=rf"PMF of $\mathcal{{M}}_\alpha(X)$")
    snapped_ax.vlines(neighbor_snapped_x, ymin=0, ymax=neighbor_snapped_mass, color="#901a1e", linestyles="--", linewidth=2.4, alpha=0.9, label=rf"PMF of $\mathcal{{M}}_\alpha(X')$")
    snapped_ax.plot(
        [full_average],
        [0],
        color="#2563eb",
        marker="o",
        markersize=7,
        linestyle="None",
        zorder=4,
        clip_on=False,
        label=rf"$f(X)={full_average:.2f}$",
    )
    snapped_ax.plot(
        [neighbor_average],
        [0],
        color="#901a1e",
        marker="o",
        markersize=7,
        linestyle="None",
        zorder=4,
        clip_on=False,
        label=rf"$f(X')={neighbor_average:.2f}$",
    )

    snapped_ax.set_title(r"Dithered-Gaussian Mechanism PMF for Neighboring Datasets")
    snapped_ax.set_xlabel("Age")
    snapped_ax.set_ylabel("Probability mass function")
    snapped_ax.set_xlim(SNAPPED_X_AXIS_MIN, SNAPPED_X_AXIS_MAX)
    snapped_ax.set_ylim(bottom=0)
    snapped_ticks = np.union1d(full_snapped_x, neighbor_snapped_x)
    snapped_ax.set_xticks(snapped_ticks)
    snapped_ax.set_xticklabels([f"{value:.1f}" for value in snapped_ticks], rotation=45, ha="right")
    snapped_ax.grid(alpha=0.24)

    snapped_legend = snapped_ax.legend(loc="upper left", framealpha=0.94, fancybox=True)
    style_legend(snapped_legend)

    snapped_details = (
        rf"$\varepsilon = {EPSILON:g}$" "\n"
        r"$\delta = 10^{-5}$" "\n"
        rf"$\Delta_2(f) = {bounded_mean_sensitivity:g}$" "\n"
        rf"$(\sigma \cdot \Delta_2(f))^2 = {noise_variance:.2f}$" "\n"
        rf"$\alpha = {SNAPPED_ALPHA:g}$" "\n"
        rf"$\gamma = {gamma_i:.10f}$"
    )
    snapped_ax.text(
        0.965,
        0.965,
        snapped_details,
        transform=snapped_ax.transAxes,
        va="top",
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

    save_figure(snapped_fig, SNAPPED_OUTPUT_PDF_PATH, SNAPPED_OUTPUT_PNG_PATH)


def main() -> None:
    dataset = build_dataset()

    ages = np.array([age for _, age in dataset], dtype=float)
    ages_without_mia = np.array(
        [age for name, age in dataset if name != "Mia"],
        dtype=float,
    )

    full_average = ages.mean()
    neighbor_average = ages_without_mia.mean()

    local_sensitivity = abs(full_average - neighbor_average)
    bounded_mean_sensitivity = (AGE_MAX - AGE_MIN) / len(ages)
    sigma = gaussian_noise_multiplier(EPSILON, DELTA)
    noise_std = sigma * bounded_mean_sensitivity
    noise_variance = noise_std**2

    plot_gaussian_mechanism(
        full_average=full_average,
        neighbor_average=neighbor_average,
        bounded_mean_sensitivity=bounded_mean_sensitivity,
        noise_std=noise_std,
        noise_variance=noise_variance,
        full_count=len(ages),
        neighbor_count=len(ages_without_mia),
    )
    plot_post_processed_mechanism(
        full_average=full_average,
        neighbor_average=neighbor_average,
        bounded_mean_sensitivity=bounded_mean_sensitivity,
        noise_std=noise_std,
        noise_variance=noise_variance,
    )

    print(f"Saved PDF plot to {OUTPUT_PDF_PATH.resolve()}")
    print(f"Saved PNG plot to {OUTPUT_PNG_PATH.resolve()}")
    print(f"Saved post-processed PDF plot to {SNAPPED_OUTPUT_PDF_PATH.resolve()}")
    print(f"Saved post-processed PNG plot to {SNAPPED_OUTPUT_PNG_PATH.resolve()}")
    print(f"Full dataset size: {len(ages)}")
    print(f"Neighboring dataset size without Mia: {len(ages_without_mia)}")
    print(f"Full dataset average: {full_average:.4f}")
    print(f"Without Mia average: {neighbor_average:.4f}")
    print(f"Actual mean change from removing Mia: {local_sensitivity:.4f}")
    print(f"Bounded mean sensitivity used for DP noise: {bounded_mean_sensitivity:.4f}")
    print(f"Gaussian noise multiplier sigma: {sigma:.4f}")
    print(f"Gaussian standard deviation after sensitivity: {noise_std:.4f}")
    print(f"Gaussian variance: {noise_variance:.4f}")
    print(f"X-axis range: {X_AXIS_MIN:.4f} to {X_AXIS_MAX:.4f}")


if __name__ == "__main__":
    main()
