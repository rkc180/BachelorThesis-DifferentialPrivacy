from matplotlib import pyplot as plt
import numpy as np
from scipy.stats import norm

from cy.buildDiscreteGaussian import build_discrete_gaussian_symmetrical

ALPHAS = [1.0, 2.0, 4.0, 8.0]

fig, ax = plt.subplots(figsize=(12, 3))
ax.set_facecolor('#EAEAF2')
fig.patch.set_facecolor('white')

## Sum of 20 gauss
x = np.linspace(-20, 20, 1000)
num_errors = 20
variance = 2.0

sum_std = np.sqrt(num_errors * variance)
gaussian_sum_cdf = norm.cdf(x, loc=0.0, scale=sum_std)

## Our
for alpha in ALPHAS:
    outcomes, probs, _ = build_discrete_gaussian_symmetrical(
        r=0.0,
        mass_threshold=0.99,
        start_k=0,
        direction="both",
        distribution_scale=alpha / np.sqrt(variance),
    )

    finite = np.isfinite(outcomes)
    ks = outcomes[finite]
    probs = probs[finite]
    probs = probs / probs.sum()

    sum_probs = probs.copy()
    for _ in range(num_errors - 1):
        sum_probs = np.convolve(sum_probs, probs)

    sum_ks = np.arange(ks.min() * num_errors, ks.max() * num_errors + 1)
    sum_values = sum_ks * alpha
    alpha_sum_cdf = np.cumsum(sum_probs)

    ax.plot(sum_values, alpha_sum_cdf, label=rf'$\alpha = {alpha}$')



ax.plot(
    x,
    gaussian_sum_cdf,
    color='black',
    linestyle='--',
    linewidth=1.8,
    label=rf'Sum of {num_errors} N(0, {variance:g})',
)

ax.set_xlim(-23, 23)
ax.set_ylim(0, 1)
ax.set_xticks([-20, -10, 0, 10, 20])
ax.set_yticks(np.linspace(0, 1, 6))
ax.grid(True, color='white', linewidth=1.2)
for spine in ax.spines.values():
    spine.set_color('white')

ax.set_ylabel('CDF', fontsize=16)
ax.set_title(f'Sum of {num_errors} independent errors (Gaussian noise)', fontsize=20, pad=10)
ax.tick_params(labelsize=14)
ax.legend(loc='upper left', frameon=False, fontsize=14)

plt.tight_layout()
plt.show()
