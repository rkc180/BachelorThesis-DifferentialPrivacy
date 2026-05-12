from matplotlib import pyplot as plt
import numpy as np
from scipy.stats import norm

from cy.buildDiscreteGaussian import build_discrete_gaussian_symmetrical

ALPHAS = [1.0, 2.0, 4.0, 8.0]
X_MIN = -23
X_MAX = 23

fig, ax = plt.subplots(figsize=(12, 3))
ax.set_facecolor('#EAEAF2')
fig.patch.set_facecolor('white')

## Sum of 20 gauss
x = np.linspace(X_MIN, X_MAX, 1000)
num_errors = 20
variance = 2.0

sum_std = np.sqrt(num_errors * variance)
gaussian_sum_cdf = norm.cdf(x, loc=0.0, scale=sum_std)
deviation_rows = []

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
    sum_values = sum_ks * alpha
    alpha_sum_cdf = np.cumsum(sum_probs)

    continuous_at_sum_values = norm.cdf(sum_values, loc=0.0, scale=sum_std)
    discrete_cdf_before_jumps = np.concatenate(([0.0], alpha_sum_cdf[:-1]))
    deviations_after_jump = np.abs(alpha_sum_cdf - continuous_at_sum_values)
    deviations_before_jump = np.abs(discrete_cdf_before_jumps - continuous_at_sum_values)
    max_deviation = max(
        np.max(deviations_after_jump),
        np.max(deviations_before_jump),
    )
    mean_deviation = np.mean((deviations_after_jump + deviations_before_jump) / 2)

    deviation_rows.append((alpha, max_deviation, mean_deviation))

    step_start = min(X_MIN, sum_values[0] - alpha)
    step_end = max(X_MAX, sum_values[-1] + alpha)
    step_x = np.concatenate(([step_start], sum_values, [step_end]))
    step_y = np.concatenate(([0.0], alpha_sum_cdf, [1.0]))

    ax.step(step_x, step_y, where='post', label=rf'$\alpha = {alpha} (discrete)$')

print(f'Deviation from sum of {num_errors} N(0, {variance:g})')
print('alpha    max_abs_cdf_deviation    mean_abs_cdf_deviation')
for alpha, max_deviation, mean_deviation in deviation_rows:
    print(f'{alpha:>5.1f}    {max_deviation:>16.6g}    {mean_deviation:>17.6g}')

ax.plot(
    x,
    gaussian_sum_cdf,
    color='black',
    linestyle='--',
    linewidth=1.8,
    label=rf'Sum of {num_errors} N(0, {variance:g})',
)

ax.set_xlim(X_MIN, X_MAX)
ax.set_ylim(0, 1.02)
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
