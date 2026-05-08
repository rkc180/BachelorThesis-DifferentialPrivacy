import torch
from pythonTorch.cdfHelpers import p_k, tail_mass_pos, tail_mass_neg

def append_tail(outcomes, probabilities, scale, r, neg_k=-1, pos_k=-1):
    if neg_k != -1:
        outcomes = torch.cat([outcomes, torch.tensor([-torch.inf], dtype=torch.float64)])
        probabilities = torch.cat([probabilities, torch.tensor([tail_mass_neg(scale, r, neg_k)], dtype=torch.float64)])

    if pos_k != -1:
        outcomes = torch.cat([outcomes, torch.tensor([torch.inf], dtype=torch.float64)])
        probabilities = torch.cat([probabilities, torch.tensor([tail_mass_pos(scale, r, pos_k)], dtype=torch.float64)])
    return outcomes, probabilities

def build_discrete_gaussian_symmetrical(
    r=0.0,
    mass_threshold=0.99,
    start_k=0,
    direction="both",
    distribution_scale=0.0
):
    outcomes = torch.empty(0, dtype=torch.float64)
    probs = torch.empty(0, dtype=torch.float64)

    if direction == "both":
        outcomes, probs, last_k = expand_two_sided_symmetric(
            distribution_scale, r, mass_threshold
        )
    else:
        outcomes, probs, last_k = expand_one_sided(
            distribution_scale, r, start_k, direction, mass_threshold
        )

    return outcomes, probs, last_k

def expand_one_sided(scale, r, start_k, direction, mass_threshold):
    tail_mass = 0.0
    sign = 0
    outcomes = torch.empty(0, dtype=torch.float64)
    probabilities = torch.empty(0, dtype=torch.float64)
    cum_prob = 0.0
    k = start_k
    p = 0.0
    p_cond = 0.0
    remaining = 0.0

    if direction == "pos":
        tail_mass = tail_mass_pos(scale, r, start_k - 1)
        sign = 1
    else:
        tail_mass = tail_mass_neg(scale, r, start_k - 1)
        sign = -1

    if tail_mass < 0:
        raise RuntimeError(f"Tail mass is negative: {tail_mass:.6f}")

    while cum_prob < mass_threshold:
        p = p_k(scale, r, sign * k)

        if p > 0:
            p_cond = p / tail_mass
            outcomes = torch.cat([outcomes, torch.tensor([sign * k], dtype=torch.float64)])
            probabilities = torch.cat([probabilities, torch.tensor([p_cond], dtype=torch.float64)])
            cum_prob += p_cond
        k += 1

    remaining = 1.0 - cum_prob
    if remaining < 0:
        remaining = 0.0

    if direction == "pos":
        outcomes = torch.cat([outcomes, torch.tensor([torch.inf], dtype=torch.float64)])
    else:
        outcomes = torch.cat([outcomes, torch.tensor([-torch.inf], dtype=torch.float64)])

    probabilities = torch.cat([probabilities, torch.tensor([remaining], dtype=torch.float64)])

    return outcomes, probabilities, k - 1


def expand_two_sided_symmetric(scale, r, mass_threshold):
    outcomes = torch.empty(0, dtype=torch.float64)
    probabilities = torch.empty(0, dtype=torch.float64)
    cum_prob = 0.0
    k = 0
    p_pos = 0.0
    p_neg = 0.0
    # d = torch.tensor(torch.inf, dtype=torch.float64)

    while cum_prob < mass_threshold:

        p_pos = p_k(scale, r, k)

        if p_pos > 0:
            outcomes = torch.cat([outcomes, torch.tensor([k], dtype=torch.float64)])
            probabilities = torch.cat([probabilities, torch.tensor([p_pos], dtype=torch.float64)])
            cum_prob += p_pos

        if k != 0:
            p_neg = p_k(scale, r, -k)

            if p_neg > 0:
                outcomes = torch.cat([outcomes, torch.tensor([-k], dtype=torch.float64)])
                probabilities = torch.cat([probabilities, torch.tensor([p_neg], dtype=torch.float64)])
                cum_prob += p_neg

        k += 1

    outcomes, probabilities = append_tail(outcomes, probabilities, scale, r, k - 1, k - 1)

    return outcomes, probabilities, k - 1



# torch.set_printoptions(sci_mode=False)
# outcomes, probs, last_k = build_discrete_gaussian_symmetrical(r=1.0, mass_threshold=0.99, start_k=0, direction="both", distribution_scale=2.0)
# print("Outcomes:", outcomes)
# print("Probabilities:", probs)
# print("Sum of probabilities:", probs.sum().item())
# print("Last k:", last_k)