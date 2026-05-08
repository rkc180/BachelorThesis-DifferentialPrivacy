import torch
from torch.distributions.normal import Normal

normal = Normal(0, 1)

def p_k(scale, r, k):
    a = (k - r + 0.5) * scale
    b = (k - r - 0.5) * scale
    return (normal.cdf(torch.tensor(a)) - normal.cdf(torch.tensor(b)))

def tail_mass_pos(scale, r, K):
    return (1.0 - normal.cdf(torch.tensor((K + 0.5 - r) * scale)))

def tail_mass_neg(scale, r, K):
    return normal.cdf(torch.tensor((- (K + 0.5) - r) * scale))