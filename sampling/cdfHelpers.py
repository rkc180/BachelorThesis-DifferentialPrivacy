from scipy.special import ndtr # Call CDF on standard normal distribution
import scipy.stats as stats

def p_k(scale, r, k):
    a = (k - r + 0.5) * scale
    b = (k - r - 0.5) * scale
    return ndtr(a) - ndtr(b)
def tail_mass_pos(scale, r, K):
    return 1.0 - ndtr((K + 0.5 - r) * scale)
def tail_mass_neg(scale, r, K):
    return ndtr((-(K + 0.5) - r) * scale)

# def normal_cdf(x, sigma):
#     return ndtr(x / sigma)

# def p_k(alpha, sigma, r, k):
#     a = (k - r + 0.5) * alpha
#     b = (k - r - 0.5) * alpha
#     #return stats.norm.cdf(a, scale=sigma) - stats.norm.cdf(b, scale=sigma)
#     return normal_cdf(a, sigma) - normal_cdf(b, sigma)

# def tail_mass_pos(alpha, sigma, r, K):
#     #return 1.0 - stats.norm.cdf((K + 0.5 - r) * alpha, scale=sigma)
#     return 1.0 - normal_cdf((K + 0.5 - r) * alpha, sigma)

# def tail_mass_neg(alpha, sigma, r, K):
#     #return stats.norm.cdf((-(K + 0.5) - r) * alpha, scale=sigma)
#     return normal_cdf((-(K + 0.5) - r) * alpha, sigma)