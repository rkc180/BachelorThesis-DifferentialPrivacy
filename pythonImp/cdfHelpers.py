from scipy.special import erfc
import math
 
SQRT2 = math.sqrt(2.0)

# using erfc
def tail_mass_pos_fast_simple(scale, r, K):
    x = (K + 0.5 - r) * scale
    return 0.5 * math.erfc(x / SQRT2)

def tail_mass_neg_fast_simple(scale, r, K):
    x = (K + 0.5 + r) * scale
    return 0.5 * math.erfc(x / SQRT2)






