from math import fsum


def effect(red, green):
    """M1: finite equal-weight binary intervention contrast."""
    if not len(red) or len(red) != len(green):
        raise ValueError("expected nonempty paired vectors")
    if any(not 0 <= p <= 1 for col in (red, green) for p in col):
        raise ValueError("expected finite probabilities")
    return fsum(g - r for r, g in zip(red, green)) / len(red)
