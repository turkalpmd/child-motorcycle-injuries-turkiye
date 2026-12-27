"""Speed-limit bands (km/h)."""
HIZ_BANT = [(0, 30, "≤30"), (31, 50, "50"), (51, 70, "60-70"), (71, 90, "80-90"), (91, 200, "≥100")]


def bantla(x, bants):
    """Label of the band that contains x."""
    for lo, hi, ad in bants:
        if lo <= x <= hi:
            return ad
    return None
