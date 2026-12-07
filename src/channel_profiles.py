"""Simplified LTE-style EPA/EVA/ETU tapped-delay profiles.

Delays are nanoseconds; powers are relative dB. This is an educational
frequency-domain tapped-delay simulation, not full 3GPP conformance.
"""
PROFILES = {
    "EPA": {
        "delays_ns": [0, 30, 70, 90, 110, 190, 410],
        "powers_db": [0, -1, -2, -3, -8, -17.2, -20.8],
    },
    "EVA": {
        "delays_ns": [0, 30, 150, 310, 370, 710, 1090, 1730, 2510],
        "powers_db": [0, -1.5, -1.4, -3.6, -0.6, -9.1, -7, -12, -16.9],
    },
    "ETU": {
        "delays_ns": [0, 50, 120, 200, 230, 500, 1600, 2300, 5000],
        "powers_db": [-1, -1, -1, 0, 0, 0, -3, -5, -7],
    },
}

def get_profile(name):
    key = name.upper()
    if key not in PROFILES:
        raise ValueError(f"Unknown profile {name!r}; choose {list(PROFILES)}")
    delays_s = [v * 1e-9 for v in PROFILES[key]["delays_ns"]]
    p = [10 ** (v / 10) for v in PROFILES[key]["powers_db"]]
    total = sum(p)
    return delays_s, [v / total for v in p]
