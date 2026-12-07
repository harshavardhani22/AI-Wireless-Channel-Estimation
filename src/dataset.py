import numpy as np
from .channel import generate_channel, observe_pilots

def make_dataset(n_samples, n_subcarriers, pilot_idx, snr_min, snr_max,
                 seed, profiles, subcarrier_spacing_hz=15000):
    """Features: noisy pilot real/imag. Targets: full channel real/imag."""
    rng = np.random.default_rng(seed)
    n_pilots = len(pilot_idx)
    x = np.zeros((n_samples, 2*n_pilots), dtype=np.float32)
    y = np.zeros((n_samples, 2*n_subcarriers), dtype=np.float32)
    channels = np.zeros((n_samples, n_subcarriers), dtype=np.complex64)
    snrs = rng.uniform(snr_min, snr_max, size=n_samples)
    profile_names = np.asarray(profiles)
    chosen = rng.choice(profile_names, size=n_samples)

    for i, (snr, profile) in enumerate(zip(snrs, chosen)):
        h = generate_channel(n_subcarriers, rng, str(profile), subcarrier_spacing_hz)
        yp = observe_pilots(h, pilot_idx, snr, rng)
        x[i] = np.concatenate([yp.real, yp.imag])
        y[i] = np.concatenate([h.real, h.imag])
        channels[i] = h
    return x, y, channels, snrs, chosen
