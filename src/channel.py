import numpy as np
from .channel_profiles import get_profile

def pilot_indices(n_subcarriers, pilot_spacing):
    if n_subcarriers < 2 or pilot_spacing < 1:
        raise ValueError("Invalid OFDM/pilot configuration")
    idx = np.arange(0, n_subcarriers, pilot_spacing, dtype=int)
    if idx[-1] != n_subcarriers - 1:
        idx = np.append(idx, n_subcarriers - 1)
    return idx

def generate_channel(n_subcarriers, rng, profile="EPA", subcarrier_spacing_hz=15000):
    """Generate a unit-average-power frequency response from a PDP."""
    delays, powers = get_profile(profile)
    delays = np.asarray(delays)
    powers = np.asarray(powers)
    gains = (rng.normal(size=len(powers)) + 1j*rng.normal(size=len(powers))) / np.sqrt(2)
    gains *= np.sqrt(powers)
    freq = np.arange(n_subcarriers) * subcarrier_spacing_hz
    response = np.exp(-2j*np.pi*np.outer(freq, delays)) @ gains
    return response

def add_awgn(signal, snr_db, rng):
    """Complex AWGN with fixed variance for unit-average channel power."""
    noise_var = 10.0 ** (-float(snr_db) / 10.0)
    noise = np.sqrt(noise_var/2) * (
        rng.normal(size=np.shape(signal)) + 1j*rng.normal(size=np.shape(signal))
    )
    return signal + noise

def observe_pilots(channel, pilot_idx, snr_db, rng):
    return add_awgn(channel[pilot_idx], snr_db, rng)
