import numpy as np
from .channel_profiles import get_profile

def ls_interpolation(received_pilots, pilot_idx, n_subcarriers):
    idx = np.arange(n_subcarriers)
    return (np.interp(idx, pilot_idx, received_pilots.real)
            + 1j*np.interp(idx, pilot_idx, received_pilots.imag))

def channel_covariance(n_subcarriers, profile="EPA", subcarrier_spacing_hz=15000):
    delays, powers = get_profile(profile)
    delays = np.asarray(delays)
    powers = np.asarray(powers)
    freq = np.arange(n_subcarriers) * subcarrier_spacing_hz
    delta = freq[:, None] - freq[None, :]
    return np.sum(
        powers[None, None, :] *
        np.exp(-2j*np.pi*delta[:, :, None]*delays[None, None, :]),
        axis=2
    )

def lmmse_estimation(received_pilots, pilot_idx, n_subcarriers, snr_db,
                     profile="EPA", subcarrier_spacing_hz=15000):
    cov = channel_covariance(n_subcarriers, profile, subcarrier_spacing_hz)
    rpp = cov[np.ix_(pilot_idx, pilot_idx)]
    rhp = cov[:, pilot_idx]
    noise_var = 10.0 ** (-float(snr_db)/10.0)
    return rhp @ np.linalg.solve(rpp + noise_var*np.eye(len(pilot_idx)), received_pilots)
