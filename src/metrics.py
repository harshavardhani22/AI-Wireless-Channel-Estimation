import numpy as np

def nmse_db(reference, estimate):
    num = np.mean(np.abs(reference-estimate)**2)
    den = np.mean(np.abs(reference)**2) + 1e-12
    return float(10*np.log10(num/den + 1e-12))

def qpsk_mod(bits):
    b = np.asarray(bits).reshape(-1,2)
    return ((1-2*b[:,0]) + 1j*(1-2*b[:,1]))/np.sqrt(2)

def qpsk_demod(symbols):
    out = np.empty((len(symbols),2), dtype=np.int8)
    out[:,0] = (symbols.real < 0).astype(np.int8)
    out[:,1] = (symbols.imag < 0).astype(np.int8)
    return out.reshape(-1)

def ber_from_estimate(channel, estimate, snr_db, rng, bits=20000):
    """Single-user QPSK, one-tap equalization; educational uncoded BER proxy."""
    n = min(len(channel), bits//2)
    tx_bits = rng.integers(0,2,size=2*n,dtype=np.int8)
    tx = qpsk_mod(tx_bits)
    noise_var = 10**(-snr_db/10)
    noise = np.sqrt(noise_var/2)*(rng.normal(size=n)+1j*rng.normal(size=n))
    rx = channel[:n]*tx + noise
    equalized = rx/(estimate[:n] + 1e-9)
    rx_bits = qpsk_demod(equalized)
    return float(np.mean(tx_bits != rx_bits))
