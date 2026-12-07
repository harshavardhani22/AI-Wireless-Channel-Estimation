import numpy as np
from src.channel import pilot_indices, generate_channel, observe_pilots
from src.baselines import ls_interpolation, lmmse_estimation
from src.metrics import nmse_db

def test_profiles_and_estimators():
    rng=np.random.default_rng(7)
    n=64
    pilots=pilot_indices(n,4)
    for profile in ["EPA","EVA","ETU"]:
        h=generate_channel(n,rng,profile)
        y=observe_pilots(h,pilots,20,rng)
        ls=ls_interpolation(y,pilots,n)
        lm=lmmse_estimation(y,pilots,n,20,profile)
        assert h.shape==(n,)
        assert ls.shape==(n,)
        assert lm.shape==(n,)
        assert np.isfinite(nmse_db(h,lm))
