# AI-Powered Wireless Channel Estimation — Milestones 1–5

A reproducible CPU-first educational project for OFDM channel estimation. It includes simplified EPA/EVA/ETU tapped-delay profiles, LS and profile-aware LMMSE baselines, scikit-learn MLP, PyTorch MLP and CNN, cross-profile/SNR evaluation, uncoded QPSK BER proxy, inference latency/model-size measurements, and an NVIDIA hardware readiness check.

**Hardware note:** CPU execution is supported. NVIDIA Aerial is not installed or executed by this repository. See `docs/NVIDIA_AERIAL_NEXT_STEPS.md`.

## Setup (Windows CMD)
```cmd
python -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```
If you already have a project venv, activate that instead.

## Run the complete pipeline
Run commands from the project root (the folder containing `requirements.txt`):

```cmd
python -m src.train
python -m src.evaluate
python -m src.ber_latency
python -m src.hardware_check
```

Training creates:
- `models/sklearn_mlp.joblib`
- `models/torch_mlp.pth`
- `models/torch_cnn.pth`
- `models/torch_scalers.joblib`

Evaluation creates:
- `results/model_evaluation.csv`
- `results/epa_all_models_nmse.png`
- `results/eva_all_models_nmse.png`
- `results/etu_all_models_nmse.png`

BER/benchmark creates:
- `results/ber_comparison.csv`
- `results/ber_vs_snr.png`
- `results/latency_model_size.json`

## Experiment design
- Training uses a mixture of EPA and EVA profiles and SNRs sampled uniformly from 5–25 dB.
- Testing uses EPA, EVA and ETU, at fixed SNRs from 0–30 dB.
- ETU is held out from training to provide an out-of-training-profile test.
- LMMSE receives the correct test profile covariance and SNR. This is a profile-informed baseline.
- Learned models do not receive the test profile label.
- Each test profile/SNR group is generated with a fixed seed for repeatability.

## Metrics and limitations
- NMSE is calculated in dB; lower (more negative) is better.
- BER is an uncoded QPSK, one-tap equalization proxy, not a complete coded OFDM link-level BER.
- Latency is a local CPU batch-inference measurement; results depend on machine load and hardware.
- The delay/power profiles are simplified educational EPA/EVA/ETU-style tables. This project omits Doppler evolution, MIMO, synchronization, coding, RF impairments and complete standards compliance.
- Use multiple seeds and confidence intervals before making strong performance claims.

## Suggested reproducibility
Change `experiment_seeds` in `configs/config.json` and repeat training/evaluation if doing multi-seed analysis. Preserve each run's CSV separately rather than overwriting previous outputs.

## Project tree
```text
configs/config.json
src/channel_profiles.py
src/channel.py
src/baselines.py
src/dataset.py
src/models.py
src/metrics.py
src/train.py
src/evaluate.py
src/ber_latency.py
src/hardware_check.py
docs/NVIDIA_AERIAL_NEXT_STEPS.md
models/
results/
tests/
```
