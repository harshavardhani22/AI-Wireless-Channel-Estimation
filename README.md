# 📡 AI-Powered Wireless Channel Estimation

**Deep Learning-Based OFDM Channel Estimation Using MLP and CNN Models**

A CPU-first wireless communication research project exploring traditional and deep learning approaches for estimating wireless channel characteristics under different multipath fading conditions.

## 🚀 Project Overview

Wireless channel estimation is an essential component of OFDM-based communication systems. Accurate channel estimation helps receivers compensate for channel distortions and improve communication reliability.

This project implements and compares traditional estimation techniques with machine learning and deep learning models across simplified EPA, EVA, and ETU-style channel profiles.

## 🎯 Objectives

- Implement Least Squares (LS) channel estimation.
- Implement profile-aware Linear Minimum Mean Square Error (LMMSE).
- Develop neural channel estimators using MLP and CNN architectures.
- Evaluate model performance under different SNR conditions.
- Analyze channel estimation accuracy using NMSE.
- Compare communication performance using an uncoded QPSK BER proxy.
- Measure CPU inference latency and model size.
- Explore future integration possibilities with NVIDIA Aerial.

## 🏗️ System Architecture

```text
             OFDM Signal Generation
                      |
                      v
             Multipath Channel Model
                      |
                      v
               Add AWGN Noise
                      |
                      v
               Pilot Extraction
                      |
          +-----------+-----------+
          |           |           |
          v           v           v
         LS         LMMSE       AI Models
                                  |
                            +-----+-----+
                            |           |
                            v           v
                           MLP         CNN
          |           |           |
          +-----------+-----------+
                      |
                      v
             Channel Estimation
                      |
                      v
             Performance Evaluation
                      |
          +-----------+-----------+
          |           |           |
          v           v           v
         NMSE        BER        Latency
```

## 🧠 Models and Techniques

| Category | Method |
|---|---|
| Traditional | Least Squares (LS) |
| Traditional | Linear MMSE (LMMSE) |
| Machine Learning | Scikit-learn MLP |
| Deep Learning | PyTorch MLP |
| Deep Learning | PyTorch 1D CNN |

## 📶 Channel Profiles

The project uses simplified educational versions of three multipath channel profiles:

- **EPA:** Extended Pedestrian A.
- **EVA:** Extended Vehicular A.
- **ETU:** Extended Typical Urban.

Training uses EPA and EVA profiles, while ETU is held out during training to examine generalization to an unseen profile.

These are simplified educational profiles, not complete standards-compliant channel implementations.

## ⚙️ Experimental Configuration

| Parameter | Configuration |
|---|---|
| Subcarriers | 64 |
| Pilot spacing | 4 |
| Subcarrier spacing | 15 kHz |
| Training SNR | 5–25 dB |
| Testing SNR | 0–30 dB |
| Channel profiles | EPA, EVA, ETU |
| Neural network framework | PyTorch |
| Execution environment | CPU |

## 📊 Performance Evaluation

The project evaluates:

- **NMSE:** Normalized Mean Square Error. Lower, more negative values indicate better channel estimation.
- **BER:** Uncoded QPSK bit error rate proxy.
- **Inference latency:** Local CPU batch-inference measurement.
- **Model size:** Storage size of trained models.

### NMSE Comparison

| Channel Profile | Result |
|---|---|
| EPA | `results/epa_all_models_nmse.png` |
| EVA | `results/eva_all_models_nmse.png` |
| ETU | `results/etu_all_models_nmse.png` |

### BER Comparison

![BER vs SNR](results/ber_vs_snr.png)

The BER experiment shows that LMMSE remains a strong baseline, while the trained neural estimators achieve competitive results at selected SNR values.

The results are experimental and should not be interpreted as proof that deep learning universally outperforms traditional estimation.

## 🛠️ Technology Stack

- Python
- NumPy
- SciPy
- Pandas
- Matplotlib
- Scikit-learn
- PyTorch
- Git and GitHub

## 📁 Project Structure

```text
AI-Wireless-Channel-Estimation/
│
├── configs/
│   └── config.json
│
├── docs/
│   └── NVIDIA_AERIAL_NEXT_STEPS.md
│
├── models/
│
├── results/
│   ├── epa_all_models_nmse.png
│   ├── eva_all_models_nmse.png
│   ├── etu_all_models_nmse.png
│   ├── ber_vs_snr.png
│   ├── model_evaluation.csv
│   ├── ber_comparison.csv
│   ├── latency_model_size.json
│   └── training_times.json
│
├── src/
│   ├── channel_profiles.py
│   ├── channel.py
│   ├── baselines.py
│   ├── dataset.py
│   ├── models.py
│   ├── metrics.py
│   ├── train.py
│   ├── evaluate.py
│   ├── ber_latency.py
│   └── hardware_check.py
│
├── tests/
│   └── test_core.py
│
├── requirements.txt
└── README.md
```

## 💻 Installation

### 1. Clone the repository

```bash
git clone https://github.com/harshavardhani22/AI-Wireless-Channel-Estimation.git
```

### 2. Navigate into the project

```bash
cd AI-Wireless-Channel-Estimation
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the environment (Windows)

```bash
venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

## ▶️ Run the Project

Execute the following commands from the project root.

**Train models:**

```bash
python -m src.train
```

**Evaluate channel estimation:**

```bash
python -m src.evaluate
```

**Run BER and latency experiments:**

```bash
python -m src.ber_latency
```

**Check hardware availability:**

```bash
python -m src.hardware_check
```

## 🖥️ Hardware Support

The current implementation supports CPU execution.

The hardware check uses PyTorch to detect CUDA availability. Actual NVIDIA Aerial execution is not included in this implementation.

See `docs/NVIDIA_AERIAL_NEXT_STEPS.md` for the planned integration pathway.

## 🔬 Limitations

- Simplified educational EPA/EVA/ETU-style channel profiles.
- No complete standards-compliant 5G or 6G link-level implementation.
- No MIMO, Doppler evolution, synchronization, channel coding, or RF impairments.
- BER is an uncoded QPSK one-tap equalization proxy.
- LMMSE uses the known test channel profile and its covariance.
- Current experiments use CPU execution.
- Multi-seed statistical validation and confidence intervals remain future work.

## 🔮 Future Scope

- Improve neural channel estimation accuracy and generalization.
- Explore attention-based and Transformer-based channel estimation.
- Investigate model robustness under changing channel conditions.
- Extend the system to MIMO-OFDM.
- Explore real-time inference and optimization.
- Integrate with NVIDIA Aerial on supported NVIDIA GPU infrastructure.
- Investigate applications in next-generation 6G wireless communication.

## 👩‍💻 Author

**Harshavardhani Balusu**

GitHub: [@harshavardhani22](https://github.com/harshavardhani22)

Project: [AI-Powered Wireless Channel Estimation](https://github.com/harshavardhani22/AI-Wireless-Channel-Estimation)

---

*Built as a hands-on exploration of machine learning, deep learning, and wireless communication systems.*
