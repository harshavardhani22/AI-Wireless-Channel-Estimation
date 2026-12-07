# Milestone 5 — NVIDIA technology exploration

## What this repository currently does
- Runs simplified wireless baseband channel estimation simulations.
- Trains scikit-learn and PyTorch models.
- Benchmarks CPU inference and evaluates NMSE/BER proxies.
- Checks whether the current PyTorch environment can see CUDA.

## What it does NOT do
- It does not execute NVIDIA Aerial Framework.
- It does not run CUDA kernels, DOCA, DPDK, TensorRT or a real-time RAN pipeline.
- It is not a 3GPP-compliant PHY implementation.
- A CUDA-enabled PyTorch environment alone is not equivalent to Aerial integration.

## Safe next steps for an actual NVIDIA environment
1. Review the current NVIDIA Aerial Framework installation and hardware requirements in NVIDIA's official documentation.
2. Confirm access to a compatible NVIDIA GPU and the required supported software stack.
3. Use the official Aerial Getting Started tutorial in the provided NVIDIA environment.
4. Reproduce an official tutorial before attempting to connect this project's estimator.
5. Record the exact GPU, driver, CUDA, Aerial release, runtime configuration and benchmark conditions.
6. Only describe Aerial integration on a resume after the code has actually run in that environment.

Run `python -m src.hardware_check` to inspect the current machine. Intel integrated graphics will not provide CUDA execution.
