"""Check whether this Python environment can see CUDA and an NVIDIA GPU."""
import torch

def main():
    print("PyTorch:",torch.__version__)
    print("CUDA build:",torch.version.cuda)
    print("CUDA available:",torch.cuda.is_available())
    if torch.cuda.is_available():
        print("GPU:",torch.cuda.get_device_name(0))
        print("Capability:",torch.cuda.get_device_capability(0))
    else:
        print("No CUDA GPU detected by this PyTorch environment.")
        print("CPU experiments remain supported.")
        print("This does not install or run NVIDIA Aerial.")

if __name__=="__main__": main()
