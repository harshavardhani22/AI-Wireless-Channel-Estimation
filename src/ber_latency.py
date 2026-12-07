"""BER proxy and inference-latency/model-size benchmarking."""
import csv,json,time,os
from pathlib import Path
import joblib
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .channel import pilot_indices
from .dataset import make_dataset
from .baselines import ls_interpolation,lmmse_estimation
from .metrics import ber_from_estimate
from .models import TorchMLP,TorchCNN

ROOT=Path(__file__).resolve().parents[1]

def main():
    cfg=json.loads((ROOT/"configs/config.json").read_text())
    n=cfg["n_subcarriers"]; spacing=cfg["subcarrier_spacing_hz"]
    pilots=pilot_indices(n,cfg["pilot_spacing"])
    sk=joblib.load(ROOT/"models"/"sklearn_mlp.joblib")
    scalers=joblib.load(ROOT/"models"/"torch_scalers.joblib")
    torch_models={}
    for name,cls in [("torch_mlp",TorchMLP),("torch_cnn",TorchCNN)]:
        ck=torch.load(ROOT/"models"/f"{name}.pth",map_location="cpu",weights_only=True)
        m=cls(2*len(pilots),2*n); m.load_state_dict(ck["state_dict"]); m.eval()
        torch_models[name]=m

    rows=[]
    for snr in cfg["test_snr_values_db"]:
        x,_,channels,_,_=make_dataset(100,n,pilots,snr,snr,
            cfg["random_seed"]+900+snr,["EPA"],spacing)
        skp=sk.predict(x)
        xs=scalers["x_scaler"].transform(x)
        with torch.no_grad():
            pt={k:m(torch.tensor(xs,dtype=torch.float32)).numpy()
                for k,m in torch_models.items()}
        pt={k:scalers["y_scaler"].inverse_transform(v) for k,v in pt.items()}
        ber={k:[] for k in ["LS","LMMSE","Sklearn_MLP","Torch_MLP","Torch_CNN"]}
        for i,h in enumerate(channels):
            rp=x[i,:len(pilots)]+1j*x[i,len(pilots):]
            estimates={
                "LS":ls_interpolation(rp,pilots,n),
                "LMMSE":lmmse_estimation(rp,pilots,n,snr,"EPA",spacing),
                "Sklearn_MLP":skp[i,:n]+1j*skp[i,n:],
                "Torch_MLP":pt["torch_mlp"][i,:n]+1j*pt["torch_mlp"][i,n:],
                "Torch_CNN":pt["torch_cnn"][i,:n]+1j*pt["torch_cnn"][i,n:]
            }
            for k,e in estimates.items():
                ber[k].append(ber_from_estimate(h,e,snr,np.random.default_rng(10000+i+snr)))
        row={"snr_db":snr}
        row.update({k+"_ber":float(np.mean(v)) for k,v in ber.items()})
        rows.append(row)
        print(row)

    out=ROOT/"results"
    with (out/"ber_comparison.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)

    # Inference latency, averaged over repeated batches (CPU)
    batch=torch.tensor(xs[:min(64,len(xs))],dtype=torch.float32)
    latency={}
    for name,m in torch_models.items():
        with torch.no_grad():
            for _ in range(10): m(batch)
            t=time.perf_counter()
            for _ in range(cfg["latency_repeats"]): m(batch)
            latency[name+"_batch_ms"]=1000*(time.perf_counter()-t)/cfg["latency_repeats"]
        latency[name+"_parameters"]=sum(p.numel() for p in m.parameters())
        torch.save(m.state_dict(),out/f"{name}_benchmark_state.tmp")
        latency[name+"_state_bytes"]=os.path.getsize(out/f"{name}_benchmark_state.tmp")
        os.remove(out/f"{name}_benchmark_state.tmp")
    latency["sklearn_mlp_parameters"]=int(sum(v.size for v in sk.named_steps["mlpregressor"].coefs_)+sum(v.size for v in sk.named_steps["mlpregressor"].intercepts_))
    (out/"latency_model_size.json").write_text(json.dumps(latency,indent=2))

    plt.figure(figsize=(9,5))
    for key in ["LS","LMMSE","Sklearn_MLP","Torch_MLP","Torch_CNN"]:
        plt.semilogy(cfg["test_snr_values_db"],[r[key+"_ber"] for r in rows],marker="o",label=key)
    plt.xlabel("SNR (dB)"); plt.ylabel("Uncoded QPSK BER")
    plt.title("BER proxy vs SNR (EPA)")
    plt.grid(True,which="both",alpha=.3); plt.legend(); plt.tight_layout()
    plt.savefig(out/"ber_vs_snr.png",dpi=160); plt.close()
    print("BER and latency evaluation saved.")

if __name__=="__main__": main()
