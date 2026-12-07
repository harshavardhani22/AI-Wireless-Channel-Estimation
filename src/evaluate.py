import csv, json, time
from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from .channel import pilot_indices
from .dataset import make_dataset
from .baselines import ls_interpolation,lmmse_estimation
from .metrics import nmse_db,ber_from_estimate
from .models import TorchMLP,TorchCNN

ROOT=Path(__file__).resolve().parents[1]

def load_models(cfg,n_pilots):
    n=cfg["n_subcarriers"]; out=2*n; inp=2*n_pilots
    sk=joblib.load(ROOT/"models"/"sklearn_mlp.joblib")
    scalers=joblib.load(ROOT/"models"/"torch_scalers.joblib")
    loaded={}
    for name,cls in [("torch_mlp",TorchMLP),("torch_cnn",TorchCNN)]:
        ck=torch.load(ROOT/"models"/f"{name}.pth",map_location="cpu",weights_only=True)
        model=cls(inp,out)
        model.load_state_dict(ck["state_dict"]); model.eval()
        loaded[name]=model
    return sk,scalers,loaded

def main():
    cfg=json.loads((ROOT/"configs/config.json").read_text())
    n=cfg["n_subcarriers"]; spacing=cfg["subcarrier_spacing_hz"]
    pilots=pilot_indices(n,cfg["pilot_spacing"])
    sk,scalers,torch_models=load_models(cfg,len(pilots))
    rows=[]
    for profile in cfg["test_profiles"]:
        for snr in cfg["test_snr_values_db"]:
            print(f"Evaluating {profile}, SNR={snr} dB")
            x,_,h,_,_=make_dataset(cfg["test_samples"],n,pilots,snr,snr,
                cfg["random_seed"]+500+snr+cfg["test_profiles"].index(profile)*100,
                [profile],spacing)
            skp=sk.predict(x)
            xscaled=scalers["x_scaler"].transform(x)
            preds={}
            for name,model in torch_models.items():
                with torch.no_grad():
                    z=model(torch.tensor(xscaled,dtype=torch.float32)).numpy()
                preds[name]=scalers["y_scaler"].inverse_transform(z)
            methods={"LS":[],"LMMSE":[],"Sklearn_MLP":[],"Torch_MLP":[],"Torch_CNN":[]}
            for i in range(len(x)):
                rp=x[i,:len(pilots)]+1j*x[i,len(pilots):]
                ests={
                    "LS":ls_interpolation(rp,pilots,n),
                    "LMMSE":lmmse_estimation(rp,pilots,n,snr,profile,spacing),
                    "Sklearn_MLP":skp[i,:n]+1j*skp[i,n:],
                    "Torch_MLP":preds["torch_mlp"][i,:n]+1j*preds["torch_mlp"][i,n:],
                    "Torch_CNN":preds["torch_cnn"][i,:n]+1j*preds["torch_cnn"][i,n:]
                }
                for name,est in ests.items(): methods[name].append(nmse_db(h[i],est))
            row={"profile":profile,"snr_db":snr}
            for name,vals in methods.items():
                row[name+"_nmse_db"]=float(np.mean(vals))
                row[name+"_nmse_std_db"]=float(np.std(vals))
            rows.append(row)

    out=ROOT/"results"; out.mkdir(exist_ok=True)
    with (out/"model_evaluation.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)

    for profile in cfg["test_profiles"]:
        subset=[r for r in rows if r["profile"]==profile]
        plt.figure(figsize=(10,6))
        for name in ["LS","LMMSE","Sklearn_MLP","Torch_MLP","Torch_CNN"]:
            plt.errorbar(cfg["test_snr_values_db"],
                [r[name+"_nmse_db"] for r in subset],
                yerr=[r[name+"_nmse_std_db"] for r in subset],
                marker="o",capsize=3,label=name)
        plt.xlabel("SNR (dB)"); plt.ylabel("NMSE (dB)")
        plt.title(f"Channel estimation — {profile}")
        plt.grid(True,alpha=.3); plt.legend(); plt.tight_layout()
        plt.savefig(out/f"{profile.lower()}_all_models_nmse.png",dpi=160); plt.close()
    print("Evaluation complete: results/model_evaluation.csv and per-profile graphs")

if __name__=="__main__": main()
