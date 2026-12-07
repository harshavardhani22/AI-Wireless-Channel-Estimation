import json, time
from pathlib import Path
import joblib
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from .dataset import make_dataset
from .channel import pilot_indices
from .models import build_sklearn_mlp, TorchMLP, TorchCNN

ROOT = Path(__file__).resolve().parents[1]

def train_torch(model, x_train, y_train, epochs, batch_size, lr, seed):
    torch.manual_seed(seed)
    ds = TensorDataset(torch.tensor(x_train,dtype=torch.float32),
                       torch.tensor(y_train,dtype=torch.float32))
    loader = DataLoader(ds,batch_size=batch_size,shuffle=True)
    opt = torch.optim.Adam(model.parameters(),lr=lr)
    loss_fn = nn.MSELoss()
    history=[]
    for epoch in range(epochs):
        model.train(); total=0.0
        for xb,yb in loader:
            opt.zero_grad()
            loss=loss_fn(model(xb),yb)
            loss.backward(); opt.step()
            total += loss.item()
        history.append(total/len(loader))
        if (epoch+1)%10==0:
            print(f"  epoch {epoch+1}/{epochs}, loss={history[-1]:.6f}")
    return history

def main():
    cfg=json.loads((ROOT/"configs/config.json").read_text())
    n=cfg["n_subcarriers"]; pilots=pilot_indices(n,cfg["pilot_spacing"])
    train_profiles=cfg["train_profiles"]
    x,y,_,_,_=make_dataset(cfg["train_samples"],n,pilots,
        cfg["train_snr_min_db"],cfg["train_snr_max_db"],
        cfg["random_seed"],train_profiles,cfg["subcarrier_spacing_hz"])

    print("Training scikit-learn MLP...")
    sk=build_sklearn_mlp(cfg["mlp_hidden_layers"],cfg["mlp_max_iter"],cfg["random_seed"])
    t0=time.perf_counter(); sk.fit(x,y); sk_seconds=time.perf_counter()-t0

    xs=StandardScaler(); ys=StandardScaler()
    xt=xs.fit_transform(x); yt=ys.fit_transform(y)
    torch_models={}
    histories={}
    for name, model in [
        ("torch_mlp",TorchMLP(xt.shape[1],yt.shape[1])),
        ("torch_cnn",TorchCNN(len(pilots),yt.shape[1]))
    ]:
        print(f"Training {name} on CPU...")
        t0=time.perf_counter()
        histories[name]=train_torch(model,xt,yt,cfg["torch_epochs"],
            cfg["torch_batch_size"],cfg["torch_learning_rate"],cfg["random_seed"])
        train_seconds=time.perf_counter()-t0
        torch_models[name]=model
        torch.save({"state_dict":model.state_dict(),"model_name":name,
                    "input_size":xt.shape[1],"output_size":yt.shape[1],
                    "n_pilots":len(pilots)}, ROOT/"models"/f"{name}.pth")
        print(f"  training time: {train_seconds:.2f}s")

    (ROOT/"models").mkdir(exist_ok=True)
    joblib.dump(sk,ROOT/"models"/"sklearn_mlp.joblib")
    joblib.dump({"x_scaler":xs,"y_scaler":ys},ROOT/"models"/"torch_scalers.joblib")
    np.savez(ROOT/"results"/"training_history.npz",**histories)
    (ROOT/"results"/"training_times.json").write_text(
        json.dumps({"sklearn_mlp_seconds":sk_seconds},indent=2))
    print("Saved trained models and training histories.")

if __name__=="__main__": main()
