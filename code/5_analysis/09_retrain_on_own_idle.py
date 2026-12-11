"""
Train the same network on the residual computed with the recording's own idle power.

Dissertation: Section 4.7. This diagnostic was made after the hardware session and is
not part of the predictions.
Same 319 trajectories, split and settings as code/3_residual_network/train.py. The mean
over five initialisation seeds is compared for the two targets:
  Delta      residual with the 32.6 W constant (as in the dissertation)
  Delta_own  residual with the idle power of each recording

Reads : data/processed/training_dataset_full.csv
        results/tables/training_idle_offset.csv
Writes: results/tables/retrain_on_own_idle.json
"""
import json
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

PROJECT = str(Path(__file__).resolve().parents[2])
df = pd.read_csv(f"{PROJECT}/data/processed/training_dataset_full.csv")
own = pd.read_csv(f"{PROJECT}/results/tables/training_idle_offset.csv").set_index('trajectory')
df = df[df.Delta >= 2.0].copy()                     # same 319 rows and split as train.py
df['Delta_own'] = own.loc[df.trajectory, 'Delta_own'].values
feat = [c for c in df.columns if c not in ['trajectory','group','E_mech','E_total','Delta','Delta_own']]
X = df[feat].values.astype(np.float32); idx = np.arange(len(df))
q = pd.qcut(df.Delta.values, 5, labels=False, duplicates='drop')
itr, itmp = train_test_split(idx, test_size=0.30, random_state=42, stratify=q)
iva, ite = train_test_split(itmp, test_size=0.50, random_state=42, stratify=q[itmp])

class Net(nn.Module):
    def __init__(self, p):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(p,16), nn.ReLU(), nn.Dropout(0.2), nn.Linear(16,8), nn.ReLU(), nn.Linear(8,1))
    def forward(self, x): return self.net(x)

def fit(y, seed):
    y = y.astype(np.float32).reshape(-1,1); sc = StandardScaler().fit(X[itr]); T = lambda a: torch.tensor(a.astype(np.float32))
    Xtr, Xva, Xte = T(sc.transform(X[itr])), T(sc.transform(X[iva])), T(sc.transform(X[ite])); ytr, yva = T(y[itr]), T(y[iva])
    torch.manual_seed(seed); m = Net(X.shape[1]); opt = torch.optim.Adam(m.parameters(), lr=3e-3); mse = nn.MSELoss(); best = 1e9; bs = None; w = 0
    for ep in range(2000):
        m.train(); opt.zero_grad()
        loss = mse(m(Xtr), ytr) + 1e-3*sum(p.abs().sum() for n, p in m.named_parameters() if 'weight' in n); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad(): v = mse(m(Xva), yva).item()
        if v < best-1e-6: best = v; bs = {k: t.clone() for k, t in m.state_dict().items()}; w = 0
        else:
            w += 1
            if w >= 100: break
    m.load_state_dict(bs); m.eval()
    with torch.no_grad(): pt = m(Xte).numpy()
    yt = y[ite]
    return np.sqrt(((yt-pt)**2).mean()), 1-((yt-pt)**2).sum()/((yt-yt.mean())**2).sum(), np.sqrt(((yt-y[itr].mean())**2).mean())

out = {}
for key, tag, y in [('constant_32p6', 'residual with the 32.6 W constant', df.Delta.values), ('own_idle', 'residual with own idle power', df.Delta_own.values)]:
    r = [fit(y, s) for s in [42, 0, 1, 2, 3]]
    rmse, r2, base = np.mean([a for a,_,_ in r]), np.mean([b for _,b,_ in r]), r[0][2]
    out[key] = dict(test_rmse_J=float(rmse), test_r2=float(r2), mean_baseline_rmse_J=float(base), improvement_pct=float(100*(1-rmse/base)))
    print(f"{tag}: test RMSE {rmse:.2f} J | R2 {r2:.2f} | mean predictor {base:.2f} J | improvement {100*(1-rmse/base):.0f} %")
json.dump(out, open(f"{PROJECT}/results/tables/retrain_on_own_idle.json", 'w'), indent=1)
print("saved: results/tables/retrain_on_own_idle.json")
