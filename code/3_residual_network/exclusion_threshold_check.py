"""
Check the effect of excluding the six trajectories with a residual below 2 J.

Dissertation: Appendix G, Tables G.1 and G.2.
Model A is trained as in train.py (319 trajectories, the six excluded). Model B is
trained on the same rows plus the six. Both are evaluated on the same test
partition and averaged over five initialisation seeds.

Reads : data/processed/training_dataset_full.csv
Writes: results/tables/exclusion_threshold_check.json
"""
import json
import numpy as np, pandas as pd, torch, torch.nn as nn
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
PROJECT=str(Path(__file__).resolve().parents[2])
CSV=f"{PROJECT}/data/processed/training_dataset_full.csv"
OUT=f"{PROJECT}/results/tables/exclusion_threshold_check.json"
SEED=42; DELTA_MIN=2.0; L1_LAMBDA,LR=1e-3,3e-3; MAX_EPOCHS,PATIENCE=2000,100
torch.set_num_threads(4)
df=pd.read_csv(CSV)
drop=['trajectory','group','E_mech','E_total','Delta']; feat=[c for c in df.columns if c not in drop]; P=len(feat)
clean=df[df.Delta>=DELTA_MIN].copy(); six=df[df.Delta<DELTA_MIN].copy()
Xc=clean[feat].values.astype(np.float32); yc=clean.Delta.values.astype(np.float32).reshape(-1,1)
idx=np.arange(len(clean)); q=pd.qcut(yc.ravel(),5,labels=False,duplicates='drop')
itr,itmp=train_test_split(idx,test_size=0.30,random_state=SEED,stratify=q)
iva,ite=train_test_split(itmp,test_size=0.50,random_state=SEED,stratify=q[itmp])
class Net(nn.Module):
    def __init__(s,p):
        super().__init__(); s.net=nn.Sequential(nn.Linear(p,16),nn.ReLU(),nn.Dropout(0.2),nn.Linear(16,8),nn.ReLU(),nn.Linear(8,1))
    def forward(s,x): return s.net(x)
def l1(m): return sum(w.abs().sum() for n,w in m.named_parameters() if 'weight' in n)
def train(Xtr,ytr,Xva,yva,seed):
    torch.manual_seed(seed); np.random.seed(seed)
    m=Net(P); opt=torch.optim.Adam(m.parameters(),lr=LR); mse=nn.MSELoss(); best=np.inf; bs=None; wait=0
    for ep in range(MAX_EPOCHS):
        m.train(); opt.zero_grad(); loss=mse(m(Xtr),ytr)+L1_LAMBDA*l1(m); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad(): v=mse(m(Xva),yva).item()
        if v<best-1e-6: best=v; bs={k:t.clone() for k,t in m.state_dict().items()}; wait=0
        else:
            wait+=1
            if wait>=PATIENCE: break
    m.load_state_dict(bs); m.eval(); return m
T=lambda a: torch.tensor(np.asarray(a,dtype=np.float32))
Xs=six[feat].values.astype(np.float32); ys=six.Delta.values.astype(np.float32).reshape(-1,1)
out={}; saved={}
for tag,Xtr_raw,ytr in [('A',Xc[itr],yc[itr]),('B',np.vstack([Xc[itr],Xs]),np.vstack([yc[itr],ys]))]:
    preds_six=[]; preds_te=[]
    for seed in [42,0,1,2,3]:
        sc=StandardScaler().fit(Xtr_raw)
        m=train(T(sc.transform(Xtr_raw)),T(ytr),T(sc.transform(Xc[iva])),T(yc[iva]),seed)
        with torch.no_grad():
            preds_six.append(m(T(sc.transform(Xs))).numpy().ravel())
            preds_te.append(m(T(sc.transform(Xc[ite]))).numpy().ravel())
    ps=np.mean(preds_six,axis=0); pt=np.mean(preds_te,axis=0)
    out[tag]=(ps,pt)
    print(f"\n=== Model {tag} (5-seed mean prediction) ===")
    print("  six excluded: true Delta", np.round(ys.ravel(),2).tolist())
    print("  six excluded: pred Delta", np.round(ps,2).tolist(), " mean over-prediction %.2f J"%(ps-ys.ravel()).mean())
    yt=yc[ite].ravel(); qt=pd.qcut(yt,5,labels=False,duplicates='drop')
    print("  test set signed bias (pred-true) by Delta quintile:")
    for k in range(5):
        mk=qt==k
        print(f"    Q{k+1}: true range {yt[mk].min():5.1f}..{yt[mk].max():5.1f} J  n={mk.sum():2d}  bias {(pt[mk]-yt[mk]).mean():+6.2f} J  MAE {np.abs(pt[mk]-yt[mk]).mean():5.2f}")
    q1=qt==0; e=pt-yt
    saved[tag]=dict(six_true=ys.ravel().tolist(),six_pred=ps.tolist(),six_mean_over_prediction=float((ps-ys.ravel()).mean()),
                    lowest_quintile_range=[float(yt[q1].min()),float(yt[q1].max())],lowest_quintile_bias=float(e[q1].mean()),
                    lowest_quintile_mae=float(np.abs(e[q1]).mean()),test_rmse=float(np.sqrt((e**2).mean())),
                    test_mae=float(np.abs(e).mean()),test_r2=float(1-(e**2).sum()/((yt-yt.mean())**2).sum()))
    print(f"  test RMSE {np.sqrt(((pt-yt)**2).mean()):.2f} MAE {np.abs(pt-yt).mean():.2f} R2 {1-((pt-yt)**2).sum()/((yt-yt.mean())**2).sum():.3f}")
print("\nA minus B on the six:", np.round(out['A'][0]-out['B'][0],2).tolist())
json.dump(saved,open(OUT,"w"),indent=1)
print("saved:",OUT)
