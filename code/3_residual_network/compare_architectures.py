"""
Compare three network sizes on the same data split.

Dissertation: Appendix H.3, Table H.3, and the five-seed result of Section H.2.
Uses the same split, scaler, optimiser and early stopping as train.py and reports
  (A) validation and test RMSE over five initialisation seeds
  (B) five-fold cross-validation RMSE on the 271 training and validation
      trajectories. The test partition is not used here.

Reads : data/processed/training_dataset_full.csv
Writes: results/tables/architecture_comparison.json
"""
import numpy as np, pandas as pd, torch, torch.nn as nn, json
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, KFold

PROJECT = str(Path(__file__).resolve().parents[2])
CSV = f"{PROJECT}/data/processed/training_dataset_full.csv"
OUT = f"{PROJECT}/results/tables/architecture_comparison.json"
L1_LAMBDA, LR = 1e-3, 3e-3
MAX_EPOCHS, PATIENCE = 2000, 100
DELTA_MIN, SEED = 2.0, 42
torch.set_num_threads(4)

df = pd.read_csv(CSV)
df_clean = df[df['Delta'] >= DELTA_MIN].copy()
drop_cols = ['trajectory','group','E_mech','E_total','Delta']
feature_cols = [c for c in df_clean.columns if c not in drop_cols]
X = df_clean[feature_cols].values.astype(np.float32)
y = df_clean['Delta'].values.astype(np.float32).reshape(-1,1)
N, P = X.shape
idx = np.arange(N)
delta_q = pd.qcut(y.ravel(), q=5, labels=False, duplicates='drop')
idx_train, idx_temp = train_test_split(idx, test_size=0.30, random_state=SEED, stratify=delta_q)
idx_val, idx_test = train_test_split(idx_temp, test_size=0.50, random_state=SEED, stratify=delta_q[idx_temp])
assert (len(idx_train),len(idx_val),len(idx_test))==(223,48,48)

class Net(nn.Module):
    def __init__(self, p, hidden):
        super().__init__()
        layers=[]; last=p
        for i,h in enumerate(hidden):
            layers += [nn.Linear(last,h), nn.ReLU()]
            if i==0: layers.append(nn.Dropout(0.2))
            last=h
        layers.append(nn.Linear(last,1))
        self.net=nn.Sequential(*layers)
    def forward(self,x): return self.net(x)

def l1_penalty(m):
    return sum(w.abs().sum() for n,w in m.named_parameters() if 'weight' in n)

def train_model(Xtr,ytr,Xva,yva,hidden,seed):
    torch.manual_seed(seed); np.random.seed(seed)
    m=Net(P,hidden); opt=torch.optim.Adam(m.parameters(),lr=LR); mse=nn.MSELoss()
    best=np.inf; best_state=None; wait=0; nep=0
    for ep in range(MAX_EPOCHS):
        m.train(); opt.zero_grad()
        loss=mse(m(Xtr),ytr)+L1_LAMBDA*l1_penalty(m); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad(): vva=mse(m(Xva),yva).item()
        nep=ep+1
        if vva<best-1e-6: best=vva; best_state={k:v.clone() for k,v in m.state_dict().items()}; wait=0
        else:
            wait+=1
            if wait>=PATIENCE: break
    m.load_state_dict(best_state); m.eval()
    return m, nep

def rmse(a,b): return float(np.sqrt(((a-b)**2).mean()))

ARCHS={'52-8-1':[8], '52-16-8-1':[16,8], '52-32-16-1':[32,16]}
nparams={k:sum(p.numel() for p in Net(P,v).parameters()) for k,v in ARCHS.items()}
print("params:", nparams)

sc=StandardScaler().fit(X[idx_train])
T=lambda a: torch.tensor(a.astype(np.float32))
Xtr,Xva,Xte=T(sc.transform(X[idx_train])),T(sc.transform(X[idx_val])),T(sc.transform(X[idx_test]))
ytr,yva,yte=T(y[idx_train]),T(y[idx_val]),T(y[idx_test])

print("\n(A) fixed split (seed-42 partition), 5 initialisation seeds")
seeds=[42,0,1,2,3]
resA={}
for name,hidden in ARCHS.items():
    vals=[];tests=[];eps=[]
    for s in seeds:
        m,nep=train_model(Xtr,ytr,Xva,yva,hidden,s)
        with torch.no_grad():
            pv=m(Xva).numpy(); pt=m(Xte).numpy()
        vals.append(rmse(y[idx_val],pv)); tests.append(rmse(y[idx_test],pt)); eps.append(nep)
    resA[name]=dict(val=vals,test=tests,epochs=eps)
    print(f"  {name:11s} params={nparams[name]:5d} | val RMSE seed42={vals[0]:.2f}  mean={np.mean(vals):.2f}±{np.std(vals):.2f} | test RMSE seed42={tests[0]:.2f} mean={np.mean(tests):.2f}±{np.std(tests):.2f} | epochs {eps}")

print("\n(B) 5-fold CV on train+val (271), test untouched, init seed 42")
idx_dev=np.concatenate([idx_train,idx_val])
kf=KFold(n_splits=5,shuffle=True,random_state=SEED)
resB={}
for name,hidden in ARCHS.items():
    fold_r=[]
    for k,(tr,va) in enumerate(kf.split(idx_dev)):
        itr,iva=idx_dev[tr],idx_dev[va]
        s=StandardScaler().fit(X[itr])
        m,_=train_model(T(s.transform(X[itr])),T(y[itr]),T(s.transform(X[iva])),T(y[iva]),hidden,42)
        with torch.no_grad(): pv=m(T(s.transform(X[iva]))).numpy()
        fold_r.append(rmse(y[iva],pv))
    resB[name]=fold_r
    print(f"  {name:11s} CV RMSE mean={np.mean(fold_r):.2f}±{np.std(fold_r):.2f} folds={np.round(fold_r,2).tolist()}")

json.dump(dict(A=resA,B=resB,params=nparams),open(OUT,'w'),indent=1)
print("\nselection by validation (seed42):", min(ARCHS,key=lambda k:resA[k]['val'][0]))
print("selection by validation (5-seed mean):", min(ARCHS,key=lambda k:np.mean(resA[k]['val'])))
print("selection by 5-fold CV:", min(ARCHS,key=lambda k:np.mean(resB[k])))
print("selection by test (seed42):", min(ARCHS,key=lambda k:resA[k]['test'][0]))
