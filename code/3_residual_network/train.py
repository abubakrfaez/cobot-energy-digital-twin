"""
Train the residual network 52 -> 16 -> 8 -> 1.

Dissertation: Section 3.6 (Phase 3), Appendix H.1 and H.2.
  - trajectories with a residual below 2 J are removed (319 of 325 remain)
  - split 70/15/15, stratified by residual quantile, seed 42
  - Adam, learning rate 3e-3, L1 1e-3, dropout 0.2, early stopping (patience 100)

Reads : data/processed/training_dataset_full.csv
Writes: rerun/network/ (weights, scaler, metadata, figure). The deployed files
        models/nn_*_FINAL.* stay untouched, because every prediction of Chapter 4
        was made with them.
"""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import pickle, os, json
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from collections import Counter

PROJECT = str(Path(__file__).resolve().parents[2])
CSV     = f"{PROJECT}/data/processed/training_dataset_full.csv"
FIGDIR  = f"{PROJECT}/rerun/network"
MODELDIR= f"{PROJECT}/rerun/network"   # the deployed weights in models/ stay untouched
os.makedirs(FIGDIR, exist_ok=True)
os.makedirs(MODELDIR, exist_ok=True)

HIDDEN1, HIDDEN2 = 16, 8
L1_LAMBDA, LR    = 1e-3, 3e-3
MAX_EPOCHS, PATIENCE = 2000, 100
DELTA_MIN, SEED  = 2.0, 42

torch.manual_seed(SEED); np.random.seed(SEED)

# ============================================================
df = pd.read_csv(CSV)
print(f"Loaded: {len(df)} trajectories")

# triple protection: excitation groups must never enter training
EXCL_GROUPS = {'calib','medium','fast'}
found_excl = df[df['group'].isin(EXCL_GROUPS)]
if len(found_excl):
    print(f"WARNING: {len(found_excl)} excitation rows found in CSV — removing!")
    df = df[~df['group'].isin(EXCL_GROUPS)].copy()
else:
    print("Excitation groups in CSV: none (as designed)")

df_clean = df[df['Delta'] >= DELTA_MIN].copy()
print(f"After Delta<{DELTA_MIN}J filter: {len(df_clean)} "
      f"(removed: {df[df['Delta']<DELTA_MIN]['trajectory'].tolist()})")

drop_cols = ['trajectory','group','E_mech','E_total','Delta']
feature_cols = [c for c in df_clean.columns if c not in drop_cols]
X = df_clean[feature_cols].values.astype(np.float32)
y = df_clean['Delta'].values.astype(np.float32).reshape(-1,1)
groups = df_clean['group'].values
N, P = X.shape
print(f"Features: {P} | Samples: {N}")
print(f"Delta: {y.min():.1f} - {y.max():.1f} J (mean {y.mean():.1f})\n")

# ============================================================
idx = np.arange(N)
delta_q = pd.qcut(y.ravel(), q=5, labels=False, duplicates='drop')
idx_train, idx_temp = train_test_split(idx, test_size=0.30,
                                        random_state=SEED, stratify=delta_q)
idx_val, idx_test = train_test_split(idx_temp, test_size=0.50,
                                      random_state=SEED,
                                      stratify=delta_q[idx_temp])
print(f"Split: train={len(idx_train)}, val={len(idx_val)}, test={len(idx_test)}")
for nm, ii in [('train',idx_train),('val',idx_val),('test',idx_test)]:
    print(f"  {nm}: {dict(sorted(Counter(groups[ii]).items()))}")
print()

sc = StandardScaler().fit(X[idx_train])
X_tr, y_tr = sc.transform(X[idx_train]), y[idx_train]
X_va, y_va = sc.transform(X[idx_val]),   y[idx_val]
X_te, y_te = sc.transform(X[idx_test]),  y[idx_test]

def to_t(a): return torch.tensor(a)
Xtr_t,ytr_t = to_t(X_tr),to_t(y_tr)
Xva_t,yva_t = to_t(X_va),to_t(y_va)
Xte_t,yte_t = to_t(X_te),to_t(y_te)

# ============================================================
class Net(nn.Module):
    def __init__(self, p, h1, h2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(p,h1), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(h1,h2), nn.ReLU(),
            nn.Linear(h2,1))
    def forward(self, x): return self.net(x)

def l1_penalty(m):
    return sum(w.abs().sum() for n,w in m.named_parameters() if 'weight' in n)

def train_model(Xtr, ytr, Xva, yva, verbose=True):
    m = Net(P, HIDDEN1, HIDDEN2)
    opt = torch.optim.Adam(m.parameters(), lr=LR)
    mse = nn.MSELoss()
    best=np.inf; best_state=None; wait=0
    trc=[]; vac=[]
    for ep in range(MAX_EPOCHS):
        m.train(); opt.zero_grad()
        loss = mse(m(Xtr),ytr) + L1_LAMBDA*l1_penalty(m)
        loss.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            vtr = mse(m(Xtr),ytr).item(); vva = mse(m(Xva),yva).item()
        trc.append(vtr); vac.append(vva)
        if vva < best-1e-6:
            best=vva; best_state={k:v.clone() for k,v in m.state_dict().items()}; wait=0
        else:
            wait+=1
            if wait>=PATIENCE: break
    m.load_state_dict(best_state)
    if verbose: print(f"  Stopped at epoch {len(trc)}, best val MSE={best:.2f}")
    return m, trc, vac

# ============================================================
baseline_pred = y_tr.mean()
bl_val  = np.sqrt(((y_va-baseline_pred)**2).mean())
bl_test = np.sqrt(((y_te-baseline_pred)**2).mean())
print(f"Baseline (mean={baseline_pred:.1f}J): val={bl_val:.2f} | test={bl_test:.2f}\n")

print("Training main model...")
model, trc, vac = train_model(Xtr_t,ytr_t,Xva_t,yva_t)
model.eval()
with torch.no_grad():
    pred_val  = model(Xva_t).numpy()
    pred_test = model(Xte_t).numpy()

rmse_val  = np.sqrt(((y_va-pred_val)**2).mean())
rmse_test = np.sqrt(((y_te-pred_test)**2).mean())
ss_res = ((y_te-pred_test)**2).sum()
ss_tot = ((y_te-y_te.mean())**2).sum()
r2 = 1 - ss_res/ss_tot
mae = np.abs(y_te-pred_test).mean()

print(f"\n{'='*60}")
print(f"FINAL RESULTS (clean dataset, {N} samples):")
print(f"  Val  RMSE: {rmse_val:.2f} J | Baseline {bl_val:.2f} | "
      f"{100*(bl_val-rmse_val)/bl_val:+.1f}%")
print(f"  Test RMSE: {rmse_test:.2f} J | Baseline {bl_test:.2f} | "
      f"{100*(bl_test-rmse_test)/bl_test:+.1f}%")
print(f"  Test MAE : {mae:.2f} J | Test R2: {r2:.3f}")
print('='*60)

print("\nPer-group test RMSE:")
tg = groups[idx_test]
for grp in sorted(set(tg)):
    mask = tg==grp
    if mask.sum():
        r = np.sqrt(((y_te[mask]-pred_test[mask])**2).mean())
        print(f"  {grp:12s}: {mask.sum():2d} samples | RMSE={r:.2f} J")

# ============================================================
print("\nLearning curve...")
fracs=[0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0]
lc_tr=[]; lc_va=[]
for frac in fracs:
    n=max(int(len(idx_train)*frac),10)
    ii=idx_train[:n]
    scs=StandardScaler().fit(X[ii])
    Xs=torch.tensor(scs.transform(X[ii]).astype(np.float32))
    Xv=torch.tensor(scs.transform(X[idx_val]).astype(np.float32))
    ys=torch.tensor(y[ii].astype(np.float32))
    m,_,_=train_model(Xs,ys,Xv,yva_t,verbose=False)
    m.eval()
    with torch.no_grad():
        rt=np.sqrt(((y[ii]-m(Xs).numpy())**2).mean())
        rv=np.sqrt(((y_va-m(Xv).numpy())**2).mean())
    lc_tr.append(rt); lc_va.append(rv)
    print(f"  {int(frac*100):3d}% ({n:3d}): train={rt:.2f} val={rv:.2f}")

# ============================================================
# SAVE model + scaler
torch.save(model.state_dict(), f"{MODELDIR}/nn_weights_FINAL.pt")
with open(f"{MODELDIR}/nn_scaler_FINAL.pkl",'wb') as f: pickle.dump(sc,f)
json.dump({'n_samples':int(N),'n_features':int(P),
           'split':[len(idx_train),len(idx_val),len(idx_test)],
           'test_rmse':float(rmse_test),'test_mae':float(mae),
           'test_r2':float(r2),'baseline_test':float(bl_test),
           'feature_cols':feature_cols},
          open(f"{MODELDIR}/nn_meta_FINAL.json",'w'),indent=2)
print(f"\nSaved: nn_weights_FINAL.pt, nn_scaler_FINAL.pkl, nn_meta_FINAL.json -> {MODELDIR}")

# ============================================================
fig,axes=plt.subplots(1,3,figsize=(18,6))
axes[0].plot(trc,color=(0,0.45,0.74),lw=1.5,label='Train')
axes[0].plot(vac,color=(0.85,0.33,0.1),lw=1.5,label='Val')
axes[0].axhline(bl_val**2,color='gray',ls='--',label='Baseline MSE')
axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('MSE Loss')
axes[0].set_title('Loss Curve (Early Stopping)',fontweight='bold')
axes[0].legend(); axes[0].grid(alpha=0.3)

grp_colors={'rand1':'orange','rand2':'purple','add_batch1':'brown',
            'add_batch2':'pink','new_F':'gray','new_H':'steelblue',
            'new_I':'seagreen','new_J':'gold'}
lim=[min(y_te.min(),pred_test.min())-5, max(y_te.max(),pred_test.max())+5]
axes[1].plot(lim,lim,'--',color='gray',label='Perfect')
axes[1].axhline(baseline_pred,color=(0.85,0.33,0.1),ls=':',
                label=f'Baseline ({baseline_pred:.0f}J)')
for grp in sorted(set(tg)):
    mask=tg==grp
    axes[1].scatter(y_te[mask],pred_test[mask],label=grp,s=80,alpha=0.8,
                    color=grp_colors.get(grp,'gray'),edgecolors='k',zorder=5)
axes[1].set_xlabel('True \u0394 (J)'); axes[1].set_ylabel('Predicted \u0394 (J)')
axes[1].set_title(f'Predicted vs True (TEST, RMSE={rmse_test:.1f}J, R\u00b2={r2:.3f})',
                  fontweight='bold')
axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3)
axes[1].set_xlim(lim); axes[1].set_ylim(lim)

ns=[max(int(f*len(idx_train)),10) for f in fracs]
axes[2].plot(ns,lc_tr,'o-',color=(0,0.45,0.74),label='Train RMSE')
axes[2].plot(ns,lc_va,'s-',color=(0.85,0.33,0.1),label='Val RMSE')
axes[2].axhline(bl_val,color='gray',ls='--',label='Baseline')
axes[2].set_xlabel('Training samples'); axes[2].set_ylabel('RMSE (J)')
axes[2].set_title('Learning Curve (data sufficiency)',fontweight='bold')
axes[2].legend(); axes[2].grid(alpha=0.3)

fig.suptitle(f'Grey-Box NN FINAL: {N} clean trajectories | '
             f'Test RMSE={rmse_test:.1f}J vs Baseline={bl_test:.1f}J '
             f'({100*(bl_test-rmse_test)/bl_test:+.1f}%) | '
             f'excitation-free dataset',
             fontsize=13,fontweight='bold')
fig.tight_layout(rect=[0,0,1,0.95])
out=f"{FIGDIR}/training_results.png"
fig.savefig(out,dpi=300,bbox_inches='tight',facecolor='white')
print(f"Saved: {out}")
print("\nALL DONE.")
