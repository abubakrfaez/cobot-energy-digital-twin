"""
Record the idle power of the arm at rest.

Dissertation: Section 3.5, Table K.1.
Usage : python code/2_training_data/record_idle.py open|mid|close
        open  at the start of a laboratory session, 300 s
        mid   in the middle, 120 s
        close at the end, 300 s
Robot : set KINOVA_IP, KINOVA_USER, KINOVA_PASSWORD if they differ from the
        factory defaults
Writes: rerun/recordings/idle/idle_<name>.csv (columns t_s, V, I, P_W, max_qd)
"""
import collections, collections.abc
for _n in ['MutableMapping','MutableSequence','Iterable','Mapping','Sequence']:
    setattr(collections,_n,getattr(collections.abc,_n))
import sys,os,time,csv
from pathlib import Path
import numpy as np
import kortex_api.autogen.client_stubs.BaseCyclicClientRpc as BaseCyclicRpc
from kortex_api.UDPTransport import UDPTransport
from kortex_api.RouterClient import RouterClient
from kortex_api.SessionManager import SessionManager
from kortex_api.autogen.messages import Session_pb2

PROJECT=str(Path(__file__).resolve().parents[2])
OUT=f"{PROJECT}/rerun/recordings/idle"; os.makedirs(OUT,exist_ok=True)   # published recordings are never overwritten
PH={'open':300,'mid':120,'close':300}
ph=sys.argv[1] if len(sys.argv)>1 and sys.argv[1] in PH else None
if not ph: print("Usage: record_idle.py open|mid|close"); sys.exit(1)
DUR=PH[ph]; CSVF=f"{OUT}/idle_{ph}.csv"

tr=UDPTransport(); tr.connect(os.environ.get("KINOVA_IP","192.168.1.10"),10001)   # factory default address
r=RouterClient(tr,lambda e:print(e))
si=Session_pb2.CreateSessionInfo()
si.username=os.environ.get('KINOVA_USER','admin'); si.password=os.environ.get('KINOVA_PASSWORD','admin')  # factory defaults
sm=SessionManager(r); sm.CreateSession(si)
bc=BaseCyclicRpc.BaseCyclicClient(r)
print(f"Connected. Recording idle '{ph}' for {DUR}s -> {CSVF}")

fb=bc.RefreshFeedback()
v0=max(abs(np.deg2rad(a.velocity)) for a in fb.actuators[:7])
if v0>0.01: print(f"ABORT: arm moving ({v0:.3f} rad/s)."); sys.exit(2)

rows=[]; t0=time.time(); n=0
try:
    while time.time()-t0<DUR:
        fb=bc.RefreshFeedback(); el=time.time()-t0
        V,I=fb.base.arm_voltage,fb.base.arm_current
        vm=max(abs(np.deg2rad(a.velocity)) for a in fb.actuators[:7])
        rows.append([el,V,I,V*I,vm]); n+=1
        if n%1000==0:
            P=np.array([x[3] for x in rows])
            print(f"  {el:5.0f}s | n={n} | mean={P.mean():.2f}W std={P.std():.2f}W")
except KeyboardInterrupt:
    print("\nStopped early, saving what was recorded.")
with open(CSVF,'w',newline='') as f:
    w=csv.writer(f); w.writerow(['t_s','V','I','P_W','max_qd']); w.writerows(rows)
P=np.array([x[3] for x in rows])
print(f"\nIDLE '{ph}': n={len(rows)} | mean={P.mean():.2f}W std={P.std():.2f}W "
      f"| vs 32.6W: {P.mean()-32.6:+.2f}W ({100*(P.mean()-32.6)/32.6:+.1f}%)")
try: sm.CloseSession(); tr.disconnect()
except: pass

