"""Can signed forward acceleration, with the phone's forward axis fitted to recent GPS, predict speed changes in an outage?
Per outage: fit weights w on the last 10 min so that w . (integrated linear acceleration) follows GPS speed change over 5 s.
usage: python3 -I test_forward_accel.py"""
import glob,os
import numpy as np,pandas as pd
rows=[]
for p in sorted(glob.glob("/Volumes/T7/idr_data/drives10hz/[!.]*.pkl")):
    if "Galaxy_S10" not in p and "iPhone_8" not in p: continue
    d=pd.read_pickle(p); a=d[["ax","ay","az"]].values.astype(float); v=d.true_speed.values; gv=d.gps_speed.values
    g=pd.DataFrame(a).rolling(100,min_periods=10).mean().bfill().values; lin=a-g; cum=np.vstack([np.zeros(3),np.cumsum(lin,0)])/10
    rng=np.random.default_rng(1); n=len(d)
    for s in rng.integers(6000,n-1300,25):
        if v[s]<3 or not d.truth_ok.values[s:s+1200].all(): continue
        t=np.arange(s-6000,s-50,10); X=cum[t+50]-cum[t]; y=gv[t+50]-gv[t]
        w=np.linalg.solve(X.T@X+np.eye(3),X.T@y); fit=1-np.var(y-X@w)/max(np.var(y),1e-6)
        for L in (10,30,60,120):
            dv=(cum[s+L*10]-cum[s])@w; rows.append(dict(L=L,fit=fit,pred=dv,true=v[s+L*10]-v[s],env=os.path.basename(p).split("__")[1]))
r=pd.DataFrame(rows)
print("fit R2 on the last 10 min: median %.2f"%r[r.L==10].fit.median())
for L,q in r.groupby("L"):
    print(f"{L:3d} s: speed-change error if holding {q.true.abs().mean():5.2f} m/s, with forward acceleration {np.abs(q.true-q.pred).mean():5.2f} m/s, R2 {1-((q.true-q.pred)**2).sum()/((q.true-q.true.mean())**2).sum():5.2f}, corr {np.corrcoef(q.pred,q.true)[0,1]:.2f}, n {len(q)}")
