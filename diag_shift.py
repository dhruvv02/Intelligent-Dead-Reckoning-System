"""Why does the AI speed fail on the six-phone drives? Feature levels, speed bias and the self-check's choice."""
import glob,os,pickle,sys
os.environ["OMP_NUM_THREADS"]="2"
import matplotlib; matplotlib.use("Agg")
import numpy as np,pandas as pd
import config,idr_all_in_one_new as L
L.MAP_DIR=__import__("pathlib").Path("/Volumes/T7/idr_data/maps")
m=pickle.load(open(config.HGB_BASELINE_FILE,"rb"))
io=pd.read_pickle(config.DRIVES_FILE)
def stats(d,name):
    s=L.motion_signals(*(d[c].values for c in ("ax","ay","az","gx","gy","gz")))
    F=L.ai_features(d); sp,sg,st=m.predict(F); v=d.true_speed.values[::10][:len(sp)]; mov=v>3
    print(f"{name:42s} vert sd {np.std(s['vert'][::1]):5.2f} horiz mean {np.mean(s['horiz']):5.2f} rot mean {np.mean(s['rot']):5.3f} | AI speed mean {sp[mov].mean():5.1f} true {v[mov].mean():5.1f} MAE {np.abs(sp-v)[mov].mean():5.1f} | stop said {100*(st>.7)[mov].mean():4.0f}% of moving")
for n in ("Y1","S2","M","Vw3"): stats(io[n],"IO-VNBD "+n)
P=[p for p in sorted(glob.glob("/Volumes/T7/idr_data/drives10hz/[!.]*.pkl"))]
pick=[p for p in P if "Golf__Highway__recording_1" in p or "Passat__Urban_Road__recording_1" in p or "Golf__Expressway__recording_1" in p]
for p in pick: stats(pd.read_pickle(p),os.path.basename(p)[3:-4][:42])
# the self-check and speed in outages
for p in [x for x in pick if "Galaxy_S10" in x or "iPhone_8" in x]:
    d=pd.read_pickle(p); k=os.path.basename(p)[:-4].split("__"); rec="__".join(k[:3])
    fx=L.gps_fix_rows(d); st=L.pick_tunnel_starts(d,fx,np.random.default_rng(3),10); last=[int(fx[fx<=s][-1]) for s in st]
    run=L.DriveRun(d,m,L.FilterSettings(),save_at=sorted(set(st)|set(last)),road_name=rec); v=d.true_speed.values; R=[]
    for s in st:
        f0=run.outage_start(s); src=run.speed_choice(f0,seed=f0); x,y=run.tunnel(s,600,L.METHODS["5 FULL"]); est=run.end_of_outage[0].s[3]; dd=np.hypot(np.diff(x),np.diff(y)).sum(); g=run.saved[f0][1]
        R.append((src[0],round(src[1],2),round(dd),round(v[s:s+600].sum()/10),round(float(est),1),round(float(v[s+600]),1),g.ok))
    print(k[0][3:],k[1][:4],k[3][:8],"(source,gain,est dist,true dist,end v est,end v true,gyro ok)",R[:6])
