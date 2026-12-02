"""Like-for-like replay on the final stretches. Each cut: last row still hidden, truth is GPS interpolated at that second, so a returned fix can never leak in."""
import sys,glob,os,json
import numpy as np,pandas as pd
pd.set_option("display.width",200);pd.set_option("display.max_columns",30)
S=sys.argv[1];names=sys.argv[2:]
def dist(a,b,c,d):return float(np.hypot((a-c)*111320,(b-d)*111320*np.cos(np.radians(c))))
def wrap(a):return (a+180)%360-180
res={}
for n in names:
    rows=[]
    for f in sorted(glob.glob(f"{S}/final_rep_{n}/*__*_*.csv")):
        nm,spec=os.path.basename(f)[:-4].split("__")
        if spec=="plain":continue
        a,b=map(float,spec.split("_"));d=f"{S}/final/{nm}"
        G=pd.read_csv(d+"/Location.csv").sort_values("time");t0=pd.read_csv(d+"/TotalAcceleration.csv",usecols=["time"],nrows=1).time[0];G["s"]=(G.time-t0)/1e9
        P=pd.read_csv(f);w=P[(P.second>a)&(P.second<=a+b-1)&P.lat.notna()]
        w=w[w.second<=G.s.max()]
        e=w.iloc[-1];s=e.second
        la=np.interp(s,G.s,G.latitude);lo=np.interp(s,G.s,G.longitude);v=np.interp(s,G.s,G.speed);br=G[G.s<=s].bearing.iloc[-1]
        g0=G[G.s<=a].iloc[-1];dt=s-g0.s
        hx=g0.latitude+g0.speed*dt*np.cos(np.radians(g0.bearing))/111320;hy=g0.longitude+g0.speed*dt*np.sin(np.radians(g0.bearing))/(111320*np.cos(np.radians(g0.latitude)))
        rows.append(dict(ride=nm[-8:],start=int(a),sec=int(s-a),err=dist(e.lat,e.lon,la,lo),dist=float(np.nansum(w.speed.values)),plain=dist(hx,hy,la,lo),head=abs(wrap(e.heading-br)) if v>2 else np.nan))
    # the one real gap, from the plain run
    nm="drive-2026-11-04--19-18-55";P=pd.read_csv(f"{S}/final_rep_{n}/{nm}__plain.csv");d=f"{S}/final/{nm}"
    G=pd.read_csv(d+"/Location.csv").sort_values("time");t0=pd.read_csv(d+"/TotalAcceleration.csv",usecols=["time"],nrows=1).time[0];G["s"]=(G.time-t0)/1e9
    i=np.where(np.diff(G.s.values)>5)[0][0];A,B=G.iloc[i],G.iloc[i+1]
    w=P[(P.second>A.s)&(P.second<=B.s)&P.lat.notna()];e=w.iloc[-1];dt=B.s-A.s
    hx=A.latitude+A.speed*dt*np.cos(np.radians(A.bearing))/111320;hy=A.longitude+A.speed*dt*np.sin(np.radians(A.bearing))/(111320*np.cos(np.radians(A.latitude)))
    rows.append(dict(ride=nm[-8:],start=int(A.s),sec=int(dt),err=dist(e.lat,e.lon,B.latitude,B.longitude),dist=float(np.nansum(w.speed.values)),plain=dist(hx,hy,B.latitude,B.longitude),head=abs(wrap(e.heading-B.bearing))))
    R=pd.DataFrame(rows);R["pct"]=(100*R.err/R.dist).where(R.dist>=20);res[n]=R
    p=R.pct.dropna();print(f"{n}: n={len(R)} total={100*R.err.sum()/R.dist.sum():.1f}% median={R.err.median():.1f} m median_pct={p.median():.1f} under10={(p<10).sum()}/{len(p)} worst={R.err.max():.0f} plain_total={100*R.plain.sum()/R.dist.sum():.1f}% plain_med={R.plain.median():.0f} better={(R.err<R.plain).sum()}/{len(R)} head_med={R['head'].median():.1f} head_worst={R['head'].max():.1f}")
X=res[names[0]][["ride","start","sec","plain"]].round(0)
for n in names:X[n+"_err"]=res[n].err.round(1);X[n+"_d"]=res[n].dist.round(0)
print(X.to_string())
