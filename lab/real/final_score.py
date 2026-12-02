"""One scorer for every ride, same rule as the app's ResultsImage.kt: a loss is a run of DR rows of 3 s or more, scored at the first fix within 4 s after its last second.
usage: score3.py PROJECT_ROOT REPLAY_ROOT OUT.csv"""
import sys, glob, os, io, json, zipfile
import numpy as np, pandas as pd
pd.set_option("display.width", 230); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 200)
root, S, out = sys.argv[1:4]
def dist(a,b,c,d): return float(np.hypot((a-c)*111320,(b-d)*111320*np.cos(np.radians(c))))
def wrap(a): return (a+180)%360-180
def score(name, L, G, meta):
    base=meta.get("started_elapsed_ns") or G.time.iloc[0]
    G=G.sort_values("time").reset_index(drop=True); G["s"]=(G.time-base)/1e9
    dr=L.status.astype(str).str.startswith("DR").values; rows=[]; i=0
    while i<len(L):
        if not dr[i]: i+=1; continue
        j=i
        while j+1<len(L) and dr[j+1]: j+=1
        sec=int(L.second[j]-L.second[i]+1)
        if sec>=3:
            end=float(L.second[j]); start=float(L.second[i])
            back=G[(G.s>=end)&(G.s<=end+4)]
            w=L.iloc[i:j+1]; ok=w.dropna(subset=["est_lat"])
            d=float(np.nansum(w.speed.values))
            row=dict(ride=name[-8:],start=int(start),sec=sec,dist=d,err=np.nan,plain=np.nan)
            g0=G[G.s<=start].iloc[-1] if (G.s<=start).any() else G.iloc[0]
            if len(back) and len(ok):
                b=back.iloc[0]; e=ok.iloc[-1]; row["err"]=dist(e.est_lat,e.est_lon,b.latitude,b.longitude)
                dt=b.s-g0.s; v=max(g0.speed,0)
                hx=g0.latitude+v*dt*np.cos(np.radians(g0.bearing))/111320
                hy=g0.longitude+v*dt*np.sin(np.radians(g0.bearing))/(111320*np.cos(np.radians(g0.latitude)))
                row["plain"]=dist(hx,hy,b.latitude,b.longitude)
                row["net_turn"]=abs(wrap(b.bearing-g0.bearing)) if b.speed>2 and g0.speed>2 else np.nan
                row["v_in"]=g0.speed*3.6; row["v_out"]=b.speed*3.6
            gw=G[(G.s>=start)&(G.s<=end)]
            row["gps_seen"]=len(gw)>=0.7*sec
            if row["gps_seen"]:
                v=gw.speed.clip(lower=0).values*3.6; brg=gw[gw.speed>1.5].bearing.values
                row.update(gps_mean_v=v.mean(),slow_share=(v<15).mean(),stopped_s=int((v<3).sum()),stops=int(((v[1:]<5)&(v[:-1]>=5)).sum()),turned=float(np.abs(wrap(np.diff(brg))).sum()) if len(brg)>1 else 0.0,vmax=v.max())
            rows.append(row)
        i=j+1
    return rows
def summ(q,lab):
    q=q.dropna(subset=["err"]); p=100*q.err/q.dist; p=p[q.dist>=20]
    return dict(set=lab,n=len(q),total=round(100*q.err.sum()/q.dist.sum(),1),med_m=round(q.err.median(),1),med_pct=round(p.median(),1),under10=f"{int((p<10).sum())}/{len(p)}",worst_m=round(q.err.max()),plain_total=round(100*q.plain.sum()/q.dist.sum(),1),plain_med=round(q.plain.median()),better=f"{int((q.err<q.plain).sum())}/{len(q)}")
all_rows=[]; ver={}
for z in sorted(glob.glob(root+"/drive-2026-11-04--*.zip")):
    zf=zipfile.ZipFile(z); names=zf.namelist(); name=os.path.basename(z)[:-4]
    if "LiveLog.csv" not in names: print(name,"no LiveLog"); continue
    meta=json.loads(zf.read("Metadata.json")); ver[name[-8:]]=meta.get("app_version")
    L=pd.read_csv(io.BytesIO(zf.read("LiveLog.csv"))); G=pd.read_csv(io.BytesIO(zf.read("Location.csv")))
    if "speed" not in L or "est_lat" not in L: print(name,"cols",list(L.columns)); continue
    all_rows+= [dict(r,app=meta.get("app_version")) for r in score(name,L,G,meta)]
R=pd.DataFrame(all_rows); R["pct"]=(100*R.err/R.dist).where(R.dist>=20)
print("versions",ver)
print(pd.DataFrame([summ(g,f"app {k}") for k,g in R.groupby("app")]).to_string())
F=R[R.app=="0.9"].copy()
print(F[["ride","start","sec","dist","err","pct","plain","net_turn","v_in","v_out","gps_mean_v","slow_share","stopped_s","stops","turned","vmax"]].round(1).to_string())
print(pd.DataFrame([summ(g,k) for k,g in F.groupby("ride")]+[summ(F,"ALL 0.9")]).to_string())
F.to_csv(out,index=False)
# difficulty groups on final cuts where GPS was logged
K=F[F.gps_seen==True]
g=[("mean under 20 km/h",K.gps_mean_v<20),("mean 20-30",(K.gps_mean_v>=20)&(K.gps_mean_v<30)),("mean over 30",K.gps_mean_v>=30),("with a stop",K.stops>0),(">=90 deg turned in all",K.turned>=90)]
print(pd.DataFrame([summ(K[m],l) for l,m in g if m.any()]).to_string())
# like for like: replay variants on the same stretches
def rep(n):
    rows=[]
    for _,l in F.iterrows():
        nm="drive-2026-11-04--"+l.ride; d=f"{S}/final/{nm}"
        G=pd.read_csv(d+"/Location.csv").sort_values("time").reset_index(drop=True); m=json.load(open(d+"/Metadata.json")); G["s"]=(G.time-m["started_elapsed_ns"])/1e9
        fs=glob.glob(f"{S}/final_rep_{n}/{nm}__*_*.csv"); pick=None
        for f in fs:
            a,b=map(float,os.path.basename(f)[:-4].split("__")[1].split("_"))
            if abs(a-(l.start-1))<=2.5 and abs(b-l.sec)<=3: pick=(f,a,b)
        if pick: f,a,b=pick; P=pd.read_csv(f); end=a+b
        else: P=pd.read_csv(f"{S}/final_rep_{n}/{nm}__plain.csv"); end=l.start+l.sec-1; a=l.start
        w=P[(P.second>a)&(P.second<=end)&P.status.astype(str).str.startswith("DR")]
        if not len(w): rows.append(dict(ride=l.ride,start=l.start,err=np.nan,dist=np.nan,plain=l.plain)); continue
        back=G[G.s>=w.second.iloc[-1]]
        if not len(back): continue
        b_=back.iloc[0]; e=w.dropna(subset=["lat"]).iloc[-1]
        rows.append(dict(ride=l.ride,start=l.start,sec=l.sec,err=dist(e.lat,e.lon,b_.latitude,b_.longitude),dist=float(np.nansum(w.speed.values)),plain=l.plain,picked=bool(pick)))
    return pd.DataFrame(rows)
tb=[summ(F,"LIVE 0.9")]; X=F[["ride","start","sec","dist","err","plain"]].round(1).copy()
for n,lab in [("09","replay 0.9 as ridden"),("car","replay car trees"),("first","replay first-ride settings, car trees")]:
    r=rep(n); tb.append(summ(r,lab)); X=X.merge(r[["ride","start","err","dist"]].round(1).rename(columns={"err":"err_"+n,"dist":"d_"+n}),on=["ride","start"],how="left")
print(pd.DataFrame(tb).to_string()); print(X.to_string()); X.to_csv(out.replace(".csv","_compare.csv"),index=False)
# speed error in hidden seconds for each model
print("speed MAE in hidden seconds, km/h, per GPS speed band")
for n in ["09","car"]:
    H=[]
    for f in glob.glob(f"{S}/final_rep_{n}/*__*_*.csv"):
        spec=os.path.basename(f)[:-4].split("__")[1]
        if spec=="plain": continue
        a,b=map(float,spec.split("_")); P=pd.read_csv(f); w=P[(P.second>a)&(P.second<=a+b)&(P.gps_age<2)].dropna(subset=["speed","gps_speed"]); H.append(w)
    H=pd.concat(H); H["e"]=(H.speed-H.gps_speed)*3.6; H["v"]=H.gps_speed*3.6
    print(n,"all n",len(H),"MAE %.2f bias %+.2f"%(H.e.abs().mean(),H.e.mean()),[(f"{lo}-{hi}",int(((H.v>=lo)&(H.v<hi)).sum()),round(H[(H.v>=lo)&(H.v<hi)].e.abs().mean(),1),round(H[(H.v>=lo)&(H.v<hi)].e.mean(),1)) for lo,hi in [(0,15),(15,30),(30,45),(45,90)]])
print(R[R.app.isin(["0.3","0.5","0.6"])][["app","ride","start","sec","dist","err","pct","plain","v_in","v_out"]].round(1).to_string())
print("0.3 as ridden, losses >=20 m", R[(R.app=="0.3")].dist.sum().round(), R[(R.app=="0.3")].err.sum().round())
