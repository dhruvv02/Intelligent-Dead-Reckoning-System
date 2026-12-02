"""7 Nov rides. One scorer for every ride, same rule as the app's ResultsImage.kt: a loss is a run of DR rows of 3 s or more, scored at the first fix within 4 s after its last second.
usage: score3.py PROJECT_ROOT REPLAY_ROOT OUT.csv"""
import sys, glob, os, io, json, zipfile
import numpy as np, pandas as pd
pd.set_option("display.width", 230); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 200)
root, out = sys.argv[1:3]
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

# 7 Nov rides (app 1.3): live tests as the app scored them, by ride, against plain phone dead reckoning.
all_rows=[]; info=[]
for z in sorted(sum([glob.glob(root+"/drive-"+d+"--*.zip") for d in os.environ.get("RIDE_DATES","2026-11-07").split(",")],[])):
    zf=zipfile.ZipFile(z); name=os.path.basename(z)[:-4]
    meta=json.loads(zf.read("Metadata.json"))
    L=pd.read_csv(io.BytesIO(zf.read("LiveLog.csv"))); G=pd.read_csv(io.BytesIO(zf.read("Location.csv")))
    rows=score(name,L,G,meta)
    gyro="Gyroscope.csv" in zf.namelist()
    models=L[L.status.astype(str).str.startswith("DR")].speed_model.value_counts().to_dict() if "speed_model" in L else {}
    info.append(dict(ride=name[-8:],device=meta.get("model"),gyro=gyro,vehicle_model=meta.get("vehicle_model"),minutes=round(meta.get("seconds",0)/60,1),km=round(meta.get("gps_distance_m",0)/1000,1),speed_models=models))
    all_rows+=[dict(r,device=meta.get("model"),gyro=gyro) for r in rows]
R=pd.DataFrame(all_rows); R["pct"]=(100*R.err/R.dist).where(R.dist>=20)
pd.set_option("display.max_colwidth",80)
print(pd.DataFrame(info).to_string())
print(R[["ride","start","sec","dist","err","pct","plain","v_in","v_out","gps_mean_v","stops","turned","net_turn"]].round(1).to_string())
print(pd.DataFrame([summ(g,k) for k,g in R.groupby("ride")]+[summ(R[R.gyro],"phone (M34) rides"),summ(R,"ALL")]).to_string())
R.to_csv(out,index=False)
