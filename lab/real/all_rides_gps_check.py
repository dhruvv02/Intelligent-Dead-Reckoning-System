import sys,glob,io,json,zipfile,os
sys.path.insert(0,"idr_advanced/lab/real")
import numpy as np,pandas as pd,roadmap
pd.set_option("display.width",220);pd.set_option("display.max_columns",30);pd.set_option("display.max_rows",100)
roads=roadmap.read(sys.argv[1]);box=np.array([[r[:,0].min(),r[:,0].max(),r[:,1].min(),r[:,1].max()] for r in roads])
def road_d(la,lo):
    m=0.0012;k=np.flatnonzero((box[:,1]>la-m)&(box[:,0]<la+m)&(box[:,3]>lo-m)&(box[:,2]<lo+m));best=999.
    kx=111320*np.cos(np.radians(la));ky=111320
    for i in k:
        r=roads[i];x=(r[:,1]-lo)*kx;y=(r[:,0]-la)*ky;ax,ay=x[:-1],y[:-1];dx,dy=x[1:]-ax,y[1:]-ay
        t=np.clip(-(ax*dx+ay*dy)/np.maximum(dx*dx+dy*dy,1e-9),0,1);best=min(best,float(np.hypot(ax+t*dx,ay+t*dy).min()))
    return best
def dist(a,b,c,d):return np.hypot((a-c)*111320,(b-d)*111320*np.cos(np.radians(c)))
rows=[];los=[]
for z in sorted(glob.glob("drive-2026-11-04--*.zip")):
    f=zipfile.ZipFile(z);m=json.loads(f.read("Metadata.json"));G=pd.read_csv(io.BytesIO(f.read("Location.csv"))).sort_values("time").reset_index(drop=True);L=pd.read_csv(io.BytesIO(f.read("LiveLog.csv")))
    G["s"]=(G.time-m["started_elapsed_ns"])/1e9;dt=np.diff(G.s);step=dist(G.latitude.values[:-1],G.longitude.values[:-1],G.latitude.values[1:],G.longitude.values[1:])
    ex=step-G.speed.values[:-1].clip(0)*dt;jumps=int(((ex>10)&(dt<3)).sum())
    rd=np.array([road_d(a,b) for a,b in zip(G.latitude[::2],G.longitude[::2])])
    rows.append(dict(ride=z[18:26],app=m["app_version"],fixes=len(G),acc_med=G.horizontalAccuracy.median(),acc_p99=round(G.horizontalAccuracy.quantile(.99),1),acc_max=G.horizontalAccuracy.max(),over15m=int((G.horizontalAccuracy>15).sum()),jumps_over_10m=jumps,road_med=round(np.median(rd),1),road_p99=round(np.quantile(rd,.99),1),off_road_20m=int((rd>20).sum())))
    dr=L.status.astype(str).str.startswith("DR").values;i=0
    while i<len(L):
        if not dr[i]:i+=1;continue
        j=i
        while j+1<len(L) and dr[j+1]:j+=1
        if L.second[j]-L.second[i]+1>=3:
            en=float(L.second[j]);bk=G[(G.s>=en)&(G.s<=en+4)];e=L.iloc[i:j+1].dropna(subset=["est_lat"])
            if len(bk) and len(e):
                b=bk.iloc[0];e=e.iloc[-1];d=float(np.nansum(L.iloc[i:j+1].speed));err=float(dist(e.est_lat,e.est_lon,b.latitude,b.longitude))
                # is the first fix wrong? project 5 s after it back along its track
                later=G[(G.s>b.s+4)&(G.s<b.s+7)]
                los.append(dict(ride=z[18:26],app=m["app_version"],sec=int(L.second[j]-L.second[i]+1),err=round(err),pct=round(100*err/d,1) if d>=20 else None,fix_acc=b.horizontalAccuracy,fix_road=round(road_d(b.latitude,b.longitude),1),est_road=round(road_d(e.est_lat,e.est_lon),1)))
        i=j+1
print(pd.DataFrame(rows).to_string());Q=pd.DataFrame(los);print(Q.to_string())
print("losses",len(Q),"fix accuracy >10 m:",int((Q.fix_acc>10).sum()),"fix >15 m off road:",int((Q.fix_road>15).sum()))
F=Q[Q.app=="0.9"];print("final by length");
for lo,hi,l in [(25,40,"30"),(50,70,"60"),(85,100,"90"),(115,130,"120")]:
    q=F[(F.sec>=lo)&(F.sec<hi)];print(l,len(q),q.err.tolist(),q.pct.tolist())
