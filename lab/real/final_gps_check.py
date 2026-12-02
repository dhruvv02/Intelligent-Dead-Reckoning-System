"""Was the GPS itself wrong when each final-drive loss was scored? Per loss: reported accuracy at the scoring fix, distance of that fix and of our estimate from the nearest road, whether the fix jumped against its neighbours, later agreement, and gyro turn against GPS turn."""
import sys,glob,json,os
sys.path.insert(0,"idr_advanced/lab/real")
import numpy as np,pandas as pd,roadmap
pd.set_option("display.width",230);pd.set_option("display.max_columns",40)
S=sys.argv[1];roads=roadmap.read(sys.argv[2])
box=np.array([[r[:,0].min(),r[:,0].max(),r[:,1].min(),r[:,1].max()] for r in roads])
def road_d(la,lo):
    m=0.0006;k=np.flatnonzero((box[:,1]>la-m)&(box[:,0]<la+m)&(box[:,3]>lo-m)&(box[:,2]<lo+m));best=1e9
    kx=111320*np.cos(np.radians(la));ky=111320
    for i in k:
        r=roads[i];x=(r[:,1]-lo)*kx;y=(r[:,0]-la)*ky;ax,ay=x[:-1],y[:-1];dx,dy=x[1:]-ax,y[1:]-ay
        t=np.clip(-(ax*dx+ay*dy)/np.maximum(dx*dx+dy*dy,1e-9),0,1);best=min(best,float(np.hypot(ax+t*dx,ay+t*dy).min()))
    return best
def dist(a,b,c,d):return float(np.hypot((a-c)*111320,(b-d)*111320*np.cos(np.radians(c))))
def wrap(a):return (a+180)%360-180
rows=[]
for d in sorted(glob.glob(S+"/final/drive-*")):
    nm=os.path.basename(d)[-8:];L=pd.read_csv(d+"/LiveLog.csv");G=pd.read_csv(d+"/Location.csv").sort_values("time").reset_index(drop=True);m=json.load(open(d+"/Metadata.json"));G["s"]=(G.time-m["started_elapsed_ns"])/1e9
    Gy=pd.read_csv(d+"/Gyroscope.csv");A=pd.read_csv(d+"/TotalAcceleration.csv",nrows=200000)
    up=A[["x","y","z"]].mean().values.copy();up=up/np.linalg.norm(up);Gy["s"]=(Gy.time-m["started_elapsed_ns"])/1e9;Gy["yaw"]=np.degrees(Gy[["x","y","z"]].values@up)
    dr=L.status.astype(str).str.startswith("DR").values;i=0
    while i<len(L):
        if not dr[i]:i+=1;continue
        j=i
        while j+1<len(L) and dr[j+1]:j+=1
        if L.second[j]-L.second[i]+1>=3:
            st,en=float(L.second[i]),float(L.second[j]);bk=G[(G.s>=en)&(G.s<=en+4)]
            e=L.iloc[i:j+1].dropna(subset=["est_lat"]).iloc[-1]
            if len(bk):
                b=bk.iloc[0];k=b.name
                err=dist(e.est_lat,e.est_lon,b.latitude,b.longitude)
                # did the scoring fix jump? compare with neighbours' straight line
                prev=G.iloc[k-1] if k>0 else b;nxt=G.iloc[min(k+1,len(G)-1)]
                dtp=b.s-prev.s
                jump=dist(prev.latitude,prev.longitude,b.latitude,b.longitude)-prev.speed*dtp if dtp<3 else np.nan
                # GPS inside the loss
                w=G[(G.s>=st)&(G.s<=en)]
                acc_max=w.horizontalAccuracy.max() if len(w)>5 else np.nan
                rd=np.mean([road_d(x,y) for x,y in zip(w.latitude[::3],w.longitude[::3])]) if len(w)>5 else np.nan
                est_rows=L.iloc[i:j+1].dropna(subset=["est_lat"])
                estrd=np.mean([road_d(x,y) for x,y in zip(est_rows.est_lat[::3],est_rows.est_lon[::3])])
                # gyro turn against GPS turn; distance from GPS speed against GPS path
                g=Gy[(Gy.s>=st)&(Gy.s<=en)];yaw=np.trapezoid(g.yaw.values,g.s.values) if len(g)>5 else np.nan
                gpst=np.nan;path=dop=np.nan
                if len(w)>5:
                    br=w.bearing.values;gpst=-np.sum(wrap(np.diff(br)));path=sum(dist(w.latitude.values[q],w.longitude.values[q],w.latitude.values[q+1],w.longitude.values[q+1]) for q in range(len(w)-1));dop=np.trapezoid(w.speed.values,w.s.values)
                model=float(np.nansum(L.iloc[i:j+1].speed.values))
                rows.append(dict(ride=nm,start=int(st),sec=int(en-st+1),err=round(err),pct=round(100*err/model,1) if model>=20 else None,fix_acc=b.horizontalAccuracy,acc_max=acc_max,jump_m=None if np.isnan(jump) else round(jump,1),gps_road_m=None if np.isnan(rd) else round(rd,1),est_road_m=round(estrd,1),fix_road=round(road_d(b.latitude,b.longitude),1),est_end_road=round(road_d(e.est_lat,e.est_lon),1),model_d=round(model),gps_path=None if np.isnan(path) else round(path),dop_d=None if np.isnan(dop) else round(dop),yaw=None if np.isnan(yaw) else round(yaw),gps_turn=None if np.isnan(gpst) else round(gpst)))
        i=j+1
R=pd.DataFrame(rows);print(R.to_string())
print("fix accuracy all GPS: median",np.median(np.concatenate([pd.read_csv(d+"/Location.csv").horizontalAccuracy.values for d in glob.glob(S+"/final/drive-*")])))
print("Scoring-fix uncertainty as share of error: sum err",R.err.sum(),"sum fix_acc",R.fix_acc.sum())
q=R.copy();q["err_minus_acc"]=(q.err-q.fix_acc).clip(lower=0);print("If every error is reduced by full reported GPS accuracy: total %.1f%%"%(100*q.err_minus_acc.sum()/q.model_d.sum()))
