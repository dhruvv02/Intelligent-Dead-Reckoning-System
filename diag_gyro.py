import glob,os,pickle
os.environ["OMP_NUM_THREADS"]="2"
import matplotlib; matplotlib.use("Agg")
import numpy as np,pandas as pd
import config,idr_all_in_one_new as L
m=pickle.load(open(config.HGB_BASELINE_FILE,"rb"))
for key in ("VW_Golf__Urban_Road__recording_1__Galaxy_S10","VW_Golf__Urban_Road__recording_1__iPhone_8_Plus","VW_Golf__Expressway__recording_1__Mi_11","VW_Golf__Highway__recording_1__iPhone_15_Pro_Max"):
    d=pd.read_pickle(f"/Volumes/T7/idr_data/drives10hz/{key}.pkl"); fx=L.gps_fix_rows(d)
    gc=np.vstack([np.zeros(3),np.cumsum(d[["gx","gy","gz"]].values,axis=0)])[:-1]; mg=d[["mx","my","mz"]].rolling(10,min_periods=1).mean().values
    out=[]
    for r in range(6000,len(d)-1200,6000):
        g,c=L.calibrate(d,fx,gc,mg,r,gyro_prior=m.gyro_prior); out.append((g.ok,np.round(g.k,2).tolist(),g.useless,c.ok,round(float(np.degrees(c.sigma)))))
    print(key[3:],"prior",np.round(m.gyro_prior,2).tolist(),"\n  (gyro ok,k,useless,compass ok,compass sigma deg)",out[:4])
    # direct check: does gyro explain the true heading change?
    h=np.unwrap(np.radians(d.true_heading.values[::50])); dh=np.diff(h); gs=np.diff(gc[::50],axis=0)/10; ok=(d.true_speed.values[::50][:-1]>4)&(np.abs(dh)<2)&d.truth_ok.values[::50][:-1]
    k=np.linalg.lstsq(gs[ok],dh[ok],rcond=None)[0]; print("  fit to RTK heading: k",np.round(k,2).tolist(),"R2 %.2f"%(1-np.var(dh[ok]-gs[ok]@k)/np.var(dh[ok])))
    cour=np.unwrap(np.radians(d.gps_course.values[::50])); dc=np.diff(cour); ok2=ok&(np.abs(dc)<2); k2=np.linalg.lstsq(gs[ok2],dc[ok2],rcond=None)[0]; print("  fit to phone GPS course: k",np.round(k2,2).tolist(),"R2 %.2f"%(1-np.var(dc[ok2]-gs[ok2]@k2)/np.var(dc[ok2])))
