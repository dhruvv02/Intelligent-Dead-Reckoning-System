cd "/Users/cosec/Downloads/Intelligent Dead Reckoning System/idr_advanced"
P=/usr/local/bin/python3; C=/Volumes/T7/idr_data; B="V11=true OWNSTOP=true ANCHOR=true TYRE=true PRACTICE=true PRACTICE_KEEP_CHECK=true CARRY=true STOPBIAS=true"
NAV_DRIVES=$PWD/lab/out/nav_sample $P test_sixphone_nav.py ns_sb ${=B} OWN=true 'MODELS="out/trees_final_without_{car}.pkl"' 2>&1 | grep Error | cut -c1-140
NAV_MAPS=$C/urbannav/deep_maps NAV_DRIVES=$C/urbannav/deep_drive NAV_PER_DRIVE=60 $P test_sixphone_nav.py hk_sb ${=B} 'MODELS="out/trees_final.pkl"' 2>&1 | grep Error | cut -c1-140
NAV_MAPS=$C/stride_maps NAV_DRIVES=$C/stride_drives NAV_PER_DRIVE=20 $P test_sixphone_nav.py st_sb ${=B} 'MODELS="out/trees_final.pkl"' 2>&1 | grep Error | cut -c1-140
NAV_MAPS=$C/comma_maps NAV_DRIVES=$C/comma_drives_c7 $P test_sixphone_nav.py c7_sb ${=B} 'MODELS="out/trees_comma_car1.pkl"' 2>&1 | grep Error | cut -c1-140
$P -I - <<'PY'
import pandas as pd
f=lambda g:pd.Series(dict(n=len(g),med=g.drift_pct.median(),tot=100*g.error_m.sum()/g.distance_m.sum(),u10=100*(g.drift_pct<10).mean(),metres=g.error_m.median(),p90=g.drift_pct.quantile(.9)))
for a,b in (("ns_c","ns_sb"),("hk_c","hk_sb"),("st_16","st_sb"),("c7_c","c7_sb")):
    for l in (a,b):
        for m in ("6 FULL+map","5 FULL"):
            r=pd.read_csv(f"out/sixphone_nav_{l}.csv");q=r[r.method==m];g=q.groupby("tunnel_s").apply(f,include_groups=False).round(1);print(f"{l:7s} {m:11s} med {g['med'].tolist()} tot {g['tot'].tolist()} u10 {g['u10'].tolist()} metres {g['metres'].tolist()}")
    x=pd.read_csv(f"out/sixphone_nav_{a}.csv");y=pd.read_csv(f"out/sixphone_nav_{b}.csv");k=[c for c in ("drive","phone","start","tunnel_s","method") if c in x];m=x.merge(y,on=k,suffixes=("_a","_b"));m=m[(m.method=="5 FULL")&(m.tunnel_s==60)];d=m.error_m_b-m.error_m_a;print(f"   sensors only, 60 s: changed by over 5 m in {100*(d.abs()>5).mean():.0f}% of outages, better {100*(d<-5).mean():.0f}%, worse {100*(d>5).mean():.0f}%")
PY
