cd "/Users/cosec/Downloads/Intelligent Dead Reckoning System/idr_advanced"
P=/usr/local/bin/python3; C=/Volumes/T7/idr_data; B="V11=true OWNSTOP=true ANCHOR=true TYRE=true PRACTICE=true PRACTICE_KEEP_CHECK=true"
for f in "" "CARRY=true"; do tag=${f:+_c}
  NAV_DRIVES=$PWD/lab/out/nav_sample $P test_sixphone_nav.py ns$tag ${=B} ${=f} OWN=true 'MODELS="out/trees_final_without_{car}.pkl"' 2>&1 | grep -E "Error" | cut -c1-150
  NAV_MAPS=$C/comma_maps NAV_DRIVES=$C/comma_drives_c7 $P test_sixphone_nav.py c7$tag ${=B} ${=f} 'MODELS="out/trees_comma_car1.pkl"' 2>&1 | grep -E "Error" | cut -c1-150
  NAV_MAPS=$C/urbannav/deep_maps NAV_DRIVES=$C/urbannav/deep_drive NAV_PER_DRIVE=60 $P test_sixphone_nav.py hk$tag ${=B} ${=f} 'MODELS="out/trees_final.pkl"' 2>&1 | grep -E "Error" | cut -c1-150
done
$P -I - <<'PY'
import pandas as pd
f=lambda g:pd.Series(dict(n=len(g),med=g.drift_pct.median(),tot=100*g.error_m.sum()/g.distance_m.sum(),u10=100*(g.drift_pct<10).mean(),metres=g.error_m.median(),p90=g.drift_pct.quantile(.9)))
for s in ("ns","c7","hk"):
    for t in ("","_c"):
        r=pd.read_csv(f"out/sixphone_nav_{s}{t}.csv");q=r[r.method=="6 FULL+map"];g=q.groupby("tunnel_s").apply(f,include_groups=False).round(1);print(f"{s+t:6s} med {g['med'].tolist()} tot {g['tot'].tolist()} u10 {g['u10'].tolist()} metres {g['metres'].tolist()} p90 {g['p90'].tolist()}")
for name,l in (("before","ns"),("carry","ns_c")):
    x=pd.read_csv(f"out/sixphone_nav_{l}.csv");q=x[x.tunnel_s==60]
    print(name);print(q[q.method.isin(["5 FULL","6 FULL+map"])].groupby(["env","method"]).apply(f,include_groups=False).round(1).to_string())
PY
