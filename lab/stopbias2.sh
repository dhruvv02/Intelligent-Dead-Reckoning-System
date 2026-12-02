cd "/Users/cosec/Downloads/Intelligent Dead Reckoning System/idr_advanced"
P=/usr/local/bin/python3; C=/Volumes/T7/idr_data; B="V11=true OWNSTOP=true ANCHOR=true TYRE=true PRACTICE=true PRACTICE_KEEP_CHECK=true CARRY=true STOPBIAS=true"
for v in "a STOP_BIAS_MIN_ROWS=100" "b STOP_BIAS_MIN_ROWS=100 STOP_BIAS_MAX_AGE_S=180" "c STOP_BIAS_MIN_ROWS=300"; do set -- ${=v}; t=$1; shift
  NAV_MAPS=$C/comma_maps NAV_DRIVES=$C/comma_drives_c7 $P test_sixphone_nav.py c7_sb$t ${=B} "$@" 'MODELS="out/trees_comma_car1.pkl"' 2>&1 | grep Error | cut -c1-140
  NAV_MAPS=$C/urbannav/deep_maps NAV_DRIVES=$C/urbannav/deep_drive NAV_PER_DRIVE=60 $P test_sixphone_nav.py hk_sb$t ${=B} "$@" 'MODELS="out/trees_final.pkl"' 2>&1 | grep Error | cut -c1-140
done
$P -I - <<'PY'
import pandas as pd
f=lambda g:pd.Series(dict(med=g.drift_pct.median(),tot=100*g.error_m.sum()/g.distance_m.sum(),u10=100*(g.drift_pct<10).mean(),metres=g.error_m.median()))
names={"":"carry only","sb":"stops, 3 s, 10 min","sba":"stops, 10 s, 10 min","sbb":"stops, 10 s, 3 min","sbc":"stops, 30 s, 10 min"}
for s in ("c7","hk"):
    for t,n in names.items():
        l={"":f"{s}_c"}.get(t,f"{s}_{t}");r=pd.read_csv(f"out/sixphone_nav_{l}.csv");q=r[r.method=="6 FULL+map"];g=q.groupby("tunnel_s").apply(f,include_groups=False).round(1);print(f"{s} {n:22s} med {g['med'].tolist()} tot {g['tot'].tolist()} u10 {g['u10'].tolist()}")
PY
