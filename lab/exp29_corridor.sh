#!/bin/zsh
# Do road maps cut around the whole drive flatter the map result? Same outages with a corridor three times wider, so the map gives far less hint of where the drive went. Paired against out/sixphone_nav_ns_c.csv.
cd "/Users/cosec/Downloads/Intelligent Dead Reckoning System/idr_advanced"
W=/Volumes/T7/idr_data/maps_wide; mkdir -p $W
out/venv_maps/bin/python - <<'PY'
import sys
import build_maps
build_maps.CORRIDOR = 0.042
sys.argv = ["x", "/Volumes/T7/idr_data/maps/china-latest.osm.pbf", "lab/out/nav_sample", "/Volumes/T7/idr_data/maps_wide"]
build_maps.main()
PY
B="V11=true OWNSTOP=true ANCHOR=true TYRE=true PRACTICE=true PRACTICE_KEEP_CHECK=true CARRY=true OWN=true"
NAV_MAPS=$W NAV_DRIVES=$PWD/lab/out/nav_sample /usr/local/bin/python3 test_sixphone_nav.py ns_wide ${=B} 'MODELS="out/trees_final_without_{car}.pkl"' 2>&1 | tail -3 | cut -c1-200
/usr/local/bin/python3 -I - <<'PY'
import pandas as pd
a=pd.read_csv("out/sixphone_nav_ns_c.csv");b=pd.read_csv("out/sixphone_nav_ns_wide.csv")
f=lambda g:pd.Series(dict(n=len(g),med=g.drift_pct.median(),tot=100*g.error_m.sum()/g.distance_m.sum(),u10=100*(g.drift_pct<10).mean(),metres=g.error_m.median()))
for name,x in (("usual corridor",a),("3x corridor",b)):
    q=x[x.method=="6 FULL+map"];print(name);print(q.groupby("tunnel_s").apply(f,include_groups=False).round(1).to_string())
PY
