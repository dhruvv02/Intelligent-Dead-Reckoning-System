cd "/Users/cosec/Downloads/Intelligent Dead Reckoning System/idr_advanced"
P=/usr/local/bin/python3; C=/Volumes/T7/idr_data; B="V11=true OWNSTOP=true ANCHOR=true TYRE=true PRACTICE=true PRACTICE_KEEP_CHECK=true CARRY=true"
$P lab/val_io.py base practice 2>&1 | grep -v Warn | cut -c1-150
$P lab/val_io.py carry practice carry 2>&1 | grep -v Warn | cut -c1-150
$P test_sixphone_nav.py six_v16 ${=B} OWN=true 'MODELS="out/trees_final_without_{car}.pkl"' 2>&1 | grep Error | cut -c1-150
for k in 6 7 8 9 10; do NAV_MAPS=$C/comma_maps NAV_DRIVES=$C/comma_drives_c$k $P test_sixphone_nav.py rest16_c$k ${=B} 'MODELS="out/trees_comma_car1.pkl"' 2>&1 | grep Error | cut -c1-150; NAV_MAPS=$C/comma_maps NAV_DRIVES=$C/comma_drives_c$k $P test_sixphone_nav.py restnc16_c$k ${=B} 'MODELS="out/trees_all_data.pkl"' 2>&1 | grep Error | cut -c1-150; done
NAV_MAPS=$C/stride_maps NAV_DRIVES=$C/stride_drives NAV_PER_DRIVE=20 $P test_sixphone_nav.py st_16 ${=B} 'MODELS="out/trees_final.pkl"' 2>&1 | grep Error | cut -c1-150
NAV_MAPS=$C/roadsens_maps NAV_DRIVES=$C/roadsens_drives NAV_PER_DRIVE=20 $P test_sixphone_nav.py rs_16 ${=B} 'MODELS="out/trees_final.pkl"' 2>&1 | grep Error | cut -c1-150
for sd in 0.02 0.04; do NAV_DRIVES=$PWD/lab/out/nav_sample $P test_sixphone_nav.py ns_lock$sd ${=B} LOCK_SD=$sd OWN=true 'MODELS="out/trees_final_without_{car}.pkl"' 2>&1 | grep Error | cut -c1-150; NAV_MAPS=$C/comma_maps NAV_DRIVES=$C/comma_drives_c7 $P test_sixphone_nav.py c7_lock$sd ${=B} LOCK_SD=$sd 'MODELS="out/trees_comma_car1.pkl"' 2>&1 | grep Error | cut -c1-150; done
$P -I - <<'PY'
import pandas as pd
f=lambda g:pd.Series(dict(n=len(g),med=g.drift_pct.median(),tot=100*g.error_m.sum()/g.distance_m.sum(),u10=100*(g.drift_pct<10).mean(),metres=g.error_m.median(),p90=g.drift_pct.quantile(.9)))
rd=lambda l:pd.read_csv(f"out/sixphone_nav_{l}.csv")
def show(name,r):
    q=r[r.method=="6 FULL+map"];g=q.groupby("tunnel_s").apply(f,include_groups=False).round(1)
    s=q[q.tunnel_s==60];s=s.assign(b=pd.cut(s.distance_m/60*3.6,[0,30,54,90,250]));b=s.groupby("b",observed=True).apply(lambda x:round(100*(x.drift_pct<10).mean()),include_groups=False).to_dict()
    print(f"{name:16s} med {g['med'].tolist()} tot {g['tot'].tolist()} u10 {g['u10'].tolist()} metres {g['metres'].tolist()} 60s by km/h {[int(x) for x in b.values()]}")
many=lambda l:pd.concat([rd(f"{l}_c{k}") for k in range(6,11)])
show("six before",rd("six_x"));show("six carry",rd("six_v16"));show("comma before",many("restx"));show("comma carry",many("rest16"));show("nc before",many("restncx"));show("nc carry",many("restnc16"));show("STRIDE before",rd("st_z"));show("STRIDE carry",rd("st_16"));show("RS before",rd("rs_z"));show("RS carry",rd("rs_16"))
r=rd("six_v16");q=r[(r.method=="6 FULL+map")&(r.tunnel_s==60)];print(q.groupby("env").apply(f,include_groups=False).round(1).to_string())
print("--- map trusting speed more when the wheel tracker covers it, sample")
for s in ("ns","c7"):
    show(s+" carry",rd(s+"_c"));show(s+" lock .02",rd(s+"_lock0.02"));show(s+" lock .04",rd(s+"_lock0.04"))
PY
