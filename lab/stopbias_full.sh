cd "/Users/cosec/Downloads/Intelligent Dead Reckoning System/idr_advanced"
P=/usr/local/bin/python3; C=/Volumes/T7/idr_data; B="V11=true OWNSTOP=true ANCHOR=true TYRE=true PRACTICE=true PRACTICE_KEEP_CHECK=true CARRY=true STOPBIAS=true STOP_BIAS_MIN_ROWS=100 STOP_BIAS_MAX_AGE_S=180"
$P test_sixphone_nav.py six_sb ${=B} OWN=true 'MODELS="out/trees_final_without_{car}.pkl"' 2>&1 | grep Error | cut -c1-140
for k in 6 7 8 9 10; do NAV_MAPS=$C/comma_maps NAV_DRIVES=$C/comma_drives_c$k $P test_sixphone_nav.py restsb_c$k ${=B} 'MODELS="out/trees_comma_car1.pkl"' 2>&1 | grep Error | cut -c1-140; NAV_MAPS=$C/comma_maps NAV_DRIVES=$C/comma_drives_c$k $P test_sixphone_nav.py restncsb_c$k ${=B} 'MODELS="out/trees_all_data.pkl"' 2>&1 | grep Error | cut -c1-140; done
NAV_MAPS=$C/stride_maps NAV_DRIVES=$C/stride_drives NAV_PER_DRIVE=20 $P test_sixphone_nav.py st_sb3 ${=B} 'MODELS="out/trees_final.pkl"' 2>&1 | grep Error | cut -c1-140
NAV_MAPS=$C/roadsens_maps NAV_DRIVES=$C/roadsens_drives NAV_PER_DRIVE=20 $P test_sixphone_nav.py rs_sb3 ${=B} 'MODELS="out/trees_final.pkl"' 2>&1 | grep Error | cut -c1-140
$P lab/val_io.py stopbias practice carry stopbias 2>&1 | grep -E "Error" | cut -c1-140
$P -I - <<'PY'
import pandas as pd
f=lambda g:pd.Series(dict(n=len(g),med=g.drift_pct.median(),tot=100*g.error_m.sum()/g.distance_m.sum(),u10=100*(g.drift_pct<10).mean(),metres=g.error_m.median()))
rd=lambda l:pd.read_csv(f"out/sixphone_nav_{l}.csv")
many=lambda l:pd.concat([rd(f"{l}_c{k}") for k in range(6,11)])
def show(name,r):
    q=r[r.method=="6 FULL+map"];g=q.groupby("tunnel_s").apply(f,include_groups=False).round(1)
    s=q[q.tunnel_s==60];s=s.assign(b=pd.cut(s.distance_m/60*3.6,[0,30,54,90,250]));b=s.groupby("b",observed=True).apply(lambda x:round(100*(x.drift_pct<10).mean()),include_groups=False).to_dict()
    print(f"{name:14s} med {g['med'].tolist()} tot {g['tot'].tolist()} u10 {g['u10'].tolist()} metres {g['metres'].tolist()} 60s by km/h {[int(x) for x in b.values()]}")
for n,a,b in (("six",rd("six_v16"),rd("six_sb")),("comma",many("rest16"),many("restsb")),("nc",many("restnc16"),many("restncsb")),("STRIDE",rd("st_16"),rd("st_sb3")),("RS",rd("rs_16"),rd("rs_sb3")),("HK",rd("hk_c"),rd("hk_sbb"))):
    show(n+" v16",a);show(n+" +stops",b)
x=pd.read_csv("lab/out/val_carry.csv");y=pd.read_csv("lab/out/val_stopbias.csv")
for l,r in (("IO v16",x),("IO +stops",y)):
    q=r[r.method=="6 FULL+map"];g=q.groupby(["mode","tunnel_s"]).apply(f,include_groups=False).round(1);print(l);print(g[["med","tot","u10"]].unstack("tunnel_s").to_string())
PY
