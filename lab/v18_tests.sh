#!/bin/zsh
# One-time test runs of v18 = v17 + road-aided heading (lab/exp87_road_heading.py: while the map's guesses agree on one road and the car moves,
# the road's direction corrects the filter heading, sigma 10 deg, gate 25 deg). Chosen on development data only (10 Nov: pooled over IO
# validation, comma chunks 2-5 and our rides -0.98, 95% -1.56 to -0.51; comma -1.16; city rides +0.22). Same flags, trees and outages as
# lab/v17_tests.sh; compare with the v17 files by lab/paired.py. The IO-VNBD final run is run_final_v18.py.
cd "/Users/cosec/Downloads/Intelligent Dead Reckoning System/idr_advanced"
P=/usr/local/bin/python3
C=/Volumes/T7/idr_data
B=(V11=true OWNSTOP=true ANCHOR=true TYRE=true PRACTICE=true PRACTICE_KEEP_CHECK=true CARRY=true)
export EXP_ANALOG=0.05,1.0,0.6 EXP_ANALOG_HISTORY=900 EXP_ROADHEAD=1
NAV_MAPS=$C/gsdc_maps NAV_DRIVES=$C/gsdc_drives NAV_PER_DRIVE=15 $P lab/exp36_nav.py v18_gsdc $B 'MODELS="out/trees_final.pkl"' 2>&1 | grep -E "^6 FULL|Error"
NAV_MAPS=$C/urbannav/deep_maps NAV_DRIVES=$C/urbannav/deep_drive NAV_PER_DRIVE=60 $P lab/exp36_nav.py v18_hk $B 'MODELS="out/trees_final.pkl"' 2>&1 | grep -E "^6 FULL|Error"
NAV_MAPS=$C/stride_maps NAV_DRIVES=$C/stride_drives NAV_PER_DRIVE=20 $P lab/exp36_nav.py v18_st $B 'MODELS="out/trees_final.pkl"' 2>&1 | grep -E "^6 FULL|Error"
NAV_MAPS=$C/roadsens_maps NAV_DRIVES=$C/roadsens_drives NAV_PER_DRIVE=20 $P lab/exp36_nav.py v18_rs $B 'MODELS="out/trees_final.pkl"' 2>&1 | grep -E "^6 FULL|Error"
for k in 6 7 8 9 10; do NAV_MAPS=$C/comma_maps NAV_DRIVES=$C/comma_drives_c$k $P lab/exp36_nav.py v18_restnc_c$k $B 'MODELS="out/trees_all_data.pkl"' 2>&1 | grep -E "Error"; done
echo NAV DONE
for s in gsdc hk st rs; do echo "== $s"; $P lab/paired.py out/sixphone_nav_v17_$s.csv out/sixphone_nav_v18_$s.csv 2>&1 | grep -v Warning | grep " all \| 60 "; done
echo "== comma c6-c10 pooled"; $P lab/pooled.py $(for k in 6 7 8 9 10; do echo out/sixphone_nav_v17_restnc_c$k.csv out/sixphone_nav_v18_restnc_c$k.csv; done) 2>&1 | grep -v Warning | tail -2
echo V18 NAV TESTS DONE
