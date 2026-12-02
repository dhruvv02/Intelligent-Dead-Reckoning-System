#!/bin/zsh
# exp87 on the city development sets (after exp86_full.sh, same sets and base): road-bearing heading feedback on top of v17 + analog stop + track heading.
cd "/Users/cosec/Downloads/Intelligent Dead Reckoning System/idr_advanced"
P=/usr/local/bin/python3; C=/Volumes/T7/idr_data
B=(V11=true OWNSTOP=true ANCHOR=true TYRE=true PRACTICE=true PRACTICE_KEEP_CHECK=true CARRY=true)
export EXP_ANALOG=0.05,1.0,0.6 EXP_ANALOG_HISTORY=900 EXP_ASTOP=max EXP_HEADING=track EXP_ROADHEAD=1
NAV_MAPS=$C/rec89_maps NAV_DRIVES=$C/rec89_drives NAV_PER_DRIVE=30 $P lab/exp36_nav.py x87_road_rec89 $B 'MODELS="out/trees_final.pkl"' 2>&1 | grep -E "Error|Traceback"
NAV_MAPS=$C/rec7_maps NAV_DRIVES=$C/rec7_drives NAV_PER_DRIVE=40 $P lab/exp36_nav.py x87_road_rec7 $B 'MODELS="out/trees_final.pkl"' 2>&1 | grep -E "Error|Traceback"
NAV_MAPS=$C/recordings/maps NAV_DRIVES=$C/rec_drives NAV_PER_DRIVE=20 $P lab/exp36_nav.py x87_road_rides $B 'MODELS="out/trees_final.pkl"' 2>&1 | grep -E "Error|Traceback"
for k in 2 3 4 5; do NAV_MAPS=$C/comma_maps NAV_DRIVES=$C/comma_drives_c$k $P lab/exp36_nav.py x87_road_c$k $B 'MODELS="lab/out/exp36_hgb.pkl"' 2>&1 | grep -E "Error|Traceback"; done
echo EXP87 DONE
