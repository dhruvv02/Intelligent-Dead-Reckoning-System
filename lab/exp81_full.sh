#!/bin/zsh
# exp81: junction-turn fixed points on top of v17, development sets: IO-VNBD validation, comma c2-c5, 4 Nov rides, 7 Nov rides. Waits for exp79.
cd "/Users/cosec/Downloads/Intelligent Dead Reckoning System/idr_advanced"
until grep -q "EXP79 DONE\|T7 missing" lab/out/exp79.log 2>/dev/null; do sleep 30; done
P=/usr/local/bin/python3; C=/Volumes/T7/idr_data
[ -d $C/comma_drives_c2 ] || { echo "T7 missing"; exit 1; }
B=(V11=true OWNSTOP=true ANCHOR=true TYRE=true PRACTICE=true PRACTICE_KEEP_CHECK=true CARRY=true)
export EXP_TURNS=1 EXP_ANALOG=0.05,1.0,0.6 EXP_ANALOG_HISTORY=900
$P lab/exp36_variants.py full hgb 2>&1 | grep -E " in |Error|Traceback"
for k in 2 3 4 5; do NAV_MAPS=$C/comma_maps NAV_DRIVES=$C/comma_drives_c$k $P lab/exp36_nav.py x81_turns_c$k $B 'MODELS="lab/out/exp36_hgb.pkl"' 2>&1 | grep -E "Error|Traceback"; done
NAV_MAPS=$C/recordings/maps NAV_DRIVES=$C/rec_drives NAV_PER_DRIVE=20 $P lab/exp36_nav.py x81_turns_rides $B 'MODELS="out/trees_final.pkl"' 2>&1 | grep -E "Error|Traceback"
NAV_MAPS=$C/rec7_maps NAV_DRIVES=$C/rec7_drives NAV_PER_DRIVE=40 $P lab/exp36_nav.py x81_turns_rec7 $B 'MODELS="out/trees_final.pkl"' 2>&1 | grep -E "Error|Traceback"
echo EXP81 DONE
