#!/bin/zsh
# exp78 (post hoc): analog stop detection on top of v17. Development sets: IO-VNBD validation, comma c2-c5 (no-comma trees), our 4 Nov rides,
# and the 7 Nov rides (rec7, a fresh city set with long stops; reported as a development check once used here).
cd "/Users/cosec/Downloads/Intelligent Dead Reckoning System/idr_advanced"
P=/usr/local/bin/python3; C=/Volumes/T7/idr_data
[ -d $C/comma_drives_c2 ] || { echo "T7 missing"; exit 1; }
B=(V11=true OWNSTOP=true ANCHOR=true TYRE=true PRACTICE=true PRACTICE_KEEP_CHECK=true CARRY=true)
export EXP_ANALOG=0.05,1.0,0.6 EXP_ANALOG_HISTORY=900
for mode in max override; do
  export EXP_ASTOP=$mode
  NAV_MAPS=$C/rec7_maps NAV_DRIVES=$C/rec7_drives NAV_PER_DRIVE=40 $P lab/exp36_nav.py x78_${mode}_rec7 $B 'MODELS="out/trees_final.pkl"' 2>&1 | grep -E "Error|Traceback"
  NAV_MAPS=$C/recordings/maps NAV_DRIVES=$C/rec_drives NAV_PER_DRIVE=20 $P lab/exp36_nav.py x78_${mode}_rides $B 'MODELS="out/trees_final.pkl"' 2>&1 | grep -E "Error|Traceback"
  $P lab/exp36_variants.py full hgb 2>&1 | grep -E " in |Error|Traceback"
  for k in 2 3 4 5; do NAV_MAPS=$C/comma_maps NAV_DRIVES=$C/comma_drives_c$k $P lab/exp36_nav.py x78_${mode}_c$k $B 'MODELS="lab/out/exp36_hgb.pkl"' 2>&1 | grep -E "Error|Traceback"; done
  echo "done $mode"
done
echo EXP78 DONE
