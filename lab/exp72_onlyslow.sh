#!/bin/zsh
# exp72 (post hoc, after the v17 test runs): analog only in slow driving. Development sets only: IO-VNBD validation, comma c2-c5, our rides.
cd "/Users/cosec/Downloads/Intelligent Dead Reckoning System/idr_advanced"
P=/usr/local/bin/python3; C=/Volumes/T7/idr_data
B=(V11=true OWNSTOP=true ANCHOR=true TYRE=true PRACTICE=true PRACTICE_KEEP_CHECK=true CARRY=true)
for v in 8 11 14; do
  export EXP_ANALOG=0.05,1.0,0.6 EXP_ANALOG_HISTORY=900 EXP_ANALOG_ONLY_SLOW=$v
  $P lab/exp36_variants.py full hgb 2>&1 | grep -E " in |Error"
  for k in 2 3 4 5; do NAV_MAPS=$C/comma_maps NAV_DRIVES=$C/comma_drives_c$k $P lab/exp36_nav.py x72_s${v}_c$k $B 'MODELS="lab/out/exp36_hgb.pkl"' 2>&1 | grep -E "Error|Traceback"; done
  NAV_MAPS=$C/recordings/maps NAV_DRIVES=$C/rec_drives NAV_PER_DRIVE=20 $P lab/exp36_nav.py x72_s${v}_rides $B 'MODELS="out/trees_final.pkl"' 2>&1 | grep -E "Error|Traceback"
  echo "done $v"
done
echo EXP72 DONE
