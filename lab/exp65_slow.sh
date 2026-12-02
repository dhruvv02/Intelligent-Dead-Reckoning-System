#!/bin/zsh
# exp65: slow-traffic regime for the analog (trust it more when recent GPS speed is low). City development set = our rides;
# no-harm checks on IO-VNBD validation and comma chunks 3-4. All against v17 (analog, 900 s).
cd "/Users/cosec/Downloads/Intelligent Dead Reckoning System/idr_advanced"
P=/usr/local/bin/python3
C=/Volumes/T7/idr_data
B=(V11=true OWNSTOP=true ANCHOR=true TYRE=true PRACTICE=true PRACTICE_KEEP_CHECK=true CARRY=true)
for slow in 8,0.9,2 8,1.0,3 10,0.9,2; do
  t=${slow//,/-}
  export EXP_ANALOG=0.05,1.0,0.6 EXP_ANALOG_HISTORY=900 EXP_ANALOG_SLOW=$slow
  NAV_MAPS=$C/recordings/maps NAV_DRIVES=$C/rec_drives NAV_PER_DRIVE=20 $P lab/exp36_nav.py x65_${t}_rides $B 'MODELS="out/trees_final.pkl"' 2>&1 | grep -E "Error|Traceback"
  $P lab/exp36_variants.py full hgb 2>&1 | grep -E " in |Error"
  for k in 3 4; do NAV_MAPS=$C/comma_maps NAV_DRIVES=$C/comma_drives_c$k $P lab/exp36_nav.py x65_${t}_c$k $B 'MODELS="lab/out/exp36_hgb.pkl"' 2>&1 | grep -E "Error|Traceback"; done
  echo "done $t"
done
echo EXP65 DONE
