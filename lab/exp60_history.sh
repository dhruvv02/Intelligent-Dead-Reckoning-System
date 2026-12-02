#!/bin/zsh
# exp60: analog memory length (all features), where own-car learning is absent (IO-VNBD validation, comma chunks 3-4).
cd "/Users/cosec/Downloads/Intelligent Dead Reckoning System/idr_advanced"
P=/usr/local/bin/python3; C=/Volumes/T7/idr_data
B=(V11=true OWNSTOP=true ANCHOR=true TYRE=true PRACTICE=true PRACTICE_KEEP_CHECK=true CARRY=true)
for h in 1500 1800; do
  EXP_ANALOG=0.05,1.0,0.6 EXP_ANALOG_HISTORY=$h $P lab/exp36_variants.py full hgb 2>&1 | grep -E " in |Error"
  for k in 3 4; do EXP_ANALOG=0.05,1.0,0.6 EXP_ANALOG_HISTORY=$h NAV_MAPS=$C/comma_maps NAV_DRIVES=$C/comma_drives_c$k $P lab/exp36_nav.py x60_h${h}_c$k $B 'MODELS="lab/out/exp36_hgb.pkl"' 2>&1 | grep -E "Error|Traceback"; done
done
echo EXP60 DONE
