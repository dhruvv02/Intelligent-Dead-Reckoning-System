#!/bin/zsh
# exp58 in the full system: gated analog speed matching on IO-VNBD validation, comma chunks 3-4 and the six-phone sample (development data),
# each against its own baseline run.
cd "/Users/cosec/Downloads/Intelligent Dead Reckoning System/idr_advanced"
P=/usr/local/bin/python3
C=/Volumes/T7/idr_data
B=(V11=true OWNSTOP=true ANCHOR=true TYRE=true PRACTICE=true PRACTICE_KEEP_CHECK=true CARRY=true)
for an in 0.05,1.0,0.6 0.05,2.0,0.6; do
  t=${an//,/-}
  EXP_ANALOG=$an $P lab/exp36_variants.py full hgb 2>&1 | grep -E " in |Error"
  for k in 3 4; do NAV_MAPS=$C/comma_maps NAV_DRIVES=$C/comma_drives_c$k EXP_ANALOG=$an $P lab/exp36_nav.py x58_${t}_c$k $B 'MODELS="lab/out/exp36_hgb.pkl"' 2>&1 | grep -E "Error|Traceback"; done
  NAV_DRIVES=$PWD/lab/out/nav_sample EXP_ANALOG=$an $P lab/exp36_nav.py x58_${t}_ns $B OWN=true 'MODELS="out/trees_final_without_{car}.pkl"' 2>&1 | grep -E "Error|Traceback"
done
echo EXP58 DONE
