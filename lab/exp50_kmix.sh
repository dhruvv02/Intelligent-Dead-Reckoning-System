#!/bin/zsh
# exp50: a share of the map filter's guesses get a wide speed factor. Development data + IO-VNBD validation, paired with the baselines.
cd "/Users/cosec/Downloads/Intelligent Dead Reckoning System/idr_advanced"
P=/usr/local/bin/python3; C=/Volumes/T7/idr_data; B=(V11=true OWNSTOP=true ANCHOR=true TYRE=true PRACTICE=true PRACTICE_KEEP_CHECK=true CARRY=true)
for mix in 0.2,0.3 0.3,0.25; do
  t=${mix/,/-}
  EXP_K_MIX=$mix $P lab/exp36_variants.py full hgb 2>&1 | grep -E " in "
  for k in 3 4; do NAV_MAPS=$C/comma_maps NAV_DRIVES=$C/comma_drives_c$k EXP_K_MIX=$mix $P lab/exp36_nav.py x50_${t}_c$k $B 'MODELS="lab/out/exp36_hgb.pkl"' 2>&1 | grep -E "Error|Traceback"; done
  NAV_DRIVES=$PWD/lab/out/nav_sample EXP_K_MIX=$mix $P lab/exp36_nav.py x50_${t}_ns $B OWN=true 'MODELS="out/trees_final_without_{car}.pkl"' 2>&1 | grep -E "Error|Traceback"
done
echo EXP50 DONE
