#!/bin/zsh
# exp41 in the full system: wheel tracker trusting the trees less (SIGMA_TREE 8). Development data only: comma chunks 3-4 (exp36 trees, no comma in training)
# and the six-phone development sample (nav_sample, trees without that car), each against its own baseline run.
cd "/Users/cosec/Downloads/Intelligent Dead Reckoning System/idr_advanced"
P=/usr/local/bin/python3; C=/Volumes/T7/idr_data; B="V11=true OWNSTOP=true ANCHOR=true TYRE=true PRACTICE=true PRACTICE_KEEP_CHECK=true CARRY=true"
for k in 3 4; do NAV_MAPS=$C/comma_maps NAV_DRIVES=$C/comma_drives_c$k EXP_TYRE_SIGMA_TREE=8 $P lab/exp36_nav.py x41_sd8_c$k ${=B} 'MODELS="lab/out/exp36_hgb.pkl"' 2>&1 | grep -E "^6 FULL"; done
NAV_DRIVES=$PWD/lab/out/nav_sample $P lab/exp36_nav.py x41_ns_base ${=B} OWN=true 'MODELS="out/trees_final_without_{car}.pkl"' 2>&1 | grep -E "^6 FULL"
NAV_DRIVES=$PWD/lab/out/nav_sample EXP_TYRE_SIGMA_TREE=8 $P lab/exp36_nav.py x41_ns_sd8 ${=B} OWN=true 'MODELS="out/trees_final_without_{car}.pkl"' 2>&1 | grep -E "^6 FULL"
echo EXP41 DONE
