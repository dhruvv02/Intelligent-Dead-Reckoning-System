#!/bin/zsh
# exp59: analog variants where own-car learning is absent (IO-VNBD validation, comma chunks 3-4), paired with the baselines.
cd "/Users/cosec/Downloads/Intelligent Dead Reckoning System/idr_advanced"
P=/usr/local/bin/python3; C=/Volumes/T7/idr_data
B=(V11=true OWNSTOP=true ANCHOR=true TYRE=true PRACTICE=true PRACTICE_KEEP_CHECK=true CARRY=true)
run() {   # $1 label, then env assignments
  local lab=$1; shift
  env "$@" $P lab/exp36_variants.py full hgb 2>&1 | grep -E " in |Error"
  for k in 3 4; do env "$@" NAV_MAPS=$C/comma_maps NAV_DRIVES=$C/comma_drives_c$k $P lab/exp36_nav.py x59_${lab}_c$k $B 'MODELS="lab/out/exp36_hgb.pkl"' 2>&1 | grep -E "Error|Traceback"; done
}
run vib     EXP_ANALOG=0.05,1.0,0.6 EXP_ANALOG_VIB=1
run vibh900 EXP_ANALOG=0.05,1.0,0.6 EXP_ANALOG_VIB=1 EXP_ANALOG_HISTORY=900
run vibw8   EXP_ANALOG=0.05,1.0,0.8 EXP_ANALOG_VIB=1
run vibs05  EXP_ANALOG=0.05,0.5,0.6 EXP_ANALOG_VIB=1
run h900    EXP_ANALOG=0.05,1.0,0.6 EXP_ANALOG_HISTORY=900
echo EXP59 DONE
