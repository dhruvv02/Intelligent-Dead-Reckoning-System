#!/bin/zsh
# exp62: mathematical upgrades of Gated Analog Speed Matching on all five development sets (IO-VNBD validation, comma chunks 2-5).
# Variants: PLS metric (supervised subspace), inverse-variance fusion, causal smoothing, and combinations. All with the 900 s memory.
cd "/Users/cosec/Downloads/Intelligent Dead Reckoning System/idr_advanced"
P=/usr/local/bin/python3
C=/Volumes/T7/idr_data
B=(V11=true OWNSTOP=true ANCHOR=true TYRE=true PRACTICE=true PRACTICE_KEEP_CHECK=true CARRY=true)
run() {   # $1 label, then env assignments
  local lab=$1; shift
  env EXP_ANALOG=0.05,1.0,0.6 EXP_ANALOG_HISTORY=900 "$@" $P lab/exp36_variants.py full hgb 2>&1 | grep -E " in |Error"
  for k in 2 3 4 5; do env EXP_ANALOG=0.05,1.0,0.6 EXP_ANALOG_HISTORY=900 "$@" NAV_MAPS=$C/comma_maps NAV_DRIVES=$C/comma_drives_c$k $P lab/exp36_nav.py x62_${lab}_c$k $B 'MODELS="lab/out/exp36_hgb.pkl"' 2>&1 | grep -E "Error|Traceback"; done
  echo "done $lab"
}
run pls6 EXP_ANALOG_METRIC=pls6
run pls10 EXP_ANALOG_METRIC=pls10
run ivw EXP_ANALOG_FUSE=ivw
run pls6ivw EXP_ANALOG_METRIC=pls6 EXP_ANALOG_FUSE=ivw
run sm5 EXP_ANALOG_SMOOTH=5
run pls6ivwsm5 EXP_ANALOG_METRIC=pls6 EXP_ANALOG_FUSE=ivw EXP_ANALOG_SMOOTH=5
echo EXP62 DONE
