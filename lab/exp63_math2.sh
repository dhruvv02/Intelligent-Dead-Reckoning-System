#!/bin/zsh
# exp63: S-map (locally weighted linear map, Sugihara 1994), Analog-Ensemble bias correction (Delle Monache et al. 2013) and a
# time-window metric, on the five development sets. Waits for exp62.
cd "/Users/cosec/Downloads/Intelligent Dead Reckoning System/idr_advanced"
P=/usr/local/bin/python3
C=/Volumes/T7/idr_data
B=(V11=true OWNSTOP=true ANCHOR=true TYRE=true PRACTICE=true PRACTICE_KEEP_CHECK=true CARRY=true)
while pgrep -f exp62_math.sh >/dev/null; do sleep 30; done
run() {   # $1 label, then env assignments
  local lab=$1; shift
  env EXP_ANALOG=0.05,1.0,0.6 EXP_ANALOG_HISTORY=900 "$@" $P lab/exp36_variants.py full hgb 2>&1 | grep -E " in |Error"
  for k in 2 3 4 5; do env EXP_ANALOG=0.05,1.0,0.6 EXP_ANALOG_HISTORY=900 "$@" NAV_MAPS=$C/comma_maps NAV_DRIVES=$C/comma_drives_c$k $P lab/exp36_nav.py x63_${lab}_c$k $B 'MODELS="lab/out/exp36_hgb.pkl"' 2>&1 | grep -E "Error|Traceback"; done
  echo "done $lab"
}
run smap2 EXP_ANALOG_MODE=smap EXP_ANALOG_METRIC=pls6 EXP_ANALOG_THETA=2 EXP_ANALOG_TAG=smap2
run smap4 EXP_ANALOG_MODE=smap EXP_ANALOG_METRIC=pls6 EXP_ANALOG_THETA=4 EXP_ANALOG_TAG=smap4
run resid EXP_ANALOG_MODE=resid EXP_ANALOG_TAG=resid
run win EXP_ANALOG_LAGS=0,3,8 EXP_ANALOG_TAG=win
run residwin EXP_ANALOG_MODE=resid EXP_ANALOG_LAGS=0,3,8 EXP_ANALOG_TAG=residwin
run smap2ivw EXP_ANALOG_MODE=smap EXP_ANALOG_METRIC=pls6 EXP_ANALOG_THETA=2 EXP_ANALOG_FUSE=ivw EXP_ANALOG_TAG=smap2ivw
echo EXP63 DONE
