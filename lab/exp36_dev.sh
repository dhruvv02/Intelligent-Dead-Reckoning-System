#!/bin/zsh
# Confirmation of exp36 choices on development data never used to choose them: comma chunks 3 and 4 (not in exp36 training, not in reported tests).
cd "/Users/cosec/Downloads/Intelligent Dead Reckoning System/idr_advanced"
P=/usr/local/bin/python3; C=/Volumes/T7/idr_data; B="V11=true OWNSTOP=true ANCHOR=true TYRE=true PRACTICE=true PRACTICE_KEEP_CHECK=true CARRY=true"
for k in 3 4; do
  NAV_MAPS=$C/comma_maps NAV_DRIVES=$C/comma_drives_c$k EXP36_SIGMA=1 $P lab/exp36_nav.py x36_hgb_c$k ${=B} 'MODELS="lab/out/exp36_hgb.pkl"' 2>&1 | grep -E "^6 FULL|outages"
  NAV_MAPS=$C/comma_maps NAV_DRIVES=$C/comma_drives_c$k EXP36_SIGMA=0.5 $P lab/exp36_nav.py x36_hgb05_c$k ${=B} 'MODELS="lab/out/exp36_hgb.pkl"' 2>&1 | grep -E "^6 FULL|outages"
  NAV_MAPS=$C/comma_maps NAV_DRIVES=$C/comma_drives_c$k EXP36_SIGMA=0.5 $P lab/exp36_nav.py x36_hsig05_c$k ${=B} 'MODELS="lab/out/exp36_hsig.pkl"' 2>&1 | grep -E "^6 FULL|outages"
done
echo DEV DONE
