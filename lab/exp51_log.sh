#!/bin/zsh
# exp51: record map-trust evidence on development data (comma chunks 2-5 with exp36 trees that never saw comma; six-phone sample with trees
# that left the car out). Waits for exp50. The judge is then trained on some sets and tested on the others (lab/exp51_judge.py).
cd "/Users/cosec/Downloads/Intelligent Dead Reckoning System/idr_advanced"
P=/usr/local/bin/python3
C=/Volumes/T7/idr_data
B=(V11=true OWNSTOP=true ANCHOR=true TYRE=true PRACTICE=true PRACTICE_KEEP_CHECK=true CARRY=true)
while pgrep -f exp50_kmix.sh >/dev/null; do sleep 20; done
for k in 2 3 4 5; do
  NAV_MAPS=$C/comma_maps NAV_DRIVES=$C/comma_drives_c$k EXP_SELECTOR_LOG=1 $P lab/exp36_nav.py x51_c$k $B 'MODELS="lab/out/exp36_hgb.pkl"' 2>&1 | grep -E "Error|Traceback|outages"
done
NAV_DRIVES=$PWD/lab/out/nav_sample EXP_SELECTOR_LOG=1 $P lab/exp36_nav.py x51_ns $B OWN=true 'MODELS="out/trees_final_without_{car}.pkl"' 2>&1 | grep -E "Error|Traceback|outages"
echo EXP51 LOG DONE
