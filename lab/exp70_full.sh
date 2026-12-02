#!/bin/zsh
# exp70: Random Forest and a boosted-trees + forest blend in the full system, development sets (IO-VNBD validation, comma chunks 2-5),
# without and with v17's analog. Waits for the fits (lab/out/exp70_fit.log).
cd "/Users/cosec/Downloads/Intelligent Dead Reckoning System/idr_advanced"
P=/usr/local/bin/python3
C=/Volumes/T7/idr_data
B=(V11=true OWNSTOP=true ANCHOR=true TYRE=true PRACTICE=true PRACTICE_KEEP_CHECK=true CARRY=true)
until [ -f lab/out/exp36_rf.pkl ] && [ -f lab/out/exp36_blend.pkl ] && ! pgrep -f "exp36_variants.py fit" >/dev/null; do sleep 30; done
for kind in blend rf; do
  $P lab/exp36_variants.py full $kind 2>&1 | grep -E " in |Error"
  for k in 2 3 4 5; do NAV_MAPS=$C/comma_maps NAV_DRIVES=$C/comma_drives_c$k $P lab/exp36_nav.py x70_${kind}_c$k $B "MODELS=\"lab/out/exp36_$kind.pkl\"" 2>&1 | grep -E "Error|Traceback"; done
  export EXP_ANALOG=0.05,1.0,0.6 EXP_ANALOG_HISTORY=900
  $P lab/exp36_variants.py full $kind 2>&1 | grep -E " in |Error"
  for k in 2 3 4 5; do NAV_MAPS=$C/comma_maps NAV_DRIVES=$C/comma_drives_c$k $P lab/exp36_nav.py x70_${kind}_an_c$k $B "MODELS=\"lab/out/exp36_$kind.pkl\"" 2>&1 | grep -E "Error|Traceback"; done
  unset EXP_ANALOG EXP_ANALOG_HISTORY
  echo "done $kind"
done
echo EXP70 DONE
