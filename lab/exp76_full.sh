#!/bin/zsh
# exp76: the anchored speed model as RF+XGB context stacking or HGB + motion-state inputs, in the full system with the v17 analog.
# Development sets only (IO-VNBD validation, comma c2-c5 with trees that never saw comma); compared with v17 (exp36_hgb + analog).
cd "/Users/cosec/Downloads/Intelligent Dead Reckoning System/idr_advanced"
P=/usr/local/bin/python3; C=/Volumes/T7/idr_data
[ -d $C/comma_drives_c2 ] || { echo "T7 missing"; exit 1; }
B=(V11=true OWNSTOP=true ANCHOR=true TYRE=true PRACTICE=true PRACTICE_KEEP_CHECK=true CARRY=true)
for kind in motion stackctx; do
  $P lab/exp36_variants.py fit $kind 2>&1 | grep -v -i warn | tail -3
  export EXP_ANALOG=0.05,1.0,0.6 EXP_ANALOG_HISTORY=900
  $P lab/exp36_variants.py full $kind 2>&1 | grep -E " in |Error|Traceback"
  for k in 2 3 4 5; do NAV_MAPS=$C/comma_maps NAV_DRIVES=$C/comma_drives_c$k $P lab/exp36_nav.py x76_${kind}_c$k $B "MODELS=\"lab/out/exp36_$kind.pkl\"" 2>&1 | grep -E "Error|Traceback"; done
  unset EXP_ANALOG EXP_ANALOG_HISTORY
  echo "done $kind"
done
echo EXP76 DONE
