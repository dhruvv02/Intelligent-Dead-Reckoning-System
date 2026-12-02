#!/bin/zsh
# One-time test runs of v17 = frozen v16 + Gated Analog Speed Matching (15-minute memory), same flags, trees and outages as the v16 runs,
# on every test set where own-car learning is not active. (Six-phone uses own-car learning, where the analog is off: v17 = v16 there.)
# Chosen on development data only (IO-VNBD validation, comma chunks 2-5). Compare with the v16 files by lab/paired.py.
cd "/Users/cosec/Downloads/Intelligent Dead Reckoning System/idr_advanced"
P=/usr/local/bin/python3
C=/Volumes/T7/idr_data
B=(V11=true OWNSTOP=true ANCHOR=true TYRE=true PRACTICE=true PRACTICE_KEEP_CHECK=true CARRY=true)
export EXP_ANALOG=0.05,1.0,0.6 EXP_ANALOG_HISTORY=900
NAV_MAPS=$C/gsdc_maps NAV_DRIVES=$C/gsdc_drives NAV_PER_DRIVE=15 $P lab/exp36_nav.py v17_gsdc $B 'MODELS="out/trees_final.pkl"' 2>&1 | grep -E "^6 FULL|Error"
NAV_MAPS=$C/urbannav/deep_maps NAV_DRIVES=$C/urbannav/deep_drive NAV_PER_DRIVE=60 $P lab/exp36_nav.py v17_hk $B 'MODELS="out/trees_final.pkl"' 2>&1 | grep -E "^6 FULL|Error"
NAV_MAPS=$C/stride_maps NAV_DRIVES=$C/stride_drives NAV_PER_DRIVE=20 $P lab/exp36_nav.py v17_st $B 'MODELS="out/trees_final.pkl"' 2>&1 | grep -E "^6 FULL|Error"
NAV_MAPS=$C/roadsens_maps NAV_DRIVES=$C/roadsens_drives NAV_PER_DRIVE=20 $P lab/exp36_nav.py v17_rs $B 'MODELS="out/trees_final.pkl"' 2>&1 | grep -E "^6 FULL|Error"
for k in 6 7 8 9 10; do NAV_MAPS=$C/comma_maps NAV_DRIVES=$C/comma_drives_c$k $P lab/exp36_nav.py v17_restnc_c$k $B 'MODELS="out/trees_all_data.pkl"' 2>&1 | grep -E "Error"; done
echo NAV DONE
unset EXP_ANALOG EXP_ANALOG_HISTORY
$P run_final_v17.py > out/final_v17.log 2>&1
tail -3 out/final_v17.log
echo V17 TESTS DONE
