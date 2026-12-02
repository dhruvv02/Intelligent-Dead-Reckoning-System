#!/bin/zsh
# Baseline for the paper: held entrance speed + gyro + road map (no learned speed) on every test set, same outages and flags as lab/v18_tests.sh.
cd "/Users/cosec/Downloads/Intelligent Dead Reckoning System/idr_advanced"
P=/usr/local/bin/python3; C=/Volumes/T7/idr_data
B=(V11=true OWNSTOP=true ANCHOR=true TYRE=true PRACTICE=true PRACTICE_KEEP_CHECK=true CARRY=true)
export EXP_HOLDMAP=1
NAV_MAPS=$C/gsdc_maps NAV_DRIVES=$C/gsdc_drives NAV_PER_DRIVE=15 $P lab/exp36_nav.py hm_gsdc $B 'MODELS="out/trees_final.pkl"' 2>&1 | grep -E "Error|Traceback"
NAV_MAPS=$C/urbannav/deep_maps NAV_DRIVES=$C/urbannav/deep_drive NAV_PER_DRIVE=60 $P lab/exp36_nav.py hm_hk $B 'MODELS="out/trees_final.pkl"' 2>&1 | grep -E "Error|Traceback"
NAV_MAPS=$C/stride_maps NAV_DRIVES=$C/stride_drives NAV_PER_DRIVE=20 $P lab/exp36_nav.py hm_st $B 'MODELS="out/trees_final.pkl"' 2>&1 | grep -E "Error|Traceback"
NAV_MAPS=$C/roadsens_maps NAV_DRIVES=$C/roadsens_drives NAV_PER_DRIVE=20 $P lab/exp36_nav.py hm_rs $B 'MODELS="out/trees_final.pkl"' 2>&1 | grep -E "Error|Traceback"
for k in 6 7 8 9 10; do NAV_MAPS=$C/comma_maps NAV_DRIVES=$C/comma_drives_c$k $P lab/exp36_nav.py hm_restnc_c$k $B 'MODELS="out/trees_all_data.pkl"' 2>&1 | grep -E "Error|Traceback"; done
NAV_MAPS=$C/rec89_maps NAV_DRIVES=$C/rec89_drives NAV_PER_DRIVE=30 $P lab/exp36_nav.py hm_rec89 $B 'MODELS="out/trees_final.pkl"' 2>&1 | grep -E "Error|Traceback"
$P test_sixphone_nav.py hm_six $B OWN=true 'MODELS="out/trees_final_without_{car}.pkl"' 2>&1 | grep -E "Error|Traceback"
echo HOLDMAP NAV DONE
$P run_final_holdmap.py > out/final_holdmap.log 2>&1; tail -2 out/final_holdmap.log
echo HOLDMAP ALL DONE
