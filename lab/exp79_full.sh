#!/bin/zsh
# exp79: TabPFN in-context correction (instead of the practice mean) + v17 analog, development sets: IO-VNBD validation, comma c2-c5, 7 Nov rides.
cd "/Users/cosec/Downloads/Intelligent Dead Reckoning System/idr_advanced"
P=/usr/local/bin/python3; C=/Volumes/T7/idr_data
[ -d $C/comma_drives_c2 ] || { echo "T7 missing"; exit 1; }
B=(V11=true OWNSTOP=true ANCHOR=true TYRE=true PRACTICE=true PRACTICE_KEEP_CHECK=true CARRY=true)
export EXP_TABPFN=1 EXP_ANALOG=0.05,1.0,0.6 EXP_ANALOG_HISTORY=900
$P lab/exp36_variants.py full hgb 2>&1 | grep -E " in |Error|Traceback"
for k in 2 3 4 5; do NAV_MAPS=$C/comma_maps NAV_DRIVES=$C/comma_drives_c$k $P lab/exp36_nav.py x79_tabpfn_c$k $B 'MODELS="lab/out/exp36_hgb.pkl"' 2>&1 | grep -E "Error|Traceback"; echo "done c$k"; done
NAV_MAPS=$C/rec7_maps NAV_DRIVES=$C/rec7_drives NAV_PER_DRIVE=40 $P lab/exp36_nav.py x79_tabpfn_rec7 $B 'MODELS="out/trees_final.pkl"' 2>&1 | grep -E "Error|Traceback"
echo EXP79 DONE
