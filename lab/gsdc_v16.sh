#!/bin/zsh
# One-time test of the frozen v16 system on GSDC 2023 (new phones, SPAN truth). Same flags and trees as the STRIDE/RoadSens runs in carry_full.sh.
cd "/Users/cosec/Downloads/Intelligent Dead Reckoning System/idr_advanced"
C=/Volumes/T7/idr_data; B="V11=true OWNSTOP=true ANCHOR=true TYRE=true PRACTICE=true PRACTICE_KEEP_CHECK=true CARRY=true"
NAV_MAPS=$C/gsdc_maps NAV_DRIVES=$C/gsdc_drives NAV_PER_DRIVE=15 nice -n 5 /usr/local/bin/python3 test_sixphone_nav.py gsdc_v16 ${=B} 'MODELS="out/trees_final.pkl"' 2>&1 | grep -v -i warn
echo GSDC DONE
