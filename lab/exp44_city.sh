#!/bin/zsh
# exp44: trees with GSDC street traces in training. Same flags as the frozen v16 runs; compared on the same outages with v16's files.
cd "/Users/cosec/Downloads/Intelligent Dead Reckoning System/idr_advanced"
P=/usr/local/bin/python3; C=/Volumes/T7/idr_data; B="V11=true OWNSTOP=true ANCHOR=true TYRE=true PRACTICE=true PRACTICE_KEEP_CHECK=true CARRY=true"
M='MODELS="out/trees_final_gsdcstreet.pkl"'
NAV_MAPS=$C/urbannav/deep_maps NAV_DRIVES=$C/urbannav/deep_drive NAV_PER_DRIVE=60 $P test_sixphone_nav.py x44_hk ${=B} $M 2>&1 | grep -E "^6 FULL"
NAV_MAPS=$C/stride_maps NAV_DRIVES=$C/stride_drives NAV_PER_DRIVE=20 $P test_sixphone_nav.py x44_st ${=B} $M 2>&1 | grep -E "^6 FULL"
NAV_MAPS=$C/roadsens_maps NAV_DRIVES=$C/roadsens_drives NAV_PER_DRIVE=20 $P test_sixphone_nav.py x44_rs ${=B} $M 2>&1 | grep -E "^6 FULL"
NAV_MAPS=$C/gsdc_maps NAV_DRIVES=$C/gsdc_drives_hwy NAV_PER_DRIVE=15 $P test_sixphone_nav.py x44_gsdc_hwy ${=B} $M 2>&1 | grep -E "^6 FULL"
echo EXP44 DONE
