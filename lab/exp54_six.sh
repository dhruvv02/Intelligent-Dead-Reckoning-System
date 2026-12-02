#!/bin/zsh
# exp54 on the six-phone development sample: trees trained without each car (final recipe) with vibration-level augmentation,
# against the same recipe without augmentation (x41_ns_base), same outages.
cd "/Users/cosec/Downloads/Intelligent Dead Reckoning System/idr_advanced"
P=/usr/local/bin/python3
C=/Volumes/T7/idr_data
ALL=($C/comma_drives $C/comma_drives_c2 $C/comma_drives_c3 $C/comma_drives_c4 $C/comma_drives_c5 $C/comma_drives_c6 $C/comma_drives_c7 $C/comma_drives_c8 $C/comma_drives_c9)
for car in VW_Golf VW_Passat; do AUG=1 $P train_more_data_gsdc.py out/trees_aug_without_$car.pkl $car $ALL 2>&1 | grep -v -i warn | tail -1; done
B=(V11=true OWNSTOP=true ANCHOR=true TYRE=true PRACTICE=true PRACTICE_KEEP_CHECK=true CARRY=true OWN=true)
NAV_DRIVES=$PWD/lab/out/nav_sample $P test_sixphone_nav.py x54_aug_ns $B 'MODELS="out/trees_aug_without_{car}.pkl"' 2>&1 | grep -E "^6 FULL|Error"
echo EXP54 SIX DONE
