#!/bin/zsh
# exp47: calibration to a known vehicle, six-phone data.
# Model "knowsA" is trained without the half-B recordings of both cars (all phones) and tested on half B, so the car's other drives were in
# training; "knowsB" is the reverse. Compared with the frozen v16 run (car fully left out) on the same outages.
cd "/Users/cosec/Downloads/Intelligent Dead Reckoning System/idr_advanced"
P=/usr/local/bin/python3
C=/Volumes/T7/idr_data
ALL=($C/comma_drives $C/comma_drives_c2 $C/comma_drives_c3 $C/comma_drives_c4 $C/comma_drives_c5 $C/comma_drives_c6 $C/comma_drives_c7 $C/comma_drives_c8 $C/comma_drives_c9)
GA="VW_Golf__Expressway__recording_1,VW_Golf__Highway__recording_1,VW_Golf__Urban_Road__recording_1,VW_Golf__Urban_Road__recording_3,VW_Golf__Urban_Road__recording_5,VW_Passat__Expressway__recording_1,VW_Passat__Highway__recording_1,VW_Passat__Urban_Road__recording_1"
GB="VW_Golf__Expressway__recording_2,VW_Golf__Highway__recording_2,VW_Golf__Urban_Road__recording_2,VW_Golf__Urban_Road__recording_4,VW_Passat__Highway__recording_2,VW_Passat__Urban_Road__recording_2"
mkdir -p $C/six_half_A $C/six_half_B
for r in ${(s:,:)GA}; do for f in $C/drives10hz/${r}__*.pkl; do ln -sf $f $C/six_half_A/; done; done
for r in ${(s:,:)GB}; do for f in $C/drives10hz/${r}__*.pkl; do ln -sf $f $C/six_half_B/; done; done
echo "half A files $(ls $C/six_half_A | wc -l), half B files $(ls $C/six_half_B | wc -l)"
LEAVE_RECS=$GB $P train_more_data_gsdc.py out/trees_knowsA.pkl - $ALL 2>&1 | grep -v -i warn | tail -1
LEAVE_RECS=$GA $P train_more_data_gsdc.py out/trees_knowsB.pkl - $ALL 2>&1 | grep -v -i warn | tail -1
B=(V11=true OWNSTOP=true ANCHOR=true TYRE=true PRACTICE=true PRACTICE_KEEP_CHECK=true CARRY=true OWN=true)
NAV_DRIVES=$C/six_half_B $P test_sixphone_nav.py x47_knowsA_on_B $B 'MODELS="out/trees_knowsA.pkl"' 2>&1 | grep -E "^6 FULL"
NAV_DRIVES=$C/six_half_A $P test_sixphone_nav.py x47_knowsB_on_A $B 'MODELS="out/trees_knowsB.pkl"' 2>&1 | grep -E "^6 FULL"
echo EXP47 DONE
