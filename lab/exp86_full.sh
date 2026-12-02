#!/bin/zsh
# exp86: low-speed heading from the GPS track, on top of v17 + analog stop. Development sets: comma c2-c5, 4 Nov, 7 Nov and 8-9 Nov rides
# (IO validation is run separately without the T7). Against the same base on the same sets.
cd "/Users/cosec/Downloads/Intelligent Dead Reckoning System/idr_advanced"
P=/usr/local/bin/python3; C=/Volumes/T7/idr_data
[ -d $C/comma_drives_c2 ] || { echo "T7 missing"; exit 1; }
B=(V11=true OWNSTOP=true ANCHOR=true TYRE=true PRACTICE=true PRACTICE_KEEP_CHECK=true CARRY=true)
if [ ! -d $C/rec89_maps ]; then
  mkdir -p $C/rec89_drives $C/rec89_maps
  $P rides_drives.py out/rides89 $C/rec89_drives $C/other_vert 2>&1 | tail -3
  out/venv_maps/bin/python build_maps.py $C/maps_india/northern-zone-latest.osm.pbf $C/rec89_drives $C/rec89_maps 2>&1 | tail -2
fi
export EXP_ANALOG=0.05,1.0,0.6 EXP_ANALOG_HISTORY=900 EXP_ASTOP=max
for mode in base track course; do
  if [ $mode = base ]; then unset EXP_HEADING; else export EXP_HEADING=$mode; fi
  NAV_MAPS=$C/rec89_maps NAV_DRIVES=$C/rec89_drives NAV_PER_DRIVE=30 $P lab/exp36_nav.py x86_${mode}_rec89 $B 'MODELS="out/trees_final.pkl"' 2>&1 | grep -E "Error|Traceback"
  NAV_MAPS=$C/rec7_maps NAV_DRIVES=$C/rec7_drives NAV_PER_DRIVE=40 $P lab/exp36_nav.py x86_${mode}_rec7 $B 'MODELS="out/trees_final.pkl"' 2>&1 | grep -E "Error|Traceback"
  NAV_MAPS=$C/recordings/maps NAV_DRIVES=$C/rec_drives NAV_PER_DRIVE=20 $P lab/exp36_nav.py x86_${mode}_rides $B 'MODELS="out/trees_final.pkl"' 2>&1 | grep -E "Error|Traceback"
  for k in 2 3 4 5; do NAV_MAPS=$C/comma_maps NAV_DRIVES=$C/comma_drives_c$k $P lab/exp36_nav.py x86_${mode}_c$k $B 'MODELS="lab/out/exp36_hgb.pkl"' 2>&1 | grep -E "Error|Traceback"; done
  echo "done $mode"
done
echo EXP86 DONE
