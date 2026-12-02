#!/bin/zsh
# exp86 on the IO-VNBD validation drives (local data): base, track, course; each file is named by its EXP_HEADING tag.
cd "/Users/cosec/Downloads/Intelligent Dead Reckoning System/idr_advanced"
export EXP_ANALOG=0.05,1.0,0.6 EXP_ANALOG_HISTORY=900 EXP_ASTOP=max
for mode in track course; do
  if [ $mode = base ]; then unset EXP_HEADING; else export EXP_HEADING=$mode; fi
  /usr/local/bin/python3 lab/exp36_variants.py full hgb 2>&1 | grep -E " in |Error|Traceback"
done
echo EXP86IO DONE
