#!/bin/zsh
# exp87 on the IO-VNBD validation drives (local), after exp86's IO run: road-bearing heading feedback on top of v17 + analog stop + track heading.
cd "/Users/cosec/Downloads/Intelligent Dead Reckoning System/idr_advanced"

export EXP_ANALOG=0.05,1.0,0.6 EXP_ANALOG_HISTORY=900 EXP_ASTOP=max EXP_HEADING=track EXP_ROADHEAD=1
/usr/local/bin/python3 lab/exp36_variants.py full hgb 2>&1 | grep -E " in |Error|Traceback"
echo EXP87IO DONE
