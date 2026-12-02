#!/bin/zsh
# exp36 full runs again after the KEEP fix (models already fitted). Waits for part 2.
cd "/Users/cosec/Downloads/Intelligent Dead Reckoning System/idr_advanced"
P=/usr/local/bin/python3
while pgrep -f exp36_run2.sh >/dev/null; do sleep 30; done
for a in "hgb" "lgb600" "ens" "ens epi=1" "hgb sigma=0.5" "hgb sigma=2"; do $P lab/exp36_variants.py full ${=a} 2>&1 | grep -v -i warn | grep -v "^ \|Traceback"; done
echo EXP36c DONE
