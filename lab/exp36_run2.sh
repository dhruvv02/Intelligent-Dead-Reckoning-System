#!/bin/zsh
# exp36 part 2: heteroscedastic sigma. Waits for part 1.
cd "/Users/cosec/Downloads/Intelligent Dead Reckoning System/idr_advanced"
P=/usr/local/bin/python3
while pgrep -f exp36_run.sh >/dev/null; do sleep 30; done
$P lab/exp36_variants.py fit hsig 2>&1 | grep -v -i warn
$P lab/exp37_calibration.py lab/out/exp36_hsig.pkl patch 2>&1 | grep -v -i warn | grep -v stddev
$P lab/exp36_variants.py full hsig 2>&1 | grep -v -i warn
echo EXP36b DONE
