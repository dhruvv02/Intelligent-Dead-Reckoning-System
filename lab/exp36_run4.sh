#!/bin/zsh
# exp36 part 4: how much to trust the speed model, alone and with the 5-model average or the learned sigma.
cd "/Users/cosec/Downloads/Intelligent Dead Reckoning System/idr_advanced"
P=/usr/local/bin/python3
for a in "hgb sigma=0.25" "hgb sigma=0.35" "hgb sigma=0.7" "ens sigma=0.5" "ens sigma=0.35" "hsig sigma=0.5" "lgb600 sigma=0.5"; do $P lab/exp36_variants.py full ${=a} 2>&1 | grep -E " in .* min"; done
echo EXP36d DONE
