#!/bin/zsh
# exp36 pipeline: fit the variants, then run each on the validation drives. Results in lab/out/exp36.log
cd "/Users/cosec/Downloads/Intelligent Dead Reckoning System/idr_advanced"
P=/usr/local/bin/python3
for k in hgb lgb600 ens; do $P lab/exp36_variants.py fit $k 2>&1 | grep -v -i warn; done
$P lab/exp36_variants.py full hgb 2>&1 | grep -v -i warn
$P lab/exp36_variants.py full lgb600 2>&1 | grep -v -i warn
$P lab/exp36_variants.py full ens 2>&1 | grep -v -i warn
$P lab/exp36_variants.py full ens epi=1 2>&1 | grep -v -i warn
$P lab/exp36_variants.py full hgb sigma=0.5 2>&1 | grep -v -i warn
$P lab/exp36_variants.py full hgb sigma=2 2>&1 | grep -v -i warn
echo EXP36 DONE
