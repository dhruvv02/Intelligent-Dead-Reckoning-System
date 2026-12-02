#!/bin/zsh
# after replay3: unit tests, then heading hold at standstill with gravity gyro on and off.
cd "/Users/cosec/Downloads/Intelligent Dead Reckoning System/idr_advanced"
until grep -q "NOV89C DONE" lab/out/nov89_replay3.log; do sleep 20; done
cd "/Users/cosec/Downloads/Intelligent Dead Reckoning System/idr_app/android"
./gradlew -q testPunjabDebugUnitTest 2>&1 | grep -E "^e: " | head -5
cat app/build/test-results/testPunjabDebugUnitTest/*.xml | grep -o 'testsuite name="[^"]*" tests="[0-9]*" skipped="[0-9]*" failures="[0-9]*" errors="[0-9]*"' | awk -F'"' '{t+=$4; s+=$6; f+=$8; e+=$10} END {print "TESTS "t" tests, "s" skipped, "f" failures, "e" errors"}'
A="/Users/cosec/Downloads/Intelligent Dead Reckoning System/idr_advanced"; O="$A/lab/out/nov89"
run() { local arm=$1 drives=$2 map=$3; shift 3; mkdir -p "$O/$arm"; env "$@" IDR_ANALOG=1 IDR_ANALOG_STOP=1 IDR_TRACK_HEADING=1 IDR_PRACTICE_OVERRIDES=1 IDR_HOLD_HEADING=1 IDR_REPLAY_SKIP_PLAIN=1 IDR_REPLAY_OUT="$O/$arm" IDR_REPLAY_DRIVES="$A/out/$drives" IDR_REPLAY_CUTS="$A/lab/out/nov89_live_cuts.txt" IDR_REPLAY_MAP="src/haryanaup/assets/live/roads_$map.bin" ./gradlew -q testPunjabDebugUnitTest --tests 'org.idr.recorder.live.ReplayTool' --rerun 2>&1 | grep -v "SDK XML" | tail -3; echo "done $arm $drives"; }
for pair in "rides89_har haryana" "rides89_up westup"; do set -- ${=pair}
  run v15_hold $1 $2 IDR_GRAVITY=1
  run v15_hold_nogravity $1 $2 IDR_GRAVITY=0
done
echo NOV89D DONE
