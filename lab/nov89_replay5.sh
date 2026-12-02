#!/bin/zsh
# 10 Nov, one last round on the 8-9 Nov windows: unit tests, then the three stop guards and the map freeze (LiveTuning.freezeMapWhenStopped,
# stopPlausibleMs, stickyStopS, pushVetoMs2) on top of candidate 1.5 (v15_hold: analog stop, track heading, practice overrides the self-check,
# heading hold). Arms: v16 (all four), v16_freeze (map freeze only), v16_stops (the three stop guards only), v15_hold_noover (1.5 without the
# practice override, which cost about 1 point on these windows). Then the same on the 4 Nov (Punjab) and 7 Nov (Haryana, gyro phones) rides as a
# check on data these guards were not designed on.
cd "/Users/cosec/Downloads/Intelligent Dead Reckoning System/idr_app/android"
./gradlew -q testPunjabDebugUnitTest 2>&1 | grep -E "^e: " | head -5
cat app/build/test-results/testPunjabDebugUnitTest/*.xml | grep -o 'testsuite name="[^"]*" tests="[0-9]*" skipped="[0-9]*" failures="[0-9]*" errors="[0-9]*"' | awk -F'"' '{t+=$4; s+=$6; f+=$8; e+=$10} END {print "TESTS "t" tests, "s" skipped, "f" failures, "e" errors"}'
A="/Users/cosec/Downloads/Intelligent Dead Reckoning System/idr_advanced"; O="$A/lab/out/nov89"
BASE=(IDR_ANALOG=1 IDR_ANALOG_STOP=1 IDR_TRACK_HEADING=1 IDR_PRACTICE_OVERRIDES=1 IDR_HOLD_HEADING=1 IDR_GRAVITY=1 IDR_REPLAY_SKIP_PLAIN=1)
OFF=(IDR_FREEZE_MAP=0 IDR_STOP_PLAUSIBLE=1e9 IDR_STICKY_STOP=0 IDR_PUSH_VETO=0)
run() { local out=$1 drives=$2 cuts=$3 map=$4; shift 4; mkdir -p "$out"; env "${BASE[@]}" "$@" IDR_REPLAY_OUT="$out" IDR_REPLAY_DRIVES="$A/out/$drives" IDR_REPLAY_CUTS="$A/lab/out/$cuts" IDR_REPLAY_MAP="src/haryanaup/assets/live/roads_$map.bin" ./gradlew -q testPunjabDebugUnitTest --tests 'org.idr.recorder.live.ReplayTool' --rerun 2>&1 | grep -v "SDK XML" | grep -E "^e: |FAIL" | head -3; echo "done $out $drives"; }
for pair in "rides89_har haryana" "rides89_up westup"; do set -- ${=pair}
  run "$O/v16" $1 nov89_live_cuts.txt $2 IDR_FREEZE_MAP=1 IDR_STOP_PLAUSIBLE=8 IDR_STICKY_STOP=3 IDR_PUSH_VETO=1.0
  run "$O/v16_freeze" $1 nov89_live_cuts.txt $2 IDR_FREEZE_MAP=1 IDR_STOP_PLAUSIBLE=1e9 IDR_STICKY_STOP=0 IDR_PUSH_VETO=0
  run "$O/v16_stops" $1 nov89_live_cuts.txt $2 IDR_FREEZE_MAP=0 IDR_STOP_PLAUSIBLE=8 IDR_STICKY_STOP=3 IDR_PUSH_VETO=1.0
  run "$O/v15_hold_noover" $1 nov89_live_cuts.txt $2 "${OFF[@]}" IDR_PRACTICE_OVERRIDES=0
done
echo NOV89E DONE
/usr/local/bin/python3 "$A/lab/real/live_window_score.py" "$O/v14" "$O/v15_hold" "$O/v15_hold_noover" "$O/v16_freeze" "$O/v16_stops" "$O/v16" 2>&1 | grep -v Warning
# the check sets: 4 Nov Punjab rides (exp73 cuts, roads_punjab) and 7 Nov Haryana rides with a gyro (nov7 live cuts)
C="$A/lab/out/check16"
for arm in v15_hold v16; do
  if [ $arm = v16 ]; then F=(IDR_FREEZE_MAP=1 IDR_STOP_PLAUSIBLE=8 IDR_STICKY_STOP=3 IDR_PUSH_VETO=1.0); else F=("${OFF[@]}"); fi
  run "$C/nov4_$arm" rides exp73_cuts.txt punjab "${F[@]}"
  run "$C/nov7_$arm" rides7_gyro nov7_live_cuts.txt haryana "${F[@]}"
done
echo CHECK16 DONE
/usr/local/bin/python3 "$A/lab/real/live_window_score.py" "$C/nov4_v15_hold" "$C/nov4_v16" 2>&1 | grep -v Warning
/usr/local/bin/python3 "$A/lab/real/live_window_score.py" "$C/nov7_v15_hold" "$C/nov7_v16" 2>&1 | grep -v Warning
echo ALL DONE
