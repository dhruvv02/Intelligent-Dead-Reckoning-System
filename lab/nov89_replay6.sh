#!/bin/zsh
# After nov89_replay5.sh: the push veto vetoed real standstills (idle vibration on a car reads above 1 m/s2), the freeze locked the map during
# false stops. Two variants: the stop guards without the push veto (v16b_stops), and the freeze only after a stop has held 10 s (v16b_freeze10).
# Then both on the 4 Nov (Punjab) and 7 Nov (Haryana) rides, with the 4 Nov map path fixed (src/punjab).
cd "/Users/cosec/Downloads/Intelligent Dead Reckoning System/idr_app/android"
A="/Users/cosec/Downloads/Intelligent Dead Reckoning System/idr_advanced"; O="$A/lab/out/nov89"; C="$A/lab/out/check16"
BASE=(IDR_ANALOG=1 IDR_ANALOG_STOP=1 IDR_TRACK_HEADING=1 IDR_PRACTICE_OVERRIDES=1 IDR_HOLD_HEADING=1 IDR_GRAVITY=1 IDR_REPLAY_SKIP_PLAIN=1)
OFF=(IDR_FREEZE_MAP=0 IDR_STOP_PLAUSIBLE=1e9 IDR_STICKY_STOP=0 IDR_PUSH_VETO=0)
STOPS=(IDR_FREEZE_MAP=0 IDR_STOP_PLAUSIBLE=8 IDR_STICKY_STOP=3 IDR_PUSH_VETO=0)
FREEZE=(IDR_FREEZE_MAP=1 IDR_FREEZE_AFTER=10 IDR_STOP_PLAUSIBLE=1e9 IDR_STICKY_STOP=0 IDR_PUSH_VETO=0)
run() { local out=$1 drives=$2 cuts=$3 map=$4; shift 4; mkdir -p "$out"; env "${BASE[@]}" "$@" IDR_REPLAY_OUT="$out" IDR_REPLAY_DRIVES="$A/out/$drives" IDR_REPLAY_CUTS="$A/lab/out/$cuts" IDR_REPLAY_MAP="$map" ./gradlew -q testPunjabDebugUnitTest --tests 'org.idr.recorder.live.ReplayTool' --rerun 2>&1 | grep -v "SDK XML" | grep -E "^e: |FAIL" | head -3; echo "done $out $drives"; }
H=src/haryanaup/assets/live/roads_haryana.bin; W=src/haryanaup/assets/live/roads_westup.bin; PU=src/punjab/assets/live/roads_punjab.bin
for pair in "rides89_har $H" "rides89_up $W"; do set -- ${=pair}
  run "$O/v16b_stops" $1 nov89_live_cuts.txt $2 "${STOPS[@]}"
  run "$O/v16b_freeze10" $1 nov89_live_cuts.txt $2 "${FREEZE[@]}"
done
echo NOV89F DONE
/usr/local/bin/python3 "$A/lab/real/live_window_score.py" "$O/v14" "$O/v15_hold" "$O/v16_freeze" "$O/v16_stops" "$O/v16b_stops" "$O/v16b_freeze10" 2>&1 | grep -v Warning
rm -rf "$C/nov4_v15_hold" "$C/nov4_v16"
run "$C/nov4_v15_hold" rides exp73_cuts.txt $PU "${OFF[@]}"
run "$C/nov4_v16b_stops" rides exp73_cuts.txt $PU "${STOPS[@]}"
run "$C/nov4_v16b_freeze10" rides exp73_cuts.txt $PU "${FREEZE[@]}"
run "$C/nov7_v16b_stops" rides7_gyro nov7_live_cuts.txt $H "${STOPS[@]}"
run "$C/nov7_v16b_freeze10" rides7_gyro nov7_live_cuts.txt $H "${FREEZE[@]}"
echo CHECK16B DONE
/usr/local/bin/python3 "$A/lab/real/live_window_score.py" "$C/nov4_v15_hold" "$C/nov4_v16b_stops" "$C/nov4_v16b_freeze10" 2>&1 | grep -v Warning
/usr/local/bin/python3 "$A/lab/real/live_window_score.py" "$C/nov7_v15_hold" "$C/nov7_v16b_stops" "$C/nov7_v16b_freeze10" 2>&1 | grep -v Warning
echo ALL DONE
