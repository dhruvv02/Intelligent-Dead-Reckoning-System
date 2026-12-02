#!/bin/zsh
# 8-9 Nov rides, the app's own windows: 1.4 vs + practice overrides self-check vs + track heading vs both (candidate 1.5).
cd "/Users/cosec/Downloads/Intelligent Dead Reckoning System/idr_app/android"
A="/Users/cosec/Downloads/Intelligent Dead Reckoning System/idr_advanced"; O="$A/lab/out/nov89"
run() { local arm=$1 drives=$2 map=$3; shift 3; mkdir -p "$O/$arm"; env "$@" IDR_ANALOG=1 IDR_ANALOG_STOP=1 IDR_REPLAY_SKIP_PLAIN=1 IDR_REPLAY_OUT="$O/$arm" IDR_REPLAY_DRIVES="$A/out/$drives" IDR_REPLAY_CUTS="$A/lab/out/nov89_live_cuts.txt" IDR_REPLAY_MAP="src/haryanaup/assets/live/roads_$map.bin" ./gradlew -q testPunjabDebugUnitTest --tests 'org.idr.recorder.live.ReplayTool' --rerun 2>&1 | grep -v "SDK XML" | tail -3; echo "done $arm $drives"; }
for pair in "rides89_har haryana" "rides89_up westup"; do set -- ${=pair}
  run v14_override $1 $2 IDR_TRACK_HEADING=0 IDR_PRACTICE_OVERRIDES=1
  run v14_track $1 $2 IDR_TRACK_HEADING=1 IDR_PRACTICE_OVERRIDES=0
  run v15 $1 $2 IDR_TRACK_HEADING=1 IDR_PRACTICE_OVERRIDES=1
done
echo NOV89B DONE
