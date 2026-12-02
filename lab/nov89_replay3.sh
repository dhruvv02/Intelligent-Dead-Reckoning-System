#!/bin/zsh
# 8-9 Nov rides: candidate 1.5 (track heading + practice override + stop) with the gravity-axis gyro off (the computer's 3-axis gyro fit instead).
cd "/Users/cosec/Downloads/Intelligent Dead Reckoning System/idr_advanced"
until grep -q "NOV89B DONE" lab/out/nov89_replay2.log; do sleep 20; done
cd "/Users/cosec/Downloads/Intelligent Dead Reckoning System/idr_app/android"
A="/Users/cosec/Downloads/Intelligent Dead Reckoning System/idr_advanced"; O="$A/lab/out/nov89"
run() { local arm=$1 drives=$2 map=$3; shift 3; mkdir -p "$O/$arm"; env "$@" IDR_ANALOG=1 IDR_ANALOG_STOP=1 IDR_TRACK_HEADING=1 IDR_PRACTICE_OVERRIDES=1 IDR_REPLAY_SKIP_PLAIN=1 IDR_REPLAY_OUT="$O/$arm" IDR_REPLAY_DRIVES="$A/out/$drives" IDR_REPLAY_CUTS="$A/lab/out/nov89_live_cuts.txt" IDR_REPLAY_MAP="src/haryanaup/assets/live/roads_$map.bin" ./gradlew -q testPunjabDebugUnitTest --tests 'org.idr.recorder.live.ReplayTool' --rerun 2>&1 | grep -v "SDK XML" | tail -3; echo "done $arm $drives"; }
for pair in "rides89_har haryana" "rides89_up westup"; do set -- ${=pair}
  run v15_nogravity $1 $2 IDR_GRAVITY=0
  run v15_nogravity_notrusted $1 $2 IDR_GRAVITY=0 IDR_TRUSTED=0
done
echo NOV89C DONE
