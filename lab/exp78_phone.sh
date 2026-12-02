#!/bin/zsh
# exp78 on the phone engine: the app's own live-test windows of the 7 Nov gyro rides (stops included), Haryana map.
# as ridden (vehicle file, analog) vs + analog stop detection; and the car models alone (no vehicle file) with and without it.
cd "/Users/cosec/Downloads/Intelligent Dead Reckoning System/idr_app/android"
A="/Users/cosec/Downloads/Intelligent Dead Reckoning System/idr_advanced"; O="$A/lab/out/exp78p"
run() { local arm=$1; shift; rm -rf "$O/$arm"; env "$@" IDR_REPLAY_SKIP_PLAIN=1 IDR_REPLAY_OUT="$O/$arm" IDR_REPLAY_DRIVES="$A/out/rides7_gyro" IDR_REPLAY_CUTS="$A/lab/out/nov7_live_cuts.txt" IDR_REPLAY_MAP="src/haryanaup/assets/live/roads_haryana.bin" ./gradlew -q testPunjabDebugUnitTest --tests 'org.idr.recorder.live.ReplayTool' --rerun 2>&1 | grep -v "SDK XML" | tail -3; echo "done $arm"; }
run asridden IDR_ANALOG=1 IDR_VEHICLE_ONE=src/main/assets/live/vehicle.bin
run asridden_stop IDR_ANALOG=1 IDR_ANALOG_STOP=1 IDR_VEHICLE_ONE=src/main/assets/live/vehicle.bin
run car IDR_ANALOG=1
run car_stop IDR_ANALOG=1 IDR_ANALOG_STOP=1
/usr/local/bin/python3 "$A/lab/real/live_window_score.py" $O/*
echo EXP78P DONE
