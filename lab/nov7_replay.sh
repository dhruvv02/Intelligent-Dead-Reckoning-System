#!/bin/zsh
# 7 Nov rides through the phone engine (app 1.3 code), simulated 30/60 s cuts after 130 s. Phone rides (M34, Jind-Safidon): as ridden (vehicle file),
# vehicle model off + analog, vehicle model off without analog. Tablet (no gyro, Muzaffarnagar-Shamli): compass in outages on/off, analog on/off.
cd "/Users/cosec/Downloads/Intelligent Dead Reckoning System/idr_app/android"
A="/Users/cosec/Downloads/Intelligent Dead Reckoning System/idr_advanced"; M=src/haryanaup/assets/live; O="$A/lab/out/nov7"
run() { local arm=$1 drives=$2 cuts=$3 map=$4; shift 4; rm -rf "$O/$arm"; env "$@" IDR_REPLAY_SKIP_PLAIN=1 IDR_REPLAY_OUT="$O/$arm" IDR_REPLAY_DRIVES="$A/out/$drives" IDR_REPLAY_CUTS="$A/lab/out/$cuts" IDR_REPLAY_MAP="$M/roads_$map.bin" ./gradlew -q testPunjabDebugUnitTest --tests 'org.idr.recorder.live.ReplayTool' --rerun 2>&1 | grep -v "SDK XML" | tail -3; echo "done $arm"; }
run phone_asridden rides7_phone nov7_cuts_phone.txt haryana IDR_ANALOG=1 IDR_VEHICLE_ONE=src/main/assets/live/vehicle.bin
run phone_car_analog rides7_phone nov7_cuts_phone.txt haryana IDR_ANALOG=1
run phone_car_plain rides7_phone nov7_cuts_phone.txt haryana IDR_ANALOG=0
run tab_analog rides7_tab nov7_cuts_tab.txt westup IDR_ANALOG=1
run tab_nocompass rides7_tab nov7_cuts_tab.txt westup IDR_ANALOG=1 IDR_COMPASS=0
run tab_plain rides7_tab nov7_cuts_tab.txt westup IDR_ANALOG=0
echo NOV7 DONE
