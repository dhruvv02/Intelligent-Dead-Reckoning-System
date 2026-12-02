#!/bin/zsh
# exp73: the phone engine with and without the analog, on our rides (car models, no vehicle file). See lab/real/analog_replay.py.
cd "/Users/cosec/Downloads/Intelligent Dead Reckoning System/idr_app/android"
A=/Users/cosec/Downloads/Intelligent\ Dead\ Reckoning\ System/idr_advanced
for arm in off on; do
  rm -rf "$A/lab/out/exp73/$arm"
  IDR_ANALOG=$([ $arm = on ] && echo 1 || echo 0) IDR_REPLAY_SKIP_PLAIN=1 IDR_REPLAY_OUT="$A/lab/out/exp73/$arm" IDR_REPLAY_DRIVES="$A/out/rides" IDR_REPLAY_CUTS="$A/lab/out/exp73_cuts.txt" \
    ./gradlew -q testDebugUnitTest --tests 'org.idr.recorder.live.ReplayTool' --rerun 2>&1 | grep -v "SDK XML" | tail -5
  echo "done $arm $(ls "$A/lab/out/exp73/$arm" | wc -l)"
done
/usr/local/bin/python3 "$A/lab/real/analog_replay.py" score "$A/lab/out/exp73/off" "$A/lab/out/exp73/on"
echo EXP73 DONE
