# IDR Advanced

Keeps estimating a vehicle's position when GPS is lost, using only phone sensors and an offline road map. It began as Smart India Hackathon problem SIH26168 (ISRO) and now aims at a research paper. The current system is v16.

## Results so far

Drift is position error as a percentage of distance travelled during a simulated 60 s GPS outage, with phone sensors and the road map. Test cars were left out of training, except where noted.

| Test | Median drift | Total error / total distance | Outages under 10% |
|---|---|---|---|
| Six-phone, highway, unseen car | 0.9% | 1.5% | 99.1% |
| Six-phone, all roads | 4.0% | 5.9% | 71.2% |
| comma2k19, California highway, no comma data in training | 3.5% | 7.6% | 75.8% |
| IO-VNBD, 1 Hz GPS before the outage | 4.1% | 8.0% | 74.4% |

Main ideas added beyond the earlier v10 system:
- **Wheel-rotation speed:** reads tyre vibration from the accelerometer, with the tyre size learned from recent GPS. It works above about 15 m/s.
- **Practice outages:** the system hides recent GPS from itself to measure and correct its own speed error, without retraining.
- **Gyro axis from gravity:** finds the vertical axis and gyro bias while GPS is available, so the phone can sit in any fixed position.
- **Road-map particle filter:** 2000 candidate positions on OpenStreetMap roads.

## What these results do not show yet

- **No real-world run yet:** GPS loss is simulated by hiding it, apart from one Hong Kong tunnel (29 m over a real tunnel, one event).
- **No Indian roads yet:** the first drives are still to be recorded.
- **No bike data:** every model and result comes from cars.
- **Slow traffic is the weakest case:** about 39% of outages are under 10% below 30 km/h on six-phone drives, and about 45% in one Hong Kong drive.
- **The IO-VNBD test drives have been run several times,** so a fresh blind test is still needed. Hard braking also remains weak, at about 21% total error.
- **The phone runs a reduced version.** It leaves out the wheel tracker, own-car and own-stop learning, and has never run on a real phone or real road. On six-phone drives this reduced version gives 7.1% total at 60 s against 5.2% for the full system.
- **Novelty is not established:** wheel vibration for speed has earlier patents and papers, so a literature check must come before any claim that the combination is new.

## Where to look

- `../context.md`: the full history, decisions and rejected ideas.
- `lab/EXPERIMENT_LOG.md`: every experiment and its result.
- `RESEARCH_NOTES.md`: what the papers and datasets offered.
- `../idr_app/`: the interactive console, API and Android recorder. Start it with `./run.sh`.

The datasets (about 119 GB) are on the team's T7 drive and are not in this package. Without them the code can be read but the tests and the console's drives cannot run.

## Files

The older single-file system next to this folder (`idr_all_in_one_new.py`, v10) stays as it is and is reused here for features, maps and the full-system test.

| File | Job |
|---|---|
| `config.py` | Paths, data splits and shared settings |
| `data.py` | Builds and caches the per-second training data |
| `speed_net.py` | The deep speed model and its loss |
| `train_speed.py` | Trains one model: `python3 train_speed.py --seed 0` |
| `compare_speed.py` | Compares models with the current trees on the same validation outages |
| `download_dataset.py` | Downloads the useful part of the public six-phone dataset |
| `blended_models.py` | Plugs blended speed into the full system |
| `route_prior.py`, `test_route_prior.py` | Planned route as a hint at junctions, and its test |
| `stack_speed.py` | Stacked boosting across the speed models |
| `hirate_data.py` | Builds features from the six-phone dataset on the T7 |
| `test_hirate.py` | Tests high-rate features on an unseen car or phone |
| `test_per_car.py` | Tests learning from this car's own recent GPS speed |
| `sixphone_drives.py` | Converts six-phone recordings to the system's 10 Hz input with real phone GPS |
| `idr/` | v16 as clean modules with no runtime patching, one code path for batch and `IDRStream.push()`. Matches v16 exactly on `tests/golden.py` |
| `tests/` | `golden.py` pins 190 results; `test_v16_*.py` holds 102 fast unit tests; `test_stream.py` checks streaming against batch |
| `export_forest.py`, `export_roads.py` | Speed trees (0.50 MB) and road map assets for the phone |
| `build_maps.py` | Builds road maps for those recordings. `../idr_app/server/drive_map.py` does the same for one uploaded drive |
| `run_final_iovnbd.py` | Final IO-VNBD run with the kept choices; results in `out/final_iovnbd` |
| `speed_context.py` | Speed model that sees the minutes before the outage |
| `RESEARCH_NOTES.md` | What the papers and datasets say, and what we take from them |
| `test_sixphone_nav.py` | Full navigation on the six-phone drives with real phone GPS |
| `engine_v11.py` | Our changes to the v10 engine: compass vote and stop detector self-check |
| `train_more_data.py` | Trains the trees on IO-VNBD plus the six-phone drives |
| `own_car.py` | Blends in a model learned from this car's own recent GPS and vibration |
| `test_real_gps_loss.py` | Tests the frozen system on real GPS losses in the six-phone drives |
| `hk_drive.py`, `test_hk_tunnel.py` | Real Hong Kong tunnel: data conversion and test |
| `test_early_start.py` | Tests outages soon after a drive begins, before the gyro is calibrated |
| `test_good_anchor.py` | Real degraded-GPS events: latest fix against last fix with good accuracy |
| `raw_data.py`, `speed_cnn.py` | Raw 100 Hz waveforms, and a CNN speed model tested on an unseen car |
| `test_cnn_own_car.py` | Tests the CNN fitted to the car's own last 10 minutes |
| `download_comma2k19.py` | Downloads comma2k19 to the T7, safe to stop and rerun |
| `comma_drives.py`, `comma_hirate.py` | Convert comma2k19 chunks to system input and own-car features, without unpacking the video |
| `diag_comma.py` | Per-outage diagnosis: speed against heading, self-check choices, perfect-speed and perfect-heading runs |
| `test_context_trees.py`, `context_speed.py` | Speed trees with GPS history before the outage: rejected in full navigation |
| `regime_trees.py` | Two sets of trees picked by recent GPS speed: not adopted, retest on Indian drives |
| `tyre.py` | Wheel-rotation speed: spectrum, comb, calibration, the tracker and its wrapper for the models |
| `practice.py` | Practice outages: corrects the speed models from recent GPS, without retraining |
| `run_final_v15.py`, `run_final_v16.py` | Final IO-VNBD runs of the frozen systems |
| `idr/` | The v16 system as clean modules with one code path for batch and live, no runtime patching and no use of the v10 file: `run.py` (engine), `live.py` (`IDRStream.push`), `planner.py`, `adapt.py`, `wheel.py`, `roads.py`, `calibration.py`, `kalman.py`, `features.py`, `models.py`, `track.py`, `settings.py`, `system.py`, `harness.py` |
| `tests/golden.py`, `tests/test_stream.py` | Pins v16's numbers (`--engine package` checks `idr/`), and checks the live stream against the batch engine |
| `lab/` | Experiments and their log, `lab/EXPERIMENT_LOG.md`. Nothing there changes the system |
| `roadsens_drives.py`, `stride_drives.py` | Convert the two Bangladesh city datasets to system input |
| `RECORDING_GUIDE.md` | Older guide for recording with a third-party app. Use `../idr_app/RECORDING.md` with our own app |

A new model replaces the current one only if it wins in the full-system test on validation drives.
