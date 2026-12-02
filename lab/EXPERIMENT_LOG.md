# Experiment log

Frozen baseline: `engine_v11` (compass vote, stop check, gravity axis with GPS-turn gate and gyro bias, own stop, good anchor) with `out/trees_final*.pkl`.

## Exp 1: are physical speed signals visible? (4 Nov, sample: 3-4 recordings per car, Galaxy S10; 3 comma drives; Hong Kong; 3 STRIDE)
Spectrum against speed shows a fan of straight lines through zero on Golf and Passat, fainter on comma: harmonics of wheel rotation.
Wheelbase echo: best-fit L was 2.6 m on Golf (real about 2.63 m), but 4.0 m at the edge of the search on Passat. Autocorrelation maps are mostly fixed-delay stripes (suspension). Hong Kong shows a curved ridge near L = 2.7 m. Weaker than the harmonics.
Decision: test wheel harmonics next.

## Exp 2: frequency / speed ratio scan (4 Nov, sample)
Exact harmonics of one fundamental, the same across phones in one car. Golf 0.515/1.025/1.545/2.06 (4 phones), so circumference 1.94 m. Passat 0.485-0.49/0.98/1.465/1.95 (4 phones), 2.05 m. Comma car 1 0.46/0.915, 2.17 m. Comma car 2 0.505/1.005/1.51, 1.98 m. STRIDE Toyota 0.575 (z 5), 1.74 m. Hong Kong: nothing.
Comma cars also have peaks at 0.21-0.32 of unknown origin. Actual tyre sizes not checked.
Decision: build a speedometer on this and test it.

## Exp 3: wheel-rotation speedometer per second (4 Nov, sample of 6 recordings)
Searching all speeds fails (MAE 6-25 m/s). Searching within 3 m/s of truth: 25+ m/s MAE 0.54 (hold 1.46); 20-25 m/s 0.66; 15-20 m/s 0.99. Below 15 m/s 1.3-1.6, which is what chance gives for a 3 m/s search. So: a tracker is needed, and the signal is not useful below about 15 m/s as built. Calibration can fail in slow drives (Passat urban picked 0.60 with z 1.8).

## Exp 4: forward tracker, trees + comb, sample of distance error (4 Nov; 16 six-phone files, 2 comma drives)
60 s, start 25+ m/s: trees median 5.45 / total 5.69 / under 10 83 %; comb + motion alone 0.82 / 2.22 / 92; fused (beta 2, sigma 4) 0.71 / 1.77 / 97. Hold 2.08 / 3.74 / 92.
Below 15 m/s the comb hurts: 10-15 m/s total 16.3 trees, 21.5 fused. Trees stay best there. Next: use the comb only when the estimate is fast enough.

## Exp 5-6: gate and handover, sample (4 Nov)
Gating only the comb leaves slow traffic worse (10-15 m/s total 21 % against trees 16.3 %), so the tracker's own smoothing was the problem.
Handover (trees unchanged while below the gate, tracker above it): total 8.29/8.39/8.10 becomes 5.80/5.84/5.56 at gate 15 m/s; slow bands 21.25 and 16.53 against 21.25 and 16.30. Gate fixed at 15 m/s, beta 3, sigma_tree 4, sigma_step 1.

## Exp 8: speed from turns (SenSpeed's idea), sample (4 Nov). REJECTED
Per-window: MAE 2-3 m/s, 40-50 % of speed, biased low. Refined to whole turns with a 1 s smooth and an axis from real turns only (rate above 0.2 rad/s): MAE 1.4-1.7 m/s at around 15 km/h, relative 32-54 %, bias about -1 m/s on both left and right. About 1.5 clear turns per km in the city. Too rare and too rough to add to the trees. SenSpeed reports 1.1 mph with an aligned phone; part of the gap may be our bias (rolling gravity estimate absorbs part of a long turn), not studied further.

## Exp 9: stop re-anchoring, sample (4 Nov). Candidate, small effect
Overall 60 s total 15.38 with stops only, 15.57-16.57 with re-anchoring. In outages with real stops, 120 s: under 10 % 26.5 becomes 33.5 at p 0.7, hold 2; total 23.8 becomes 24.4. Does not fix Hong Kong (ratio 1.45) or STRIDE (1.22), where the over-estimate comes from elsewhere.

## Exp 7: wheel-rotation tracker on full data, speed only (4 Nov, 248 files, calibration from GPS speed before each outage)
Median/total/under 10 at 60 s, trees then tracked. Highway 3.30/4.61/89.0 then 0.44/0.81/99.3. Expressway 5.89/6.96/71.1 then 3.44/5.18/76.9. Urban 11.44/11.66/45.8 then 11.35/10.99/46.7. Comma car 1 (trees without comma) 10.96/13.16/45.8 then 5.81/9.67/59.4. Comma car 2 (trees from car 1) 4.36/6.62/73.3 then 2.48/5.73/74.5. All: 5.87/7.90/65.9 then 2.85/6.17/70.2.
Ratio is the same across drives of a car (quartiles): Golf 0.515-0.515, Passat 0.486-0.488, comma 0.505-0.508, 0.458-0.463. Calibrated share: highway 100 %, expressway 92 %, urban 54 %, comma 75-80 %.
Decision: test in full navigation.

## Exp 12: engine lines at 400 Hz, sample (4 Nov). DROPPED
The dongle logs speed only, no rpm, so lines cannot be checked. No clean per-gear fan in spectrum against speed. Stopped cars show sharp lines at 27, 40, 53 Hz (Golf), probably engine idle: possible input for stop detection. Wheel fan is visible down to about 5 m/s when averaged.

## Exp 13: wheel signal below 15 m/s, sample (4 Nov)
With the correct ratio given, search within 3 m/s (chance 33 % within 1 m/s, MAE 1.5). Best setup, 4 s window, vertical, harmonics 1-8: 3-6 m/s 39 %, 6-9 m/s 28 %, 9-12 m/s 52 %, 12-15 m/s 50 %, 15-20 m/s 57 %, 20-25 m/s 69 %. All 4 channels are no better than vertical alone below 15 m/s. Narrower flatten (1 Hz) did not win. So a real floor near 9 m/s. Slow traffic needs another source.

## Exp 10: wheel tracker in full navigation (4 Nov). ADOPT
Phone + map, 30/60/120 s, median, total, under 10. Six-phone, car left out: 6.0/5.5/5.3, 7.5/7.2/7.4, 66.0/69.2/70.2 becomes 4.7/4.3/4.7, 6.7/6.2/6.8, 68.1/70.7/71.4. Six-phone highway at 60 s: median 2.6 to 1.3, total 3.3 to 1.9, under 10 95.9 to 97.7. Comma chunks 6-10, car 1 trees: 4.2/3.4/2.8, 6.7/6.9/7.6, 78.1/77.7/77.1 becomes 3.6/3.2/2.7, 6.4/6.7/7.6, 78.8/78.9/77.5. Same chunks, no comma in training: 6.6/4.6/3.5, 9.3/8.8/10.7, 66.2/70.7/67.7 becomes 4.4/3.8/3.0, 7.6/7.9/9.8, 73.1/75.3/70.0. Hong Kong and RoadSens unchanged, STRIDE within 0.6. IO-VNBD cannot use it: 10 Hz files.
Note: chunks 6-10 had been used once, as a blind test of the earlier system; this choice used them too.

## Exp 16: forward acceleration, sample (4 Nov). SET ASIDE
Integrated forward acceleration against predicting no change. Skill near 0 overall (gravity window 30 s: h=5 s 0.04, h=10 s -0.03, h=30 s -0.19). By band at 5 s: 0-8 m/s -0.14, 8-15 m/s 0.27, 15-25 m/s 0.04, 25+ m/s 0.14. Hong Kong 0.39 at 10 s. Forward axis fit against GPS dv/dt: correlation 0.35-0.82, scale 0.3-0.75, so far from a clean accelerometer. SenSpeed-style integration is not usable with these unaligned phones.

## Exp 11: where is the error now, with the tracker on? (4 Nov, chunk 6)
60 s: 20 % of outages over 10 %; perfect speed fixes 88 % of those, perfect heading 17 %. At 54+ km/h 90 % under 10, below that 26 %. Slow speed is the limit, not heading.

## Exp 14: instance normalisation for trees, speed only (4 Nov). REJECTED
All sets, median/total/under 10, 60 s: plain 7.31/8.64/59.0; normalised 7.95/9.98/56.1; both 7.12/8.60/59.1. Hong Kong gets worse (total 43.2 to 70.2). Trees over-estimate on all three city sets: Hong Kong ratio 1.43, RoadSens 1.26, STRIDE 1.18.

## Exp 17: practice outages (test-time adaptation), speed only, sample (4 Nov). VERY PROMISING
Before the real outage, pretend GPS was lost at up to 40 moments in the last 10 minutes and compare trees with GPS. Additive correction by seconds since anchor, shrunk by n / (n + 10).
All sets, median/total/under 10 at 60 s: trees 11.81/13.06/44.8; additive 7.36/9.08/57.3; additive with matched start speed 7.34/9.19/58.5; scale 9.15/9.63/52.7. Start under 8 m/s: 66.67/53.98/9.1 becomes 16.01/21.33/36.6. Bangladesh 74.25/47.66/12.8 becomes 11.88/19.92/47.7. Hong Kong 58.75/50.59/5.1 becomes 24.12/24.53/27.1. Highway 4.15/6.16/75.8 becomes 2.81/4.04/90.0. Comma about the same (7.55/10.71/54.7 and 8.01/10.82/56.0). Expressway the same.

## Exp 18: practice outages in navigation, sample (4 Nov)
Phone + map, 30/60/120 s, total and under 10. Correction measured on plain trees, older self-check off: Hong Kong 15.2/16.0/20.6, 38.6/51.7/50.0 (from 24.1/24.2/28.7, 38.6/34.5/36.7); STRIDE worse 17.3/24.8/27.1, 40.0/31.7/25.8 (from 16.5/22.4/22.1, 48.3/40.0/45.8).
Measured on the road-aware trees that navigation really uses, self-check kept: Hong Kong 15.5/19.3/21.8, 38.6/43.1/48.3; STRIDE 14.6/20.1/20.8, 50.8/44.2/45.8; six-phone sample 6.9/5.6/6.3, 62.1/72.9/73.3 (from 6.9/5.4/6.2, 62.9/75.2/74.3). Next: skip practice where the wheel tracker is active.

## Exp 19: tracker + practice on all data, navigation (4 Nov)
Total, 30/60/120 s, tracker then both. Six-phone 6.7/6.2/6.8, 6.7/6.2/6.6. Comma car 1 trees 6.4/6.7/7.6, 6.5/6.8/7.8. Comma, no comma in training 7.6/7.9/9.8, 7.4/7.8/9.7. Hong Kong 24.1/24.2/28.7, 15.5/19.3/21.8. STRIDE 16.5/22.4/22.1, 14.6/20.4/20.9. RoadSens 24.6/26.1/13.9, 23.9/24.3/11.3. IO-VNBD validation mean: 1 Hz 10.4 to 10.5, under 10 62.0 to 62.6; sparse 12.2 to 12.6, under 10 59.0 to 57.3.
Practice helps where the trees are badly off and adds noise elsewhere. Next: correct only with a clear bias (15 %, fixed before testing).

## Exp 20: do cars stop at junctions? sample (4 Nov). REJECTED
Within 50 m of a map junction, stops against ordinary driving: six urban 70 % / 59 %; Hong Kong 78 / 76; comma 61 / 44; six expressway 91 / 61 (23 stops); STRIDE 40 / 51 (10 stops). Junction nodes are about 40 m apart in these maps, so a stop says little about position.

## Exp 21a: is the ratio stable over time? (4 Nov, from Exp 7)
Per-drive medians: Golf 0.515-0.5175 over 5 recordings; Passat 0.4875 over 2; comma car 2 by month May-Nov 2018: 0.505-0.5075 (103 drives); comma car 1 quartiles 0.4575-0.4625 (29 drives). A few wrong calibrations pass z 3: range 0.41-0.63 on car 2 and 0.40-0.61 on car 1.

## Exp 19b: practice only with clear bias (15 %), navigation (4 Nov). REJECTED
No better than always correcting. Hong Kong the same, STRIDE total 14.7/21.3/21.9 against 14.6/20.4/20.9, six-phone the same within noise, IO-VNBD 1 Hz worse: total 10.9, under 10 58.8, against 10.5 and 62.6. Removed. Sparse GPS harm has a likely cause: practice takes held GPS speed as truth. Next: skip practice when fixes are too rare.

## Exp 21b: GPS-rate rule for practice, and remembered tyre ratio, navigation (4 Nov). ADOPT BOTH
Practice skipped below 0.3 fixes per second: IO-VNBD sparse back to 7.3/12.2/59.0 (from 7.6/12.6/57.3); 1 Hz 6.3/10.5/62.6 (before practice 6.5/10.4/62.0); city sets unchanged.
Memory (ratio from the car's other drives, overrides calibration when it differs by over 3 % or is unclear). Total and under 10, 30/60/120 s. Comma car 1 trees 6.5/6.8/7.8, 77.7/78.6/76.8 becomes 5.9/6.5/7.5, 80.8/79.0/76.5. Comma no-comma trees 7.4/7.8/9.7, 75.1/75.8/70.0 becomes 6.6/7.1/9.0, 78.6/77.4/70.9. Six-phone 6.7/6.2/6.6, 67.7/70.3/71.6 becomes 6.6/6.1/6.6, 68.2/69.9/71.9. Assumes the car was driven before; always report beside first-drive numbers. Ratios here were medians over the same data, so very slightly optimistic.

## Exp 22: own-car learning on city sets, navigation (4 Nov). NOT EXTENDED
Total and under 10. Hong Kong 15.5/19.3/21.8, 38.6/43.1/48.3 becomes 14.7/18.3/23.5, 40.4/34.5/43.3. STRIDE 14.6/20.4/20.9, 50.8/44.2/45.8 becomes 14.8/19.2/20.1, 50.8/45.8/45.8. RoadSens no change (sessions too short).
Absolute median error at 60 s (m, of median distance): six under 30 km/h 42 of 352, over 90 km/h 22 of 1846; comma 70 of 229, 39 of 1815; Hong Kong 19 of 244; STRIDE under 30 km/h 22 of 223. Error in metres is about flat with speed, so slow outages look worse in percent. Report both.

## Exp 23: tracker settings, speed only, sample, start above 15 m/s (4 Nov). KEEP SETTINGS
60 s, median/total/under 10: trees 8.16/9.53/56.8; current (step 1, beta 3, window 4) 1.93/5.71/68.8; best (step 1, beta 5) 1.74/5.51/70.2; others 2.4-4.4/5.65-6.8/66.6-70.0. Not worth another round of tuning. Outages with speed sd above 3 m/s (31 %): total about 21 % under every setting. The tracker loses lock in hard braking.

## Exp 24: forward acceleration as tracker input, speed only, sample, start above 15 m/s (4 Nov). NOT ADOPTED, FUTURE OPTION
Total 30/60/120: no accel 4.38/5.75/6.80; accel with step 0.7 3.88/5.29/6.45. Speed sd above 3 m/s at 60 s: comma 16.6 to 16.7, six 26.0 to 22.9. Fitted scale rho median 0.61. Small gain for one more moving part.

## v15 frozen (4 Nov): v14 + wheel tracker + practice outages (only with fixes at 0.3 per second or more, only where the tracker is not active) + remembered ratio.
## Exp 25: shape of the practice correction, speed only, sample (4 Nov). KEEP ADDITIVE
Median/total/under 10 at 60 s: trees 11.92/13.13/44.5; additive by time 7.36/9.11/57.1; linear in predicted speed 8.49/9.75/54.4; binned by predicted speed 9.00/9.05/55.1; binned + additive 8.33/8.66/55.0. Under 8 m/s linear is best (13.90/17.48/37.0, additive 16.01/21.45/36.4) but it hurts at 8-15 m/s and above 25 m/s. No shape wins overall.

## IO-VNBD final, frozen v15, run once (4 Nov)
Same 450 outages per length. 1 Hz total 9.3/8.1/8.4 becomes 9.5/8.1/8.6, under 10 64.0/75.1/76.0 becomes 65.8/74.2/74.4. Sparse total 9.9/8.6/8.1 becomes 9.9/8.5/8.1. Other drivers total 9.8/8.9/9.1 becomes 9.7/8.7/9.0. No real change: 10 Hz files, so no wheel tracker.
Real-world compute on this Mac, one thread: spectrum 1.1 ms per second of driving, tracker 0.05 ms per second, calibration 5 ms per minute, practice 71 ms per outage.
## Exp 26: is the map shifted? sample (4 Nov). REJECTED
Truth to nearest same-direction road, median: six highway 2.5 m, expressway 2.4, urban 1.8, comma 1.7, Hong Kong 1.4. Consistent shift within a drive: 0.1-1.5 m by group, at most 2.4 m by drive. So no map registration problem, including in China. Led to Exp 27.

## Exp 27: map output held still between its once-a-second updates (4 Nov). Bug found through the app; sample
Between updates the position stayed at the last answer, up to 27 m behind at 110 km/h. Fix: carry it forward along the current heading. Sample, 30/60/120 s total: six-phone 6.9/5.4/6.2 becomes 6.1/5.2/6.2, under 10 62.1/73.6/73.3 becomes 66.4/74.4/74.3; comma c7 6.4/6.8/7.7 becomes 6.0/6.7/7.6; Hong Kong about the same. Highway median at 60 s 22 m becomes 18 m. Smaller than first thought, because scored rows fall at random within the second.

## Exp 27b: carry-forward on full data, navigation (4 Nov). Adopted, subject to IO-VNBD check
Median, total, under 10, 30/60/120 s, before then after. Six-phone 4.9/4.2/4.4, 6.7/6.2/6.6, 67.7/70.3/71.6 becomes 4.3/4.0/4.2, 6.0/5.9/6.6, 69.6/71.2/71.3. Six-phone highway at 60 s 1.3, 1.9, 97.7 becomes 0.9, 1.5, 99.1. Comma car 1 trees 3.6/3.2/2.7, 6.5/6.8/7.8, 77.7/78.6/76.8 becomes 2.9/3.0/2.7, 6.0/6.7/7.7, 79.2/78.8/77.4. Comma no-comma trees 4.1/3.7/2.9, 7.4/7.8/9.7, 75.1/75.8/70.0 becomes 3.4/3.5/3.0, 6.8/7.6/9.4, 76.2/75.8/70.5. STRIDE and RoadSens within noise.

## Exp 28: map trusts speed more when the wheel tracker covers the outage, sample (4 Nov). REJECTED
From AI-IMU and EVC-Mamba: fusion should follow confidence. Speed spread 0.08 narrowed to 0.02 or 0.04 while covered. Better median (comma 2.9/2.8/2.6 to 2.2/2.2/2.4) but worse long outages (120 s total: six-phone 6.2 to 7.3, comma 7.6 to 8.6 at 0.02; 6.7 and 7.8 at 0.04), about flat under 10. Without spread, the filter has less room to fit real distance on the map. Code stays as the LOCK_SD option in test_sixphone_nav.py.

## Exp 27c: carry-forward on IO-VNBD validation (4 Nov). ADOPTED: v16
Same 1076 outages, before then after. 1 Hz total 11.5/10.0/10.1 becomes 11.0/9.6/10.0, under 10 58.7/64.8/64.2 becomes 60.9/66.5/65.4. Sparse total 12.1/11.7/13.0 becomes 11.5/11.3/12.9, under 10 54.7/62.8/59.4 becomes 57.5/62.8/60.6. First change on the 10 Hz dataset in this round of work.

## v16 frozen (4 Nov): v15 + map carry-forward.
## Exp 29: gyro bias from stops, sample (4 Nov). Candidate
From OdoNet and RINS-W: while stopped, the gyro reading is its bias. Replaces the bias from GPS turns when stops give a quiet reading. Total and under 10, 30/60/120 s, carry-forward only then with stops.
Stops from the last 10 min: Hong Kong 15.8/19.3/21.9, 38.6/44.8/46.7 becomes 16.7/16.6/19.1, 38.6/51.7/48.3; comma c7 6.0/6.7/7.6, 76.2/74.2/77.1 becomes 6.2/8.7/13.7, 77.5/70.0/71.7, harmful. Six-phone sample and STRIDE about unchanged. Longer stops (10 s, 30 s) do not help comma. Stops from the last 3 min, at least 10 s: comma 5.9/6.9/8.3, 77.5/74.6/76.2; Hong Kong 15.7/17.5/18.0, 38.6/44.8/46.7. So recency is what matters: gyro bias drifts over minutes. Full test next.

## Exp 29b: gyro bias from stops of at least 10 s in the last 3 min, all data (4 Nov). NOT ADOPTED, option
Total and under 10, 30/60/120 s, v16 then with stops. Six-phone 6.0/5.9/6.6, 69.6/71.2/71.3 becomes 6.0/5.9/6.7, 69.8/71.2/71.4. Comma car 1 trees 6.0/6.7/7.7, 79.2/78.8/77.4 becomes 5.9/6.7/8.0, 79.4/78.8/76.8. Comma no-comma trees 6.8/7.6/9.4 becomes 6.9/7.7/9.5. STRIDE and RoadSens unchanged (no qualifying stops with a calibrated gyro). IO-VNBD 1 Hz total 11.0/9.6/10.0 becomes 10.9/9.8/9.8; sparse 11.5/11.3/12.9 becomes 11.6/11.3/13.0. Hong Kong 15.8/19.3/21.9 becomes 15.7/17.5/18.0, one drive. Neutral at scale. Retest on our own city drives. Code: `engine_v11.install_stop_bias`, off.

## IO-VNBD final, frozen v16, run once (4 Nov)
Same 450 outages per length, phone + map, 30/60/120 s, earlier final then v16. 1 Hz median 6.9/4.3/3.1 becomes 6.4/4.1/3.2, total 9.3/8.1/8.4 becomes 9.2/8.0/8.6, under 10 64.0/75.1/76.0 becomes 66.0/74.4/74.7. Sparse total 9.9/8.6/8.1 becomes 9.7/8.4/8.1, under 10 61.1/73.8/74.0 becomes 62.0/74.2/73.8. Other drivers total 9.8/8.9/9.1 becomes 9.0/8.4/8.9, under 10 68.2/73.1/77.4 becomes 71.3/75.9/77.9. Small gains, mostly short outages. These test drives have now been run three times, so they are no longer untouched.

## 4 Nov: checks prompted by a teammate's comparison (his project: ~/Downloads/main)

Same 4 test drives (A8, T7, Vta29, Vw4), dataset phone GPS, 60 s, different outage starts. His int8 engine + map: median 13.2%, total 18.4% (95% range 8.1-36.9, bootstrap by drive), under 10% 41.7%. v16 FULL+map: 3.3%, 5.6% (4.1-8.2), 83.3%. His 10 test+val drives, total: 32.3% against 6.9%. Our test drives have been run several times, so this is not blind.

**exp27, wrong fixes with normal accuracy (6 validation drives, 90 outages, FULL+map).** 15% of fixes moved 200 m. 60 s total 12.6 to 14.2, median 5.8 to 6.1, p95 208 to 254 m. 120 s total 13.5 to 14.7. A small real cost. A fix-rejection gate is worth testing; not built.

**exp28, compass (same drives, FULL+map).** 60 s total: normal 12.6, none 12.4, simulated steel 10.0. 120 s: 13.5, 13.8, 10.6. Removing the compass costs nothing measurable here. The steel run looks better than normal, but totals rest on a few large errors in 6 drives, so that is not a finding. The steel is a synthetic field offset, not a real tunnel.

**exp29, map corridor three times wider (6 six-phone recordings, paired FULL+map).** Total at 30/60/120 s: 6.1/5.2/6.2 to 6.3/5.4/6.2. 96% of outages unchanged. On this sample, cutting the map around the drive flatters the result very little. Not tested on the other datasets.

## exp30: truth in the practice road features (4 Nov). Harmless, should still be fixed for live use
Practice read road features using the true heading, and the whole true track if any GPS row was 0, which is true of 10 of the 12 six-phone sample recordings. Causal version: GPS course and held GPS position. FULL+map, paired, as built then causal.
Six-phone sample, 30/60/120 s: total 6.11/5.21/6.22 becomes 6.11/5.27/6.22; median 4.58/3.37/4.72 becomes 4.59/3.20/4.34; under 10 66.43/74.42/74.29 unchanged. 60% of outages unchanged, mean change +0.2 m.
IO validation, 1 Hz: total 10.43/9.12/8.58 becomes 10.43/9.20/8.33; under 10 58.43/68.54/65.56 becomes 57.30/67.42/64.44. Phone GPS: identical, since practice is skipped on sparse fixes. Earlier results did not depend on this leak in any visible way.

## exp31, 31b, 31c: gate on GPS fixes (4 Nov). NOT ADOPTED, candidate only
Same test as exp27. v10's trusted_fix lets through 16.7% of moved fixes on dataset phone GPS and 4.7% on simulated 1 Hz: it accepts a fix if any of three recent fixes agrees, and its slack grows with time and speed. It also acts only at the anchor; the filter still sees the fix.
Three variants on validation drives, FULL+map, total at 30/60/120 s:

| GPS, test | No gate | Drop fix, 60 s limit | Replace position, 60 s limit | Drop fix, 15 s limit |
|---|---|---|---|---|
| Phone, clean | 13.21/12.60/13.52 | 11.35/10.98/11.26 | 13.21/12.61/13.42 | 11.26/10.94/10.60 |
| Phone, jumps | 14.57/14.17/14.74 | 15.25/15.01/18.40 | 15.72/16.04/15.85 | 12.98/12.84/15.03 |
| 1 Hz, clean | 10.10/9.09/8.50 | 10.10/9.09/8.50 | 10.10/9.09/8.50 | 10.10/9.09/8.50 |
| 1 Hz, jumps | 9.53/9.16/7.30 | 9.66/9.20/7.88 | 9.51/9.26/7.89 | 9.66/9.20/7.88 |

Six-phone sample, no gate then 15 s drop: clean 6.11/5.21/6.22, the same; jumps 6.63/5.47/6.73 becomes 6.42/5.47/6.52. Replace, jumps: 6.58/5.83/7.45.
The 15 s drop gives most of its clean gain on one drive: M goes from 24.3 to 10.6 at all lengths pooled, S2 10.4 to 9.8, Vw3 11.4 to 11.6, others unchanged. With jumps, M 23.3 to 17.7, Vta30 14.1 to 10.1, Vw16a 15.3 to 11.3, but S2 10.7 to 16.1 and Vw3 11.8 to 18.5. At 120 s phone jumps get worse (median 7.19 to 8.41, p95 638 to 739 m), and 1 Hz jumps get slightly worse. It fails the rule that jumps must improve, so it stays out. It may be worth a fresh look with more validation data, since three variants have now been tried on these drives.

## Estimator unit tests (4 Nov)
`tests/test_v16_*.py`: 102 tests, 3.5 s, no T7. Five deliberate breaks tried on a scratch copy. Three were caught at once. Two showed weak tests, a wheel comb change passed and the road speed limit was caught only by chance, so two tests were strengthened and both breaks are now caught.


## First real rides, 4 Nov: Samsung M34, Phagwara-Jalandhar, 3 usable drives (16.9 min, 9 km), GPS really switched off 13 times
Scripts in `lab/real/`, replay tool in `idr_app/android/.../live/ReplayTool.kt`. Scored at the first fix back. Truth is the same phone's GPS, and every setting below was chosen on these same 13 outages, so these numbers may flatter. A new ride is the real test.
**Scoring bug found:** the app's 75-117% drift compared the estimate with a fix from before GPS was turned off. Not model error. Now scored at GPS return.
**Rejoin bug found:** a test could start right after a real gap, and good_anchor reached back across the gap to an older fix, holding the estimate about 200 m off. The anchor can no longer cross an ended gap, and tests wait for 20 s of steady GPS.
**The road data was sound:** GPS tracks sat on OSM roads throughout. Errors were along the road (speed), or came from strict one-way logic at a divided highway.
**Heading:** gyro about gravity alone tracked real turns (81 against 85 deg; 179 against 178). The model's calibrated heading did not (worst 133 deg at GPS return), because fits to patchy GPS were poor.
Total error / estimated distance on the 13, with median error: as ridden 29.9%, 30 m; plain phone 51.6%, 126 m. One-way change only 29.5%. Restart at 3 s only 27.9%. Both 17.1%, 43 m. + gravity gyro 12.8%, 35 m. Then gravity, no compass, restart at 3, 5 and 7 s: 12.0, 10.4 and 11.8%. Compass always on with restart at 5 s: 26.7%, because of the U-turn (worst heading 163 deg). Gyro-trust rule at 1, 2, 3 and 5 deg/s: 10.4% at each. **Kept: one-way roads passable both ways at weight 0.3, restart at 5 s, gravity gyro, gyro-trust rule at 2 deg/s.**
Speed source forced to normal 9.3% but with a 124 m failure and worse 20-30 s cuts (median 24.8 against 12.9 m); hold 19.2%; relative 11.3%. Self-check kept. Speed itself is unchanged: mean absolute error 5.7 km/h on 29.6 km/h. The remaining errors are mostly speed during acceleration and braking.
Heading error in 32 simulated cuts with real GPS, median: GPS turning 8-15 deg/s, 29.8 to 6.2 deg; over 15 deg/s, 32.0 to 0.5 deg (only 14 s of data in these two bands together).

## exp33: the same heading choices on 42 Android car recordings, exact truth (4 Nov)
Python, phone version, FULL+map, total at 30/60/120 s. As before 7.1/7.6/7.7. Gravity gyro 7.0/7.3/7.7. Gravity with no compass 8.6/8.9/8.3 (Galaxy S10 at 60 s 8.4 to 12.9): rejected as a fixed setting. Gyro-trust at 2 deg/s 7.0/7.6/7.4 (Galaxy S10 8.7). Adopted for the phone. Under 10% at 60 s falls slightly: 64.8 to 64.2.

## One-way change and restart on 6 car recordings, phone code, Mi 11, 72 outages per length (4 Nov)
Total at 30/60 s, truth is phone GPS: off 13.0/15.0, on 12.8/14.8. City improves (60 s 43.8 to 40.8). Highway slightly worse (60 s 5.9 to 6.3), from one outage. Neutral overall, kept for the phone.
The frozen v16 system on the computer is unchanged. These apply to the phone code only for now.


## Second real rides, 4 Nov: app 0.5, same phone, 3 drives (14 min), 8 real GPS losses. FRESH TEST of the settings chosen on the first rides
Nothing was tuned on these. Live on the phone: total 26.0%, median error 95 m. Replay: total 29.2%, plain phone 55.6%, median 95 m against 272 m, better in 7 of 8. Compare the 10.4% from the rides the settings were chosen on: that figure flattered, as expected.
Held up: heading at GPS return, median 2 deg, worst 6 deg, including a U-turn scored at 4.4 m live. Speed is now the main error: mean absolute 7.3 km/h on 29.1, bias +4.7 km/h, in cuts where GPS was really there. Largest: 372 m and 311 m, both where the rider slowed and the model kept its speed (est 51-52 km/h, real 23 km/h at return). A fresh test of speed fixes needs a new ride.
Rider's reports against the data. Delay: the model took over 3.5-3.8 s after the last fix, from a 3 s minimum wait; 0.3-0.6 s behind GPS while GPS is on; expected speed runs 1-2 s behind GPS speed. GPS after returning sits on the road, with accuracy 6-10 m on the first fix and about 2 m within 5 s, so "GPS shows the wrong way" is most likely the app's blue line drawn straight across the gap. Path changing on return: the app moved the orange path onto the first fix.
Bug found: a fix queued at the moment of hiding ended the test after 0 s, and the model then ran about 30 s without road map or speed trees.
App 0.6: takes over at once when Location is switched off (otherwise after 2 s), screen position updates 4 times a second, GPS line broken at gaps, orange path left as drawn with a dotted link to the first fix, queued-fix bug fixed. Display changes were not ridden yet.


## Vehicle speed model from raw vibration, 4 Nov: 7 real rides on one vehicle and phone
The car trees on this vehicle were no better than holding the last speed. Scripts: `lab/real/speed_data.py`, `speed_lab.py`, `speed_lab2.py`, `speed_lab3.py`, `train_vehicle.py`, `vibration.py`.
30 s distance error, each ride tested with a model that never saw it: hold 19.5%, car trees 19.7%, ride-trained 89 features 13.7%, plus 500 Hz vibration 9.4%. Speed MAE 7.2, 8.1, 5.8, 3.9 km/h. Variants all 9.0-9.8%: a plateau, so the simplest was kept (89 features plus 20 vibration bands, 250 small trees, 20 KB). Peak frequencies and gyro bands added nothing; vibration alone 9.8%. Usual-mount rides only: 8.8 to 8.3%. Correcting from earlier GPS in the same ride made it worse (8.8 to 9.1-9.5%): rejected.
Full replay through phone code, each ride with a model trained without it, 26 real GPS losses, scored at first fix back. Car trees: total 19.4%, median 57 m. Vehicle model, no stop detector: 19.9%, 46 m. With stop detector: 17.6%, 46 m. With fallback to car trees when the phone's angle differs by over 25 deg: **13.6%, 34 m; plain phone 64.7%, 165 m**. Better than car trees in 15 of 26; under 10% in 13 of 26 (car 12); worst new loss 12 to 112 m. On the usual mount only: 21.8 to 15.3%. Speed MAE in simulated cuts 6.7 to 3.5 km/h. Median error at 20-30 s 28.6 to 17.1 m. Truth is the same phone's GPS. The other settings were chosen on the first 3 of these rides, and the variant on all 7, so a new ride is the real test.
The rider's "delay": the 0.6 log shows takeover in 1-2 s and 0.4 s behind GPS, so what remained was likely on screen. 0.7 lightens the screen: fewer trail points, no slow camera moves, road map read before the ride. Not yet measured on a ride.
App 0.7 ships this model trained on the 6 usual-mount rides. Car mode and the computer system are unchanged.


## Forward acceleration and speed-itself blend, 4 Nov: `lab/real/speed_lab4.py`, no new ride
Forward axis from GPS speed changes on the usual mount: correlation 0.925 with GPS acceleration. Each usual-mount ride tested with models that never saw it, 15/30 s distance error, speed MAE, MAE in hard acceleration or braking. Base 7.7/8.3, 3.7, 4.6 km/h. Forward acceleration 6.2/7.8, 3.0, 3.7. Absolute 30% 8.1/8.4; 50% 8.7/9.0. Vehicle stop classifier 7.6/8.3, no gain: rejected. 5 averaged 7.7/8.4. Forward + 5 averaged 6.2/7.7, 2.9. **Forward + absolute 30% + 5 averaged 6.3/7.0, 2.8, 3.5: adopted.** Model 135 KB.
Full replay through phone code, 26 real GPS losses: 0.7 model 13.6%, 34 m; **this 11.9%, 26 m, under 10% in 14 of 26**; plain phone 66%, 165 m. Speed MAE in simulated cuts 2.9 km/h. Not better on every loss (for example 18 to 59 m and 18 to 60 m on two U-turn stretches). The ride-by-ride spread is wide: on one ride the 30 s error in the lab was 22.9%, against 21.0 before.
Map speed spread 0.05, 0.08, 0.12, 0.16: 13.4, 11.9, 11.3, 11.5% with median 33, 26, 34, 33 m. Noise: left at 0.08.
All of this was tuned on the same 7 rides, one vehicle and one phone position, although each model was tested on rides it never saw. Earlier replay figures have run below fresh rides (10.4 against 26%).
App 0.8: AutoCutPlan (from minute 1, only moving on steady GPS, 30/60/90/120 s, 45 s gaps, countdown, beep, true GPS distance for cuts), map full screen with floating panel, zoom and recenter. Bug caught by tests before release: with the vehicle model off, every outage crashed the model.


## Small CNN as one vote, and other checks, 4 Nov
`lab/real/speed_cnn_lab.py`: 3 convolutions on a spectrogram of the last 8 s (2 signals, 64 frequency bins), usual-mount rides, each tested with models that never saw it. 15/30 s distance error, 30 s speed MAE: CNN alone 10.1/10.3%, 4.2 km/h. Trees + acceleration + absolute 5.6/6.4%, 2.7. Trees + acceleration + CNN 30% 5.1/5.8%, 2.4. All three (0.6/0.2/0.2) 5.0/5.6%, 2.3: adopted. The CNN alone loses to the trees, again; it helps as a vote. One training seed, so the size of the gain is uncertain.
Full replay through phone code, 26 real GPS losses: before 11.9%, 26 m, under 10% 14 of 26, speed MAE 2.9 km/h. **With the CNN 10.9%, 27 m, 14 of 26, 2.6 km/h.** Better in 13, worse in 5, by more than 1 m. Plain phone 66%, 165 m. The Kotlin CNN matches PyTorch within 2e-6 m/s.
Rejected as no real change: vehicle-model trust 1.0 and 2.5 m/s (11.8, 11.9%), outage acceleration 1.0 and 3.5 (12.0, 11.9%).
Stress test: a 131-minute car drive at 425 Hz with the vehicle model forced on and GPS cuts at 25, 67 and 120 minutes, past the 21-minute history wrap: no crash and no empty positions. It tests robustness only, as this model does not apply to that car.
App 0.9 also keeps the trail when switching tabs, and thins long trails for drawing. Not yet ridden.


## Final drive, 4 Nov: app 0.9 live, 3 new rides, one vehicle, Samsung M34
Zips `drive-2026-11-04--19-18-55`, `19-29-57`, `19-31-25`. Nothing tuned on them. `vehicle.bin` in the source tree has the same checksum as in the ridden APK. Rider reports jams, slow traffic, narrow streets, U-turns, sharp turns; the logs confirm low speeds and turns, not street width. 11 automatic cuts, 2 real GPS losses. Two cuts were ended early by stopping the recording. Scripts `lab/real/final_score.py` (the app's own rule from ResultsImage.kt; matches the Results.png images) and `final_compare.py`. Results in `out/final_drive/`.
**Live, 13 losses: total 12.0%, median 29 m, under 10% in 6 of 12, worst 133 m. Plain phone 51.0%, 92 m. Better in 11 of 13.** By ride: 19:18 9.1% (plain 69.1), 19:31 14.7% (plain 17.3, better 3 of 5), 19:29 37.8%, 56 m on 148 m, wrong road at a fork. Speed error in hidden seconds 3.8 km/h, bias -0.8. By GPS speed: under 15, 3.4; 15-30, 3.3; 30-45, 2.7; 45-60, 14.7 low; 60-90, 21.3 low (31 of 673 s above 45).
**Same stretches, replay, 12 of the 13 (last row still hidden, GPS interpolated at that second), total, median, under 10:** first-ride settings with car trees 17.8%, 59 m, 3/12. Current settings with car trees 17.0%, 53 m, 3/12. App 0.9 as ridden 11.0%, 29 m, 6/12. Speed error car trees 7.76, 0.9 3.97 km/h. Heading at the end of the cut, 0.9, median 4.5, worst 20 deg. The settings changes add little here; the speed model does the work. A first version of this comparison scored 5 m on one loss because a returned fix leaked into the last row; fixed by stopping one second before the cut ends.
**Live totals with the same rule, different roads:** 0.3 15.3% (11 losses, 33 m, worst 541 m, mean 33 km/h); 0.5 25.9% (8, 92 m, 346 m, 31 km/h); 0.6 19.9% (7, 66 m, 170 m, 29 km/h); 0.9 12.0% (13, 29 m, 133 m, 23 km/h). The 29.9% in the first-rides entry above came from a replay of those settings over 13 outages; the phone's own 0.3 log gives 15.3% on 11. The difference was not traced.
**Brief's limits, from cuts with GPS logged:** at 50 m driven, 10 cuts, median 6.4 m, 4 under 5 m, worst 24 m (truth is GPS, itself a few metres). At 1 km, 1 cut, 128 m, mean 34 km/h.
**Real phone:** engine busy 2.3-2.9% of the time, about 500 Hz, no samples dropped, worst single step 0.83-1.06 s, cause not checked.
**Retrain with the final rides, not adopted:** each final ride tested with a model that never saw it, trained on the other rides. One seed. Total 11.0 to 15.4%, median 29 to 33 m, under 10 still 6/12, one loss 67 to 268 m. Speed error 3.97 to 3.93 km/h, above 45 km/h still 15 low. App stays 0.9. The likely cause above 45 km/h is too little fast riding in training (untested).


## Was the GPS wrong? Final-drive scoring check, 5 Nov
The rider felt GPS was sometimes wrong while the estimate tracked correctly. Scripts `lab/real/final_gps_check.py`, `all_rides_gps_check.py`. Across 39 scored losses on all 11 recordings, 1 scoring fix had accuracy worse than 10 m (15.5 m), and that loss was 4 m off. Final rides: scoring fixes 1.5-2.5 m, 9.5 m on the fix after the real 56 s loss; no jumps over 10 m; GPS within about 3 m of a road in each stretch; GPS path and integrated GPS speed agree (for example 1123 and 1117 m in the 133 m miss, model 920 m); gyro turn and GPS turn agree (87 and 87 deg; -328 and -344 deg). Subtracting the full reported accuracy from every loss moves 12.0% to 11.3%. First rides have a few fixes about 40 m from a mapped road and accuracy up to 20 m, which do not change the scores. **GPS error does not explain the misses, so we do not claim under 10% overall.**
Honest figures under 10%: losses of about 60 s, the length used for the other datasets, 6.3% (35, 29, 12 m; 3 of 3; plain phone 75.0%; only 3 losses). Best ride 9.1%. By length: about 30 s 15.0% (4, including the fork), 90 s 12.3% (2), 120 s 14.7% (2). All 13: 12.0%.


## exp34: random forest against boosted trees (5-6 Nov), `lab/exp34_random_forest.py`, `lab/real/rf_rides.py`
Speed model alone, the anchored model, same 180 inputs, trained on IO-VNBD training drives + six-phone features (426,006 rows), scored on IO-VNBD validation drives: distance error from a known speed over 30/60/120 s.
Boosted trees 14.99/16.10/15.30%, speed error 8.97 km/h, 1.1 MB, 12,200 nodes. Forests, 100 trees: leaf 5 features 0.33 14.45/16.26/16.59 (383 MB); leaf 5 all features 14.58/15.89/15.83 (383 MB); leaf 20 0.33 14.87/16.65/16.93 (93 MB); leaf 20 all 14.89/16.27/15.98 (93 MB); leaf 50 0.33 15.15/17.24/17.47 (37 MB); leaf 50 all 15.26/16.68/16.47 (37 MB); 300 trees leaf 20 0.33 14.79/16.68/16.98 (279 MB, 3.1 h to fit). Forests tie at 30 s and lose at 120 s, at 35-350 times the size and more node visits per prediction.
Our rides, ride speed model (89 features + 500 Hz bands, no forward push or CNN), each ride tested with models that never saw it: boosted 10.0/11.1% at 30/60 s, forest leaf 20 12.5/14.5%, leaf 5 12.1/14.1%; boosted better on 8 of 9 rides (forest better only on 14-13-27). 0.7 MB against 8-34 MB.
**Verdict: random forest not adopted.** Full-system test not run, because the speed test showed no gain and the models do not fit a phone.

## exp35: learner comparison, same protocol as exp34 (6 Nov), `lab/exp35_algorithms.py`
Distance error 30/60/120 s, speed error km/h, fit s, size MB, ms per single-row call:
hgb (ours) 14.99/16.10/15.30, 8.97, 11 s, 1.08 MB, 2.71 ms. hgb 600 lr .04 14.66/15.90/14.87, 8.86, 2.5 MB, 8.26 ms. LightGBM 14.52/15.82/14.93, 8.91, 0.62 MB, 0.17 ms. LightGBM 600 bagged 14.36/15.59/14.65, 8.77, 1.84 MB, 0.17 ms. LightGBM dart 15.47/16.96/16.79. XGBoost 14.44/15.95/15.06, 8.87, 0.99 MB, 0.11 ms. XGBoost 600 bagged 14.54/15.86/14.93. CatBoost 14.93/16.08/15.08. ExtraTrees 16.13/18.85/19.47, 90 MB. Ridge 20.20/24.60/24.54, 12.06 km/h.
All boosting libraries are within about 0.6 points; forests and the linear model are clearly worse. Speed alone; full-system check in exp36.
Added: sklearn MLP 256-128 (standardised, early stopping) 15.12/15.94/15.56, speed 9.63 km/h, 1.6 MB, 0.18 ms. On the anchored problem a small MLP is close to the trees (slightly better at 60 s, worse at 30 and 120 s and in speed error). Earlier deep results (GRU, raw CNN) were on other set-ups; this is the same-protocol figure.

## exp37: is the speed sigma honest? (6 Nov), `lab/exp37_calibration.py`, exp36 baseline trees
IO-VNBD validation, 360 anchored windows of 120 s, 43,200 seconds. Coverage of the per-second sigma: 1 sigma 67.1% (ideal 68.3), 2 sigma 91.6% (95.4), RMS z 1.14: slightly overconfident, about right on average. By seconds since the anchor: sigma 2.14/2.84/3.30/3.57 m/s against RMS error 2.53/3.48/3.82/3.90 at 1-9/10-29/30-59/60-120 s.
**But sigma carries no information about the case:** it depends only on seconds since the anchor, so r(sigma, |error|) is 0.12 and every drive gets the same mean sigma (3.28 m/s) while drive RMS error ranges 3.20-4.16. Idea taken from learned-covariance work (AirIO, EVC-Mamba, Neural Augmented KF): an input-dependent sigma (exp36 kind hsig).

## New dataset: GSDC 2023 (6 Nov), `gsdc_drives.py`, `gsdc_vert.py`
Google Smartphone Decimeter Challenge 2023 training traces, pre-processed copy by T. Suzuki (ION GNSS+ 2024), taroz.net/data/dataset_2023.zip, 2.76 GB. 41 traces, 31 routes, about 19 h, California (Mountain View, San Jose, Los Angeles, I-280), 15 phone models (Pixel 4/4XL/5/6 Pro/7 Pro, Mi 8, Samsung A205U/A217M/A325F/A325G/A505G/G988B/S908B), IMU 50-200 Hz. Truth: NovAtel SPAN RTK/INS at 1 Hz, independent of the phone. Phone fix before an outage: the phone's own WLS solution (median error 2.7-9.8 m per trace); speed and course from truth with 0.2 m/s and 3 deg noise, as the logs carry no Android Location speed. Maps from Geofabrik norcal and socal. Not used for any training or tuning: a test set for new phones.
**GSDC 2023, frozen v16, run once (6 Nov), `lab/gsdc_v16.sh`, trees_final.pkl (no GSDC in training), same flags as STRIDE/RoadSens:** 611/615/615 outages at 30/60/120 s. FULL+map median 5.3/4.5/4.7%, total 9.0/8.7/9.0%, under 10% 65.0/65.2/66.3%, p90 36.2/33.6/33.0%. No map (FULL): total 11.1/12.7/15.1. Gyro + held speed: 17.6/25.1/32.4. Last GPS 33.2/45.7/61.6. At 60 s by road: highway median 3.7, total 8.2, under 10 71.3%; street 10.7, 11.8, 49.1%. **New phones, independent SPAN truth: under 10% total at every length, in line with IO-VNBD (8.2%).** Note: California, as comma is in training (I-280 overlaps one GSDC route), so this tests new phones and routes more than a new country.

## exp38: self-learning during a ride, GPS as the teacher (6 Nov), `lab/real/self_learning.py`
Ride speed model (89 features + 500 Hz bands), each ride's base model trained without it. At each anchor (after 2 min of the ride) a small residual booster (40 trees, 7 leaves) is fitted only on that ride's earlier GPS, added with shrinkage alpha; "guard" uses it only if it improved the most recent 20% of those earlier pairs. Distance error 30/60 s, 125/97 windows:
base 10.28/11.69; alpha 0.3 10.16/11.59 (guard 10.24/11.56); 0.6 10.32/11.76 (guard 10.37/11.55); 1.0 11.25/12.28 (guard 10.76/11.67). **No real gain overall.**
Exception: ride 14-13-27, the one with a different phone angle (gravity [0.38, 6.05, 7.41] against the usual [0, 9.3, 2.97]): 58.0 to 6.2% (alpha 0.6, guard). Self-learning repairs a model facing a shift, and does little otherwise. One ride, so not established. Needs rides with other mounts or phones. Rebuilt ride data permanently in `out/rides` and `out/rides_speed_data.pkl` (the scratch copy was lost).

## Results matrix of frozen v16 (6 Nov), `lab/results_matrix.py` -> `lab/out/results_matrix.csv`
From saved files, FULL+map, 95% interval of the total bootstrapped by recording. 60 s: IO-VNBD phone GPS 4.3/8.2 (6.5-10.1)/75.3, p95 250 m; 1 Hz 4.0/7.8 (6.0-9.7)/76.7; six-phone 4.0/5.9 (3.6-9.3)/71.2, highway 0.9/1.5 (1.2-1.9)/99.1; comma no comma 3.5/7.6 (6.4-8.9)/75.8, p95 488 m; GSDC 4.5/8.7 (6.6-11.1)/65.2, p95 421 m; Hong Kong 15.8/19.3/44.8 (one recording); STRIDE 11.6/20.4 (9.6-30.0)/42.5; RoadSens 18.5/24.4 (10.9-49.5)/38.3. The v16 RoadSens figure is 24.4; the 24.3 put in the presentation on 5 Nov was v15, now corrected. Medians are small; a few large failures (p95 hundreds of metres) carry the totals, so the tail is the target.

## exp36: full-system variants, IO-VNBD validation, paired by outage (6 Nov), `lab/exp36_variants.py`, `lab/paired.py`
All share exp34's training recipe (IO training drives + six-phone features); 1,078 paired outages (2 GPS modes x 30/60/120 s), change in total with 95% interval bootstrapped by drive.
LightGBM 600 bagged -0.08 (-1.06 to +1.21). 5-seed average -0.42 (-0.84 to +0.05); + epistemic spread -0.15. Learned input-dependent sigma (hsig) +0.13. Speed sigma x0.25 -0.64, x0.35 -0.72 (-1.46 to -0.09), x0.5 -0.59 (-1.04 to -0.14), x0.7 -0.29, x2 +1.10 (+0.32 to +1.93). 5-seed x0.5 -0.74; hsig x0.5 -0.91 (-1.43 to -0.36), p95 351 to 285 m; LightGBM x0.5 +0.08.
hsig calibration (exp37 on hsig): r(sigma,|err|) 0.12 -> 0.25, coverage 1/2 sigma 73.0/95.3%, RMS z 0.97, drive-level r 0.61.
**Confirmation on development data never used to choose (comma chunks 3-4, exp36 trees have no comma):** sigma x0.5 c3 -0.21, c4 +0.24; hsig x0.5 c3 +0.16, c4 +0.50; 5-seed c3 +0.26, c4 +0.15. **None generalises: all rejected.** The IO-VNBD gain was specific to that data. Rule from now on: adopt only if IO validation improves and development sets of other datasets do not get worse.

## exp39: what fails in the worst outages? (6 Nov), `lab/exp39_diag.py`, comma chunks 3-4 development
With the car's real speed and the map, totals fall 8.8 -> 2.3% (c3) and 9.0 -> 4.7% (c4); in the worst 5% at 60 s, ours ~730 m against 28 m with real speed (7 of 11 fixed below 50 m in c3). Logged per second: the anchor speed is right (GPS speed at the last fix within 1 m/s of truth); stop detector fired 0-2 s; the trees miss hard speed changes (e.g. stay at ~16 m/s while the car goes 16 -> 27 m/s, or hold 19-27 while it brakes to 12). The wheel tracker was calibrated in 6 of 8 of these and still followed the trees.

## exp40: forward acceleration as tree inputs, IMU-only axis (6 Nov), `lab/exp40_forward.py`, speed only
Forward axis from yaw-rate x horizontal acceleration correlation (left), forward = left x up; leaky sum (tau 60 s, 120 s slow mean removed) and 5 s mean as inputs. Axis quality: corr with true dv/dt +0.47 to +0.63 on comma and six-phone (as good as the best fixed axis fitted to truth), but negative on IO-VNBD (-0.27 to -0.55): the sign follows the phone's gyro convention. With the sign fixed from GPS in the first 10 min: IO validation 15.76/16.46/14.52 -> 15.32/16.36/14.63; comma dev 10.66/12.39/14.40 -> 10.62/12.25/14.00; hard changes up to -1.1. Small, consistent; not taken into the full system (a candidate only).

## exp41-42: wheel tracker trust in the trees (6 Nov), `lab/exp41_tracker.py`, `lab/exp42_adaptive_tyre.py`
Speed only, comma dev, starts >= 15 m/s with a calibrated ratio, 250 windows: trees alone 10.76/11.21/11.40; tracker as frozen 4.38/5.06/6.06; SIGMA_TREE 8 3.72/3.71/4.55 (hard changes 23.7 -> 15.0 at 60 s); 12 3.85/4.14/5.02; 20 4.67/5.16/6.77; BETA 5 or SIGMA_STEP 0.5/2 add nothing reliable. Background window 60/1200 s no gain.
Full system, development: SIGMA_TREE 8 comma c3 -1.40 (-3.67 to +0.09), c4 +0.01, **six-phone sample +1.01 (worse)**. Per-outage choice of 4 or 8 by practice on the last 10 min of GPS: c3 -1.28, c4 +0.36, six-phone +0.84. **Rejected:** the right trust depends on car and phone, and practice on recent GPS does not pick it reliably.

## exp43: robust loss for the anchored trees, from DVSE (6 Nov), `lab/exp43_loss.py`, speed only
Distance error 30/60/120 s. IO-VNBD validation: squared (ours) 15.76/16.46/14.52; absolute 15.66/17.40/16.53; LightGBM Huber 1 16.89/19.81/20.00; Huber 2 15.97/17.77/17.38; LightGBM squared 15.48/16.28/14.54. Comma dev: squared 10.66/12.39/14.40; absolute 9.62/11.59/13.74; Huber 1 7.99/10.24/13.00; Huber 2 8.98/10.92/13.18; LightGBM squared 11.22/12.92/14.79. Robust losses help comma and hurt IO-VNBD: opposite directions, rejected.
GSDC street traces available for training: 11 (about 5.5 h), not 15 as said earlier.

## exp44: GSDC street traces in training, for slow city driving (6 Nov), `train_more_data_gsdc.py`, `lab/exp44_city.sh`
Trees: the trees_final recipe (IO training drives + six-phone + comma 1-9) + the 11 GSDC street traces (about 5.5 h; 79.2 h extra in all) -> out/trees_final_gsdcstreet.pkl. Same flags and outages as the v16 runs, paired.
Change in total (all lengths; 60 s total before -> after): STRIDE -1.17 (-2.25 to -0.63), 20.38 -> 19.45; RoadSens -1.56 (-3.42 to +0.02), 24.44 -> 23.68, median -5.5; Hong Kong +2.80 (one recording), 19.33 -> 20.68; GSDC highway (not in training) -0.03 at 60 s, +0.09 all; IO-VNBD validation -0.04 all, +0.46 at 60 s (+0.05 to +1.12).
Pooled city sets 18.59 -> 17.72; mean of the three sets 18.89 -> 18.91. **Not adopted:** small and uneven, and the city sets are test sets, so choosing on them would not be clean. More generic street data is not the fix for slow driving.
By contrast, a speed model trained on the one vehicle's own rides cut the same final-drive stretches from 17.0% (car trees) to 11.0% at about 23 km/h (see the final-drive entry): at low speed, per-vehicle calibration matters far more than more data from other cars.

## exp45: physics-propagated speed, 1-D Kalman of forward acceleration + trees (6 Nov), `lab/exp45_physics_speed.py`, speed only
Forward acceleration (IMU-only axis) scaled per vehicle by a fit k*a+c to GPS speed changes over the 300 s before the outage. 30/60/120 s distance error. IO validation: trees 20.25/18.38/19.58; physics alone 33.96/37.32/46.49; fusion sd 2/3/5 22.0/19.2/19.6, 23.1/19.8/19.8, 25.3/21.2/20.3 (worse). Comma dev: trees 10.79/11.63/14.47; physics alone 10.17/13.77/23.30; fusion sd 5 9.29/10.96/14.62, **but hard changes worse** (21.9 -> 26.7 at 30 s). **Rejected:** phone forward acceleration is too inaccurate to integrate, even with a per-vehicle fit.

## exp46: wheel-trust gated by calibration strength (6 Nov), `lab/exp46_gated_tyre.py`, not run in full
Calibration z quartiles: comma c3 3.4/5.5/5.9 (90th 6.4, few calibrations); six-phone sample 3.6/6.1/9.5 (90th 12.1). Six-phone has the stronger wheel lines yet SIGMA_TREE 8 hurt there (exp41), so z cannot separate the cases. Dropped before the full run.

## exp47: calibration to a known vehicle, six-phone half split (6 Nov), `lab/exp47_vehicle.sh`, train_more_data_gsdc.py LEAVE_RECS
Trees trained with the car's other recordings (half A or half B of both cars, all phones of the test half kept out) against v16 trees with the car left out, same outages, 2,263 paired: total 6.26 -> 6.30 (+0.04, -0.32 to +0.49); 60 s 5.91 -> 5.84; urban 60 s 11.24 -> 10.84 (-0.40, -1.01 to +0.12); expressway 8.98 -> 9.47. **No gain:** six-phone runs already learn the car from its own GPS and high-rate vibration in the drive (own-car learning), so the car's other drives add nothing. Per-vehicle calibration helped where the vehicle was unlike training and own-car learning was absent: our rides 17.0 -> 11.0 (same stretches), comma car-1 trees 7.8 -> 6.8 at 60 s.

## exp48: up-weighting training pairs with large speed changes (6 Nov), `lab/exp48_weights.py`, speed only
Weight 1 + alpha |dv|/5. IO validation all 30/60/120: alpha 0 15.65/16.08/14.65, 1 16.38/16.06/14.59, 4 18.06/17.14/15.65; hard changes 20.57/18.73/14.32 -> (alpha 1) 19.23/17.49/13.19. Comma dev: alpha 0 11.18/12.84/14.66, 1 12.76/14.24/15.64, 4 14.95/16.24/17.21; hard changes no better. **Rejected:** helps IO hard cases a little and costs everything else.

## Summary of 6 Nov (exp34-48)
16 ideas tested on validation and development data; none improves the full system on more than one dataset, so v16 stays frozen. Robust findings for the paper: (1) speed on an unseen vehicle is the bottleneck (real speed + map: 8.8 -> 2.3% on comma dev); (2) boosting libraries are equivalent, forests and linear worse, a small MLP close; (3) the speed sigma is calibrated on average but not informative per case; (4) per-vehicle learning (own-car from high-rate vibration in v16, or a model from the vehicle's own rides) is what helps on vehicles unlike training; (5) GSDC 2023 confirms generalisation to 15 new phones (8.7% total at 60 s).

## exp49: navigation mode, planned route = road driven (6 Nov), `lab/exp36_nav.py` EXP_ROUTE=1 (route_prior.py, bonus 10)
Development, paired: comma c3 +0.06 all (+0.20 at 60 s); c4 -0.52 all (-0.45 at 60 s, -0.91 to -0.07); six-phone sample +0.16 (+0.01 to +0.31). No reliable gain on these sets (wrong roads are rare there; speed dominates). Earlier IO validation gain (120 s 7.8 -> 7.0 at 1 Hz) does not carry. Not adopted. GSDC 2023 training traces contain no real WLS gaps over 5 s, so no real-tunnel test is possible with this copy.

## Frozen v16 in the measures other works use (6 Nov), 60 s, FULL+map
Median / total / under 10% / median metres; highway-speed outages (>= 900 m in 60 s): median error per km and share under 100 m per km.
IO-VNBD phone 4.3/8.2/75.3/35 m; fast n=148: 41 m/km, 82.4%. Six-phone 4.0/5.9/71.2/31 m; fast n=393: 14 m/km, 93.6%. Comma 3.5/7.6/75.8/54 m; fast n=916: 29 m/km, 83.2%. GSDC 4.5/8.7/65.2/53 m; fast n=412: 31 m/km, 79.4%. Hong Kong 15.8/19.3/44.8/20 m. STRIDE 11.6/20.4/42.5/37 m (fast n=13: 130 m/km). RoadSens 18.5/24.4/38.3/54 m.

## exp50: a share of map guesses with a wide speed factor, so bends can fix large speed errors (6 Nov), EXP_K_MIX
Idea from curvature/route-shape matching (route-constrained fusion, arXiv 2606.19687; curvature-integral matching). Share 0.2 at sd 0.3 / share 0.3 at sd 0.25, paired totals: IO validation +0.71 / +0.02; comma c3 -1.01 / -0.83; c4 +1.42 (+0.23 to +2.61) / +0.60; six-phone sample +0.23 / +0.77 (+0.44 to +1.18). **Rejected:** wide guesses also lock onto wrong speeds where the road shape is ambiguous.

## exp51: learned map-trust judge (6 Nov), `lab/exp51_selector.py`, `lab/exp51_judge.py`, `lab/exp51_cross.py`
At the end of each outage, choose the map or the no-map estimate with a classifier on live evidence (gap between the two estimates and relative to distance, map heading fit last 10 s/min/mean, particle spread end/max/relative, map restarts, heading turned, length). Evidence recorded on comma chunks 2-5 (exp36 trees, no comma in training) and the six-phone sample; 2,884 outage rows.
Leave-one-set-out: always-map 8.49% mean over held-out sets -> judge 8.06% (perfect choice 7.01); c2 6.19 -> 5.94, c3 10.47 -> 10.35, c4 9.74 -> 8.95, c5 10.15 -> 9.15, six 5.88 -> 5.89.
**Cross-dataset (trained on comma + six, tested on IO-VNBD validation): 10.75 -> 13.69 (+2.93, +1.46 to +4.35)**; it switched 16% of outages to no-map, which is far worse on IO-VNBD (21.9%). Thresholds 0.6/0.7: 12.48/11.53. **Rejected:** the evidence that the map is wrong does not transfer between datasets (the comma chunks share a car and road, which flattered the first test).

## exp52: recent-trend inputs and vibration-level augmentation (6 Nov), `lab/exp52_trend_aug.py`, speed only
trend = F[t]-F[t-3] and F[t]-F[t-10] added (after DVSE's 10 s sequences); aug = each training drive copied twice with accelerometer magnitudes x g (0.6-1.6), gyro x h (0.8-1.25), log band powers +2 log g (after DVSE's augmentation, its largest ablation effect). Distance error 30/60/120 s:
IO validation: base 15.76/16.46/14.52; trend 15.06/15.89/14.22; aug 14.93/16.20/15.44; both 14.76/15.58/15.12. Comma dev: base 10.66/12.39/14.40; trend 11.32/12.86/14.58; aug 9.92/11.87/14.12; both 10.17/12.08/14.35. Trend helps IO and hurts comma (rejected); aug helps both at 30-60 s.

## exp53: dataset experts (after MosaicIMU), `lab/exp53_experts.py`, speed only
Comma dev (unseen by both experts) 30/60/120: pooled 10.66/12.39/14.40; IO expert 25.65/26.49/28.21; six expert 11.46/13.16/15.06; average 18.16/19.32/21.00; routed by feature distance 13.95/15.46/17.23. IO validation: pooled 15.76/16.46/14.52; IO expert 15.08/15.07/12.84; routed 14.93/15.17/12.86. **Rejected:** pooled training generalises best to an unseen car; experts only win in their own domain.

## exp54: augmentation in the full system (6 Nov), exp36 kind "aug" (673,527 rows), `lab/exp54_six.sh`
Paired totals, all lengths: IO validation 10.75 -> 10.45 (-0.30, -1.02 to +0.39), p95 351 -> 294 m; comma c3 10.47 -> 10.26 (-0.22); c4 9.74 -> 9.61 (-0.14). Pooled over the three: 10.30 -> 10.09 (-0.21, -0.59 to +0.14); 48.5% of 33 drives better. Same direction everywhere but within noise. Six-phone check (trees without the car, augmented) running.

## exp55: IO-VNBD validation with the car's real speed (6 Nov), exp36 hgb with EXP_KEEP adding "8 vehicle speed+map"
Totals: last GPS 65.34, gyro 33.59, FULL 21.89, FULL+map 10.75, **real speed + map 3.30**. Worst 5% at 60 s: ours median 303 m, real speed 6 m, 17 of 18 fixed below 50 m; at 120 s 657 -> 54 m, 9 of 18. Per drive (ours, real speed): M 8.8/4.2, S2 10.3/2.9, Vta30 12.9/5.5, Vw16a 13.4/2.2, Vw3 8.3/3.3, Y1 10.6/2.7. Speed is the cause of nearly all large errors in IO-VNBD too, as in comma (exp39).

## exp56: wheel tracker below 15 m/s (6 Nov), EXP_TYRE_GATE
Paired totals, all lengths: gate 12 m/s comma c3 +0.11, c4 +0.00, six-phone +0.30; gate 10 m/s c3 +0.32, c4 +0.04, six +0.03. **Rejected:** the wheel line is too weak at low speed.
**exp54 six-phone check:** trees without each car, augmented, against the same recipe without augmentation, nav_sample: total 5.88 -> 6.16 (+0.29, -0.24 to +1.25); 30 s +0.36, 60 s +0.02, 120 s +0.43. **Augmentation rejected:** worse on the six-phone sample, within noise elsewhere.

## Running summary (6 Nov evening): 26 ideas, none adopted
Every candidate that helped on one dataset was neutral or worse on another. With the car's real speed, IO-VNBD validation goes 10.75 -> 3.30% and comma 8.8 -> 2.3%: the remaining error is speed on unseen vehicles, and no phone-only learner, loss, augmentation, physics integration, wheel-tracker setting or map trick tried here fixes it across datasets. v16 stays frozen.

## exp57: Multi-Anchor Consensus and Gated Analog Speed Matching, speed only (6 Nov), `lab/exp57_multianchor.py`
Fair unseen-vehicle test: trees trained on IO-VNBD training drives only; tested on IO validation, comma c3-c4 and the six-phone sample. Distance error 30/60/120 s.
Multi-Anchor Consensus (many past GPS anchors, long-horizon model, similarity weights): fails (comma 21.85/24.75/25.75 -> 38-47; six 19.33/20.94/22.10 -> 39-41). A long-horizon change is as hard as absolute speed across vehicles (single anchor with the long model: comma 30.8, six 30.8).
Analog matching (GPS speed of the past moments whose standardised features look most like now, tau 0.05): IO 18.79/19.94/18.88; comma 28.28/35.42/39.34 (bad); six 9.62/8.90/8.58 (hold last speed 11.09/15.26/16.52; 9-min mean 16.77/15.77/14.14).
**Gated analog** (blend weight 0.6 exp(-spread/1 m/s), spread = how much the matched moments disagree): IO 16.31/17.42/17.34 -> 15.82/17.04/16.58; comma 21.85/24.75/25.75 -> 20.84/23.96/25.46; six 19.33/20.94/22.10 -> 15.68/16.95/17.27. Better on all three sets at all lengths, against IO-only trees.

## exp58: Gated Analog Speed Matching in the full system (6 Nov), `lab/exp58_analog.py` (after practice outages), `lab/exp58_full.sh`
Paired totals, all lengths (60 s): s0 1 m/s: IO validation +0.02 (-0.28); comma c3 -0.20 (-0.29); c4 -0.31 (+0.06); six-phone sample +0.09 (+0.24, +0.07 to +0.55). s0 2: IO +0.95 (+0.19 to +1.67), c3 -0.49, c4 +0.37, six +0.15. **Not adopted:** next to pooled training, practice outages and own-car learning, which already calibrate to the vehicle, the analog adds nothing reliable. The speed-only gain was against a weaker, IO-only model.

## exp59-61: Gated Analog Speed Matching, variants and confirmation (6 Nov), where own-car learning is absent
exp59 (IO validation / comma c3 / c4, change in total): vibration-only features +0.26 / -0.08 / +0.49; vibration-only 900 s -0.09 / -0.23 / +0.39; vibration-only w_max 0.8 +0.01 / +0.06 / +0.89; vibration-only s0 0.5 -0.27 / +0.13 / +0.22; **all features, 900 s memory -0.23 / -0.28 / -0.39 (-0.65 to -0.12)**; pooled over the three -0.31 (-0.51 to -0.11), 67% of 33 drives better.
exp60: 1500 s and 1800 s memory: pooled -0.32 (-0.53 to -0.13): a plateau from 900 s; 900 s kept (cheaper).
exp61, fresh chunks never used to choose (comma c2, c5): c2 6.19 -> 6.10 (-0.09), c5 10.15 -> 10.06 (-0.09); pooled -0.09 (-0.34 to +0.19), 69% of 29 drives better; medians lower in both.
**All five development sets pooled (IO validation, comma c2-c5): 9.18 -> 8.97 (-0.21, -0.37 to -0.03), 68% of 62 drives better; under 10% up in all five; p95 down in four of five.** Off where own-car learning is active (six-phone sample: +0.09, exp58).
**Adopted as v17 = v16 + Gated Analog Speed Matching (tau 0.05, s0 1 m/s, w_max 0.6, 900 s memory, step 5 s), off when own-car learning runs.** One-time test runs started: `lab/v17_tests.sh` (GSDC, Hong Kong, STRIDE, RoadSens, comma c6-c10 no-comma trees) and `run_final_v17.py` (IO-VNBD test drives, out/final_v17).

## v17 TEST RESULTS, run once (6 Nov), `lab/v17_tests.sh`; v17 chosen on development data only
Same flags, trees and outages as v16; paired with the v16 files. Change in total, all lengths (60 s total v16 -> v17):
**Hong Kong -1.95 (19.33 -> 15.39 at 60 s; median -7.88); STRIDE -1.07 (-2.48 to -0.46) (20.38 -> 18.99; median -2.51); RoadSens -2.95 (-5.08 to -0.71) (24.44 -> 22.54; median -4.84).**
GSDC +0.07 (-0.15 to +0.30) (8.66 -> 8.63 at 60 s). Comma c6-c10, no comma in training: pooled +0.16 (-0.05 to +0.37); c6 -0.12, c7 +0.02, c8 +0.29, c9 +0.07, c10 +0.40.
**Gated Analog Speed Matching fixes much of the slow-city weakness and is neutral on highways.** IO-VNBD test drives (run_final_v17.py) still running. Six-phone unchanged by design (analog off with own-car learning).

## Our rides as a city development set (6 Nov), `rides_drives.py` (app server converter), maps from Geofabrik northern India
10 rides, about 63 min, 17-36 km/h; truth is the phone's GPS. Car trees (trees_final), standard flags, no own-car learning. v16 total 30/60/120 18.6/19.0/18.8 (median 13.8/13.4/13.7); **v17 19.0/18.4/14.8, all lengths 18.80 -> 16.77 (-2.02), 120 s -3.95, 71% of 120 s outages better.**

## exp62: mathematical upgrades of the analog, five development sets (IO validation, comma c2-c5), against v17
PLS metric, 6 components: +0.34 (+0.13 to +0.60), worse; 10 components +0.10; inverse-variance fusion (sigma_a^2 = spread^2/n_eff + 0.5^2): +1.91 (+1.10 to +2.72), much worse; PLS6 + IVW +2.20; trailing 5 s smoothing +0.05. **None adopted.** Matching on all 89 features beats the speed-predictive subspace (turning and road features identify similar situations), and the analog's own spread is overconfident (matches are not independent), so the conservative agreement gate beats textbook IVW.

## exp64: lifelong vehicle memory for the analog (6 Nov), `lab/exp64_bank.py`, EXP_ANALOG_BANK
Bank of (features, GPS speed) every 5 s from each vehicle's earlier drives (comma car 99c94dc7: 136 drives, b0c9d232: 42; our rides: 10), up to 3000 rows, added to the current drive's 15 min. Against v17: comma c3 +0.20, c4 +0.90 (+0.08 to +1.91); rides +0.53 (120 s +1.74). **Rejected:** features shift between drives (placement, mount), so other drives' moments match badly.

## City floor with real speed (6 Nov): copies with real_obd = true speed, "8 vehicle speed+map", v16 flags
60 s median / total, ours (FULL+map) -> real speed + map: Hong Kong 15.8/19.3 -> 3.2/8.1; STRIDE 11.6/20.4 -> 3.3/11.7; RoadSens 18.5/24.4 -> 2.5/3.1; our rides 13.4/19.0 -> 2.6/5.3. With perfect speed the city median is about 3% everywhere, so a 5% city median is reachable with better speed; totals in Hong Kong and STRIDE stay at 8-12% from map and heading failures.

## exp65: slow-traffic regime for the analog (6 Nov), EXP_ANALOG_SLOW="v,w_max,s0" when the memory's median GPS speed < v
Against v17, all lengths: 8,0.9,2: rides -0.31 (median +1.21), c3 +0.05, c4 -0.01, IO +0.12; 8,1.0,3: rides +0.07 (median +1.07), c3 +0.16, IO +0.21; 10,0.9,2: rides -0.28 (median +2.13), c3 +0.14, IO +0.28. **Rejected.** Traffic signals: no traffic_signals nodes in OSM around our rides (Phagwara) or STRIDE (Rajshahi), and our maps keep ways only; dropped at the owner's request.

## exp66: XGBoost for every speed model, full system (6 Nov), exp36 kind xgb (max_depth 6, hist), fit 5.5 min
Against HistGradientBoosting (same recipe), all lengths: IO validation -0.20 (-0.71 to +0.45); comma c3 +0.62 (-0.42 to +1.71); c4 +0.99 (-0.08 to +2.35); pooled +0.52 (-0.04 to +1.19), 36% of 33 drives better. **Rejected:** its small speed-only edge (exp35) does not survive, and it is worse on the unseen car.

## exp63 + exp67: S-map, Analog-Ensemble bias correction, time-window metric (6 Nov), against v17
Five development sets pooled: S-map theta 2 (PLS6) +0.19; theta 4 +0.34 (+0.11 to +0.62); bias correction (abs model + analog of its error) +0.07; time window (lags 0,3,8 s) +0.20; bias + window +0.11; S-map + IVW +3.83. Our rides (city development): bias correction +0.34, S-map +1.36 (120 s +2.64), time window +0.71. **None adopted:** the plain gated analog of v17 remains best on highway and city development data.

## exp68: analog on top of the one-vehicle ride model (6 Nov), `lab/real/analog_rides.py`, speed only, each ride with a model that never saw it
Distance 30/60 s: ride model 9.81/11.89; + analog on 89 features 10.57/12.46; + analog on 89 + 500 Hz bands 10.02/11.90; analog alone 20.73/20.19 (89) and 16.84/16.24 (with bands). No gain overall; on the ride with a different phone angle (14-13-27) 58.0 -> 26.5-30.2. The analog calibrates to the vehicle; where a model already is (one-vehicle model, own-car learning) it adds nothing, but it rescues a shifted mount or an unseen vehicle.

## City status after 6 Nov (60 s, median / total): v17 Hong Kong 7.9/15.4, STRIDE 9.0/19.0, RoadSens 13.6/22.5, our rides (car trees) 13.3/18.4; with real speed 2.5-3.3 median. App's one-vehicle model on the final drive: 12.0% total live (slow ride 14.7%).

## exp69: speed-estimator benchmark, 11 families, one protocol (6 Nov), `lab/exp69_speed_zoo.py`
Anchored speed; train IO training drives + six-phone (240,000 pairs); test IO validation (360 windows) and comma c3-c4 (1,752 windows, car/phone/country unseen). Sequence models see the last 20 s of the 89 features + [F(anchor), v0, time since anchor]; tabular models [F(t), F(t)-F(a), v0, t-a]. Distance error 30/60/120 s:
IO validation: XGBoost 15.67/16.77/16.30; Transformer 19.66/17.08/17.96; ours (HGB) 16.21/17.33/16.59; 1D CNN 15.82/18.00/16.75; CNN-LSTM 16.73/18.31/17.12; LSTM 17.84/18.50/17.27; Random Forest 16.00/18.92/18.82; GRU 17.78/19.08/18.08; TCN 17.26/21.56/20.34; SVR 17.69/23.21/24.35; Ridge 21.66/25.32/26.38.
**Comma (unseen car): Random Forest 8.35/9.84/13.58; SVR 8.20/10.80/15.16; ours 11.51/12.58/15.62; XGBoost 11.51/12.69/15.68; Ridge 12.06/13.53/16.57; TCN 17.87/17.75/19.70; LSTM 20.06/19.47/20.48; Transformer 21.58/21.75/22.55; 1D CNN 26.66/26.51/27.04; GRU 27.18/27.22/28.28; CNN-LSTM 28.70/29.36/29.41.**
Sizes: RF 52 MB, SVR 20 MB (2 ms per second), HGB 1.1, XGBoost 3.0, deep models 0.3-0.4 MB. Deep sequence models are close in domain and 1.4-2.3x worse on an unseen car; the smoothest models (bagging, kernel, even linear) generalise best. (exp34's RF verdict used IO validation only, which missed this.)
**v17 on IO-VNBD test drives (run_final_v17.py, 142.7 min, out/final_v17), paired with v16, FULL+map:** phone GPS all lengths 8.23 -> 8.55 (+0.31, +0.01 to +0.69); 30/60/120 s +0.09/+0.09/+0.48; median at 60 s 4.28 -> 4.38. 1 Hz GPS all 8.39 -> 8.51 (+0.12, -0.16 to +0.41). **v17 is a trade-off on test data: slow cities clearly better (Hong Kong, STRIDE, RoadSens), highways unchanged (GSDC, comma), IO-VNBD mixed roads slightly worse.** A slow-traffic-only switch would follow from these test results, so it must be designed on development data and reported as post hoc.

## exp72-74: finishing the analog for the phone (6 Nov evening). Post hoc (after the v17 test runs), development data only
- **exp72 slow-only switch** (analog only when the memory's median GPS speed < 8 m/s), against v16: IO validation all lengths +0.02 (v17 -0.23); rides against v17 -0.15. Does nothing useful; **rejected.**
- **exp74 v17.2 self-tuned gate** (`EXP_ANALOG_ADAPT=0,0.5,1,1.5,2`): at each loss, practice losses of 60 s every 10 s over the last 600 s; at each, the analog (from analogs before it) is blended with the plain trees at gate scales 0/0.5/1/1.5/2 (weight capped 0.95), and the scale with the least total distance error against this drive's GPS is used (v17 gate if fewer than 8 practice losses). Against v16, all lengths: IO validation 10.75 -> 10.48 (v17 10.52; adapt vs v17 -0.04, -0.54 to +0.27); rides 18.80 -> 16.47 (-2.33, -3.49 to -0.18; vs v17 -0.31, n.s.). **Comma c2-c5 pooled against v17: 8.68 -> 9.06 (+0.37, +0.10 to +0.69), 32% of 56 drives better (against v16: self-tuned +0.17, -0.21 to +0.59; v17 -0.20, -0.38 to -0.01). Rejected:** choosing among 5 gate scales on about 50 noisy practice losses overfits the scale on highway drives. Kept in code, off (`LiveTuning.analogTune`, `EXP_ANALOG_ADAPT`).
- **exp73 phone engine** (`idr_app/.../live/AnalogSpeed.kt`, replayed with `ReplayTool` through `lab/exp73_replay.sh` + `lab/real/analog_replay.py`), our 10 rides, car models, 145 simulated cuts after 130 s, scored at the last DR second against the hidden fix:
  30 s total/median: off 7.43/8.35, v17 analog 6.99/8.73, self-tuned 7.04/8.35. 60 s total/median/p95: off 13.12/12.80/228 m, v17 12.41/12.24/202 m, **self-tuned 12.21/11.07/181 m**. Kotlin matches numpy on made-up data (AnalogSpeedTest, 5 tests); the 24 vector tests against the computer system still pass (analog off in likeComputer()).
- **App 1.0 (6 Nov, `idr_app/dist/IDR-Recorder-1.0.apk`) = 0.9 + v17 gated analog (`AnalogSpeed.kt`, plain gate, tau 0.05, s0 1 m/s, w_max 0.6, 900 s memory, step 5 s)** on the car-model path (vehicle-model switch off, or phone angle moved). Log label `car + analog`. 66 app tests pass. Ride plan: `idr_app/RIDE_PLAN_1.0.md`. Tomorrow's rides are a fresh test.

## exp70: Random Forest and HGB+forest blend in the full system (6 Nov), `lab/exp70_full.sh`, development sets, all with the v17 analog
Against v17 (HGB + analog), IO validation + comma c2-c5 pooled: blend 8.97 -> 9.26 (+0.29, -0.10 to +0.71), 40% of 62 drives better; forest 8.97 -> 9.44 (+0.47, -0.02 to +1.01), 31% better. IO alone: blend +0.07, forest +0.49. **Rejected:** the forest's speed-only edge on an unseen car (exp69) does not survive practice outages, the analog and the map; HGB stays.

## exp71: the Transformer trained properly (6 Nov), `lab/exp71_tuned_deep.py`, same data and scoring as exp69 (distance error 30/60/120 s)
exp69's Transformer was untuned (constant lr 1e-3, 8 epochs, no warm-up or clipping, jumpy held-out curve). Tuned: AdamW lr 3e-4, 1 epoch warm-up then cosine, clipping 1, dropout 0.2, weight decay 1e-2, up to 25 epochs, best held-out epoch.
IO validation / comma (unseen car): tuned 17.65/15.79/14.98 / 24.59/24.45/25.48; +60 s window 16.15/17.19/14.74 / 35.16/35.11/36.00; **+per-drive running normalisation (past only) 19.60/17.59/16.21 / 16.96/16.51/18.08**; +vibration rescaling augmentation 16.84/15.02/14.69 / 23.23/23.17/24.21; all three 18.52/17.00/17.61 / 18.84/18.48/20.06.
Tuning gives the best in-domain numbers of any model (IO 60 s 15.0 with augmentation, against HGB 17.3 and XGBoost 16.8), but on an unseen car it stays behind the trees (HGB 12.6, forest 9.8 at 60 s). Per-drive normalisation is the one fix that transfers (24.4 -> 16.5); worth trying on the trees' features (not yet done). LSTM arms still running at the time of writing.

## 7 Nov rides, app 1.3 (fresh test, nothing tuned on them), `lab/real/score_nov7.py`, `lab/nov7_replay.sh`
Three rides: two on the Samsung M34 near Jind-Safidon (11.0 and 6.5 min, 8.6 km), one on a Galaxy Tab A9 (SM-X115, **no gyroscope**) near Muzaffarnagar-Shamli (32.6 min, 10.9 km). Vehicle-model switch on in all, but the app used "car + analog" in every loss (phone at another angle than the vehicle model learned, so the car models took over).
**Live, scored at GPS return:** M34 rides 9 losses: **total 12.2 %, median 62.6 m, 4/9 under 10 %, plain phone 39.5 %, better than plain in 8/9.** Tablet 17 losses: total 47.3 %, plain 37.6 %: without a gyro the heading in a loss comes from the compass alone, worse than holding the last heading.
**Replay through the phone code, simulated 30/60 s cuts after 130 s:** M34 (96 cuts) 60 s total/median/p95: car models without analog 17.18 / 14.33 / 191 m, **with the v17 analog 15.03 / 12.20 / 178 m** (30 s 18.69 -> 17.08); as ridden = with analog (identical). **First fresh-ride confirmation of the analog.** Tablet (238 cuts) 60 s: analog 60.26, no analog 62.41, compass off in losses 62.65: a phone without a gyroscope cannot be supported by tuning.

## exp75: the owner's proposed speed pipeline, speed only (7 Nov), `lab/exp75_stacking.py`, exp69 protocol (distance error 30/60/120 s)
Out-of-fold (3 folds by recording) MAE: RF 2.22, XGB 2.15, HGB 2.18 m/s. Linear meta weights RF 0.18 / XGB 0.82 (+HGB 0.09 when included). Motion classifier (stopped / accelerating / braking / cruising, RF on the 89 features) 74.4 % accurate on comma.
IO validation / comma (unseen car): HGB 16.21/17.33/16.59 / 11.51/12.58/15.62; XGB 15.67/16.77/16.30 / 11.51/12.69/15.68; RF 16.00/18.92/18.82 / 8.35/9.84/13.58; RF+XGB average 15.57/17.58/17.00 / 9.73/11.06/14.32; **RF+XGB linear stacking 15.96/17.75/17.09 / 10.37/11.66/14.77** (between the two: the meta learns from training cars to trust XGB, wrong for an unseen car); RF+XGB+HGB stacking 16.01/17.76/17.11 / 10.45/11.72/14.83; **RF+XGB stacking with a context meta-model (also sees v0 and t-a) 14.80/17.29/16.74 / 8.37/9.84/13.27** (the forest's unseen-car accuracy with HGB-level in-domain: best balance so far); **motion classes -> XGB 15.25/16.47/15.79 / 10.62/12.16/15.14** (small gain on both). The last two go to the full system (exp76).

## exp76: exp75's two best speed ideas in the full system (7 Nov), `lab/exp76_stack_models.py`, `lab/exp76_full.sh`, with the v17 analog, development sets
**Motion-state inputs (RF classifier probabilities now and since the anchor, added to HGB):** against v17, IO validation + comma c2-c5 pooled 8.97 -> 9.22 (+0.25, +0.01 to +0.57), 47 % of 62 drives better; IO +0.71, c2 +0.09, c3 +0.23, c4 +0.55, c5 -0.18. **Rejected:** the speed-only gain does not survive practice outages, the analog, the stop detector and the map.
**RF + XGB stacking with a context meta-model:** against v17, pooled 8.97 -> 9.13 (+0.16, -0.10 to +0.44), 44 % better; IO +0.06, c2 -0.11, c3 +0.35 (+0.02 to +0.82), c4 +0.68 (+0.05 to +1.58), c5 -0.09. **Rejected.** So far no combination of native models beats HGB + the analog in the full system (exp70 forest and blend, exp76 stacking and motion inputs).

## 7 Nov evening ride (Xiaomi 22101316I, car, phone on the dashboard, 71 min, 26.8 km, 34 min of it stopped), app 1.3 live
48 losses: total 29.8 %, median 27.7 m, plain phone 41.7 %; without the single worst loss (1,930 m: from 9 to 55 km/h in a town, speed held near 30 km/h) 20.0 %. Pictures: Desktop `IDR_Rides_7Nov/` (`lab/real/plot_rides7.py`). All four 7 Nov rides together (live): 74 losses, total 30.5 %, median 43 m; M34 + Xiaomi 57 losses 25.8 %.
**Failure 1, phantom creep at stops:** in 5 losses the car stood still for 26-263 s and the estimate drifted 91-260 m; the live speed bounced between 0 and 20 km/h (engine vibration through the dashboard). `lab/real/stop_diag.py`: the general stop detector caught 59 % of GPS-confirmed stopped seconds (2 % false alarms); the car trees read 13.8 km/h when stopped. Learned from this drive's own earlier GPS (first half -> second half): boosted 94 % / 0.1 %; live-style every 10 s with only the past 900 s: **analog weights 95 % / 0.0 %** (79 stopped tests), logistic 94 % / 0.0 %, boosted 94 % / 0.0 % (50 tests: need 20 stopped seconds first). -> exp78.
**Failure 2, big speed changes from a standstill:** two losses from 0-9 km/h to 55-79 km/h ended 801 and 1,930 m off; estimate held near 30 km/h. The known "too slow above 45 km/h".
Computer system v17 on the converted rides (`rec7_drives`, corridor maps from northern-zone): 60 s total 11.0 / 42.7 / 15.8 % (15-46, 16-07, 18-53); the 16-07 map has only 38 junctions (map filter fails there: p95 1.2-2.6 km), so judge that ride by the app, not the computer run.

## CORRECTION (7 Nov): replay scorer bug
`lab/real/analog_replay.py score` summed the distance over every dead-reckoning row of a replay file, including earlier real GPS losses before the cut, so totals were too low (errors were right). Fixed: only rows inside the cut. Corrected exp73 (4 Nov rides, phone code, car models): 60 s total off 20.92 / v17 analog 19.77 / self-tuned 19.30 % (was reported 13.12 / 12.41 / 12.21); 30 s 22.57 / 21.22 / 21.34. 7 Nov phone rides (simulated cuts): 60 s 17.47 -> 15.28 (was 17.18 -> 15.03). Directions unchanged. Also: the app's own score divides by the model's distance, which phantom creep inflates; judge by GPS distance.

## exp78: analog stop detection (7 Nov), `lab/exp78_analog_stop.py`, phone `AnalogSpeed.stopProb` + `LiveTuning.analogStop`
Stop probability = analog weight on memory moments with GPS speed < 0.5 m/s (at least 3 such moments). Computer system (outages start while moving, so standstill losses are not tested): 'max' 7 Nov rides -0.01, 4 Nov rides -0.17, IO + comma pooled -0.00 (-0.09 to +0.11); 'override' +0.07 pooled. Phone engine on the app's own 60 live-test windows of the three 7 Nov gyro rides (`lab/exp78_phone.sh`, `lab/real/live_window_score.py`): total of GPS distance 27.8 -> 26.3 %, median 38.6 -> 32.6 m, sum of errors 7,551 -> 6,661 m (-12 %), errors in windows at a standstill 1,572 -> 1,005 m (-36 %). As ridden = car models (the vehicle model was never used: phone angle). **Adopted for the app (post hoc: designed from these rides; fresh rides must confirm).**

## exp79: TabPFN in-context correction (7 Nov), `lab/exp79_tabpfn.py`
TabPFN v2 regressor (Prior-Labs/TabPFN-v2-reg, 44 MB, Prior Labs licence: research use with attribution; package Apache-2.0), on the practice-outage table (tree's predicted change, v0, seconds since anchor, 29 PCs of [F(t), F(t)-F(a)]; target GPS - trees; up to 1,500 rows), replacing the practice mean. CPU, 1 estimator, about 2 s per loss. 4 Nov rides: 16.77 -> 17.43 (+0.65, -2.91 to +4.05), median +1.85, better 40 % / worse 47 %. Development sets running.

## exp80: do junction turns reset the error? (7 Nov), `lab/exp80_turn_resets.py`, v17 on IO validation
60 s outages by where the last big turn (> 60 deg in 15 s) was: in the final third (mean 33 m driven after it) total 9.6 %, median 22.2 m; middle 9.9 %, 72 m; first third 14.2 %, 37 m; no turn 10.5 %, 38.9 m. 120 s: final third 9.6 %, 69.9 m (78 m after the turn); no turn 12.5 %, 90.5 m. Error correlates with distance since the last turn 0.31-0.33, with whole distance 0.28. The map already halves error on late-turn outages (no map 20.6 -> 9.6 %), but a full reset would leave about 10 m (60 s) and 18 m (120 s): turns are under-used. -> exp81 (sharper heading score only during sharp turns), queued.

## exp82: per-drive linear recalibration of the trees from practice outages (7 Nov), `lab/exp82_recal.py`, speed only
Distance error 30/60/120 s. 7 Nov rides: trees 11.71/14.64/16.53, practice 11.00/11.56/11.08, analog (v17) 11.12/11.70/10.93, linear (GPS ~ a + b trees) 14.65/13.28/13.93, linear + time 12.48/13.20/13.83, linear + analog 14.30/12.83/13.31. IO validation: practice 14.74/14.18/15.48, analog 14.24/13.90/14.96, linear 16.57/16.06/17.81. Comma c3: practice 12.29/19.25/23.82, analog 11.98/18.81/23.47, linear 13.57/20.53/25.15. **Rejected:** worse than the practice mean everywhere. (A bug in a quick check earlier the same evening made the trees look 2x too fast on the Xiaomi ride; corrected: 44-68 km/h against 39-60 km/h true.)
**exp79 result, development sets:** against v17, IO validation 10.52 -> 12.30 (+1.78, +1.24 to +2.27), worse 25.6 % / better 16.0 %; comma c2 +1.54 (-0.02 to +3.25), c3 +0.89 (+0.07 to +2.31). **Rejected and stopped early** (c4, c5, 7 Nov rides not run). In-context learning from about 40 practice outages is noisier than the plain mean correction; paper: one line in future work.
**exp82b, practice from comparable anchor speeds** (practice anchors at any speed, each weighted exp(-0.5 ((v_anchor - v0) / 3 m/s)^2), shrink by effective count): 60 s, same windows within the run: 7 Nov rides practice 12.99 -> 14.27; IO validation 13.83 -> 14.05; comma c3 18.90 -> 20.44 (with the analog on top also worse than v17). **Rejected:** fewer effective practice outages make the correction noisier.
**exp81 result (junction turns as sharper fixed points, IO validation, against v17):** sigma 7 deg / floor 1e-5 / rate 8 deg/s: 10.52 -> 11.33 (+0.81, +0.16 to +1.58); sigma 10 / 1e-4 / 8: +0.16 (-0.36 to +0.76); sigma 12 / 1e-3 / 12: +0.22 (-0.24 to +0.58). **Rejected** (comma runs stopped): the measured heading in a turn leads or lags the road geometry, so a sharper score also removes good guesses; the plain filter already uses turns about as well as the heading allows.

## exp83: tuning the anchored trees and context features (7 Nov), `lab/exp83_tune.py`, speed only, exp69 protocol (30/60/120 s; hard = |dv| > 5 m/s at 60 s)
IO validation / comma (unseen car) at 60 s: base (v17 settings) 17.33 / 12.58; 600 iterations lr 0.03 17.15 / 12.03; min leaf 200 + l2 5 17.25 / **11.61**; 15 leaves 18.01 / 11.82; **63 leaves, min leaf 50, 300 it, lr 0.05: 16.69 / 11.99** (hard 22.05 -> 20.68 on IO); max_features 0.5 17.32 / 12.34; max_features 0.3 17.40 / 11.89; context features (mean F last 10 s, mean F since anchor - F(a)) 16.57 / 12.83; context + 63 leaves **16.02** / 12.81. The anchored trees were never tuned before; two settings go to the full system (exp84). Context features need new phone feature code and hurt comma: not taken now.

## exp84: exp83's tuned anchored trees in the full system (7 Nov), `lab/exp84_tuned.py`, with the v17 analog, against v17
63 leaves / min leaf 50: IO validation +0.32 (-0.07 to +0.66); IO + comma c2-c5 pooled 8.97 -> 9.05 (+0.08, -0.03 to +0.18). Min leaf 200 / l2 5: IO +0.23; pooled +0.25 (+0.01 to +0.54); c4 +0.65. **Rejected.** Pattern across exp70, exp76, exp84: speed-only gains of the trees (forest, stacking, motion inputs, tuning) vanish in the full system, because practice outages, the analog and the map already remove most of what a different tree model changes. Gains must come from what those layers cannot fix.

## exp85: our speed estimation under the published protocols (7 Nov), `lab/exp85_paper_protocols.py`
Papers checked: DVSE (arXiv 2505.18490; private 200 h, 300 drivers; no code; 60 s: speed MAE 2.35 m/s, p80 3.62; distance MAE 50.84 m, p80 83.65; 30 s 1.78 m/s, 20.04 m; DeepTrack 58.56 m, DeepVIP 102.93 m at 60 s; no starting speed used), CarSpeedNet (arXiv 2401.07468; private 13.2 h, one car, test 0.5 h; speed MAE 0.72 m/s with 4 s windows; no distance metric; no code), AVNet / DMDVDR (Satellite Navigation 2025; GSDC tunnel data; the PDF could not be fetched automatically: publisher check; owner to download it). Windows every 20 s (GPS > 2 m/s, 600 s history), trees that never saw the set.
60 s, speed MAE / p80 (m/s), distance MAE / p80 (m), distance %: **IO validation** v17 speed path 2.45 / 3.78, 94.9 / 147.8, 16.9 %; trees alone 2.56, 106.9 m; absolute model without start speed 3.96, 195.1 m. **GSDC 2023** v17 3.08 / 4.80, 146.0 / 224.6, 11.8 %; absolute 7.34, 407.5 m. **Comma c3-c4** v17 4.27 / 6.42, 222.3 / 352.6, 20.2 %; absolute 8.33, 462.1 m. **Our rides** v17 2.77 / 4.23, 118.1 / 186.6, 19.3 %; absolute 4.10, 207.2 m. 30 s: IO 2.34 m/s, 50.9 m; GSDC 2.50, 59.6 m; comma 3.54, 96.9 m; rides 2.47, 56.5 m.
**Where we stand:** per-second speed error close to DVSE's on their own data (2.45-3.08 against 2.35 m/s; comma highway 4.27), but 60 s distance error about 2x (95-222 against 51 m): our errors persist within a window (IO: distance MAE is 65 % of speed MAE x 60 s; DVSE about 36 %). Without the starting speed our model breaks on new cars (4-8 m/s): anchoring is essential in our setting, while DVSE's 300-driver training makes its unanchored model generalise across trips. **What to do:** (1) target the window bias (train or correct for the distance over the window, as DVSE's integrated-speed loss does); (2) more training diversity (GSDC, our rides, more public sets). Earlier "DVSE 51 m vs ours 31-54 m" compared different metrics: corrected in RESEARCH_NOTES.

## 8-9 Nov rides (10 rides, apps 1.3/1.4, fresh test), `lab/real/score_nov7.py` with RIDE_DATES, `lab/nov89_replay.sh`
Live: 84 losses, total 18.2 %, median 39 m (11.7 %), 36/73 under 10 %, plain phone 38.7 %, better than plain in 52/84. By ride: 11-54 3.0 %, 13-36 5.4 % (9/9 under 10 %), 14-00 11.2 %, 14-19 11.7 %, 13-44 19.2 %, 16-31 15.9 %, 16-15 (Xiaomi dashboard, 59 min, still app 1.3) 29.3 %. The 10 worst losses hold 53 % of all error. Pictures: Desktop `IDR_Rides_8-9Nov/`.
**Replay of the app's own 87 windows through the phone code:** 1.3 (no analog stop) total of GPS distance 22.8 %, errors at standstills 1,529 m; **1.4 (analog stop) 22.3 %, standstill errors 808 m (-47 %), median 42 -> 35 m: the stop detector confirmed on fresh rides.** No compass in losses 23.6 %; no map 28.9 %.
**Failure 1 found: stale heading at slow starts.** Heading error at the start of a loss (replay heading vs GPS course): losses starting under 12 km/h median 32 deg, 57 % over 30 deg, total error 60.6 %; 12-30 km/h 5 deg, 24.1 %; over 30 km/h 2.4 deg, 13.2 %. Cause: both engines ignore the GPS course below 4 m/s, so in a village crawl the heading runs on the gyro alone and a loss from a crawl starts pointing wrong (e.g. 13-44-07 at 855 s: 6 km/h start, 371 m off; 16-15-16 at 3346 s: 103 deg off, 661 m). -> exp86 (heading from the GPS track bearing at low speed), computer and phone.
**Failure 2 found: the phone's old self-check "hold".** In 9 of 126 losses (7-9 Nov, all on the Xiaomi 22031116AI) the phone froze the speed at the last GPS speed for the whole loss and ignored practice and the analog (the computer system has replaced the self-check by practice since v16). Fixed on the phone: practice replaces the self-check when it ran (`LiveTuning.practiceOverridesSelfCheck`).

## exp86-87 and phone fixes on the 8-9 Nov windows (10 Nov), `lab/exp86_heading.py`, `lab/exp87_road_heading.py`, `lab/nov89_replay*.sh`
Phone replays of the app's own 87 windows, total % of GPS distance / median m / sum of errors m: app 1.4 22.3 / 34.8 / 7,488; + practice replaces the self-check 23.4 / 35.9 / 7,853; **+ track-bearing heading below 4 m/s 21.5 / 31.4 / 7,032**; both (candidate 1.5) 21.7 / 31.4 / 7,103, p95 360 -> 308 m. Gravity-axis gyro off (3-axis GPS fit only) 24.3 / 39.4 (worse; and without the trusted-gyro rule 27.5): the gravity gyro stays.
Computer, IO validation (UK, few crawls): track heading +0.22 at 60 s (+0.01 to +0.58), course variant +0.22: a small cost there; the phone's gain is on village crawls the UK set lacks. Decision: track heading on in the app (city use), off in the computer baseline unless the city development sets (comma/rides, T7 needed) say otherwise.
**Finding 3, heading walks away at standstills:** on the dashboard ride, with GPS on but the car standing for minutes, the heading drifted 60-100 deg from a correct value (compass pull and gyro bias; below 4 m/s nothing corrects it), so losses that began from those stops started 30-180 deg off. Track bearing cannot help at 0 km/h. -> heading hold at standstill (`LiveTuning.holdHeadingWhenStopped`: no gyro integration and no compass while GPS speed < 0.5 m/s with GPS on, or while the analog stop probability is above the threshold in a loss), replay running.
**Finding 4, gyro scale/axis error on tilted dashboard phones:** five losses began right and ended 36-92 deg off identically with or without the map and compass; raw gyro about the gravity axis gave 0.24-0.78 of the GPS turn on the Xiaomi phones tilted 41-45 deg. Not fixed by the 3-axis fit (above). Open: map-aided heading (exp87), a cleaner gyro axis from turns, or a mount warning.

## 10 Nov, last round on the 8-9 Nov windows: heading hold scored, four stop guards tried and rejected, `lab/nov89_replay4-6.sh`
Phone replays of the app's own 87 windows (total % of GPS distance / median m / sum of errors m / error at the 26 standstill windows m):
app 1.4 22.3 / 34.8 / 7,488 / 808; candidate 1.5 (= 1.4 + practice overrides the self-check + track heading + **heading hold at standstill**) **20.4 / 29.7 / 6,875 / 768**, p95 312 m. Without the gravity-axis gyro 24.3 (worse, stays on). Without the practice override 20.4 / 27.9 / 6,760 / 665 but p95 365 and two rides worse (13-44 11.3 -> 23.5 %): kept the override (same total, same rule as the computer system).
**Standstill jumps diagnosed:** at long stops the car models flicker to 12-27 km/h for single seconds and the map filter then jumps the position 80-170 m (with no map at most 11 m): the map's heading score means nothing at 0 km/h and the restart rule relocates the guesses. **Three worst windows:** 16-15-16 @391 the car drove off at 20-27 km/h and the model stayed at 0 for 120 s (495 m; the trees themselves read 0 on this smooth car, not only the stop detector); @1656 the model read 20-38 km/h against 38-66 and then "stopped" at 55 km/h (684 m); @3176 the model stayed at 50-58 km/h after the car braked to 27 (476 m).
**Four guards, all rejected** (LiveTuning.freezeMapWhenStopped / freezeAfterS, stopPlausibleMs, stickyStopS, pushVetoMs2; off by default, kept for replays): all four 21.8 / 40.1 / 7,844 / 1,320; map freeze alone 21.2 (fixes 2 windows, 152 -> 14 and 476 -> 377 m, but locks the map during false stops: 48 -> 203, 127 -> 279 m); freeze only after 10 s of stop 21.2; the three stop guards 21.5 / 40.1 / 1,404 at stops; without the push veto 22.6 / 34.6 / 870. Cause: the horizontal acceleration magnitude at idle on the dashboard car is already above 1 m/s2 (vibration), so the push veto vetoed real standstills and the model distance at stops tripled (599 -> 1,739 m); the plausibility gate softened the 55 km/h stop only slightly (614 -> 592 m) because the trees read low there anyway.
**Check sets (not used for the design):** 4 Nov Punjab rides (145 windows, exp73 cuts) 1.5 = 20.4 %, stop guards 20.4, freeze 20.4 (no standstill windows); 7 Nov Haryana rides (60 windows) 1.5 = 22.7 %, all guards 23.0, stop guards 24.2, freeze 22.7. **Decision: app 1.5 = candidate 1.5, nothing else.** Live 8-9 Nov as recorded (apps 1.3/1.4): 84 losses, 18.2 % total, median 39 m, plain phone 38.7 %.
What remains, by cause (8-9 Nov replay, 1.5): speed scale on a smooth car the trees never saw (the dashboard ride holds about 40 % of its own distance in error and most of the sum), standstill flicker + map jumps, wrong road at forks (13-36 @855: 300 m with the map, 159 without), gyro scale on tilted phones (Finding 4). Literature pass of 10 Nov (RESEARCH_NOTES.md): no 2022-2026 method found that is both better under our conditions and buildable in hours.

## exp86-87 on the city development sets from the T7 (10 Nov night), `lab/exp86_full.sh`, `lab/exp87_full.sh`; v18 chosen and tested
Track heading (exp86) on the computer system: neutral everywhere (pooled over rec89, rec7, rides, comma c2-c5: within noise); stays off in the computer baseline, on in the app. **Road-aided heading (exp87, EXP_ROADHEAD=1: the most likely road's direction corrects the filter heading, sigma 10 deg, gate 25 deg, when 70 % of the particle mass agrees and speed > 3 m/s): pooled over the seven development sets -0.98 (-1.52 to -0.53), 60 % of 72 drives better; comma c2-c5 alone -1.16 (-1.80 to -0.64); our three city ride sets +0.22 (+0.02 to +0.45); IO validation -0.04.** Adopted as **v18 = v17 + road-aided heading** for the computer system (phone stays at 1.5: the city sets say no gain there).
**v18 one-time tests (`lab/v18_tests.sh`, `run_final_v18.py`, paired with v17 on the same outages, all-length total):** comma c6-c10 (no comma in training) pooled 8.66 -> 7.09 (-1.57, -2.34 to -0.84; 73 % of 71 drives better); IO-VNBD test 1 Hz 8.51 -> 7.67 (-0.84, -2.73 to +0.32), sparse 8.55 -> 8.20 (-0.35, -0.79 to +0.04); Hong Kong 18.17 -> 17.20 (-0.97); GSDC -0.09 (-0.37 to +0.25); STRIDE -0.36 (-1.65 to +0.62); RoadSens +1.68 (-0.05 to +4.78). Results in `out/final_v18`, `out/sixphone_nav_v18_*.csv`. The paper (`paper_v18/`) reports v18 everywhere.

## Baseline for the paper: held entrance speed + gyro + road map (11 Nov), `lab/holdmap_tests.sh`, `run_final_holdmap.py`, EXP_HOLDMAP=1 (method "2m gyro+map")
Same filter, map, flags and outages as the v18 one-time tests, with no learned speed. Not a tuning run: nothing was chosen from it. All-length total, held speed + map -> v18, paired, 95 % interval by drive: IO-VNBD 1 Hz 15.03 -> 7.67 (-7.36, -10.07 to -5.02), sparse 16.85 -> 8.20 (-8.65, -11.85 to -5.87); six-phone 15.78 -> 6.26 (-9.52, -16.68 to -5.29); comma c6-c10 11.52 -> 7.09 (-4.43, -6.11 to -3.06); GSDC 22.74 -> 8.87 (-13.87, -17.55 to -10.89); Hong Kong 57.7 -> 17.2 (one drive); STRIDE 30.76 -> 18.30 (-12.46, -20.21 to -2.46); RoadSens 23.78 -> 15.53 (-8.25, -16.12 to -0.17); our 8-9 Nov rides (computer system) 26.65 -> 22.17 (-4.48, -10.98 to +1.02, not significant). **The learned and adapted speed is needed even with the map on every large set; the gain is smallest where the speed models are weakest (slow Indian roads).** Added to the paper (table row, figure, paragraph, abstract) with 95 % intervals of the 60 s totals.
