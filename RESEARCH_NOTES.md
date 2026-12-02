# What the literature says, and what we take from it

Read in full unless marked. "Abstract only" means the full text could not be opened. Numbers are the authors' own.

## The official problem (SIH26168, sih.gov.in)
- Drift under 10 % of distance during GNSS blackout, using smartphone IMU sensors. Example: under 100 m over 1 km at 60 km/h. Also under 5 m over 50 m.
- 10 Hz position updates on the phone, about 200 Hz for an edge engine with FOG IMU data.
- Alignment engine for pitch, roll and yaw, map matching (AI or UKF + HMM), offline OSM allowed.
- "During the screening process more datasets will be provided", so tuning to one dataset is risky.

## Closest projects
- **SIH_final:** residual TFT + 9-state EKF + 300-particle OSM filter on IO-VNBD: median 9.6 % at 60 s, 51 % under 10 %. Tested on the on-road subset only, and test drives were used in choices.
- **OFFGRID, car:** median 2.18 % end-of-blackout smoother, 3.16 % live, 91.9 % under 10 %, but with the car's own CAN yaw and acceleration, not a phone, and tuned on the reported blackouts.
- **OFFGRID, phone:** a bicycle, one rider, two roads, same roads in training and test.
- Worth copying from OFFGRID: GRU that sees 60 s before the cut with held GPS speed; heading fitted to GPS bearings over the 45 s before the cut; impact clipping; refusing bad stand calibrations.

## Speed from inertial data
- **DVSE (200 h, 300 drivers):** 60 s distance MAE 50.8 m. Worse without rotation augmentation 84.1, forward-axis net 79.7, noise net 75.9, label-delay matching 63.8. Its unseen-trip errors are about twice its random-split errors.
- **CarSpeedNet:** longer windows help: MAE 2.50 m/s at 0.25 s, 0.72 m/s at 4 s. One 0.5 h holdout.
- **Freydin & Or:** rough road speed RMSE 3.30 against 1.08 m/s.
- **AI-IMU (KITTI, research-grade IMU):** 1.10 % of distance; 1.94 % without adaptive noise, 1.65 % without mount states, on one sequence.
- **WhONet:** abstract only. Needs wheel speed.

## Filters and heading
- **TLIO:** learned displacement and covariance in an EKF, chi-square gate, covariance scaled by 10 for correlated errors. Pedestrian.
- **KalmanNet:** learned gain, about 3 dB better on a robot dataset; no uncertainty output. Low priority.
- **RoNIN, IONet:** pedestrian; orientation normalisation has the larger effect.

## Maps and tunnels
- **Graph localisation by heading and length (Cheng & Song):** matching heading and length needs 3.1 segments to lock against 6.3 with heading only; a distance scale from map length over driven length. Maps of 44-53 km, no tunnels.
- **ISPRS 2022 (abstract only):** phone INS with non-holonomic constraint, 3.1 % of distance in a tunnel.
- **ION 2025 geomagnetic tunnel matching (abstract only):** maximum error under 50 m in over 100 tunnels, but needs a pre-built magnetic map.
- **Could not open:** AVNet, Applied Sciences 2024 tunnel paper, Rao-Blackwellised map-aided paper (IEEE), Newson & Krumm body text.

## Datasets
- **In use:** IO-VNBD (the official one); six-phone Smartphone-in-Vehicle set (CC BY 4.0).
- **UrbanNav HK:** the one verified real tunnel: 1.7 km sea tunnel with a Xiaomi 8 IMU at 239 Hz and 1 Hz truth. Downloaded phone IMU and truth for Tunnel-1 and Deep-Urban-1.
- **comma2k19 (MIT):** 33 h, 2 cars, California highway, phone-like EON sensors at 100 Hz, CAN speed. Downloading to the T7 from the Hugging Face mirror, for training variety and a test in a new country.
- **Not taken:** PPC (no phone), GSDC (needs a Kaggle account, IMU contents unverified), IIT Jodhpur set (needs an IEEE subscription, which we do not have).
- **Open but limited:** Pune driver-behaviour set (Mendeley, phone fixed in 3 cars, 50 Hz, about 6 h, Indian roads, but no GPS or truth): usable only to check sensor levels on Indian roads. SHL (UK, 88 h in cars, phones on the body): its site was unreachable, and it has no independent truth.
- **Could not open:** RoadSens-4M and the 2024 Nature road-safety set (login redirect), Illinois long drive (refused).

## Physics-based speed (read 4 Nov)
- **SenSpeed (INFOCOM 2014, read in full up to its evaluation):** speed from integrated forward acceleration, corrected at reference points: turns (v = a / w, average error 1.1 mph), stops, bumps (wheelbase / autocorrelation delay, about 1.1 mph). Real-time 1.32 mph on local roads, phone aligned to the car, wheelbase taken from the specification. Our tests of the same ideas on unaligned phones: turns too rough and too rare, integration not useful.
- **Patent family "Mileage and speed estimation" (US 9842438, 11276255):** autocorrelation at wheelbase / speed, GPS calibration, spectral peaks that scale with speed. Patent PDFs are images, so read through search summaries only. Any commercial use of our wheel tracker needs a proper check of these.
- **MIT smartphone wheel imbalance detection:** tyre frequency near 13.4 Hz from a windshield phone. Summary only: the PDF could not be downloaded.
- **OdoNet (2021, read in part):** 1D CNN pseudo-odometer; reports that IMU biases and mounting angles strongly hurt a learned speed model, and cleans data with GNSS/INS first. Fits our finding that physics carries across domains and vibration levels do not.
- **RINS-W (2019, read in part):** learned detectors for zero velocity and no lateral slip fed to an invariant EKF: 20 m over 21 km with a moderate IMU, not a phone.
- **AVNet (Satellite Navigation 2025):** smartphone IMU attitude and velocity with an invariant EKF, tested on GSDC tunnel data. Page blocks automated download, so not read.

## Reread on 4 Nov: what is left to take from the papers
Tried: speed confidence in the map filter (AI-IMU, EVC-Mamba): rejected, see Exp 28. Practice outages are our form of adapting to a new platform without retraining the base model, the goal of MosaicIMU's added expert.
Not yet tried, most useful first:
- **Phone moved during a drive (SenSpeed Fig. 12 shows the gyro spike when a phone is picked up):** real drives will have this, and it would corrupt the axis and wheel calibration. Detect the spike, then recalibrate. Cannot be tested on current data, as the phones were fixed. Needs a drive where someone does it on purpose while parked.
- **Bias from stops (OdoNet, RINS-W):** while stopped, the gyro reading is its bias. Our bias comes from GPS turns only.
- **Stopped is not the same as not turning (RINS-W):** a car rocks after stopping, so zero speed and zero turn are separate facts.
- **GPS noise from the data (Newson & Krumm):** sigma = 1.4826 x median distance between GPS and road. Our accuracy input is the phone's own number, or a fixed 5 m on comma, which has none.
- **Distance scale from the map (Cheng & Song):** partly done through each particle's speed factor.
Numbers worth citing: EVC-Mamba max drift 1.0 m at 2 min and 5.9 m at 10 min, but with the car's wheel speeds and steering. OdoNet 68 % error reduction against 74 % with a real odometer. RINS-W 20 m over 21 km with a moderate IMU, not a phone. None of these is a phone-only test across countries, so they are not directly comparable.

## 2023-2026 review (6 Nov), for the paper
Read through arXiv HTML. "Not read" means the publisher blocked automated access (Springer, MDPI, CVF).
- **EVC-Mamba** (Kalyanasundaram, Chandra Sekaran, Utschick, Botsch; arXiv 2607.05669, Jul 2026): Mamba + evidential head gives vehicle-frame velocity and uncertainty into a 15-state ES-EKF as a virtual measurement [vx, vy, 0]. Inputs are CAN signals (wheel speeds, steering, yaw rate) at 50 Hz, one car, one test track, 5 h, 70/10/20 split. Max drift 1.0/2.4/5.9 m at 2/5/10 min, against 7.8/31.8/142 m uncorrected. Uncertainty-error Pearson r 0.47. No ablation of the uncertainty part. Not phone-only.
- **Neural Augmented KF for road networks** (van Gorp, Belli, Jalalirad, Major, Qualcomm; arXiv 2507.00654, Jul 2025): GNSS pseudoranges + temporal GNN choosing OSM road segments, learned along/across-road variances. Median/95th error 10.75/77.23 m (KF) to 8.74/55.02 m. Learned variance helps the tail more than the median. No IMU, so parallel roads fool it; no outage test.
- **MosaicIMU** (Zou et al.; arXiv 2606.09355, Jun 2026): mixture of carrier experts (vehicle, pedestrian, quadruped, drone), body-frame input beats global frame for vehicles (ATE 14.64 against 26.76 m). Online adaptation trains a 0.52 M-parameter residual on mismatched windows, but needs LiDAR odometry as the label. Vehicle ATE 10.56 m against TLIO 20.87 and Tartan IMU 25.44. Our practice outages already use GNSS as the label, which removes their stated need for a reference.
- **Shared bikes, MTIMNet** (Liu et al., Beijing Jiaotong / DiDi; arXiv 2605.07412, 2026): IMU on the bike, about 100 Hz, about 312 km, 2 cities. Mixture-of-experts CNN predicts displacement and heading change with NLL uncertainty; pseudo wheel speed from pedalling cadence fused by inverse variance (ATE 13.50 to 10.81 m). ATE about 11-17 m on 2-3 min trajectories. No outages defined, no filter, no map, no tree baseline. Removing the uncertainty head did not hurt (15.47 against 14.91).
- **Inertial navigation meets deep learning** (Cohen & Klein; arXiv 2307.00014, 2023/2024; DOI 10.1016/j.rineng.2024.103565): survey of 35 land-vehicle papers. Names the lack of common benchmarks across platforms and overfitting to specific dynamics as open problems.
- **Tartan IMU** (Zhao, Zhou, Blanchard, Qiu, Wang, Scherer; CVPR 2025, pp. 22520-22529): inertial foundation model with online adaptation. Not read (403); cited from MosaicIMU.
- **AVNet** (Satellite Navigation 2025, doi 10.1186/s43020-025-00168-7): CNN-GRU attitude and velocity from a smartphone IMU in an invariant EKF. Not read (login wall); known from search summaries only.
- **Deep learning vehicle speed from smartphone, GNSS-denied** (Applied Sciences 15(16) 8824, 2025): LSTM speed for underground parking. Not read (403).
- **Others seen in search, not read:** Cascade-LSTM pseudo-velocity (Measurement 240, 115518, 2025, NovAtel IGM-A1 MEMS); OSS-Transformer for GNSS/INS; deep-learning-assisted KF for GNSS/MEMS (NAVIGATION 2025); FedKalmanNet (arXiv 2411.05847); PUA-LightGBM GNSS/INS (Applied Sciences 12, 5565, 2022: LightGBM beat random forest for outage position change).
**Gap for our paper:** no 2023-2026 paper found tests a phone-only system across several countries, unseen cars and phones, plus live rides, and none compares gradient-boosted trees against deep models for this task under the same protocol. Most recent work is neural, single-dataset, and often needs car signals or a better IMU.
**Ideas taken for testing (exp35+):** an algorithm comparison including LightGBM, XGBoost and CatBoost; ensemble (between-seed) variance added to the speed sigma (EVC-Mamba's epistemic term); a sigma scale chosen on validation by the 95th-percentile error (Neural Augmented KF); a calibration check of sigma (Pearson r, coverage); body-frame features (MosaicIMU, AirIO). Report max drift and the 95th percentile, not only medians.
- **DVSE** (Xiao, Ren, Li; arXiv 2505.18490, May 2025), read in full: 200 h, over 300 drivers, unknown phone pose; GRU noise compensation + learned phone-to-vehicle rotation on 1 s statistical features, 10 s windows, SmoothL1 on per-second dv and on integrated speed (lambda 0.7), GNSS delay matched by min over 0/1 s shift. 60 s distance MAE 50.84 m (80th pct 83.65) against DeepTrack 58.56, DeepVIP 102.93, VeTorch 162.31, AI-IMU 144.06 (baselines given extra initialisation). Ablation: without augmentation 84.06, without rotation net 79.71, without noise net 75.9. Random split against trajectory split: 1.2 against 2.26 m/s (about 1.9x). No speed-band or low-speed results, one run per method. Supports testing on unseen trips; ideas: Huber loss, per-trip GNSS delay.
- **Diffusion for MEMS IMU** (Lv, Zhu, Zhang; arXiv 2605.16391, May 2026): conditional U-Net diffusion makes "virtual" high-grade IMU data from low-cost IMU; needs paired high/low-grade training data. Abstract only (no HTML). Not transferable to a phone-only system.
- **AVNet** (2025), from a search summary only: 0.64% final drift in a tunnel and under 1% relative error in car parks. Not verified (paper not readable).
- Search found no 2023-2026 paper focused on slow, stop-and-go city driving over multi-minute outages with a phone: a gap our city results (and their honest failure) can address.

## Who reports better than us? Search of 6 Nov (phone-only, vehicles, GNSS outages)
No published result found that beats ours under the same conditions (phone sensors only, total over many outages, vehicles/phones unseen in training). Comparison points:
- **AVNet/DMDVDR** (Chen et al., Wuhan/Chongqing; Satellite Navigation 2025, doi 10.1186/s43020-025-00168-7), from the EurekAlert release of 30 Jun 2025: "less than 0.5% of the distance traveled"; parking lot 0.4%; GSDC tunnel 0.64% "after 578 meters of GPS signal loss". Phone placement, split and baselines not stated in the release; single segments.
- **OFFGRID** (github.com/VaradhaCodes/offgrid, SIH 2026): bicycle, one rider, Galaxy S23 Ultra in the bottle cage, 30 rides, 71 min, 15 km on two campus roads; simulated outages; median per ride 1.52% (road 2, "corridor mode", road known) to 4.31%; worst ride 5.7-6.8%. Their IO-VNBD result (median 2.2%, 20 m/km at 54+ km/h, 92% under 10%) uses "only the car's own 10 Hz IMU channels", i.e. the vehicle's sensors, not the phone, and was tuned on the drive families it reports.
- **SIH_final** (github.com/pranjali2105/SIH_final): IO-VNBD phone IMU, residual TFT + EKF + OSM particles, median 60 s drift 9.1-9.6% (3 seeds), held-out Y1+M, Vw4. Ours on IO-VNBD: median 4.3%.
- **DVSE** (arXiv 2505.18490): 60 s distance MAE 50.84 m (along-track only, 200 h crowdsourced). Ours, full position: median 31-54 m at 60 s.
  **Correction (7 Nov, exp85):** that line compares different metrics (our full-system position median vs their speed-only distance MAE) and must not be quoted as 'better'. Under DVSE's own metric (speed only, mean |distance error| over 60 s windows) we score 94.9 m (IO-VNBD validation), 118.1 m (our rides), 146.0 m (GSDC 2023), 222.3 m (comma, unseen car) against their 50.84 m on their private data; per-second speed MAE is close (2.45-3.08 m/s against 2.35, comma 4.27). Our speed errors persist within a window (bias), theirs largely cancel.
- **ISPRS 2022 (Chen)**: phone INS/NHC in a tunnel 3.1% of distance.
- Vendor MEMS INS (Inertial Labs, not phone): 0.2-0.4% of distance travelled over 25-30 min.

## 10 Nov search (2022-2026), for the paper's related work
Searched again for phone-only vehicle positioning in GNSS outages, online/test-time adaptation of inertial models, learned stop detection and map-aided filters. Nothing found that is both better under our conditions and implementable in hours; the methods with substance need days of training (foundation model + LoRA/online adaptation: Tartan IMU, CVPR 2025; MosaicIMU, 2026) or are already represented in our system (gravity-aligned, rotation-invariant features = EqNIO's canonical frame, NeurIPS 2024; practice outages and the analog = test-time adaptation from this drive's own GPS). New references (abstract-level only, full text not opened):
- **Wang, Chen, Shao, Weng, Cui, "Robust 3-D velocity-constrained vehicle positioning system: immunity to variances in smartphone mounting angles", IEEE Sensors Journal 25(1):1313-1322, 2024, doi 10.1109/JSEN.2024.3492172.** Deep odometry velocity + automatic mounting-angle estimation from GNSS, IMU, barometer and map matching; "85 % improvement in GNSS-degraded areas"; no outage lengths given. Relevant to our Finding 4 (tilted dashboard phones).
- **Wang, Weng, Qu, Ding, Chen, "A novel deep odometry network for vehicle positioning based on smartphone (DeepOdo)", IEEE Trans. Instrum. Meas. 72:1-12, 2023, doi 10.1109/TIM.2023.3240227.** CNN-GRU velocity from phone IMU + barometer, labels from the phone's own GNSS/IMU solution, runs on Android; 73 % horizontal improvement over NHC-aided IMU; no outage lengths.
- **Iyer, Dey, Xu, Sharma, Hsu, "Enhancing positioning in GNSS denied environments based on an EKF using past GNSS measurements and IMU", IEEE Trans. Veh. Technol. 73(6):7908-7924, 2024, doi 10.1109/TVT.2024.3360076.** Synthetic GNSS from past fixes + IMU in an EKF; about 4 m mean error in a Hong Kong sea tunnel; platform not stated.
- AVNet press figures (0.64 % after 578 m, GSDC tunnel) come from the EurekAlert release, not the paper: cite as reported by the authors.
