# Remote-center compliance: insertion trials

**10/20 successful**. Mean successful solve time: 26.51 s. Highest insertion force: 42.45 N.

Target insertion depth: **40.0 mm**; socket depth: **40 mm**. Timeout: **30 s**; force abort before table contact: **30 N**. The force abort is checked at control steps; measured peaks can exceed its threshold.

Controller: **Remote-center compliance**, implemented as a Cartesian admittance variant. Virtual compliance center 20 mm beyond the peg tip, with uniform translational damping. Nominal axial drive: 2.5 N after the entrance; 0.5 N near the entrance. Friction: static 0.3, dynamic 0.2. Peg and gripper weld unchanged.

Travel speed is capped at 2.5 mm/s, reducing to 0.35 mm/s over the last 1 mm according to the biased pose estimate. Peak force is the sampled norm of net contact force on the peg.

Seed 9100; the same 20 saved starting errors as the earlier shallow-insertion batch. Each start combines a uniform 0.75–2.5 mm radial XY offset and a uniform 1–5° tilt about a random XY axis. Position/rotation errors below are **initial** signed XY translation and XY rotation-vector components, with their magnitudes in parentheses.

Success: the peg contacts the tabletop at the bottom of the socket (at least 0.1 N of peg-to-table force), with depth within 1 mm of the 40 mm bottom. The trial ends immediately; no settling hold is required. The reported peak force and 30 N abort apply only before table contact. The exposed tip-to-gripper length is about 41.9 mm, leaving about 1.9 mm clearance when bottomed. A fixed 1 mm command margin beyond nominal seating allows contact despite the biased pose estimate; no true pose is used to correct the motion. Lateral offset and tilt are diagnostics, not additional pass conditions. Solve time is time to first qualifying table contact; failed trials have no solve time. The controller uses robot pose, contact wrench and a fixed biased socket estimate; true socket pose is reserved for scoring.

[CSV](trials.csv) · [Raw results and source hashes](trials.json). MP4s show each simulated trial at real-time playback speed, with recovery periods highlighted.

| Trial | Position [x,y] (norm), mm | Rotation [rx,ry] (norm), ° | Peak force, N | Solve time, s | Final depth, mm | Result | Recovery start(s) | Video |
| --- | --- | --- | ---: | ---: | ---: | --- | --- | --- |
| 01 | [-1.63, -0.18] (1.64) | [+0.52, -3.78] (3.81) | 27.68 | 26.75 | 39.87 | Pass | No | [Watch MP4](videos/trial_01.mp4) |
| 02 | [-0.77, +1.88] (2.03) | [+1.49, -0.82] (1.70) | 33.04 | — | 24.71 | force_limit | No | [Watch MP4](videos/trial_02.mp4) |
| 03 | [-2.16, +0.40] (2.20) | [-2.93, -2.96] (4.16) | 28.87 | 27.78 | 39.87 | Pass | No | [Watch MP4](videos/trial_03.mp4) |
| 04 | [-1.14, -0.24] (1.16) | [-1.36, -2.27] (2.65) | 24.38 | 25.98 | 39.87 | Pass | No | [Watch MP4](videos/trial_04.mp4) |
| 05 | [-0.46, +0.99] (1.09) | [-1.25, -3.17] (3.41) | 31.63 | — | 35.75 | force_limit | No | [Watch MP4](videos/trial_05.mp4) |
| 06 | [+0.43, +1.88] (1.93) | [-1.83, +0.04] (1.83) | 22.92 | 26.61 | 39.91 | Pass | No | [Watch MP4](videos/trial_06.mp4) |
| 07 | [-1.63, -1.15] (1.99) | [-3.34, -1.92] (3.86) | 33.44 | — | 14.27 | force_limit | No | [Watch MP4](videos/trial_07.mp4) |
| 08 | [+0.72, -1.18] (1.39) | [+0.20, +1.37] (1.39) | 8.36 | 25.85 | 39.88 | Pass | No | [Watch MP4](videos/trial_08.mp4) |
| 09 | [+0.52, +0.93] (1.07) | [-0.39, +4.28] (4.30) | 35.61 | — | 16.40 | force_limit | No | [Watch MP4](videos/trial_09.mp4) |
| 10 | [-1.71, +0.65] (1.83) | [+1.53, -0.55] (1.62) | 30.40 | — | 23.43 | force_limit | No | [Watch MP4](videos/trial_10.mp4) |
| 11 | [-0.92, +0.36] (0.99) | [+2.38, -0.67] (2.47) | 42.45 | — | 22.40 | force_limit | No | [Watch MP4](videos/trial_11.mp4) |
| 12 | [+0.78, -1.14] (1.38) | [-1.19, +1.21] (1.70) | 34.67 | — | 23.33 | force_limit | No | [Watch MP4](videos/trial_12.mp4) |
| 13 | [+1.88, +1.28] (2.28) | [-1.52, +0.38] (1.56) | 18.80 | 27.02 | 39.89 | Pass | No | [Watch MP4](videos/trial_13.mp4) |
| 14 | [+1.10, -1.22] (1.64) | [+3.83, -2.70] (4.68) | 40.87 | — | 17.59 | force_limit | No | [Watch MP4](videos/trial_14.mp4) |
| 15 | [-0.84, +2.35] (2.50) | [-1.95, +0.07] (1.95) | 11.73 | 27.27 | 39.91 | Pass | No | [Watch MP4](videos/trial_15.mp4) |
| 16 | [+1.06, +1.18] (1.59) | [-1.33, -0.20] (1.35) | 10.45 | 26.13 | 39.88 | Pass | No | [Watch MP4](videos/trial_16.mp4) |
| 17 | [+0.07, +0.93] (0.93) | [-1.01, +1.36] (1.70) | 28.56 | 25.45 | 39.88 | Pass | No | [Watch MP4](videos/trial_17.mp4) |
| 18 | [+1.46, +0.53] (1.56) | [+2.58, +2.05] (3.29) | 30.54 | — | 23.78 | force_limit | No | [Watch MP4](videos/trial_18.mp4) |
| 19 | [-1.57, -1.07] (1.90) | [-3.01, +1.36] (3.30) | 33.42 | — | 15.34 | force_limit | No | [Watch MP4](videos/trial_19.mp4) |
| 20 | [+0.37, -1.66] (1.70) | [+2.00, +0.33] (2.03) | 7.72 | 26.23 | 39.88 | Pass | No | [Watch MP4](videos/trial_20.mp4) |
