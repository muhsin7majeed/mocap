# Experiment 01: can consumer cameras give usable game mocap?

Known animation -> virtual cameras -> pose tracker -> whole-clip solver -> compare with the original.
The solver estimates camera positions, focal length, sync and joint motion together. No calibration board.

## Rendered mannequin video, real MediaPipe tracker (one 4.5 s clip)
| Capture | Mean joint error | Worst 5% above | Joint angle error |
|---|---|---|---|
| 1 camera | 11.8 cm | 26.2 cm | 11.4 deg |
| 1 camera, 3 repeated takes (6 deg / 4 cm variation) | 4.3 cm | 8.6 cm | 5.7 deg |
| 2 cameras together, 80 deg apart | 3.1 cm | 5.9 cm | 4.1 deg |
| 3 cameras together | 2.7 cm | 5.3 cm | 4.1 deg |
| 2 cameras, perfect 2D tracking | 0.8 cm | 2.1 cm | 0.8 deg |

## Learned
- With two or more cameras the 2D tracker is the bottleneck: perfect 2D gives 0.8 cm.
- Tracker 3D output has a generic body size. It must be rescaled to the performer (`solve`, `body_len`).
- Constant landmark->joint offsets (`calib.py`) were tried and made results worse. Not used.
- Repeated takes only help if the performances match; "loose" repeats approach single-camera quality.

## Not tested
Real people, rooms, clothing, lens distortion, rolling shutter, large sync offsets, props hiding the body.
Leg length is given exactly in the rendered test. The size of variation between repeated takes is assumed.
The mannequin has no face or clothes, which may make tracking harder or easier than a person.

## Files
`rig.py` ground truth, `sim.py` simulated tracker, `solver.py` solver, `takes.py` simulated comparison,
`bake.py`/`bake_cal.py`/`render.py`/`track_real.py` rendered videos, `real.py`/`diag.py` real-tracker results, `video.py` overlay.
