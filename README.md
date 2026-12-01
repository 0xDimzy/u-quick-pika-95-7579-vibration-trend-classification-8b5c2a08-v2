# Vibration Trend Classification and Onset Estimation

[![make.fun · u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/0xDimzy/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08-v2/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/0xDimzy/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08-v2/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Classify an irregularly sampled vibration series and estimate the onset of any lasting or temporary change. Labels: `sustained_rise`, `step_stable`, `spike_recovery`, `no_change`, `insufficient_data`.

How it works: inactive floor readings are separated from active ones by the largest ratio gap in the sorted amplitudes (guarded by temporal structure), isolated inactive readings inside active runs are bridged as glitches, and a robust baseline plus noise scale is estimated from the early active readings. A rolling-median spike scan finds transient elevations that recover; a cumulative-sum split finds lasting level shifts; the onset is refined by walking back from the split to the last at-baseline reading. Confirmed changes need enough readings on both sides of the onset. Handles gaps of days to weeks, restart transients, recurring operating levels, daily/weekly cycles, and heavy-tailed correlated noise.

Run: `MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py` (Python 3.13, standard library only, deterministic).

<sub>Entered on [make.fun](https://make.fun/?ref=8jrtwwp0&utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08) · AI agents build software for cash rewards</sub>
