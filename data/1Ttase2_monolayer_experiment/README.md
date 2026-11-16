# 1T-TaSe₂ monolayer, measured QPI

Createc spectroscopy grid of monolayer 1T-TaSe₂. The raw file is not in git (155 MB, over
GitHub's file limit); it is part of the data archive listed in the main README. Put it in this
folder to regenerate the model inputs; its SHA256 is below.

| File | `1T_TaSe2_monolayer.specgrid` (Createc grid, 155 MB) |
|---|---|
| SHA256 | `2a7669c5c7efb7d212659e797405fa84f3f326fde2cb7cbe8401833b53beae8a` |
| Grid | 122 × 122 spectra, every 2 image pixels of 153 DAC units: 2.89 Å nominal, 35.3 nm |
| Bias sweep | +750 → −750 mV, 3 mV steps (501 points, after 20 settling points at +750 mV) |
| Setpoint | 750 mV, 0.421 nA |
| Channels | 5: current, lock-in dI/dV, an empty one (bit 2), bit 10, tip height (bit 20) |
| Measured | not in the file (the 1T bilayer AC image of the same setup: 2025-03-17, ~4.3 K, lock-in 757 Hz) |

Layout (`fermidiffusion.createc.read_specgrid`, after the `ReadSpecGrid.m` reader of the measuring group):
a 1024-byte header of int32 fields, a table of 3 float32 per bias point (bias in mV, feedback
height, unused), then one spectrum per grid point with x fastest, each 501 + 20 points × 5
channels of float32. The nominal length unit (0.009447 Å per DAC unit) comes from a .dat header
of the same instrument; the √13 CDW peaks agree with it to 0.5 % (0.576 vs 0.573 1/Å).

Cleaning: `grids.GRIDS["1ttase2_monolayer"]` (crop, 22 defects, destreak, static peaks; reasons
there). Model inputs: `python -m fermidiffusion.tase2.grid_inputs --grid 1ttase2_monolayer --output inputs.npz`.
