# 1H-NbSe₂ measured QPI

Raw STM grid spectroscopy of monolayer 1H-NbSe₂ (the file headers do not name the material).
The raw file is not in git; it is part of the data archive listed in the main README. Put it in
this folder to regenerate the model inputs; its SHA256 is below.

| File | `Grid Spectroscopy001.3ds` (Nanonis grid, 48 MB) |
|---|---|
| SHA256 | `2605ac727ec0d6f26e182bcb53622b62474e7f3f804831801775b5bcf0307bcc` |
| Measured | 2019-10-29 23:18 to 2019-10-30 17:53 |
| Conditions | 4 K, 5 mV lock-in, 20 ms integration time (header comment) |
| Substrate | HOPG (not in the file header) |
| Grid | 220 × 220 px over 20 × 20 nm, scan angle 0° |
| Bias sweep | +400 mV → −50 mV, 46 points (10 mV steps), Z-controller held |
| Channels | Current, Bias, Z, LIX 1 omega (dI/dV), LIY 1 omega |

Record layout: an ASCII header ending in `:HEADER_END:`, then for each pixel 17 big-endian
float32 parameters (sweep start, sweep end, X, Y, Z, ...) followed by 5 channels × 46
points. The header has no lock-in or setpoint block, unlike the TaSe₂ file.
