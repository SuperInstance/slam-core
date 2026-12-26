# Changelog

## 0.2.0

- Resampling works for any particle positions and resets the weights to equal.
- Particles are spread at random, not along a line, and motion noise is random with the
  standard deviation you set. Default noise is `[0.01, 0.01, 0.0025]`.
- Weight updates multiply the prior weight, and refuse NaN, negative or all-zero likelihoods.
- Landmarks are associated by position. The same landmark seen from elsewhere no longer
  becomes a new one. Positions are running means.
- Off-grid cells are unknown. `OccupancyGrid::new`, `apply_motion` and `update_weights` return
  `Result`; `world_to_cell`, `estimate` and `associate_or_create` return `Option`.
- `normalize_angle` no longer loops forever on infinite input.
- Map similarity pairs landmarks one to one.
