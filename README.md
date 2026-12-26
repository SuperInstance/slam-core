# slam-core

Simultaneous Localization and Mapping (SLAM) primitives for robotics: occupancy grid mapping, particle filter localization, and landmark detection. Pure Rust, no external dependencies.

## Features

- **Occupancy Grid**: Log-odds mapping with ray casting (Bresenham)
- **Particle Filter**: Monte Carlo localization with low-variance resampling
- **Landmarks**: Positions from range-bearing scans (no feature extraction), data association by position, landmark DB
- **Maps**: 2D map representation, merging, submap coordinate transforms
- **Poses**: SE(2) pose composition, inversion, odometry, point transforms

These are building blocks. The crate does not run a joint SLAM loop for you.

## Version history

See CHANGELOG.md and crates.io.

## License

MIT
