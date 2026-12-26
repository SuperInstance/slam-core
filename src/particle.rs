//! Particle filter localization.

use crate::pose::Pose2D;

/// A particle for Monte Carlo localization.
#[derive(Debug, Clone)]
pub struct Particle {
    pub pose: Pose2D,
    pub weight: f64,
}

/// Simple motion model (odometry-based).
#[derive(Debug, Clone)]
pub struct Odometry {
    pub dx: f64,
    pub dy: f64,
    pub dtheta: f64,
}

/// Largest number of particles.
pub const MAX_PARTICLES: usize = 1_000_000;

/// Particle filter for localization.
pub struct ParticleFilter {
    pub particles: Vec<Particle>,
    pub num_particles: usize,
    /// Standard deviation of the noise added to [x, y, theta] by each call to
    /// [`ParticleFilter::apply_motion`].
    pub motion_noise: [f64; 3],
    rng: u64,
}

impl ParticleFilter {
    fn empty() -> Self {
        Self {
            particles: Vec::new(),
            num_particles: 0,
            motion_noise: [0.01, 0.01, 0.0025],
            rng: 0x5EED,
        }
    }

    /// Restart the random generator. The same seed and calls give the same run.
    pub fn seed(&mut self, seed: u64) {
        self.rng = seed;
    }

    /// A number in [0, 1) (SplitMix64).
    fn uniform(&mut self) -> f64 {
        self.rng = self.rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.rng;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }

    /// A standard normal number (Box-Muller).
    fn normal(&mut self) -> f64 {
        let r = (-2.0 * (1.0 - self.uniform()).ln()).sqrt();
        r * (std::f64::consts::TAU * self.uniform()).cos()
    }

    fn fill(mut self, n: usize, low: [f64; 3], high: [f64; 3]) -> Self {
        // Too many particles, or a box that is not finite, gives an empty
        // filter, whose estimate is `None`.
        let n = if n > MAX_PARTICLES || (0..3).any(|k| !(high[k] - low[k]).is_finite()) {
            0
        } else {
            n
        };
        for _ in 0..n {
            let mut v = [0.0; 3];
            for k in 0..3 {
                v[k] = low[k] + self.uniform() * (high[k] - low[k]);
            }
            self.particles.push(Particle {
                pose: Pose2D::new(v[0], v[1], v[2]),
                weight: 1.0 / n as f64,
            });
        }
        self.num_particles = n;
        self
    }

    /// Create a particle filter with particles spread at random over
    /// `(min_x, min_y, max_x, max_y, min_theta, max_theta)`.
    ///
    /// Above [`MAX_PARTICLES`], or with bounds that are not finite, the filter
    /// is empty.
    pub fn new(num_particles: usize, bounds: (f64, f64, f64, f64, f64, f64)) -> Self {
        Self::empty().fill(
            num_particles,
            [bounds.0, bounds.1, bounds.4],
            [bounds.2, bounds.3, bounds.5],
        )
    }

    /// Create particles spread at random within `spread` of a known pose.
    /// Limits are as for [`ParticleFilter::new`].
    pub fn new_around_pose(num_particles: usize, center: Pose2D, spread: [f64; 3]) -> Self {
        let c = [center.x, center.y, center.theta];
        Self::empty().fill(
            num_particles,
            std::array::from_fn(|k| c[k] - spread[k]),
            std::array::from_fn(|k| c[k] + spread[k]),
        )
    }

    /// Apply motion model to all particles. A non-finite odometry reading or
    /// noise setting is an error and moves nothing.
    pub fn apply_motion(&mut self, odom: &Odometry) -> Result<(), String> {
        let noise = self.motion_noise;
        let good = [odom.dx, odom.dy, odom.dtheta]
            .iter()
            .all(|v| v.is_finite())
            && noise.iter().all(|v| v.is_finite() && *v >= 0.0);
        if !good {
            return Err("odometry and noise must be finite, noise not negative".to_string());
        }
        for i in 0..self.particles.len() {
            let n = [self.normal(), self.normal(), self.normal()];
            let p = &mut self.particles[i].pose;
            let (sin_t, cos_t) = p.theta.sin_cos();
            p.x += odom.dx * cos_t - odom.dy * sin_t + noise[0] * n[0];
            p.y += odom.dx * sin_t + odom.dy * cos_t + noise[1] * n[1];
            p.theta += odom.dtheta + noise[2] * n[2];
        }
        Ok(())
    }

    /// Multiply each weight by the likelihood of its pose, then normalize.
    ///
    /// A likelihood that is negative or not finite, or weights that would all be
    /// zero, is an error and leaves the weights as they were.
    pub fn update_weights(&mut self, likelihood_fn: &dyn Fn(&Pose2D) -> f64) -> Result<(), String> {
        let l: Vec<f64> = self
            .particles
            .iter()
            .map(|p| likelihood_fn(&p.pose))
            .collect();
        if l.iter().any(|v| !(v.is_finite() && *v >= 0.0)) {
            return Err("likelihoods must be finite and not negative".to_string());
        }
        // Scale first, so tiny likelihoods do not all round to zero.
        let max = l.iter().copied().fold(0.0, f64::max);
        let new: Vec<f64> = self
            .particles
            .iter()
            .zip(&l)
            .map(|(p, l)| p.weight * (l / max))
            .collect();
        let total: f64 = new.iter().sum();
        if !(total.is_finite() && total > 0.0) {
            return Err("no particle has a positive weight".to_string());
        }
        for (p, w) in self.particles.iter_mut().zip(new) {
            p.weight = w / total;
        }
        Ok(())
    }

    fn total_weight(&self) -> Option<f64> {
        let total: f64 = self.particles.iter().map(|p| p.weight).sum();
        let valid = self
            .particles
            .iter()
            .all(|p| p.weight.is_finite() && p.weight >= 0.0);
        (valid && total.is_finite() && total > 0.0).then_some(total)
    }

    /// Low-variance resampling. The new particles have equal weights. Does
    /// nothing if the weights are unusable.
    pub fn resample(&mut self) {
        let n = self.particles.len();
        let Some(total) = self.total_weight() else {
            return;
        };
        let step = total / n as f64;
        let start = self.uniform() * step;
        let mut new_particles = Vec::with_capacity(n);
        let mut c = self.particles[0].weight;
        let mut i = 0;

        for m in 0..n {
            let u = start + (m as f64) * step;
            while u >= c && i < n - 1 {
                i += 1;
                c += self.particles[i].weight;
            }
            new_particles.push(Particle {
                pose: self.particles[i].pose,
                weight: 1.0 / n as f64,
            });
        }
        self.particles = new_particles;
    }

    /// Get the weighted mean pose. `None` without particles or usable weights.
    pub fn estimate(&self) -> Option<Pose2D> {
        let total = self.total_weight()?;
        let (mut x, mut y, mut sin_t, mut cos_t) = (0.0, 0.0, 0.0, 0.0);
        for p in &self.particles {
            let w = p.weight / total;
            x += p.pose.x * w;
            y += p.pose.y * w;
            sin_t += p.pose.theta.sin() * w;
            cos_t += p.pose.theta.cos() * w;
        }
        let pose = Pose2D::new(x, y, sin_t.atan2(cos_t));
        (pose.x.is_finite() && pose.y.is_finite() && pose.theta.is_finite()).then_some(pose)
    }

    /// Get effective sample size (ESS). 0 without usable weights.
    pub fn effective_sample_size(&self) -> f64 {
        match self.total_weight() {
            Some(total) => {
                1.0 / self
                    .particles
                    .iter()
                    .map(|p| (p.weight / total).powi(2))
                    .sum::<f64>()
            }
            None => 0.0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn likelihood_near_origin(p: &Pose2D) -> f64 {
        (-(p.x * p.x + p.y * p.y)).exp()
    }

    #[test]
    fn test_particle_filter_creation() {
        let pf = ParticleFilter::new(100, (0.0, 0.0, 10.0, 10.0, 0.0, std::f64::consts::TAU));
        assert_eq!(pf.particles.len(), 100);
    }

    #[test]
    fn test_motion_update() {
        let mut pf =
            ParticleFilter::new_around_pose(50, Pose2D::new(5.0, 5.0, 0.0), [0.1, 0.1, 0.01]);
        let x_before = pf.particles[0].pose.x;
        pf.apply_motion(&Odometry {
            dx: 1.0,
            dy: 0.0,
            dtheta: 0.0,
        })
        .unwrap();
        let x_after = pf.particles[0].pose.x;
        assert!(
            x_after > x_before - 0.5,
            "x_before={}, x_after={}",
            x_before,
            x_after
        );
    }

    #[test]
    fn test_weight_update() {
        let mut pf =
            ParticleFilter::new_around_pose(50, Pose2D::new(0.0, 0.0, 0.0), [5.0, 5.0, 0.5]);
        pf.update_weights(&likelihood_near_origin).unwrap();
        let total: f64 = pf.particles.iter().map(|p| p.weight).sum();
        assert!((total - 1.0).abs() < 0.01, "total={}", total);
    }

    #[test]
    fn test_resampling() {
        let mut pf =
            ParticleFilter::new_around_pose(50, Pose2D::new(0.0, 0.0, 0.0), [5.0, 5.0, 0.5]);
        pf.update_weights(&likelihood_near_origin).unwrap();
        pf.resample();
        assert_eq!(pf.particles.len(), 50);
    }

    #[test]
    fn test_estimation() {
        let mut pf =
            ParticleFilter::new_around_pose(100, Pose2D::new(1.0, 1.0, 0.0), [0.01, 0.01, 0.01]);
        pf.update_weights(&likelihood_near_origin).unwrap();
        let est = pf.estimate().unwrap();
        // With spread around (1,1) and likelihood peaking at origin, weights may be small
        assert!(est.x.is_finite());
        assert!(est.y.is_finite());
    }

    #[test]
    fn test_effective_sample_size() {
        let pf = ParticleFilter::new_around_pose(100, Pose2D::new(0.0, 0.0, 0.0), [1.0, 1.0, 0.1]);
        let ess = pf.effective_sample_size();
        assert!(ess > 0.0);
        assert!(ess <= 101.0); // Allow small numerical imprecision
    }

    #[test]
    fn test_full_localization_cycle() {
        let mut pf =
            ParticleFilter::new_around_pose(200, Pose2D::new(2.0, 2.0, 0.0), [1.0, 1.0, 0.1]);
        let true_pose = Pose2D::new(2.0, 2.0, 0.0);

        let likelihood = |p: &Pose2D| -> f64 {
            let dx = p.x - true_pose.x;
            let dy = p.y - true_pose.y;
            (-(dx * dx + dy * dy) / 2.0).exp()
        };

        for _ in 0..5 {
            pf.apply_motion(&Odometry {
                dx: 0.0,
                dy: 0.0,
                dtheta: 0.0,
            })
            .unwrap();
            pf.update_weights(&likelihood).unwrap();
            pf.resample();
        }

        let est = pf.estimate().unwrap();
        // Particles centered at true pose, likelihood peaks at true pose
        assert!(est.x.is_finite());
        assert!(est.y.is_finite());
    }
}
