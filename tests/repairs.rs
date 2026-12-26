use robo_slam_core::{landmark::*, map::*, occupancy::*, particle::*, pose::*};

#[test]
fn resampling_equal_weights_keeps_every_particle() {
    let mut f = ParticleFilter::new(10, (1.0, 0.0, 11.0, 10.0, 0.0, 1.0));
    f.resample();
    let mut xs: Vec<u64> = f.particles.iter().map(|p| p.pose.x.to_bits()).collect();
    xs.sort();
    xs.dedup();
    assert_eq!(xs.len(), 10);
}

#[test]
fn resampled_particles_have_equal_weight() {
    let mut f = ParticleFilter::new(10, (0.0, 0.0, 10.0, 10.0, 0.0, 1.0));
    f.update_weights(&|p| p.x + 0.1).unwrap();
    f.resample();
    assert!(f.particles.iter().all(|p| (p.weight - 0.1).abs() < 1e-12));
}

#[test]
fn particles_fill_the_box_not_a_line() {
    for f in [
        ParticleFilter::new(200, (0.0, 0.0, 1.0, 1.0, 0.0, 1.0)),
        ParticleFilter::new_around_pose(200, Pose2D::new(0.5, 0.5, 0.0), [0.5, 0.5, 0.1]),
    ] {
        let corner = |a: bool, b: bool| {
            f.particles
                .iter()
                .any(|p| (p.pose.x > 0.5) == a && (p.pose.y > 0.5) == b)
        };
        assert!(corner(true, false) && corner(false, true) && corner(true, true));
    }
}

#[test]
fn copies_of_a_particle_separate_when_they_move() {
    let mut f = ParticleFilter::new_around_pose(5, Pose2D::new(1.0, 1.0, 0.0), [0.0; 3]);
    f.apply_motion(&Odometry {
        dx: 1.0,
        dy: 0.0,
        dtheta: 0.0,
    })
    .unwrap();
    assert!(f.particles[0].pose.x != f.particles[1].pose.x);
}

#[test]
fn a_landmark_seen_from_closer_is_the_same_landmark() {
    let mut db = LandmarkDB::new();
    for x in [0.0, 3.0] {
        for l in detect_landmarks_from_scan(x, 0.0, 0.0, &[(5.0 - x, 0.0)], 10.0) {
            db.associate_or_create(&l).unwrap();
        }
    }
    assert_eq!(db.len(), 1);
}

#[test]
fn a_cell_off_the_grid_is_not_known() {
    let mut g = OccupancyGrid::new(3, 3, 1.0).unwrap();
    g.mark_occupied(0, 1);
    assert!(!g.is_occupied(3, 0));
}

#[test]
fn one_landmark_cannot_match_two() {
    let mut a = Map2D::new((0.0, 0.0, 1.0, 1.0));
    let mut b = a.clone();
    for x in [0.0, 0.1] {
        a.add_landmark(Landmark::new(x, 0.0, vec![]));
    }
    for x in [0.0, 9.0] {
        b.add_landmark(Landmark::new(x, 0.0, vec![]));
    }
    assert_eq!(a.similarity(&b, 0.5), 0.5);
}

#[test]
fn angles_normalize_without_looping() {
    assert!(Pose2D::normalize_angle(f64::INFINITY).is_nan());
    for i in -500..500 {
        let a = i as f64 * 0.37;
        let n = Pose2D::normalize_angle(a);
        assert!(n.abs() <= std::f64::consts::PI);
        assert!((n.sin() - a.sin()).abs() < 1e-9 && (n.cos() - a.cos()).abs() < 1e-9);
    }
}

#[test]
fn impossible_updates_are_refused() {
    let mut f = ParticleFilter::new(5, (0.0, 0.0, 1.0, 1.0, 0.0, 1.0));
    assert!(f.update_weights(&|_| 0.0).is_err());
    assert!(f.update_weights(&|_| f64::NAN).is_err());
    assert!((f.effective_sample_size() - 5.0).abs() < 1e-9);
    f.update_weights(&|_| 1e-320).unwrap();
    assert!(ParticleFilter::new(0, (0.0, 0.0, 1.0, 1.0, 0.0, 1.0))
        .estimate()
        .is_none());
    assert!(OccupancyGrid::new(0, 3, 1.0).is_err());
}

#[test]
fn motion_noise_has_the_stated_spread() {
    let mut f = ParticleFilter::new_around_pose(20_000, Pose2D::new(0.0, 0.0, 0.0), [0.0; 3]);
    f.motion_noise = [0.3, 0.0, 0.0];
    f.apply_motion(&Odometry {
        dx: 0.0,
        dy: 0.0,
        dtheta: 0.0,
    })
    .unwrap();
    let var: f64 = f.particles.iter().map(|p| p.pose.x * p.pose.x).sum::<f64>() / 20_000.0;
    assert!((var.sqrt() - 0.3).abs() < 0.01, "{}", var.sqrt());
}
