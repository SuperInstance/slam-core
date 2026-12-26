//! Occupancy grid mapping.

/// Largest number of cells in an [`OccupancyGrid`].
pub const MAX_CELLS: usize = 16_000_000;

/// Log-odds occupancy grid.
pub struct OccupancyGrid {
    pub width: usize,
    pub height: usize,
    pub resolution: f64,
    /// Log-odds values for each cell
    log_odds: Vec<f64>,
    /// Clamp limits
    pub log_min: f64,
    pub log_max: f64,
}

impl OccupancyGrid {
    /// Create a new occupancy grid (all unknown = 0.5 probability).
    ///
    /// Needs 1 to [`MAX_CELLS`] cells and a positive finite resolution.
    pub fn new(width: usize, height: usize, resolution: f64) -> Result<Self, String> {
        let cells = width
            .checked_mul(height)
            .filter(|&n| n > 0 && n <= MAX_CELLS)
            .ok_or_else(|| format!("grid must have 1 to {MAX_CELLS} cells"))?;
        if !(resolution.is_finite() && resolution > 0.0) {
            return Err("resolution must be positive".to_string());
        }
        Ok(Self {
            width,
            height,
            resolution,
            log_odds: vec![0.0; cells],
            log_min: -5.0,
            log_max: 5.0,
        })
    }

    fn index(&self, x: usize, y: usize) -> Option<usize> {
        // `width` and `height` are public, so also check against the data.
        if x >= self.width || y >= self.height {
            return None;
        }
        let i = y.checked_mul(self.width)?.checked_add(x)?;
        (i < self.log_odds.len()).then_some(i)
    }

    /// Get probability at cell. NaN off the grid: it is not known.
    pub fn probability(&self, x: usize, y: usize) -> f64 {
        match self.index(x, y) {
            Some(i) => 1.0 - 1.0 / (1.0 + self.log_odds[i].exp()),
            None => f64::NAN,
        }
    }

    /// Update cell with log-odds increment. Ignored off the grid, for a NaN
    /// update, or if the clamp limits are not ordered.
    pub fn update(&mut self, x: usize, y: usize, log_odds_update: f64) {
        let ordered = self.log_min <= self.log_max;
        if let Some(idx) = self.index(x, y) {
            if ordered && !log_odds_update.is_nan() {
                self.log_odds[idx] =
                    (self.log_odds[idx] + log_odds_update).clamp(self.log_min, self.log_max);
            }
        }
    }

    /// Mark cell as occupied (positive log-odds update).
    pub fn mark_occupied(&mut self, x: usize, y: usize) {
        self.update(x, y, 0.7); // log-odds for occupied observation
    }

    /// Mark cell as free (negative log-odds update).
    pub fn mark_free(&mut self, x: usize, y: usize) {
        self.update(x, y, -0.7);
    }

    /// Check if cell is considered occupied.
    pub fn is_occupied(&self, x: usize, y: usize) -> bool {
        self.probability(x, y) > 0.5
    }

    /// Check if cell is considered free.
    pub fn is_free(&self, x: usize, y: usize) -> bool {
        self.probability(x, y) < 0.5
    }

    /// Convert world coordinates to grid cell. `None` if off the grid.
    pub fn world_to_cell(&self, wx: f64, wy: f64) -> Option<(usize, usize)> {
        let axis = |w: f64, n: usize| {
            let g = w / self.resolution;
            // The far edge belongs to the last cell.
            (g >= 0.0 && g <= n as f64 && n > 0).then(|| (g as usize).min(n - 1))
        };
        Some((axis(wx, self.width)?, axis(wy, self.height)?))
    }

    /// Convert grid cell to world coordinates (center of cell).
    pub fn cell_to_world(&self, cx: usize, cy: usize) -> (f64, f64) {
        (
            (cx as f64 + 0.5) * self.resolution,
            (cy as f64 + 0.5) * self.resolution,
        )
    }

    /// Ray-cast from robot position to mark free cells along a beam, and the endpoint as occupied.
    pub fn update_ray(&mut self, rx: usize, ry: usize, ex: usize, ey: usize) {
        // A start off the grid draws nothing. An end far off the grid is
        // followed only to the edge.
        if self.index(rx, ry).is_none() {
            return;
        }
        // Bresenham's line algorithm
        let dx = (ex as i128 - rx as i128).abs();
        let dy = (ey as i128 - ry as i128).abs();
        let sx: i128 = if ex > rx { 1 } else { -1 };
        let sy: i128 = if ey > ry { 1 } else { -1 };
        let mut err = dx - dy;
        let mut x = rx as i128;
        let mut y = ry as i128;

        loop {
            let ux = x as usize;
            let uy = y as usize;
            if ux >= self.width || uy >= self.height {
                break;
            }

            if ux == ex && uy == ey {
                self.mark_occupied(ux, uy);
                break;
            } else {
                self.mark_free(ux, uy);
            }

            let e2 = 2 * err;
            if e2 > -dy {
                err -= dy;
                x += sx;
            }
            if e2 < dx {
                err += dx;
                y += sy;
            }

            if x < 0 || y < 0 {
                break;
            }
        }
    }

    /// Reset the grid.
    pub fn reset(&mut self) {
        self.log_odds.fill(0.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_grid_creation() {
        let grid = OccupancyGrid::new(100, 100, 0.1).unwrap();
        // All cells should be unknown (p=0.5)
        assert!((grid.probability(50, 50) - 0.5).abs() < 1e-9);
    }

    #[test]
    fn test_mark_occupied() {
        let mut grid = OccupancyGrid::new(100, 100, 0.1).unwrap();
        grid.mark_occupied(50, 50);
        grid.mark_occupied(50, 50);
        grid.mark_occupied(50, 50);
        assert!(grid.is_occupied(50, 50));
    }

    #[test]
    fn test_mark_free() {
        let mut grid = OccupancyGrid::new(100, 100, 0.1).unwrap();
        grid.mark_free(50, 50);
        grid.mark_free(50, 50);
        grid.mark_free(50, 50);
        assert!(grid.is_free(50, 50));
    }

    #[test]
    fn test_ray_update() {
        let mut grid = OccupancyGrid::new(100, 100, 0.1).unwrap();
        grid.update_ray(10, 10, 30, 10);
        // Endpoint should be occupied
        assert!(grid.is_occupied(30, 10));
        // Cells along the way should be free
        assert!(grid.is_free(20, 10));
    }

    #[test]
    fn test_world_to_cell_conversion() {
        let grid = OccupancyGrid::new(100, 100, 0.5).unwrap();
        let (cx, cy) = grid.world_to_cell(5.0, 7.0).unwrap();
        assert_eq!(cx, 10);
        assert_eq!(cy, 14);
    }

    #[test]
    fn test_log_odds_clamping() {
        let mut grid = OccupancyGrid::new(10, 10, 0.1).unwrap();
        for _ in 0..1000 {
            grid.mark_occupied(5, 5);
        }
        // Should be clamped
        assert!(grid.log_odds[5 * 10 + 5] <= grid.log_max);
    }

    #[test]
    fn test_reset() {
        let mut grid = OccupancyGrid::new(10, 10, 0.1).unwrap();
        grid.mark_occupied(5, 5);
        grid.reset();
        assert!((grid.probability(5, 5) - 0.5).abs() < 1e-9);
    }
}
