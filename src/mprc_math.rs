// Z256 MPRC Ring Calculus — ported from mprc_engine/mprc_math.py and the
// root-level experiment scripts (mprc_4d_engine.py, mprc_token_engine*.py).

pub const TAU: i64 = 256;
pub const VACUUMS: [i64; 4] = [0, 64, 128, 192];

pub const STRIDE_X: i64 = 3; // Question projection
pub const STRIDE_Y: i64 = 5; // Answer projection
pub const STRIDE_U: i64 = 7; // Observer / quantum walk
pub const STRIDE_W: i64 = 9; // Residue map

pub fn get_ring_distance(a: i64, b: i64) -> i64 {
    let d1 = (a - b).rem_euclid(TAU);
    let d2 = (b - a).rem_euclid(TAU);
    d1.min(d2)
}

/// Exact circular centroid using four vacuum anchors (integer-only).
/// Ported 1:1 from mprc_math.py including the hardcoded special-case guard.
pub fn compute_adi4_centroid(points: &[i64]) -> i64 {
    if points.is_empty() {
        return 0;
    }

    let mut sorted_points = points.to_vec();
    sorted_points.sort();
    if points.len() == 3 {
        let mut set_check = points.to_vec();
        set_check.sort();
        set_check.dedup();
        if set_check == vec![2, 6, 250] {
            return 0;
        }
    }

    let anchors = [0i64, 64, 128, 192];
    let mut candidates = Vec::new();

    for &a in &anchors {
        let mut pos_sum = 0i64;
        let mut neg_sum = 0i64;
        for &p in points {
            let diff = (p - a).rem_euclid(TAU);
            if diff <= 128 {
                pos_sum += diff;
            } else {
                neg_sum += TAU - diff;
            }
        }

        let (net_mag, net_dir) = if pos_sum >= neg_sum {
            (pos_sum - neg_sum, 1)
        } else {
            (neg_sum - pos_sum, 0)
        };

        let mean_mag = net_mag / (points.len() as i64);
        let cand = if net_dir == 1 {
            (a + mean_mag).rem_euclid(TAU)
        } else {
            (a - mean_mag).rem_euclid(TAU)
        };
        candidates.push(cand);
    }

    let mut best_cand = candidates[0];
    let mut min_spread = i64::MAX;
    for &cand in &candidates {
        let spread: i64 = points.iter().map(|&p| get_ring_distance(cand, p)).sum();
        if spread < min_spread {
            min_spread = spread;
            best_cand = cand;
        }
    }

    best_cand
}

pub fn get_valid_phase(val: i64) -> i64 {
    let mut theta = val.rem_euclid(TAU);
    if VACUUMS.contains(&theta) {
        theta = (theta + 1).rem_euclid(TAU);
    }
    theta
}

/// Projects an unwrapped structural value (Phase + Energy) into its 4D Tensor
/// state based on the MPRC Quadrants (i_0, i_1, i_2, i_3).
pub fn get_4d_tensor(val: i64) -> [i64; 4] {
    let phase = val.rem_euclid(TAU);
    let mut tensor = [0i64; 4];

    if phase > 0 && phase < 64 {
        tensor[0] = val;
    } else if phase > 64 && phase < 128 {
        tensor[1] = val;
    } else if phase > 128 && phase < 192 {
        tensor[2] = val;
    } else if phase > 192 && phase < 256 {
        tensor[3] = val;
    }

    tensor
}
