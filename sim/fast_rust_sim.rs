// Native Rust physics kernel for sim/league_env.py (4x sub-stepping + soft separation).
// Exports the exact C ABI symbol `run_substeps_c` loaded by sim/fast_sim.py via ctypes.CDLL
// (which releases the Python GIL automatically across VectorizedClashEnv worker threads).
//
// Build on Windows / Linux / macOS:
//   rustc --crate-type=cdylib -C opt-level=3 sim/fast_rust_sim.rs -o sim/_fast_c_sim.dll

use std::os::raw::{c_double, c_int};

const SUBSTEPS: usize = 4;
const SUB_DT: f64 = 0.125;
const RIVER_Y: f64 = 8.0;
const BRIDGE_X0: f64 = 2.5;
const BRIDGE_X1: f64 = 9.5;
const BRIDGE_HALF_WIDTH: f64 = 0.85;

#[inline(always)]
fn clamp_f64(v: f64, lo: f64, hi: f64) -> f64 {
    if v < lo {
        lo
    } else if v > hi {
        hi
    } else {
        v
    }
}

#[inline(always)]
unsafe fn damage_tower(t_idx: usize, dmg: f64, t_hp: *mut c_double, t_active: *mut c_int) {
    let hp = *t_hp.add(t_idx);
    if hp <= 0.0 {
        return;
    }
    let next_hp = (hp - dmg).max(0.0);
    *t_hp.add(t_idx) = next_hp;
    let side = t_idx / 3;
    let role = t_idx % 3;
    let king_idx = side * 3 + 2;
    if role == 2 || next_hp <= 0.0 {
        *t_active.add(king_idx) = 1;
    }
}

#[inline(always)]
unsafe fn move_unit_toward(
    i: usize,
    goal_y: f64,
    goal_x: f64,
    u_y: *mut c_double,
    u_x: *mut c_double,
    u_speed: *const c_double,
    u_flying: *const c_int,
) {
    let step_dist = *u_speed.add(i) * SUB_DT;
    let uy = *u_y.add(i);
    let ux = *u_x.add(i);
    let mut wy = goal_y;
    let mut wx = goal_x;
    let flying = *u_flying.add(i) != 0;

    if !flying {
        let u_below = uy >= RIVER_Y;
        let g_below = goal_y >= RIVER_Y;
        if u_below != g_below {
            let bx = if ux < 6.0 { BRIDGE_X0 } else { BRIDGE_X1 };
            if (ux - bx).abs() > BRIDGE_HALF_WIDTH {
                wy = RIVER_Y + if u_below { 0.25 } else { -0.25 };
                wx = bx;
            } else {
                wy = goal_y;
                wx = bx;
            }
        }
    }

    let dy = wy - uy;
    let dx = wx - ux;
    let dist = dy.hypot(dx);
    if dist <= 1e-6 {
        return;
    }

    let (mut new_y, new_x) = if dist <= step_dist {
        (wy, wx)
    } else {
        let scale = step_dist / dist;
        (uy + dy * scale, ux + dx * scale)
    };

    if !flying {
        let crossing = (uy >= RIVER_Y) != (new_y >= RIVER_Y);
        if crossing {
            let on_left = (new_x - BRIDGE_X0).abs() <= BRIDGE_HALF_WIDTH + 0.15;
            let on_right = (new_x - BRIDGE_X1).abs() <= BRIDGE_HALF_WIDTH + 0.15;
            if !(on_left || on_right) {
                new_y = RIVER_Y + if uy >= RIVER_Y { 0.05 } else { -0.05 };
            }
        }
    }

    *u_y.add(i) = clamp_f64(new_y, 0.2, 15.8);
    *u_x.add(i) = clamp_f64(new_x, 0.2, 11.8);
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn unit_attack_point(
    a: usize,
    n_units: usize,
    impact_y: f64,
    impact_x: f64,
    target_u_idx: isize,
    target_t_idx: isize,
    u_side: *const c_int,
    u_y: *const c_double,
    u_x: *const c_double,
    u_hp: *mut c_double,
    u_deploy: *const c_int,
    u_dmg: *const c_double,
    u_range: *const c_double,
    u_splash: *const c_double,
    u_flying: *const c_int,
    u_hits_air: *const c_int,
    t_y: *const c_double,
    t_x: *const c_double,
    t_hp: *mut c_double,
    t_radius: *const c_double,
    t_active: *mut c_int,
) {
    let dmg = *u_dmg.add(a);
    let splash = *u_splash.add(a);
    if splash > 0.0 {
        let is_melee = *u_range.add(a) <= 1.25;
        let cy = if is_melee { *u_y.add(a) } else { impact_y };
        let cx = if is_melee { *u_x.add(a) } else { impact_x };
        let r_sq = splash * splash;
        let enemy_side = 1 - *u_side.add(a);
        let hits_air = *u_hits_air.add(a) != 0;
        for j in 0..n_units {
            if *u_side.add(j) == enemy_side && *u_hp.add(j) > 0.0 && *u_deploy.add(j) <= 0 {
                if *u_flying.add(j) != 0 && !hits_air {
                    continue;
                }
                let dy = *u_y.add(j) - cy;
                let dx = *u_x.add(j) - cx;
                if dy * dy + dx * dx <= r_sq {
                    *u_hp.add(j) -= dmg;
                }
            }
        }
        let base_t = (enemy_side as usize) * 3;
        for k in 0..3 {
            let ti = base_t + k;
            if *t_hp.add(ti) > 0.0 {
                let eff_r = splash + *t_radius.add(ti);
                let dy = *t_y.add(ti) - cy;
                let dx = *t_x.add(ti) - cx;
                if dy * dy + dx * dx <= eff_r * eff_r {
                    damage_tower(ti, dmg, t_hp, t_active);
                }
            }
        }
    } else if target_u_idx >= 0 {
        *u_hp.add(target_u_idx as usize) -= dmg;
    } else if target_t_idx >= 0 {
        damage_tower(target_t_idx as usize, dmg, t_hp, t_active);
    }
}

#[allow(clippy::too_many_arguments)]
#[no_mangle]
pub unsafe extern "C" fn run_substeps_c(
    n_units_in: c_int,
    u_uid: *const c_int,
    u_side: *const c_int,
    u_y: *mut c_double,
    u_x: *mut c_double,
    u_hp: *mut c_double,
    u_deploy: *const c_int,
    u_cd: *mut c_double,
    u_target_uid: *mut c_int,
    u_dmg: *const c_double,
    u_hit_speed: *const c_double,
    u_speed: *const c_double,
    u_range: *const c_double,
    u_sight: *const c_double,
    u_splash: *const c_double,
    u_flying: *const c_int,
    u_hits_air: *const c_int,
    u_bldg_only: *const c_int,
    t_y: *const c_double,
    t_x: *const c_double,
    t_hp: *mut c_double,
    t_dmg: *const c_double,
    t_hit_speed: *const c_double,
    t_range: *const c_double,
    t_radius: *const c_double,
    t_active: *mut c_int,
    t_cd: *mut c_double,
) {
    let n_units = if n_units_in > 0 { n_units_in as usize } else { 0 };

    for _sub in 0..SUBSTEPS {
        // 1. Decay attack cooldowns
        for i in 0..n_units {
            if *u_cd.add(i) > 0.0 {
                *u_cd.add(i) -= SUB_DT;
            }
        }
        for ti in 0..6 {
            if *t_cd.add(ti) > 0.0 {
                *t_cd.add(ti) -= SUB_DT;
            }
        }

        // 2. Towers fire
        for ti in 0..6 {
            if *t_hp.add(ti) <= 0.0 || *t_active.add(ti) == 0 || *t_cd.add(ti) > 0.0 {
                continue;
            }
            let enemy_side = 1 - ((ti / 3) as c_int);
            let mut best_u: isize = -1;
            let mut best_d2 = *t_range.add(ti) * *t_range.add(ti);
            let ty = *t_y.add(ti);
            let tx = *t_x.add(ti);
            for j in 0..n_units {
                if *u_side.add(j) == enemy_side && *u_hp.add(j) > 0.0 && *u_deploy.add(j) <= 0 {
                    let dy = *u_y.add(j) - ty;
                    let dx = *u_x.add(j) - tx;
                    let d2 = dy * dy + dx * dx;
                    if d2 <= best_d2 {
                        best_d2 = d2;
                        best_u = j as isize;
                    }
                }
            }
            if best_u >= 0 {
                *u_hp.add(best_u as usize) -= *t_dmg.add(ti);
                *t_cd.add(ti) += *t_hit_speed.add(ti);
            }
        }

        // 3. Units target, move, and attack
        for i in 0..n_units {
            if *u_hp.add(i) <= 0.0 || *u_deploy.add(i) > 0 {
                continue;
            }
            let enemy_side = 1 - *u_side.add(i);
            let mut target_u: isize = -1;
            let mut target_t: isize = -1;

            if *u_bldg_only.add(i) == 0 {
                let sight = (*u_sight.add(i)).max(*u_range.add(i));
                let sight_sq = sight * sight;
                let uy = *u_y.add(i);
                let ux = *u_x.add(i);
                let u_ally_half = uy >= RIVER_Y;
                let hits_air = *u_hits_air.add(i) != 0;
                let ground_melee = (*u_range.add(i) <= 1.25) && (*u_flying.add(i) == 0);

                if *u_target_uid.add(i) > 0 {
                    let want = *u_target_uid.add(i);
                    for j in 0..n_units {
                        if *u_uid.add(j) == want {
                            if *u_side.add(j) == enemy_side
                                && *u_hp.add(j) > 0.0
                                && *u_deploy.add(j) <= 0
                                && (hits_air || *u_flying.add(j) == 0)
                            {
                                let dy = *u_y.add(j) - uy;
                                let dx = *u_x.add(j) - ux;
                                let cross_river_block = ground_melee
                                    && ((*u_y.add(j) >= RIVER_Y) != u_ally_half)
                                    && (ux - BRIDGE_X0).abs() > 1.5
                                    && (ux - BRIDGE_X1).abs() > 1.5;
                                if dy * dy + dx * dx <= sight_sq && !cross_river_block {
                                    target_u = j as isize;
                                }
                            }
                            break;
                        }
                    }
                }

                if target_u < 0 {
                    let mut best_d2 = sight_sq;
                    for j in 0..n_units {
                        if *u_side.add(j) != enemy_side
                            || *u_hp.add(j) <= 0.0
                            || *u_deploy.add(j) > 0
                        {
                            continue;
                        }
                        if *u_flying.add(j) != 0 && !hits_air {
                            continue;
                        }
                        if ground_melee && ((*u_y.add(j) >= RIVER_Y) != u_ally_half) {
                            if (ux - BRIDGE_X0).abs() > 1.5 && (ux - BRIDGE_X1).abs() > 1.5 {
                                continue;
                            }
                        }
                        let dy = *u_y.add(j) - uy;
                        let dx = *u_x.add(j) - ux;
                        let d2 = dy * dy + dx * dx;
                        if d2 <= best_d2 {
                            best_d2 = d2;
                            target_u = j as isize;
                        }
                    }
                    *u_target_uid.add(i) = if target_u >= 0 {
                        *u_uid.add(target_u as usize)
                    } else {
                        0
                    };
                }
            }

            if target_u >= 0 {
                let tu = target_u as usize;
                let dist = (*u_y.add(tu) - *u_y.add(i)).hypot(*u_x.add(tu) - *u_x.add(i));
                if dist <= *u_range.add(i) {
                    if *u_cd.add(i) <= 0.0 {
                        unit_attack_point(
                            i,
                            n_units,
                            *u_y.add(tu),
                            *u_x.add(tu),
                            target_u,
                            -1,
                            u_side,
                            u_y,
                            u_x,
                            u_hp,
                            u_deploy,
                            u_dmg,
                            u_range,
                            u_splash,
                            u_flying,
                            u_hits_air,
                            t_y,
                            t_x,
                            t_hp,
                            t_radius,
                            t_active,
                        );
                        *u_cd.add(i) += *u_hit_speed.add(i);
                    }
                } else {
                    move_unit_toward(i, *u_y.add(tu), *u_x.add(tu), u_y, u_x, u_speed, u_flying);
                }
            } else {
                let mut best_t_d2 = 1e9_f64;
                let uy = *u_y.add(i);
                let ux = *u_x.add(i);
                let base_t = (enemy_side as usize) * 3;
                for k in 0..3 {
                    let ti = base_t + k;
                    if *t_hp.add(ti) <= 0.0 {
                        continue;
                    }
                    let dy = *t_y.add(ti) - uy;
                    let dx = *t_x.add(ti) - ux;
                    let d2 = dy * dy + dx * dx;
                    if d2 < best_t_d2 {
                        best_t_d2 = d2;
                        target_t = ti as isize;
                    }
                }
                if target_t >= 0 {
                    let tt = target_t as usize;
                    let dist = best_t_d2.sqrt();
                    if dist <= *u_range.add(i) + *t_radius.add(tt) {
                        if *u_cd.add(i) <= 0.0 {
                            unit_attack_point(
                                i,
                                n_units,
                                *t_y.add(tt),
                                *t_x.add(tt),
                                -1,
                                target_t,
                                u_side,
                                u_y,
                                u_x,
                                u_hp,
                                u_deploy,
                                u_dmg,
                                u_range,
                                u_splash,
                                u_flying,
                                u_hits_air,
                                t_y,
                                t_x,
                                t_hp,
                                t_radius,
                                t_active,
                            );
                            *u_cd.add(i) += *u_hit_speed.add(i);
                        }
                    } else {
                        move_unit_toward(i, *t_y.add(tt), *t_x.add(tt), u_y, u_x, u_speed, u_flying);
                    }
                }
            }
        }
    }

    // 4. Soft separation between overlapping units on the same layer
    if n_units > 1 {
        for i in 0..n_units {
            if *u_hp.add(i) <= 0.0 {
                continue;
            }
            for j in (i + 1)..n_units {
                if *u_hp.add(j) <= 0.0 || *u_flying.add(i) != *u_flying.add(j) {
                    continue;
                }
                let mut dy = *u_y.add(j) - *u_y.add(i);
                let mut dx = *u_x.add(j) - *u_x.add(i);
                let d2 = dy * dy + dx * dx;
                if d2 < 0.12 {
                    let dist = if d2 < 1e-6 {
                        dy = 0.0;
                        dx = 0.1;
                        0.1
                    } else {
                        d2.sqrt()
                    };
                    let push = 0.08 * (0.35 - dist) / dist;
                    let ny = dy * push;
                    let nx = dx * push;
                    *u_x.add(i) = clamp_f64(*u_x.add(i) - nx, 0.2, 11.8);
                    *u_x.add(j) = clamp_f64(*u_x.add(j) + nx, 0.2, 11.8);
                    if *u_flying.add(i) != 0 || (*u_y.add(i) - RIVER_Y).abs() > 0.35 {
                        *u_y.add(i) = clamp_f64(*u_y.add(i) - ny, 0.2, 15.8);
                    }
                    if *u_flying.add(j) != 0 || (*u_y.add(j) - RIVER_Y).abs() > 0.35 {
                        *u_y.add(j) = clamp_f64(*u_y.add(j) + ny, 0.2, 15.8);
                    }
                }
            }
        }
    }
}
