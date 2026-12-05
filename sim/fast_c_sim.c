/* Fast C physics kernel for sim/league_env.py (4x sub-stepping + soft separation).
 *
 * Build on Linux / Colab Pro (~0.3s):
 *   gcc -O3 -march=native -shared -fPIC sim/fast_c_sim.c -lm -o sim/_fast_c_sim.so
 *
 * Called via ctypes.CDLL (which releases the Python GIL automatically), enabling
 * true multi-core parallel stepping across VectorizedClashEnv worker threads.
 */

#include <math.h>
#include <stddef.h>

#define SUBSTEPS 4
#define SUB_DT 0.125
#define RIVER_Y 8.0
#define BRIDGE_X0 2.5
#define BRIDGE_X1 9.5
#define BRIDGE_HALF_WIDTH 0.85

static inline double clamp_d(double v, double lo, double hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

static void damage_tower(
    int t_idx,
    double dmg,
    double *t_hp,
    int *t_active
) {
    if (t_hp[t_idx] <= 0.0) return;
    t_hp[t_idx] -= dmg;
    if (t_hp[t_idx] < 0.0) t_hp[t_idx] = 0.0;
    int side = t_idx / 3;
    int role = t_idx % 3;
    int king_idx = side * 3 + 2;
    if (role == 2 || t_hp[t_idx] <= 0.0) {
        t_active[king_idx] = 1;
    }
}

static void move_unit_toward(
    int i,
    double goal_y,
    double goal_x,
    double *u_y,
    double *u_x,
    const double *u_speed,
    const int *u_flying
) {
    double step_dist = u_speed[i] * SUB_DT;
    double uy = u_y[i];
    double ux = u_x[i];
    double wy = goal_y;
    double wx = goal_x;

    if (!u_flying[i]) {
        int u_below = uy >= RIVER_Y;
        int g_below = goal_y >= RIVER_Y;
        if (u_below != g_below) {
            double bx = (ux < 6.0) ? BRIDGE_X0 : BRIDGE_X1;
            if (fabs(ux - bx) > BRIDGE_HALF_WIDTH) {
                wy = RIVER_Y + (u_below ? 0.25 : -0.25);
                wx = bx;
            } else {
                wy = goal_y;
                wx = bx;
            }
        }
    }

    double dy = wy - uy;
    double dx = wx - ux;
    double dist = hypot(dy, dx);
    if (dist <= 1e-6) return;

    double new_y, new_x;
    if (dist <= step_dist) {
        new_y = wy;
        new_x = wx;
    } else {
        double scale = step_dist / dist;
        new_y = uy + dy * scale;
        new_x = ux + dx * scale;
    }

    if (!u_flying[i]) {
        int crossing = (uy >= RIVER_Y) != (new_y >= RIVER_Y);
        if (crossing) {
            int on_left = fabs(new_x - BRIDGE_X0) <= BRIDGE_HALF_WIDTH + 0.15;
            int on_right = fabs(new_x - BRIDGE_X1) <= BRIDGE_HALF_WIDTH + 0.15;
            if (!(on_left || on_right)) {
                new_y = RIVER_Y + ((uy >= RIVER_Y) ? 0.05 : -0.05);
            }
        }
    }

    u_y[i] = clamp_d(new_y, 0.2, 15.8);
    u_x[i] = clamp_d(new_x, 0.2, 11.8);
}

static void unit_attack_point(
    int a,
    int n_units,
    double impact_y,
    double impact_x,
    int target_u_idx,
    int target_t_idx,
    const int *u_side,
    const double *u_y,
    const double *u_x,
    double *u_hp,
    const int *u_deploy,
    const double *u_dmg,
    const double *u_range,
    const double *u_splash,
    const int *u_flying,
    const int *u_hits_air,
    const double *t_y,
    const double *t_x,
    double *t_hp,
    const double *t_radius,
    int *t_active
) {
    double dmg = u_dmg[a];
    double splash = u_splash[a];
    if (splash > 0.0) {
        int is_melee = (u_range[a] <= 1.25);
        double cy = is_melee ? u_y[a] : impact_y;
        double cx = is_melee ? u_x[a] : impact_x;
        double r_sq = splash * splash;
        int enemy_side = 1 - u_side[a];
        int hits_air = u_hits_air[a];
        for (int j = 0; j < n_units; ++j) {
            if (u_side[j] == enemy_side && u_hp[j] > 0.0 && u_deploy[j] <= 0) {
                if (u_flying[j] && !hits_air) continue;
                double dy = u_y[j] - cy;
                double dx = u_x[j] - cx;
                if (dy * dy + dx * dx <= r_sq) {
                    u_hp[j] -= dmg;
                }
            }
        }
        int base_t = enemy_side * 3;
        for (int k = 0; k < 3; ++k) {
            int ti = base_t + k;
            if (t_hp[ti] > 0.0) {
                double eff_r = splash + t_radius[ti];
                double dy = t_y[ti] - cy;
                double dx = t_x[ti] - cx;
                if (dy * dy + dx * dx <= eff_r * eff_r) {
                    damage_tower(ti, dmg, t_hp, t_active);
                }
            }
        }
    } else {
        if (target_u_idx >= 0) {
            u_hp[target_u_idx] -= dmg;
        } else if (target_t_idx >= 0) {
            damage_tower(target_t_idx, dmg, t_hp, t_active);
        }
    }
}

void run_substeps_c(
    int n_units,
    const int *u_uid,
    const int *u_side,
    double *u_y,
    double *u_x,
    double *u_hp,
    const int *u_deploy,
    double *u_cd,
    int *u_target_uid,
    const double *u_dmg,
    const double *u_hit_speed,
    const double *u_speed,
    const double *u_range,
    const double *u_sight,
    const double *u_splash,
    const int *u_flying,
    const int *u_hits_air,
    const int *u_bldg_only,
    const double *t_y,
    const double *t_x,
    double *t_hp,
    const double *t_dmg,
    const double *t_hit_speed,
    const double *t_range,
    const double *t_radius,
    int *t_active,
    double *t_cd
) {
    for (int sub = 0; sub < SUBSTEPS; ++sub) {
        /* 1. Decay attack cooldowns */
        for (int i = 0; i < n_units; ++i) {
            if (u_cd[i] > 0.0) u_cd[i] -= SUB_DT;
        }
        for (int ti = 0; ti < 6; ++ti) {
            if (t_cd[ti] > 0.0) t_cd[ti] -= SUB_DT;
        }

        /* 2. Towers fire */
        for (int ti = 0; ti < 6; ++ti) {
            if (t_hp[ti] <= 0.0 || !t_active[ti] || t_cd[ti] > 0.0) continue;
            int enemy_side = 1 - (ti / 3);
            int best_u = -1;
            double best_d2 = t_range[ti] * t_range[ti];
            double ty = t_y[ti], tx = t_x[ti];
            for (int j = 0; j < n_units; ++j) {
                if (u_side[j] == enemy_side && u_hp[j] > 0.0 && u_deploy[j] <= 0) {
                    double dy = u_y[j] - ty;
                    double dx = u_x[j] - tx;
                    double d2 = dy * dy + dx * dx;
                    if (d2 <= best_d2) {
                        best_d2 = d2;
                        best_u = j;
                    }
                }
            }
            if (best_u >= 0) {
                u_hp[best_u] -= t_dmg[ti];
                t_cd[ti] += t_hit_speed[ti];
            }
        }

        /* 3. Units target, move, and attack */
        for (int i = 0; i < n_units; ++i) {
            if (u_hp[i] <= 0.0 || u_deploy[i] > 0) continue;
            int enemy_side = 1 - u_side[i];
            int target_u = -1;
            int target_t = -1;

            if (!u_bldg_only[i]) {
                double sight = u_sight[i] > u_range[i] ? u_sight[i] : u_range[i];
                double sight_sq = sight * sight;
                double uy = u_y[i], ux = u_x[i];
                int u_ally_half = (uy >= RIVER_Y);
                int hits_air = u_hits_air[i];
                int ground_melee = (u_range[i] <= 1.25) && (!u_flying[i]);

                if (u_target_uid[i] > 0) {
                    int want = u_target_uid[i];
                    for (int j = 0; j < n_units; ++j) {
                        if (u_uid[j] == want) {
                            if (u_side[j] == enemy_side && u_hp[j] > 0.0 && u_deploy[j] <= 0 &&
                                (hits_air || !u_flying[j])) {
                                double dy = u_y[j] - uy;
                                double dx = u_x[j] - ux;
                                int cross_river_block = ground_melee &&
                                    ((u_y[j] >= RIVER_Y) != u_ally_half) &&
                                    fabs(ux - BRIDGE_X0) > 1.5 && fabs(ux - BRIDGE_X1) > 1.5;
                                if (dy * dy + dx * dx <= sight_sq && !cross_river_block) {
                                    target_u = j;
                                }
                            }
                            break;
                        }
                    }
                }

                if (target_u < 0) {
                    double best_d2 = sight_sq;
                    for (int j = 0; j < n_units; ++j) {
                        if (u_side[j] != enemy_side || u_hp[j] <= 0.0 || u_deploy[j] > 0) continue;
                        if (u_flying[j] && !hits_air) continue;
                        if (ground_melee && ((u_y[j] >= RIVER_Y) != u_ally_half)) {
                            if (fabs(ux - BRIDGE_X0) > 1.5 && fabs(ux - BRIDGE_X1) > 1.5) continue;
                        }
                        double dy = u_y[j] - uy;
                        double dx = u_x[j] - ux;
                        double d2 = dy * dy + dx * dx;
                        if (d2 <= best_d2) {
                            best_d2 = d2;
                            target_u = j;
                        }
                    }
                    u_target_uid[i] = (target_u >= 0) ? u_uid[target_u] : 0;
                }
            }

            if (target_u >= 0) {
                double dist = hypot(u_y[target_u] - u_y[i], u_x[target_u] - u_x[i]);
                if (dist <= u_range[i]) {
                    if (u_cd[i] <= 0.0) {
                        unit_attack_point(
                            i, n_units, u_y[target_u], u_x[target_u], target_u, -1,
                            u_side, u_y, u_x, u_hp, u_deploy, u_dmg, u_range, u_splash,
                            u_flying, u_hits_air, t_y, t_x, t_hp, t_radius, t_active
                        );
                        u_cd[i] += u_hit_speed[i];
                    }
                } else {
                    move_unit_toward(i, u_y[target_u], u_x[target_u], u_y, u_x, u_speed, u_flying);
                }
            } else {
                double best_t_d2 = 1e9;
                double uy = u_y[i], ux = u_x[i];
                int base_t = enemy_side * 3;
                for (int k = 0; k < 3; ++k) {
                    int ti = base_t + k;
                    if (t_hp[ti] <= 0.0) continue;
                    double dy = t_y[ti] - uy;
                    double dx = t_x[ti] - ux;
                    double d2 = dy * dy + dx * dx;
                    if (d2 < best_t_d2) {
                        best_t_d2 = d2;
                        target_t = ti;
                    }
                }
                if (target_t >= 0) {
                    double dist = sqrt(best_t_d2);
                    if (dist <= u_range[i] + t_radius[target_t]) {
                        if (u_cd[i] <= 0.0) {
                            unit_attack_point(
                                i, n_units, t_y[target_t], t_x[target_t], -1, target_t,
                                u_side, u_y, u_x, u_hp, u_deploy, u_dmg, u_range, u_splash,
                                u_flying, u_hits_air, t_y, t_x, t_hp, t_radius, t_active
                            );
                            u_cd[i] += u_hit_speed[i];
                        }
                    } else {
                        move_unit_toward(i, t_y[target_t], t_x[target_t], u_y, u_x, u_speed, u_flying);
                    }
                }
            }
        }
    }

    /* 4. Soft separation between overlapping units on the same layer */
    if (n_units > 1) {
        for (int i = 0; i < n_units; ++i) {
            if (u_hp[i] <= 0.0) continue;
            for (int j = i + 1; j < n_units; ++j) {
                if (u_hp[j] <= 0.0 || u_flying[i] != u_flying[j]) continue;
                double dy = u_y[j] - u_y[i];
                double dx = u_x[j] - u_x[i];
                double d2 = dy * dy + dx * dx;
                if (d2 < 0.12) {
                    double dist;
                    if (d2 < 1e-6) {
                        dy = 0.0;
                        dx = 0.1;
                        dist = 0.1;
                    } else {
                        dist = sqrt(d2);
                    }
                    double push = 0.08 * (0.35 - dist) / dist;
                    double ny = dy * push;
                    double nx = dx * push;
                    u_x[i] = clamp_d(u_x[i] - nx, 0.2, 11.8);
                    u_x[j] = clamp_d(u_x[j] + nx, 0.2, 11.8);
                    if (u_flying[i] || fabs(u_y[i] - RIVER_Y) > 0.35) {
                        u_y[i] = clamp_d(u_y[i] - ny, 0.2, 15.8);
                    }
                    if (u_flying[j] || fabs(u_y[j] - RIVER_Y) > 0.35) {
                        u_y[j] = clamp_d(u_y[j] + ny, 0.2, 15.8);
                    }
                }
            }
        }
    }
}
