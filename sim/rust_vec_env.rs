// Full standalone Rust vectorized Clash Royale simulator (zero external crates).
// Compiles in ~2 seconds via:
//   rustc --crate-type=cdylib -C opt-level=3 -C target-cpu=native sim/rust_vec_env.rs -o sim/_rust_vec_env.dll
//
// Steps N environments in parallel using std::thread::scope (zero Python GIL),
// executes scripted opponents, physics (4x sub-steps + soft separation), spells,
// rewards + PBRS, auto-resets, and writes observations directly into contiguous
// NumPy buffers:
//   spatial   [N, 14, 16, 12] f32
//   global    [N, 20]         f32
//   card_mask [N, 5]          u8
//   tile_mask [N, 8, 12]      u8
//   rewards   [N]             f32
//   dones     [N]             u8
//   wins      [N]             f32
//   opp_elix  [N]             f32
//   opp_hand  [N, 8]          f32

use std::os::raw::{c_float, c_int};
use std::slice;
use std::thread;

const ARENA_ROWS: usize = 16;
const ARENA_COLS: usize = 12;
const TACTICAL_ROWS: usize = 8;
const TACTICAL_COLS: usize = 12;
const NUM_CARDS: usize = 8;
const SUBSTEPS: usize = 4;
const SUB_DT: f64 = 0.125;
const RIVER_Y: f64 = 8.0;
const BRIDGE_X0: f64 = 2.5;
const BRIDGE_X1: f64 = 9.5;
const BRIDGE_HALF_WIDTH: f64 = 0.85;

const REGULATION_TICKS: i32 = 360;
const DOUBLE_ELIXIR_TICK: i32 = 240;
const MAX_TICKS: i32 = 480;

const STARTING_ELIXIR: f64 = 5.0;
const ELIXIR_MAX: f64 = 10.0;
const ELIXIR_REGEN_1X: f64 = 0.178;
const ELIXIR_REGEN_2X: f64 = 0.357;
const PLAY_NORM_TICKS: f64 = 20.0;

const PRINCESS_MAX_HP: f64 = 3052.0;
const PRINCESS_DAMAGE: f64 = 109.0;
const PRINCESS_HIT_SPEED: f64 = 0.8;
const PRINCESS_RANGE: f64 = 4.25;
const PRINCESS_RADIUS: f64 = 1.0;

const KING_MAX_HP: f64 = 4824.0;
const KING_DAMAGE: f64 = 109.0;
const KING_HIT_SPEED: f64 = 1.0;
const KING_RANGE: f64 = 4.0;
const KING_RADIUS: f64 = 1.1;

const PBRS_CROWN_WEIGHT: f64 = 0.25;
const PBRS_TOWER_WEIGHT: f64 = 0.15;
const PBRS_ELIXIR_WEIGHT: f64 = 0.05;
const FIREBALL_KNOCKBACK: f64 = 1.0;
const KNOCKBACK_HP_LIMIT: f64 = 3000.0;

#[derive(Clone, Copy)]
struct CardSpec {
    cost: i32,
    is_spell: bool,
    channel: i32,
    spawn_count: usize,
    hp: f64,
    damage: f64,
    hit_speed: f64,
    speed: f64,
    attack_range: f64,
    sight_range: f64,
    splash_radius: f64,
    flying: bool,
    hits_air: bool,
    bldg_only: bool,
    deploy_ticks: i32,
    spell_radius: f64,
    spell_tower_damage: f64,
    spell_base_ticks: i32,
    is_fireball: bool,
}

// Locked 8-card deck matching contracts/state_schema.json and sim/league_env.py:
// 0: knight, 1: archers, 2: giant, 3: musketeer, 4: valkyrie, 5: minions, 6: fireball, 7: arrows
const CARDS: [CardSpec; NUM_CARDS] = [
    // 0: knight
    CardSpec {
        cost: 3, is_spell: false, channel: 0, spawn_count: 1,
        hp: 1766.0, damage: 202.0, hit_speed: 1.2, speed: 1.0,
        attack_range: 0.85, sight_range: 3.2, splash_radius: 0.0,
        flying: false, hits_air: false, bldg_only: false, deploy_ticks: 2,
        spell_radius: 0.0, spell_tower_damage: 0.0, spell_base_ticks: 1, is_fireball: false,
    },
    // 1: archers
    CardSpec {
        cost: 3, is_spell: false, channel: 2, spawn_count: 2,
        hp: 304.0, damage: 107.0, hit_speed: 0.9, speed: 1.0,
        attack_range: 3.0, sight_range: 3.6, splash_radius: 0.0,
        flying: false, hits_air: true, bldg_only: false, deploy_ticks: 2,
        spell_radius: 0.0, spell_tower_damage: 0.0, spell_base_ticks: 1, is_fireball: false,
    },
    // 2: giant
    CardSpec {
        cost: 5, is_spell: false, channel: 4, spawn_count: 1,
        hp: 4091.0, damage: 254.0, hit_speed: 1.5, speed: 0.72,
        attack_range: 0.95, sight_range: 4.0, splash_radius: 0.0,
        flying: false, hits_air: false, bldg_only: true, deploy_ticks: 2,
        spell_radius: 0.0, spell_tower_damage: 0.0, spell_base_ticks: 1, is_fireball: false,
    },
    // 3: musketeer
    CardSpec {
        cost: 4, is_spell: false, channel: 2, spawn_count: 1,
        hp: 720.0, damage: 218.0, hit_speed: 1.0, speed: 1.0,
        attack_range: 3.5, sight_range: 3.8, splash_radius: 0.0,
        flying: false, hits_air: true, bldg_only: false, deploy_ticks: 2,
        spell_radius: 0.0, spell_tower_damage: 0.0, spell_base_ticks: 1, is_fireball: false,
    },
    // 4: valkyrie
    CardSpec {
        cost: 4, is_spell: false, channel: 0, spawn_count: 1,
        hp: 1908.0, damage: 267.0, hit_speed: 1.5, speed: 1.0,
        attack_range: 0.9, sight_range: 3.2, splash_radius: 1.4,
        flying: false, hits_air: false, bldg_only: false, deploy_ticks: 2,
        spell_radius: 0.0, spell_tower_damage: 0.0, spell_base_ticks: 1, is_fireball: false,
    },
    // 5: minions
    CardSpec {
        cost: 3, is_spell: false, channel: 3, spawn_count: 3,
        hp: 230.0, damage: 102.0, hit_speed: 1.0, speed: 1.45,
        attack_range: 1.25, sight_range: 3.5, splash_radius: 0.0,
        flying: true, hits_air: true, bldg_only: false, deploy_ticks: 2,
        spell_radius: 0.0, spell_tower_damage: 0.0, spell_base_ticks: 1, is_fireball: false,
    },
    // 6: fireball
    CardSpec {
        cost: 4, is_spell: true, channel: -1, spawn_count: 0,
        hp: 0.0, damage: 689.0, hit_speed: 1.0, speed: 0.0,
        attack_range: 0.0, sight_range: 0.0, splash_radius: 0.0,
        flying: false, hits_air: true, bldg_only: false, deploy_ticks: 0,
        spell_radius: 1.6, spell_tower_damage: 207.0, spell_base_ticks: 1, is_fireball: true,
    },
    // 7: arrows
    CardSpec {
        cost: 3, is_spell: true, channel: -1, spawn_count: 0,
        hp: 0.0, damage: 366.0, hit_speed: 1.0, speed: 0.0,
        attack_range: 0.0, sight_range: 0.0, splash_radius: 0.0,
        flying: false, hits_air: true, bldg_only: false, deploy_ticks: 0,
        spell_radius: 2.4, spell_tower_damage: 110.0, spell_base_ticks: 1, is_fireball: false,
    },
];

#[derive(Clone, Copy)]
struct Rng64 {
    state: u64,
}

impl Rng64 {
    fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed },
        }
    }
    #[inline(always)]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x
    }
    #[inline(always)]
    fn next_usize(&mut self, n: usize) -> usize {
        (self.next_u64() as usize) % n
    }
    #[inline(always)]
    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64))
    }
}

#[derive(Clone, Copy)]
struct Tower {
    y: f64,
    x: f64,
    max_hp: f64,
    hp: f64,
    damage: f64,
    hit_speed: f64,
    range: f64,
    radius: f64,
    active: bool,
    cd: f64,
}

impl Tower {
    fn new(side: usize, role: usize) -> Self {
        // role: 0=left, 1=right, 2=king
        let (y, x) = match (side, role) {
            (0, 0) => (13.0, 2.0),
            (0, 1) => (13.0, 10.0),
            (0, 2) => (15.0, 6.0),
            (1, 0) => (3.0, 2.0),
            (1, 1) => (3.0, 10.0),
            _ => (1.0, 6.0),
        };
        if role == 2 {
            Self {
                y, x,
                max_hp: KING_MAX_HP, hp: KING_MAX_HP,
                damage: KING_DAMAGE, hit_speed: KING_HIT_SPEED,
                range: KING_RANGE, radius: KING_RADIUS,
                active: false, cd: 0.0,
            }
        } else {
            Self {
                y, x,
                max_hp: PRINCESS_MAX_HP, hp: PRINCESS_MAX_HP,
                damage: PRINCESS_DAMAGE, hit_speed: PRINCESS_HIT_SPEED,
                range: PRINCESS_RANGE, radius: PRINCESS_RADIUS,
                active: true, cd: 0.0,
            }
        }
    }
    #[inline(always)]
    fn alive(&self) -> bool {
        self.hp > 0.0
    }
    #[inline(always)]
    fn hp_norm(&self) -> f64 {
        if self.hp <= 0.0 { 0.0 } else { self.hp / self.max_hp }
    }
}

#[derive(Clone, Copy)]
struct Unit {
    uid: i32,
    side: usize,
    card_id: usize,
    y: f64,
    x: f64,
    hp: f64,
    max_hp: f64,
    elixir_value: f64,
    deploy_ticks: i32,
    cd: f64,
    target_uid: i32,
}

#[derive(Clone, Copy)]
struct Spell {
    side: usize,
    card_id: usize,
    y: f64,
    x: f64,
    ticks_remaining: i32,
}

#[derive(Clone)]
struct Player {
    elixir: f64,
    hand: [usize; 4],
    queue: [usize; 4],
    ticks_since_play: i32,
    towers: [Tower; 3],
}

impl Player {
    fn new(side: usize, rng: &mut Rng64) -> Self {
        let mut deck = [0usize, 1, 2, 3, 4, 5, 6, 7];
        for i in (1..NUM_CARDS).rev() {
            let j = rng.next_usize(i + 1);
            deck.swap(i, j);
        }
        Self {
            elixir: STARTING_ELIXIR,
            hand: [deck[0], deck[1], deck[2], deck[3]],
            queue: [deck[4], deck[5], deck[6], deck[7]],
            ticks_since_play: 0,
            towers: [Tower::new(side, 0), Tower::new(side, 1), Tower::new(side, 2)],
        }
    }

    #[inline(always)]
    fn cycle_slot(&mut self, hand_idx: usize) -> usize {
        let played = self.hand[hand_idx];
        let next = self.queue[0];
        self.queue[0] = self.queue[1];
        self.queue[1] = self.queue[2];
        self.queue[2] = self.queue[3];
        self.queue[3] = played;
        self.hand[hand_idx] = next;
        played
    }
}

#[derive(Clone, Copy)]
struct RewardConfig {
    princess_damage_weight: f64,
    king_damage_weight: f64,
    defense_weight: f64,
    crown_reward: f64,
    win_reward: f64,
    elixir_trade_weight: f64,
    elixir_leak_penalty: f64,
    time_penalty: f64,
    use_pbrs: bool,
    pbrs_gamma: f64,
}

impl Default for RewardConfig {
    fn default() -> Self {
        Self {
            princess_damage_weight: 2.0,
            king_damage_weight: 3.0,
            defense_weight: 1.0,
            crown_reward: 1.5,
            win_reward: 5.0,
            elixir_trade_weight: 0.06,
            elixir_leak_penalty: 0.025,
            time_penalty: 0.0,
            use_pbrs: true,
            pbrs_gamma: 0.995,
        }
    }
}

#[inline(always)]
fn clamp_f64(v: f64, lo: f64, hi: f64) -> f64 {
    if v < lo { lo } else if v > hi { hi } else { v }
}

struct RustClashEnv {
    rng: Rng64,
    tick: i32,
    next_uid: i32,
    players: [Player; 2],
    units: Vec<Unit>,
    spells: Vec<Spell>,
    phi_prev: f64,
    reward_cfg: RewardConfig,
    // 0 = PassiveBot, 1 = RandomLegalBot, 2 = BridgeRushBot, 3 = ReactiveDefenseBot
    opponent_mode: i32,
}

impl RustClashEnv {
    fn new(seed: u64, reward_cfg: RewardConfig, opponent_mode: i32) -> Self {
        let mut rng = Rng64::new(seed);
        let p0 = Player::new(0, &mut rng);
        let p1 = Player::new(1, &mut rng);
        let mut env = Self {
            rng,
            tick: 0,
            next_uid: 1,
            players: [p0, p1],
            units: Vec::with_capacity(32),
            spells: Vec::with_capacity(8),
            phi_prev: 0.0,
            reward_cfg,
            opponent_mode,
        };
        env.phi_prev = env.potential();
        env
    }

    fn reset(&mut self) {
        self.tick = 0;
        self.next_uid = 1;
        let p0 = Player::new(0, &mut self.rng);
        let p1 = Player::new(1, &mut self.rng);
        self.players = [p0, p1];
        self.units.clear();
        self.spells.clear();
        self.phi_prev = self.potential();
    }

    #[inline(always)]
    fn crowns_for(&self, side: usize) -> i32 {
        let et = &self.players[1 - side].towers;
        if !et[2].alive() {
            return 3;
        }
        let mut c = 0;
        if !et[0].alive() { c += 1; }
        if !et[1].alive() { c += 1; }
        c
    }

    #[inline(always)]
    fn potential(&self) -> f64 {
        let crown_diff = (self.crowns_for(0) - self.crowns_for(1)) as f64;
        let own_hp = self.players[0].towers[0].hp_norm()
            + self.players[0].towers[1].hp_norm()
            + self.players[0].towers[2].hp_norm();
        let opp_hp = self.players[1].towers[0].hp_norm()
            + self.players[1].towers[1].hp_norm()
            + self.players[1].towers[2].hp_norm();
        PBRS_CROWN_WEIGHT * crown_diff
            + PBRS_TOWER_WEIGHT * (own_hp - opp_hp)
            + PBRS_ELIXIR_WEIGHT * (self.players[0].elixir - self.players[1].elixir) / ELIXIR_MAX
    }

    #[inline(always)]
    fn is_tile_legal(&self, side: usize, tr: usize, tc: usize) -> bool {
        if tr >= 4 {
            if tr == 6 && (tc == 1 || tc == 2 || tc == 9 || tc == 10) {
                let own = &self.players[side];
                let t = if side == 0 {
                    if tc <= 2 { &own.towers[0] } else { &own.towers[1] }
                } else {
                    if tc <= 2 { &own.towers[1] } else { &own.towers[0] }
                };
                return !t.alive();
            }
            if tr == 7 && (tc == 5 || tc == 6) {
                return !self.players[side].towers[2].alive();
            }
            return true;
        }
        if tr == 2 || tr == 3 {
            let opp = &self.players[1 - side];
            let (left_dead, right_dead) = if side == 0 {
                (!opp.towers[0].alive(), !opp.towers[1].alive())
            } else {
                (!opp.towers[1].alive(), !opp.towers[0].alive())
            };
            return if tc < 6 { left_dead } else { right_dead };
        }
        false
    }

    fn choose_scripted_opponent_action(&mut self) -> (i32, i32, i32) {
        if self.opponent_mode <= 0 {
            return (0, 0, 0);
        }
        let enemy = &self.players[1];
        let mut affordable = [0usize; 4];
        let mut n_aff = 0usize;
        for i in 0..4 {
            let cid = enemy.hand[i];
            if CARDS[cid].cost as f64 <= enemy.elixir + 1e-4 {
                affordable[n_aff] = i;
                n_aff += 1;
            }
        }
        if n_aff == 0 {
            return (0, 0, 0);
        }
        match self.opponent_mode {
            1 => {
                // RandomLegalBot: ~25% play rate when affordable
                if self.rng.next_f64() > 0.25 && enemy.elixir < 9.0 {
                    return (0, 0, 0);
                }
                let h_idx = affordable[self.rng.next_usize(n_aff)];
                let cid = enemy.hand[h_idx];
                let tr = if CARDS[cid].is_spell {
                    self.rng.next_usize(TACTICAL_ROWS)
                } else {
                    4 + self.rng.next_usize(4)
                };
                let tc = self.rng.next_usize(TACTICAL_COLS);
                ((h_idx + 1) as i32, tr as i32, tc as i32)
            }
            2 => {
                // BridgeRushBot: saves to 6+ elixir then drops at bridge
                if enemy.elixir < 6.0 {
                    return (0, 0, 0);
                }
                let h_idx = affordable[self.rng.next_usize(n_aff)];
                let cid = enemy.hand[h_idx];
                let tc = if self.rng.next_u64() & 1 == 0 { 2 } else { 9 };
                let tr = if CARDS[cid].is_spell { 1 } else { 4 };
                ((h_idx + 1) as i32, tr, tc)
            }
            _ => {
                // ReactiveDefenseBot: defends threats on enemy half, else pushes at 7+ elixir
                let mut threat: Option<(f64, f64)> = None;
                for u in &self.units {
                    if u.side == 0 && u.hp > 0.0 && u.y < 8.5 {
                        threat = Some((u.y, u.x));
                        break;
                    }
                }
                if let Some((ty, tx)) = threat {
                    let h_idx = affordable[self.rng.next_usize(n_aff)];
                    let cid = enemy.hand[h_idx];
                    if CARDS[cid].is_spell {
                        let tr = clamp_f64((15.0 - ty) * 0.5, 0.0, 7.0) as i32;
                        let tc = clamp_f64(11.5 - tx, 0.0, 11.0) as i32;
                        return ((h_idx + 1) as i32, tr, tc);
                    }
                    let tc = if tx < 6.0 { 9 } else { 2 };
                    return ((h_idx + 1) as i32, 5, tc);
                }
                if enemy.elixir < 7.5 {
                    return (0, 0, 0);
                }
                let h_idx = affordable[self.rng.next_usize(n_aff)];
                let tc = if self.rng.next_u64() & 1 == 0 { 2 } else { 9 };
                ((h_idx + 1) as i32, 4, tc)
            }
        }
    }

    fn apply_action(&mut self, side: usize, slot: i32, tr_in: i32, tc_in: i32) -> bool {
        if slot <= 0 || slot > 4 {
            return false;
        }
        if tr_in < 0 || tr_in >= TACTICAL_ROWS as i32 || tc_in < 0 || tc_in >= TACTICAL_COLS as i32 {
            return false;
        }
        let tr = tr_in as usize;
        let tc = tc_in as usize;
        let hand_idx = (slot - 1) as usize;
        let cid = self.players[side].hand[hand_idx];
        let spec = CARDS[cid];

        let elixir_f = (self.players[side].elixir / ELIXIR_MAX) as f32 as f64;
        if (spec.cost as f64) / ELIXIR_MAX > elixir_f + 1e-4 {
            return false;
        }
        if !spec.is_spell && !self.is_tile_legal(side, tr, tc) {
            return false;
        }

        self.players[side].elixir = (self.players[side].elixir - spec.cost as f64).max(0.0);
        self.players[side].cycle_slot(hand_idx);

        let (wy, wx) = if side == 0 {
            (2.0 * tr as f64 + 1.0, tc as f64 + 0.5)
        } else {
            (15.0 - 2.0 * tr as f64, 11.5 - tc as f64)
        };

        if spec.is_spell {
            let king = self.players[side].towers[2];
            let dist = (wy - king.y).hypot(wx - king.x);
            let travel = spec.spell_base_ticks + if spec.is_fireball && dist > 9.0 { 1 } else { 0 };
            self.spells.push(Spell {
                side,
                card_id: cid,
                y: wy,
                x: wx,
                ticks_remaining: travel,
            });
        } else {
            let offsets: &[(f64, f64)] = match spec.spawn_count {
                1 => &[(0.0, 0.0)],
                2 => &[(0.0, -0.35), (0.0, 0.35)],
                _ => &[(-0.28, 0.0), (0.24, -0.35), (0.24, 0.35)],
            };
            let (y_lo, y_hi) = if wy >= RIVER_Y { (8.15, 15.8) } else { (0.2, 7.85) };
            let ev = (spec.cost as f64) / (spec.spawn_count as f64);
            for &(dy, dx) in offsets {
                let uy = clamp_f64(wy + if side == 0 { dy } else { -dy }, y_lo, y_hi);
                let ux = clamp_f64(wx + if side == 0 { dx } else { -dx }, 0.2, 11.8);
                let uid = self.next_uid;
                self.next_uid += 1;
                self.units.push(Unit {
                    uid,
                    side,
                    card_id: cid,
                    y: uy,
                    x: ux,
                    hp: spec.hp,
                    max_hp: spec.hp,
                    elixir_value: ev,
                    deploy_ticks: spec.deploy_ticks,
                    cd: 0.0,
                    target_uid: 0,
                });
            }
        }
        true
    }

    #[inline(always)]
    fn damage_tower(&mut self, side: usize, role: usize, dmg: f64) {
        let t = &mut self.players[side].towers[role];
        if t.hp <= 0.0 {
            return;
        }
        t.hp = (t.hp - dmg).max(0.0);
        if role == 2 || t.hp <= 0.0 {
            self.players[side].towers[2].active = true;
        }
    }

    fn simulate_tick(&mut self) -> (f64, f64) {
        for u in &mut self.units {
            if u.deploy_ticks > 0 {
                u.deploy_ticks -= 1;
            }
        }

        let mut spell_ally_cost = 0.0;
        let mut spell_enemy_cost = 0.0;

        if !self.spells.is_empty() {
            let mut i = 0;
            while i < self.spells.len() {
                self.spells[i].ticks_remaining -= 1;
                if self.spells[i].ticks_remaining > 0 {
                    i += 1;
                    continue;
                }
                let sp = self.spells.swap_remove(i);
                let spec = CARDS[sp.card_id];
                if sp.side == 0 {
                    spell_ally_cost += spec.cost as f64;
                } else {
                    spell_enemy_cost += spec.cost as f64;
                }
                let enemy_side = 1 - sp.side;
                let r_sq = spec.spell_radius * spec.spell_radius;
                for u in &mut self.units {
                    if u.side == enemy_side && u.hp > 0.0 && u.deploy_ticks <= 0 {
                        let dy = u.y - sp.y;
                        let dx = u.x - sp.x;
                        if dy * dy + dx * dx <= r_sq {
                            u.hp -= spec.damage;
                            if spec.is_fireball && u.hp > 0.0 && u.max_hp < KNOCKBACK_HP_LIMIT {
                                let d = dy.hypot(dx);
                                let (ky, kx) = if d > 1e-6 {
                                    (dy / d * FIREBALL_KNOCKBACK, dx / d * FIREBALL_KNOCKBACK)
                                } else {
                                    (if u.side == 0 { FIREBALL_KNOCKBACK } else { -FIREBALL_KNOCKBACK }, 0.0)
                                };
                                u.y = clamp_f64(u.y + ky, 0.2, 15.8);
                                u.x = clamp_f64(u.x + kx, 0.2, 11.8);
                            }
                        }
                    }
                }
                for role in 0..3 {
                    let t = self.players[enemy_side].towers[role];
                    if t.alive() {
                        let eff_r = spec.spell_radius + t.radius;
                        let dy = t.y - sp.y;
                        let dx = t.x - sp.x;
                        if dy * dy + dx * dx <= eff_r * eff_r {
                            self.damage_tower(enemy_side, role, spec.spell_tower_damage);
                        }
                    }
                }
            }
        }

        // 4x physics sub-steps
        let n = self.units.len();
        for _ in 0..SUBSTEPS {
            for u in &mut self.units {
                if u.cd > 0.0 { u.cd -= SUB_DT; }
            }
            for s in 0..2 {
                for r in 0..3 {
                    if self.players[s].towers[r].cd > 0.0 {
                        self.players[s].towers[r].cd -= SUB_DT;
                    }
                }
            }

            // Towers fire
            for s in 0..2 {
                let enemy_side = 1 - s;
                for r in 0..3 {
                    let t = self.players[s].towers[r];
                    if !t.alive() || !t.active || t.cd > 0.0 {
                        continue;
                    }
                    let mut best_u: Option<usize> = None;
                    let mut best_d2 = t.range * t.range;
                    for j in 0..n {
                        let uj = &self.units[j];
                        if uj.side == enemy_side && uj.hp > 0.0 && uj.deploy_ticks <= 0 {
                            let dy = uj.y - t.y;
                            let dx = uj.x - t.x;
                            let d2 = dy * dy + dx * dx;
                            if d2 <= best_d2 {
                                best_d2 = d2;
                                best_u = Some(j);
                            }
                        }
                    }
                    if let Some(j) = best_u {
                        self.units[j].hp -= t.damage;
                        self.players[s].towers[r].cd += t.hit_speed;
                    }
                }
            }

            // Units target, move, attack
            for i in 0..n {
                if self.units[i].hp <= 0.0 || self.units[i].deploy_ticks > 0 {
                    continue;
                }
                let u_side = self.units[i].side;
                let enemy_side = 1 - u_side;
                let spec = CARDS[self.units[i].card_id];
                let uy = self.units[i].y;
                let ux = self.units[i].x;

                let mut target_u: Option<usize> = None;
                if !spec.bldg_only {
                    let sight = spec.sight_range.max(spec.attack_range);
                    let sight_sq = sight * sight;
                    let u_ally_half = uy >= RIVER_Y;
                    let ground_melee = spec.attack_range <= 1.25 && !spec.flying;

                    let want = self.units[i].target_uid;
                    if want > 0 {
                        for j in 0..n {
                            let uj = &self.units[j];
                            if uj.uid == want {
                                if uj.side == enemy_side
                                    && uj.hp > 0.0
                                    && uj.deploy_ticks <= 0
                                    && (spec.hits_air || !CARDS[uj.card_id].flying)
                                {
                                    let dy = uj.y - uy;
                                    let dx = uj.x - ux;
                                    let blocked = ground_melee
                                        && ((uj.y >= RIVER_Y) != u_ally_half)
                                        && (ux - BRIDGE_X0).abs() > 1.5
                                        && (ux - BRIDGE_X1).abs() > 1.5;
                                    if dy * dy + dx * dx <= sight_sq && !blocked {
                                        target_u = Some(j);
                                    }
                                }
                                break;
                            }
                        }
                    }

                    if target_u.is_none() {
                        let mut best_d2 = sight_sq;
                        for j in 0..n {
                            let uj = &self.units[j];
                            if uj.side != enemy_side || uj.hp <= 0.0 || uj.deploy_ticks > 0 {
                                continue;
                            }
                            if CARDS[uj.card_id].flying && !spec.hits_air {
                                continue;
                            }
                            if ground_melee && ((uj.y >= RIVER_Y) != u_ally_half) {
                                if (ux - BRIDGE_X0).abs() > 1.5 && (ux - BRIDGE_X1).abs() > 1.5 {
                                    continue;
                                }
                            }
                            let dy = uj.y - uy;
                            let dx = uj.x - ux;
                            let d2 = dy * dy + dx * dx;
                            if d2 <= best_d2 {
                                best_d2 = d2;
                                target_u = Some(j);
                            }
                        }
                        self.units[i].target_uid = match target_u {
                            Some(j) => self.units[j].uid,
                            None => 0,
                        };
                    }
                }

                if let Some(tu) = target_u {
                    let ty = self.units[tu].y;
                    let tx = self.units[tu].x;
                    let dist = (ty - uy).hypot(tx - ux);
                    if dist <= spec.attack_range {
                        if self.units[i].cd <= 0.0 {
                            self.unit_attack(i, ty, tx, Some(tu), None);
                            self.units[i].cd += spec.hit_speed;
                        }
                    } else {
                        self.move_unit(i, ty, tx);
                    }
                } else {
                    let mut best_t: Option<usize> = None;
                    let mut best_d2 = 1e9_f64;
                    for role in 0..3 {
                        let t = self.players[enemy_side].towers[role];
                        if !t.alive() { continue; }
                        let dy = t.y - uy;
                        let dx = t.x - ux;
                        let d2 = dy * dy + dx * dx;
                        if d2 < best_d2 {
                            best_d2 = d2;
                            best_t = Some(role);
                        }
                    }
                    if let Some(role) = best_t {
                        let t = self.players[enemy_side].towers[role];
                        let dist = best_d2.sqrt();
                        if dist <= spec.attack_range + t.radius {
                            if self.units[i].cd <= 0.0 {
                                self.unit_attack(i, t.y, t.x, None, Some((enemy_side, role)));
                                self.units[i].cd += spec.hit_speed;
                            }
                        } else {
                            self.move_unit(i, t.y, t.x);
                        }
                    }
                }
            }
        }

        // Soft separation
        if n > 1 {
            for i in 0..n {
                if self.units[i].hp <= 0.0 { continue; }
                let fi = CARDS[self.units[i].card_id].flying;
                for j in (i + 1)..n {
                    if self.units[j].hp <= 0.0 || fi != CARDS[self.units[j].card_id].flying {
                        continue;
                    }
                    let mut dy = self.units[j].y - self.units[i].y;
                    let mut dx = self.units[j].x - self.units[i].x;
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
                        self.units[i].x = clamp_f64(self.units[i].x - nx, 0.2, 11.8);
                        self.units[j].x = clamp_f64(self.units[j].x + nx, 0.2, 11.8);
                        if fi || (self.units[i].y - RIVER_Y).abs() > 0.35 {
                            self.units[i].y = clamp_f64(self.units[i].y - ny, 0.2, 15.8);
                        }
                        if fi || (self.units[j].y - RIVER_Y).abs() > 0.35 {
                            self.units[j].y = clamp_f64(self.units[j].y + ny, 0.2, 15.8);
                        }
                    }
                }
            }
        }

        // Collect dead units & elixir trades
        let mut killed_enemy = spell_enemy_cost;
        let mut killed_ally = spell_ally_cost;
        self.units.retain(|u| {
            if u.hp > 0.0 {
                true
            } else {
                if u.side == 1 {
                    killed_enemy += u.elixir_value;
                } else {
                    killed_ally += u.elixir_value;
                }
                false
            }
        });

        // Sync king destruction
        for s in 0..2 {
            if !self.players[s].towers[2].alive() {
                self.players[s].towers[0].hp = 0.0;
                self.players[s].towers[1].hp = 0.0;
            }
        }

        (killed_enemy, killed_ally)
    }

    #[inline(always)]
    fn move_unit(&mut self, i: usize, goal_y: f64, goal_x: f64) {
        let spec = CARDS[self.units[i].card_id];
        let step_dist = spec.speed * SUB_DT;
        let uy = self.units[i].y;
        let ux = self.units[i].x;
        let mut wy = goal_y;
        let mut wx = goal_x;
        if !spec.flying {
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
        if dist <= 1e-6 { return; }
        let (mut ny, nx) = if dist <= step_dist {
            (wy, wx)
        } else {
            let s = step_dist / dist;
            (uy + dy * s, ux + dx * s)
        };
        if !spec.flying {
            let crossing = (uy >= RIVER_Y) != (ny >= RIVER_Y);
            if crossing {
                let on_l = (nx - BRIDGE_X0).abs() <= BRIDGE_HALF_WIDTH + 0.15;
                let on_r = (nx - BRIDGE_X1).abs() <= BRIDGE_HALF_WIDTH + 0.15;
                if !(on_l || on_r) {
                    ny = RIVER_Y + if uy >= RIVER_Y { 0.05 } else { -0.05 };
                }
            }
        }
        self.units[i].y = clamp_f64(ny, 0.2, 15.8);
        self.units[i].x = clamp_f64(nx, 0.2, 11.8);
    }

    fn unit_attack(
        &mut self,
        a: usize,
        impact_y: f64,
        impact_x: f64,
        target_u: Option<usize>,
        target_t: Option<(usize, usize)>,
    ) {
        let spec = CARDS[self.units[a].card_id];
        if spec.splash_radius > 0.0 {
            let is_melee = spec.attack_range <= 1.25;
            let cy = if is_melee { self.units[a].y } else { impact_y };
            let cx = if is_melee { self.units[a].x } else { impact_x };
            let r_sq = spec.splash_radius * spec.splash_radius;
            let enemy_side = 1 - self.units[a].side;
            for j in 0..self.units.len() {
                let uj = &mut self.units[j];
                if uj.side == enemy_side && uj.hp > 0.0 && uj.deploy_ticks <= 0 {
                    if CARDS[uj.card_id].flying && !spec.hits_air { continue; }
                    let dy = uj.y - cy;
                    let dx = uj.x - cx;
                    if dy * dy + dx * dx <= r_sq {
                        uj.hp -= spec.damage;
                    }
                }
            }
            for role in 0..3 {
                let t = self.players[enemy_side].towers[role];
                if t.alive() {
                    let eff_r = spec.splash_radius + t.radius;
                    let dy = t.y - cy;
                    let dx = t.x - cx;
                    if dy * dy + dx * dx <= eff_r * eff_r {
                        self.damage_tower(enemy_side, role, spec.damage);
                    }
                }
            }
        } else if let Some(tu) = target_u {
            self.units[tu].hp -= spec.damage;
        } else if let Some((ts, tr)) = target_t {
            self.damage_tower(ts, tr, spec.damage);
        }
    }

    fn write_obs(
        &self,
        spatial: &mut [f32],
        gvec: &mut [f32],
        card_mask: &mut [u8],
        tile_mask: &mut [u8],
        opp_hand: &mut [f32],
    ) {
        spatial.fill(0.0);
        gvec.fill(0.0);
        opp_hand.fill(0.0);

        let own = &self.players[0];
        let opp = &self.players[1];

        for u in &self.units {
            if u.hp <= 0.0 { continue; }
            let base_ch = CARDS[u.card_id].channel;
            if base_ch < 0 { continue; }
            let ch = (if u.side == 0 { base_ch } else { base_ch + 6 }) as usize;
            let r = (u.y as isize).clamp(0, (ARENA_ROWS - 1) as isize) as usize;
            let c = (u.x as isize).clamp(0, (ARENA_COLS - 1) as isize) as usize;
            let idx = (ch * ARENA_ROWS + r) * ARENA_COLS + c;
            let val = spatial[idx] + (u.hp / u.max_hp) as f32;
            spatial[idx] = if val > 1.0 { 1.0 } else { val };
        }

        // Channel 12: tower HP map
        let t12 = 12 * ARENA_ROWS * ARENA_COLS;
        let fill_rect = |buf: &mut [f32], base: usize, r0: usize, r1: usize, c0: usize, c1: usize, v: f32| {
            for r in r0..r1 {
                for c in c0..c1 {
                    buf[base + r * ARENA_COLS + c] = v;
                }
            }
        };
        if own.towers[0].alive() { fill_rect(spatial, t12, 12, 14, 1, 3, own.towers[0].hp_norm() as f32); }
        if own.towers[1].alive() { fill_rect(spatial, t12, 12, 14, 9, 11, own.towers[1].hp_norm() as f32); }
        if own.towers[2].alive() { fill_rect(spatial, t12, 14, 16, 5, 7, own.towers[2].hp_norm() as f32); }
        if opp.towers[0].alive() { fill_rect(spatial, t12, 2, 4, 1, 3, opp.towers[0].hp_norm() as f32); }
        if opp.towers[1].alive() { fill_rect(spatial, t12, 2, 4, 9, 11, opp.towers[1].hp_norm() as f32); }
        if opp.towers[2].alive() { fill_rect(spatial, t12, 0, 2, 5, 7, opp.towers[2].hp_norm() as f32); }

        // Channel 13: placement mask
        let t13 = 13 * ARENA_ROWS * ARENA_COLS;
        fill_rect(spatial, t13, 8, 16, 0, 12, 1.0);
        if !opp.towers[0].alive() { fill_rect(spatial, t13, 4, 8, 0, 6, 1.0); }
        if !opp.towers[1].alive() { fill_rect(spatial, t13, 4, 8, 6, 12, 1.0); }
        if own.towers[0].alive() { fill_rect(spatial, t13, 12, 14, 1, 3, 0.0); }
        if own.towers[1].alive() { fill_rect(spatial, t13, 12, 14, 9, 11, 0.0); }
        if own.towers[2].alive() { fill_rect(spatial, t13, 14, 16, 5, 7, 0.0); }

        for tr in 0..TACTICAL_ROWS {
            for tc in 0..TACTICAL_COLS {
                let v0 = spatial[t13 + (tr * 2) * ARENA_COLS + tc];
                let v1 = spatial[t13 + (tr * 2 + 1) * ARENA_COLS + tc];
                tile_mask[tr * TACTICAL_COLS + tc] = if v0 >= 0.5 && v1 >= 0.5 { 1 } else { 0 };
            }
        }

        let elix_norm = clamp_f64(own.elixir / ELIXIR_MAX, 0.0, 1.0) as f32;
        gvec[0] = elix_norm;
        gvec[1] = (self.tick as f64 / REGULATION_TICKS as f64).min(1.0) as f32;
        gvec[2] = if self.tick >= DOUBLE_ELIXIR_TICK { 1.0 } else { 0.0 };
        gvec[3] = if self.tick >= REGULATION_TICKS { 1.0 } else { 0.0 };
        for i in 0..4 {
            let cid = own.hand[i];
            gvec[4 + i] = cid as f32;
            gvec[8 + i] = (CARDS[cid].cost as f64 / ELIXIR_MAX) as f32;
        }
        gvec[12] = own.queue[0] as f32;
        gvec[13] = own.towers[0].hp_norm() as f32;
        gvec[14] = own.towers[1].hp_norm() as f32;
        gvec[15] = own.towers[2].hp_norm() as f32;
        gvec[16] = opp.towers[0].hp_norm() as f32;
        gvec[17] = opp.towers[1].hp_norm() as f32;
        gvec[18] = opp.towers[2].hp_norm() as f32;
        gvec[19] = (own.ticks_since_play as f64 / PLAY_NORM_TICKS).min(1.0) as f32;

        card_mask[0] = 1;
        for i in 0..4 {
            card_mask[1 + i] = if (gvec[8 + i] as f64) <= (elix_norm as f64) + 1e-4 { 1 } else { 0 };
        }

        for &cid in &opp.hand {
            if cid < NUM_CARDS {
                opp_hand[cid] = 1.0;
            }
        }
    }

    fn step_one(&mut self, slot: i32, tr: i32, tc: i32) -> (f32, u8, f32, f32) {
        let prev_a0 = self.players[0].towers[0].hp_norm();
        let prev_a1 = self.players[0].towers[1].hp_norm();
        let prev_a2 = self.players[0].towers[2].hp_norm();
        let prev_e0 = self.players[1].towers[0].hp_norm();
        let prev_e1 = self.players[1].towers[1].hp_norm();
        let prev_e2 = self.players[1].towers[2].hp_norm();
        let prev_ac = self.crowns_for(0);
        let prev_ec = self.crowns_for(1);

        let (e_slot, e_tr, e_tc) = self.choose_scripted_opponent_action();
        let ally_played = self.apply_action(0, slot, tr, tc);
        let enemy_played = self.apply_action(1, e_slot, e_tr, e_tc);

        let (killed_enemy, killed_ally) = self.simulate_tick();

        self.tick += 1;
        let regen = if self.tick >= DOUBLE_ELIXIR_TICK { ELIXIR_REGEN_2X } else { ELIXIR_REGEN_1X };
        let a_raw = self.players[0].elixir + regen;
        let a_leak = (a_raw - ELIXIR_MAX).max(0.0);
        self.players[0].elixir = a_raw.min(ELIXIR_MAX);
        self.players[1].elixir = (self.players[1].elixir + regen).min(ELIXIR_MAX);

        self.players[0].ticks_since_play = if ally_played { 0 } else { self.players[0].ticks_since_play + 1 };
        self.players[1].ticks_since_play = if enemy_played { 0 } else { self.players[1].ticks_since_play + 1 };

        let ac = self.crowns_for(0);
        let ec = self.crowns_for(1);
        let terminated = !self.players[0].towers[2].alive()
            || !self.players[1].towers[2].alive()
            || (self.tick >= REGULATION_TICKS && ac != ec)
            || self.tick >= MAX_TICKS;

        let cfg = self.reward_cfg;
        let ep_d = (prev_e0 - self.players[1].towers[0].hp_norm()) + (prev_e1 - self.players[1].towers[1].hp_norm());
        let ek_d = prev_e2 - self.players[1].towers[2].hp_norm();
        let ap_d = (prev_a0 - self.players[0].towers[0].hp_norm()) + (prev_a1 - self.players[0].towers[1].hp_norm());
        let ak_d = prev_a2 - self.players[0].towers[2].hp_norm();

        let mut reward = cfg.princess_damage_weight * ep_d
            + cfg.king_damage_weight * ek_d
            - cfg.defense_weight * (cfg.princess_damage_weight * ap_d + cfg.king_damage_weight * ak_d);
        reward += cfg.crown_reward * ((ac - prev_ac) - (ec - prev_ec)) as f64;
        reward += cfg.elixir_trade_weight * (killed_enemy - killed_ally);
        if a_leak > 0.0 {
            reward -= cfg.elixir_leak_penalty * (a_leak / ELIXIR_REGEN_1X);
        }
        reward -= cfg.time_penalty;

        let win = if ac > ec { 1.0f32 } else if ac < ec { 0.0f32 } else { 0.5f32 };
        if terminated {
            if ac > ec { reward += cfg.win_reward; }
            else if ac < ec { reward -= cfg.win_reward; }
        }
        if cfg.use_pbrs {
            let phi_next = if terminated { 0.0 } else { self.potential() };
            reward += cfg.pbrs_gamma * phi_next - self.phi_prev;
            self.phi_prev = phi_next;
        }

        let enemy_elix = self.players[1].elixir as f32;
        if terminated {
            self.reset();
        }
        (reward as f32, if terminated { 1 } else { 0 }, win, enemy_elix)
    }
}

pub struct RustVecEnv {
    envs: Vec<RustClashEnv>,
    num_workers: usize,
}

#[no_mangle]
pub unsafe extern "C" fn rust_vec_create(
    num_envs: c_int,
    num_workers: c_int,
    seed: u64,
    opponent_mode: c_int,
) -> *mut RustVecEnv {
    let n = num_envs.max(1) as usize;
    let w = (num_workers.max(1) as usize).min(n);
    let cfg = RewardConfig::default();
    let mut envs = Vec::with_capacity(n);
    for i in 0..n {
        let mode = if opponent_mode < 0 { (i % 4) as i32 } else { opponent_mode };
        envs.push(RustClashEnv::new(seed.wrapping_add(i as u64 + 1), cfg, mode));
    }
    Box::into_raw(Box::new(RustVecEnv { envs, num_workers: w }))
}

#[no_mangle]
pub unsafe extern "C" fn rust_vec_destroy(ptr: *mut RustVecEnv) {
    if !ptr.is_null() {
        drop(Box::from_raw(ptr));
    }
}

#[no_mangle]
pub unsafe extern "C" fn rust_vec_set_opponent(ptr: *mut RustVecEnv, opponent_mode: c_int) {
    if ptr.is_null() { return; }
    let vec_env = &mut *ptr;
    for (i, env) in vec_env.envs.iter_mut().enumerate() {
        env.opponent_mode = if opponent_mode < 0 { (i % 4) as i32 } else { opponent_mode };
    }
}

#[no_mangle]
pub unsafe extern "C" fn rust_vec_reset(
    ptr: *mut RustVecEnv,
    spatial_out: *mut c_float,
    global_out: *mut c_float,
    card_mask_out: *mut u8,
    tile_mask_out: *mut u8,
    opp_hand_out: *mut c_float,
) {
    let vec_env = &mut *ptr;
    let n = vec_env.envs.len();
    let sp_stride = 14 * ARENA_ROWS * ARENA_COLS;
    let sp = slice::from_raw_parts_mut(spatial_out, n * sp_stride);
    let gv = slice::from_raw_parts_mut(global_out, n * 20);
    let cm = slice::from_raw_parts_mut(card_mask_out, n * 5);
    let tm = slice::from_raw_parts_mut(tile_mask_out, n * TACTICAL_ROWS * TACTICAL_COLS);
    let oh = slice::from_raw_parts_mut(opp_hand_out, n * NUM_CARDS);

    for (i, env) in vec_env.envs.iter_mut().enumerate() {
        env.reset();
        env.write_obs(
            &mut sp[i * sp_stride..(i + 1) * sp_stride],
            &mut gv[i * 20..(i + 1) * 20],
            &mut cm[i * 5..(i + 1) * 5],
            &mut tm[i * 96..(i + 1) * 96],
            &mut oh[i * NUM_CARDS..(i + 1) * NUM_CARDS],
        );
    }
}

#[no_mangle]
pub unsafe extern "C" fn rust_vec_step(
    ptr: *mut RustVecEnv,
    slots: *const c_int,
    rows: *const c_int,
    cols: *const c_int,
    spatial_out: *mut c_float,
    global_out: *mut c_float,
    card_mask_out: *mut u8,
    tile_mask_out: *mut u8,
    rewards_out: *mut c_float,
    dones_out: *mut u8,
    wins_out: *mut c_float,
    enemy_elix_out: *mut c_float,
    opp_hand_out: *mut c_float,
) {
    let vec_env = &mut *ptr;
    let n = vec_env.envs.len();
    let w = vec_env.num_workers;
    let sp_stride = 14 * ARENA_ROWS * ARENA_COLS;

    let slots_s = slice::from_raw_parts(slots, n);
    let rows_s = slice::from_raw_parts(rows, n);
    let cols_s = slice::from_raw_parts(cols, n);
    let sp = slice::from_raw_parts_mut(spatial_out, n * sp_stride);
    let gv = slice::from_raw_parts_mut(global_out, n * 20);
    let cm = slice::from_raw_parts_mut(card_mask_out, n * 5);
    let tm = slice::from_raw_parts_mut(tile_mask_out, n * 96);
    let rw = slice::from_raw_parts_mut(rewards_out, n);
    let dn = slice::from_raw_parts_mut(dones_out, n);
    let wn = slice::from_raw_parts_mut(wins_out, n);
    let ee = slice::from_raw_parts_mut(enemy_elix_out, n);
    let oh = slice::from_raw_parts_mut(opp_hand_out, n * NUM_CARDS);

    if w <= 1 || n < 4 {
        for (i, env) in vec_env.envs.iter_mut().enumerate() {
            let (r, d, win, elix) = env.step_one(slots_s[i], rows_s[i], cols_s[i]);
            rw[i] = r;
            dn[i] = d;
            wn[i] = win;
            ee[i] = elix;
            env.write_obs(
                &mut sp[i * sp_stride..(i + 1) * sp_stride],
                &mut gv[i * 20..(i + 1) * 20],
                &mut cm[i * 5..(i + 1) * 5],
                &mut tm[i * 96..(i + 1) * 96],
                &mut oh[i * NUM_CARDS..(i + 1) * NUM_CARDS],
            );
        }
        return;
    }

    let chunk = (n + w - 1) / w;
    thread::scope(|scope| {
        let mut env_chunks = vec_env.envs.chunks_mut(chunk);
        let mut sp_chunks = sp.chunks_mut(chunk * sp_stride);
        let mut gv_chunks = gv.chunks_mut(chunk * 20);
        let mut cm_chunks = cm.chunks_mut(chunk * 5);
        let mut tm_chunks = tm.chunks_mut(chunk * 96);
        let mut rw_chunks = rw.chunks_mut(chunk);
        let mut dn_chunks = dn.chunks_mut(chunk);
        let mut wn_chunks = wn.chunks_mut(chunk);
        let mut ee_chunks = ee.chunks_mut(chunk);
        let mut oh_chunks = oh.chunks_mut(chunk * NUM_CARDS);
        let mut offset = 0usize;

        while let (
            Some(ec), Some(spc), Some(gvc), Some(cmc), Some(tmc),
            Some(rwc), Some(dnc), Some(wnc), Some(eec), Some(ohc),
        ) = (
            env_chunks.next(), sp_chunks.next(), gv_chunks.next(), cm_chunks.next(), tm_chunks.next(),
            rw_chunks.next(), dn_chunks.next(), wn_chunks.next(), ee_chunks.next(), oh_chunks.next(),
        ) {
            let len = ec.len();
            let sl = &slots_s[offset..offset + len];
            let rl = &rows_s[offset..offset + len];
            let cl = &cols_s[offset..offset + len];
            offset += len;

            scope.spawn(move || {
                for i in 0..len {
                    let (r, d, win, elix) = ec[i].step_one(sl[i], rl[i], cl[i]);
                    rwc[i] = r;
                    dnc[i] = d;
                    wnc[i] = win;
                    eec[i] = elix;
                    ec[i].write_obs(
                        &mut spc[i * sp_stride..(i + 1) * sp_stride],
                        &mut gvc[i * 20..(i + 1) * 20],
                        &mut cmc[i * 5..(i + 1) * 5],
                        &mut tmc[i * 96..(i + 1) * 96],
                        &mut ohc[i * NUM_CARDS..(i + 1) * NUM_CARDS],
                    );
                }
            });
        }
    });
}
