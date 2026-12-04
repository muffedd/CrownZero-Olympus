"""Stage 1: PPO from blank weights in the simulator, against scripted opponents.

Usage:
  python ml/train_ppo.py --config ml/configs/ppo.yaml [--seed S] [--max-minutes M] [--resume runs/<run>/last.pt]

The agent's only hand-written logic is legality masking (ml/masks.py; a spell may
target any zone, a troop only a legal tile, as in serve/policy_server.legality).
Scripted bots appear only as opponents. Writes runs/<run_name>/ (resolved config,
metrics.csv, last.pt for resuming) and exports the final policy with
export/export_ts.py: <tag>_<params>M.pt (TorchScript, what the policy server loads),
its .json sidecar with the evaluation results, and <tag>_<params>M_state_dict.pt
(what audit/verify_submission.py loads).
"""
from __future__ import annotations

import argparse
import copy
import csv
import random
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import yaml  # noqa: E402
from torch import Tensor, nn  # noqa: E402
from torch.distributions import Categorical  # noqa: E402

from ml.bc_data import card_zone_mask  # noqa: E402
from ml.masks import WAIT_INDEX, apply_masks  # noqa: E402
from ml.model import SpatialPolicyNet, build_model, count_params, load_config  # noqa: E402
from sim.env_wrapper import ClashEnv  # noqa: E402
from sim.scripted_opponents import BridgeSpamBot, HeavyBeatdownBot, PassiveBot, RandomBot  # noqa: E402

FRAMES, CHANNELS, ROWS, COLS, ZONE_COLS = 4, 14, 16, 12, 12
TROOP_CHANNELS = 12  # spatial channels 0..11: ally and enemy troops (empty on the phone until troop detection lands)

OPPONENTS: Dict[str, Callable[[int], Any]] = {
    "none": lambda seed: None,  # opponent always waits
    "random": lambda seed: RandomBot(seed),
    "passive": lambda seed: PassiveBot(),
    "bridge_spam": lambda seed: BridgeSpamBot(),
    "heavy_beatdown": lambda seed: HeavyBeatdownBot(),
}


def _resolve(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_envs(opponents: List[str], seed: int) -> gym.vector.AsyncVectorEnv:
    """One process per env; env i plays opponents[i]. Finished matches reset in the same step."""
    for name in opponents:
        if name not in OPPONENTS:
            raise ValueError(f"unknown opponent {name!r}; choose from {sorted(OPPONENTS)}")
    fns = [lambda i=i, n=n: ClashEnv(OPPONENTS[n](seed * 1000 + i)) for i, n in enumerate(opponents)]
    return gym.vector.AsyncVectorEnv(fns, autoreset_mode=gym.vector.AutoresetMode.SAME_STEP)


class FrameStack:
    """Last 4 spatial frames per env, oldest first (as serve/policy_server.py stacks them).
    A new match starts with its first frame repeated 4 times."""

    def __init__(self, first: np.ndarray) -> None:
        self.buf = np.repeat(first[:, None], FRAMES, axis=1).astype(np.float32)  # [N,4,14,16,12]

    def push(self, frames: np.ndarray, new_match: np.ndarray) -> None:
        self.buf = np.roll(self.buf, -1, axis=1)
        self.buf[:, -1] = frames
        if new_match.any():
            self.buf[new_match] = frames[new_match][:, None]

    def stacked(self) -> np.ndarray:
        return self.buf.reshape(self.buf.shape[0], FRAMES * CHANNELS, ROWS, COLS)


def legal_masks(obs: Dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """-> card mask [N,5] bool, zone mask [N,5,96] bool. Same rule as serve/policy_server.legality:
    wait is always legal; spells may target any zone; a troop needs a legal tile, else its slot is illegal."""
    g = obs["global_vector"].astype(np.float32)
    zones = card_zone_mask(obs["legal_tile_mask"].reshape(len(g), -1).astype(bool), g)
    cards = obs["legal_card_mask"].astype(bool).copy()
    slots = [i for i in range(cards.shape[1]) if i != WAIT_INDEX]
    cards[:, slots] &= zones[:, slots].any(-1)
    cards[:, WAIT_INDEX] = True
    return cards, zones


class ActorCritic(nn.Module):
    """SpatialPolicyNet plus a value head on its features. Only `net` is exported."""

    def __init__(self, net: SpatialPolicyNet) -> None:
        super().__init__()
        self.net = net
        self.value_head = nn.Linear(net.hidden, 1)
        nn.init.orthogonal_(self.value_head.weight, gain=1.0)
        nn.init.zeros_(self.value_head.bias)

    @torch.no_grad()
    def shrink_policy_heads(self, gain: float) -> None:
        """Standard PPO init: small policy-head weights, so the first policy is near uniform over
        legal actions (the default orthogonal init makes it almost deterministic)."""
        for head in (self.net.card_head, self.net.zone_head):
            head.weight.mul_(gain)

    def forward(self, spatial: Tensor, global_vec: Tensor, card_mask: Tensor, zone_mask: Tensor):
        z, _ = self.net.features(spatial, global_vec, None)
        card, zone, win, elix = self.net.heads(z)
        card, zone = apply_masks(card, zone, card_mask, zone_mask)
        return card, zone, win.squeeze(1), elix.squeeze(1), self.value_head(z).squeeze(1)


def act(ac: ActorCritic, spatial, global_vec, card_mask, zone_mask, greedy: bool = False):
    """-> card [N], zone [N], logp [N], value [N] (tensors)."""
    card_l, zone_l, _, _, value = ac(spatial, global_vec, card_mask, zone_mask)
    card_d = Categorical(logits=card_l)
    card = card_l.argmax(1) if greedy else card_d.sample()
    zone_rows = zone_l[torch.arange(card.shape[0]), card]
    zone_d = Categorical(logits=zone_rows)
    zone = zone_rows.argmax(1) if greedy else zone_d.sample()
    play = (card != WAIT_INDEX).float()
    logp = card_d.log_prob(card) + play * zone_d.log_prob(zone)
    return card, torch.where(card == WAIT_INDEX, torch.zeros_like(zone), zone), logp, value


def env_actions(card: Tensor, zone: Tensor) -> Dict[str, np.ndarray]:
    c, z = card.numpy().astype(np.int64), zone.numpy().astype(np.int64)
    return {"action_card_slot": c, "action_zone_xy": np.stack([z // ZONE_COLS, z % ZONE_COLS], axis=1)}


def _obs_tensors(stack: FrameStack, obs):
    cm, zm = legal_masks(obs)
    return (torch.from_numpy(stack.stacked().copy()), torch.from_numpy(obs["global_vector"].astype(np.float32)),
            torch.from_numpy(cm), torch.from_numpy(zm))


def _final(info: Dict[str, Any], key: str, i: int) -> Any:
    return info["final_info"][key][i]


@torch.no_grad()
def evaluate(net: SpatialPolicyNet, opponent: str, matches_per_env: int, n_envs: int, seed: int,
             greedy: bool = True, blank_troops: bool = False) -> Dict[str, Any]:
    """Each of n_envs envs plays exactly matches_per_env matches (no bias toward short matches).
    blank_troops zeroes the agent's troop channels 0..11, as the phone extractor sends them today."""
    ac = ActorCritic(net).eval()
    envs = make_envs([opponent] * n_envs, seed)
    try:
        obs, _ = envs.reset(seed=seed)
        if blank_troops:
            obs["spatial_grid"][:, :TROOP_CHANNELS] = 0
        stack = FrameStack(obs["spatial_grid"])
        done_count = np.zeros(n_envs, np.int64)
        results: List[float] = []
        crowns: List[List[int]] = []
        plays, steps = 0, 0
        while (done_count < matches_per_env).any():
            sp, g, cm, zm = _obs_tensors(stack, obs)
            card, zone, _, _ = act(ac, sp, g, cm, zm, greedy=greedy)
            active = done_count < matches_per_env
            plays += int(((card != WAIT_INDEX).numpy() & active).sum())
            steps += int(active.sum())
            obs, _, term, trunc, info = envs.step(env_actions(card, zone))
            done = term | trunc
            for i in np.flatnonzero(done):
                if done_count[i] < matches_per_env:
                    results.append(float(_final(info, "outcome", i)))
                    crowns.append([int(x) for x in _final(info, "crowns", i)])
                done_count[i] += 1
            if blank_troops:
                obs["spatial_grid"][:, :TROOP_CHANNELS] = 0
            stack.push(obs["spatial_grid"], done)
    finally:
        envs.close()
    r = np.array(results)
    return {"opponent": opponent, "matches": len(r), "wins": int((r > 0).sum()), "losses": int((r < 0).sum()),
            "draws": int((r == 0).sum()), "win_rate": round(float((r > 0).mean()), 4),
            "mean_crowns_for": round(float(np.mean([c[0] for c in crowns])), 3),
            "mean_crowns_against": round(float(np.mean([c[1] for c in crowns])), 3),
            "play_rate": round(plays / max(steps, 1), 4), "greedy": greedy, "troops_blanked": blank_troops}


def evaluate_all(net, cfg, seed, blank_troops: bool = False) -> List[Dict[str, Any]]:
    ev = cfg["eval"]
    return [evaluate(net, opp, int(ev["matches_per_env"]), int(ev["n_envs"]), seed=seed, greedy=bool(ev["greedy"]),
                     blank_troops=blank_troops)
            for opp in ev["opponents"]]


def evaluate_checkpoint(cfg: Dict[str, Any], state_dict: str | Path, sidecar: Optional[str | Path] = None,
                        seed: int = 30_000) -> Dict[str, Any]:
    """Evaluate a saved state_dict on every eval opponent, with full observations and with troop channels
    blanked. With sidecar, writes the results into that .json as "evaluation_final"."""
    import json

    net = build_model(load_config(_resolve(cfg["model_config"])), seed=0)
    net.load_state_dict(torch.load(_resolve(state_dict), map_location="cpu", weights_only=True))
    net.eval()
    out = {"seed": seed, "protocol": f"{cfg['eval']['n_envs']} envs x {cfg['eval']['matches_per_env']} matches per "
                                     f"opponent, {'argmax' if cfg['eval']['greedy'] else 'sampled'} actions",
           "full_observation": evaluate_all(net, cfg, seed),
           "troops_blanked": evaluate_all(net, cfg, seed, blank_troops=True)}
    print(f"full observation: {_fmt_eval(out['full_observation'])}")
    print(f"troops blanked:   {_fmt_eval(out['troops_blanked'])}")
    if sidecar:
        path = _resolve(sidecar)
        meta = json.loads(path.read_text(encoding="utf-8"))
        meta["evaluation_final"] = out
        path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        print(f"wrote evaluation_final into {path}")
    return out


def _fmt_eval(rows: List[Dict[str, Any]]) -> str:
    return ", ".join(f"{r['opponent']} {r['wins']}/{r['matches']} won" for r in rows)


def train(cfg: Dict[str, Any], seed: Optional[int] = None, max_minutes: Optional[float] = None,
          resume: Optional[str | Path] = None, export_dir: Optional[str] = None,
          export_tag: Optional[str] = None) -> Dict[str, Any]:
    cfg = copy.deepcopy(cfg)
    if seed is not None:
        cfg["seed"] = seed
    if export_dir is not None:
        cfg["export_dir"] = export_dir
    if export_tag is not None:
        cfg["export_tag"] = export_tag
    seed = int(cfg["seed"])
    seed_everything(seed)
    torch.set_num_threads(int(cfg.get("torch_threads", 8)))

    model_cfg = load_config(_resolve(cfg["model_config"]))
    net = build_model(model_cfg, seed=seed)
    ac = ActorCritic(net)
    ac.shrink_policy_heads(float(cfg.get("policy_head_init_gain", 0.01)))
    opt = torch.optim.Adam(ac.parameters(), lr=float(cfg["lr"]), eps=1e-5)
    opponents: List[str] = list(cfg["opponents"])
    N, T = len(opponents), int(cfg["rollout_steps"])
    total_updates = max(1, int(cfg["total_env_steps"]) // (N * T))

    run_name = cfg["run_name"].format(N=cfg.get("ablation", 0), name=cfg.get("name", "ppo"), S=seed)
    run_dir = _resolve(cfg["out_dir"]) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    resolved = {**cfg, "model": model_cfg["model"], "run_name_resolved": run_name}
    (run_dir / "config.yaml").write_text(yaml.safe_dump(resolved, sort_keys=False), encoding="utf-8")
    print(f"run {run_name}: {count_params(net):,} policy params, {N} envs {opponents}, "
          f"{total_updates} updates x {N * T} steps")

    start_update, env_steps = 1, 0
    if resume:
        ck = torch.load(_resolve(resume), map_location="cpu", weights_only=True)
        ac.load_state_dict(ck["actor_critic"])
        opt.load_state_dict(ck["optimizer"])
        start_update, env_steps = int(ck["update"]) + 1, int(ck["env_steps"])
        print(f"resumed from {resume} at update {start_update - 1} ({env_steps:,} env steps)")

    baseline = None
    if cfg["eval"].get("baseline", True) and not resume:
        baseline = evaluate_all(build_model(model_cfg, seed=seed).eval(), cfg, seed=10_000 + seed)
        print(f"blank-weight baseline: {_fmt_eval(baseline)}")

    csv_path = run_dir / "metrics.csv"
    header = ["update", "env_steps", "elapsed_min", "steps_per_sec", "lr", "matches", "win_rate", "mean_return",
              "loss_pi", "loss_v", "entropy", "loss_win", "loss_elixir", "approx_kl", "clip_frac", "play_rate"]
    if not (resume and csv_path.exists()):
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(header)

    envs = make_envs(opponents, seed)
    gamma, lam = float(cfg["gamma"]), float(cfg["gae_lambda"])
    w = {k: float(v) for k, v in cfg["loss_weights"].items()}
    t_start = time.perf_counter()
    deadline = t_start + max_minutes * 60 if max_minutes else None
    recent = deque(maxlen=int(cfg.get("log_window", 100)))  # (opponent, outcome, return)
    history: List[Dict[str, Any]] = []
    try:
        obs, _ = envs.reset(seed=seed)
        stack = FrameStack(obs["spatial_grid"])
        ep_ret = np.zeros(N)
        cur_elix, elix_ok = np.zeros(N, np.float32), np.zeros(N, bool)
        update = start_update - 1
        for update in range(start_update, total_updates + 1):
            frac = 1.0 - (update - 1) / total_updates
            for gparam in opt.param_groups:
                gparam["lr"] = float(cfg["lr"]) * (frac if cfg.get("anneal_lr", True) else 1.0)
            t_roll = time.perf_counter()
            B = {"sp": torch.zeros(T, N, FRAMES * CHANNELS, ROWS, COLS), "g": torch.zeros(T, N, 20),
                 "cm": torch.zeros(T, N, 5, dtype=torch.bool), "zm": torch.zeros(T, N, 5, 96, dtype=torch.bool),
                 "card": torch.zeros(T, N, dtype=torch.long), "zone": torch.zeros(T, N, dtype=torch.long),
                 "logp": torch.zeros(T, N), "val": torch.zeros(T, N), "rew": torch.zeros(T, N),
                 "done": torch.zeros(T, N), "win_y": torch.zeros(T, N), "win_m": torch.zeros(T, N),
                 "elix_y": torch.zeros(T, N), "elix_m": torch.zeros(T, N)}
            ep_rows: List[List[int]] = [[] for _ in range(N)]  # this rollout's steps of each env's current match
            plays = 0
            ac.eval()
            for t in range(T):
                sp, g, cm, zm = _obs_tensors(stack, obs)
                with torch.no_grad():
                    card, zone, logp, val = act(ac, sp, g, cm, zm)
                B["sp"][t], B["g"][t], B["cm"][t], B["zm"][t] = sp, g, cm, zm
                B["card"][t], B["zone"][t], B["logp"][t], B["val"][t] = card, zone, logp, val
                B["elix_y"][t] = torch.from_numpy(cur_elix / 10.0)
                B["elix_m"][t] = torch.from_numpy(elix_ok.astype(np.float32))
                plays += int((card != WAIT_INDEX).sum())
                obs, rew, term, trunc, info = envs.step(env_actions(card, zone))
                done = term | trunc
                B["rew"][t] = torch.from_numpy(rew.astype(np.float32))
                B["done"][t] = torch.from_numpy(done.astype(np.float32))
                ep_ret += rew
                for i in range(N):
                    ep_rows[i].append(t)
                if "enemy_elixir" in info:
                    has = info["_enemy_elixir"] & ~done
                    cur_elix[has] = info["enemy_elixir"][has]
                    elix_ok = has.copy()
                else:
                    elix_ok[:] = False
                for i in np.flatnonzero(done):
                    outcome = float(_final(info, "outcome", i))
                    rows = torch.tensor(ep_rows[i], dtype=torch.long)
                    B["win_y"][rows, i] = (outcome + 1.0) / 2.0  # win 1, draw 0.5, loss 0
                    B["win_m"][rows, i] = 1.0
                    recent.append((opponents[i], outcome, float(ep_ret[i])))
                    ep_ret[i], ep_rows[i] = 0.0, []
                env_steps += N
                stack.push(obs["spatial_grid"], done)
            roll_s = time.perf_counter() - t_roll

            with torch.no_grad():
                sp, g, cm, zm = _obs_tensors(stack, obs)
                next_val = ac(sp, g, cm, zm)[4]
            adv = torch.zeros(T, N)
            last = torch.zeros(N)
            for t in reversed(range(T)):
                nonterm = 1.0 - B["done"][t]
                nv = next_val if t == T - 1 else B["val"][t + 1]
                delta = B["rew"][t] + gamma * nv * nonterm - B["val"][t]
                last = delta + gamma * lam * nonterm * last
                adv[t] = last
            ret = adv + B["val"]

            flat = {k: v.reshape(T * N, *v.shape[2:]) for k, v in B.items()}
            flat["adv"], flat["ret"] = adv.reshape(-1), ret.reshape(-1)
            ac.train()
            stats: Dict[str, List[float]] = {k: [] for k in ["pi", "v", "ent", "win", "elix", "kl", "clip"]}
            mb = int(cfg["minibatch_size"])
            for _ in range(int(cfg["update_epochs"])):
                for idx in torch.randperm(T * N).split(mb):
                    m = {k: v[idx] for k, v in flat.items()}
                    card_l, zone_l, win_l, elix_p, v = ac(m["sp"], m["g"], m["cm"], m["zm"])
                    card_d = Categorical(logits=card_l)
                    zone_d = Categorical(logits=zone_l[torch.arange(len(idx)), m["card"]])
                    play = (m["card"] != WAIT_INDEX).float()
                    logp = card_d.log_prob(m["card"]) + play * zone_d.log_prob(m["zone"])
                    ratio = (logp - m["logp"]).exp()
                    a = m["adv"]
                    a = (a - a.mean()) / (a.std() + 1e-8)
                    clip = float(cfg["clip_coef"])
                    loss_pi = -torch.min(ratio * a, ratio.clamp(1 - clip, 1 + clip) * a).mean()
                    loss_v = 0.5 * (v - m["ret"]).pow(2).mean()
                    ent = (card_d.entropy() + play * zone_d.entropy()).mean()
                    loss_win = (F.binary_cross_entropy_with_logits(win_l, m["win_y"], reduction="none") * m["win_m"]
                                ).sum() / m["win_m"].sum().clamp(min=1.0)
                    loss_elix = ((elix_p - m["elix_y"]).pow(2) * m["elix_m"]).sum() / m["elix_m"].sum().clamp(min=1.0)
                    loss = (loss_pi + w["value"] * loss_v - w["entropy"] * ent
                            + w["win"] * loss_win + w["elixir"] * loss_elix)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(ac.parameters(), float(cfg["max_grad_norm"]))
                    opt.step()
                    with torch.no_grad():
                        lr_ = logp - m["logp"]
                        stats["kl"].append(float(((lr_.exp() - 1) - lr_).mean()))
                        stats["clip"].append(float(((ratio - 1).abs() > clip).float().mean()))
                    for k, val_ in (("pi", loss_pi), ("v", loss_v), ("ent", ent), ("win", loss_win),
                                    ("elix", loss_elix)):
                        stats[k].append(val_.item())

            elapsed = (time.perf_counter() - t_start) / 60
            outs = [o for _, o, _ in recent]
            row = {"update": update, "env_steps": env_steps, "elapsed_min": round(elapsed, 3),
                   "steps_per_sec": round(N * T / max(time.perf_counter() - t_roll, 1e-9), 1),
                   "lr": opt.param_groups[0]["lr"], "matches": len(outs),
                   "win_rate": round(float(np.mean([o > 0 for o in outs])), 4) if outs else float("nan"),
                   "mean_return": round(float(np.mean([r for *_, r in recent])), 4) if outs else float("nan"),
                   "loss_pi": np.mean(stats["pi"]), "loss_v": np.mean(stats["v"]), "entropy": np.mean(stats["ent"]),
                   "loss_win": np.mean(stats["win"]), "loss_elixir": np.mean(stats["elix"]),
                   "approx_kl": np.mean(stats["kl"]), "clip_frac": np.mean(stats["clip"]),
                   "play_rate": round(plays / (N * T), 4)}
            history.append(row)
            with open(csv_path, "a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([row[h] for h in header])
            if update % int(cfg.get("print_every", 5)) == 0 or update == total_updates:
                print(f"upd {update:>4}/{total_updates} | {env_steps:>9,} steps | {elapsed:6.1f} min | "
                      f"win {row['win_rate']:.3f} ret {row['mean_return']:+.3f} (last {len(outs)}) | "
                      f"ent {row['entropy']:.3f} kl {row['approx_kl']:.4f} v {row['loss_v']:.4f} "
                      f"win_bce {row['loss_win']:.3f} | play {row['play_rate']:.3f} | "
                      f"{row['steps_per_sec']:.0f} steps/s (rollout {roll_s:.1f}s)", flush=True)
            if update % int(cfg.get("save_every", 10)) == 0 or update == total_updates:
                torch.save({"actor_critic": ac.state_dict(), "optimizer": opt.state_dict(), "update": update,
                            "env_steps": env_steps, "seed": seed}, run_dir / "last.pt")
            if deadline and time.perf_counter() > deadline:
                print(f"stopping: --max-minutes {max_minutes} reached at update {update}")
                torch.save({"actor_critic": ac.state_dict(), "optimizer": opt.state_dict(), "update": update,
                            "env_steps": env_steps, "seed": seed}, run_dir / "last.pt")
                break
    finally:
        envs.close()

    net.eval()
    final = evaluate_all(net, cfg, seed=20_000 + seed)
    print(f"trained policy:        {_fmt_eval(final)}")
    minutes = (time.perf_counter() - t_start) / 60

    from export.export_ts import export

    export_dir = _resolve(cfg.get("export_dir") or run_dir)
    tag = cfg.get("export_tag") or run_name
    meta = {
        "weights": f"PPO stage 1 from blank weights (seed {seed}), {env_steps:,} simulator steps, {update} updates",
        "training": {"script": "ml/train_ppo.py", "config": cfg, "env_steps": env_steps, "updates": update,
                     "minutes": round(minutes, 2), "opponents": opponents, "run": run_name},
        "evaluation": {"protocol": f"{cfg['eval']['n_envs']} envs x {cfg['eval']['matches_per_env']} matches per "
                                   f"opponent, {'argmax' if cfg['eval']['greedy'] else 'sampled'} actions as served",
                       "trained": final, "blank_weight_baseline": baseline},
    }
    exp = export(model_cfg, tag=tag, seed=seed, out_dir=export_dir, model=net, extra_meta=meta)
    sd_path = exp["pt"].with_name(exp["pt"].stem + "_state_dict.pt")
    torch.save(net.state_dict(), sd_path)
    print(f"state_dict for audit/verify_submission.py: {sd_path}")
    return {"run_dir": run_dir, "history": history, "export": exp, "state_dict": sd_path, "eval": final,
            "baseline": baseline, "env_steps": env_steps, "minutes": minutes}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "ml" / "configs" / "ppo.yaml"))
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--max-minutes", type=float, default=None)
    ap.add_argument("--resume", default=None, help="runs/<run>/last.pt to continue from")
    ap.add_argument("--export-dir", default=None, help="where the final .pt/.json go (default: the run folder)")
    ap.add_argument("--export-tag", default=None, help="file name tag (default: the run name)")
    ap.add_argument("--evaluate", default=None, metavar="STATE_DICT",
                    help="only evaluate this state_dict (full observation and troop channels blanked)")
    ap.add_argument("--sidecar", default=None, help="with --evaluate: write the results into this .json")
    ap.add_argument("--matches-per-env", type=int, default=None, help="override eval.matches_per_env")
    args = ap.parse_args(argv)
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if args.matches_per_env:
        cfg["eval"]["matches_per_env"] = args.matches_per_env
    if args.evaluate:
        evaluate_checkpoint(cfg, args.evaluate, args.sidecar)
        return 0
    train(cfg, seed=args.seed, max_minutes=args.max_minutes, resume=args.resume,
          export_dir=args.export_dir, export_tag=args.export_tag)
    return 0


if __name__ == "__main__":
    sys.exit(main())
