"""Dev-only feed with match-like density, for checking the dashboard layout.

Card 4's mock fills every unit channel with random noise (~90 units). A real match
has a handful per side. This emits the same message shape with units that spawn on
their own side, walk their lane toward the enemy tower, take damage and die.

    python ui/dashboard/dev/realistic_mock.py --port 8766      # then open /?ws=ws://127.0.0.1:8766
"""
import argparse, asyncio, base64, json, time
import numpy as np

CARDS = ["knight", "archers", "giant", "musketeer", "valkyrie", "minions", "fireball", "arrows"]
COST = [3, 3, 5, 4, 4, 3, 4, 3]
KIND = {0: 0, 1: 1, 2: 4, 3: 2, 4: 0, 5: 3}  # card id -> channel offset (tank, swarm, ranged, air, targeter)
TOWERS = {"aL": (14, 2), "aR": (14, 9), "aK": (15, 5), "eL": (1, 2), "eR": (1, 9), "eK": (0, 5)}


class Sim:
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
        self.units, self.elixir, self.enemy, self.win = [], 5.0, 5.0, 0.5
        self.hp = {k: 1.0 for k in TOWERS}
        self.hand, self.queue = [0, 1, 2, 3], [4, 5, 6, 7]
        self.last = None
        self.i = 0

    def step(self):
        r = self.rng
        self.i += 1
        self.elixir = min(10.0, self.elixir + 0.18)
        self.enemy = min(10.0, self.enemy + 0.18)
        play = (-1, None)
        if self.i % 7 == 0:
            ok = [s for s, c in enumerate(self.hand) if COST[c] <= self.elixir]
            if ok:
                s = int(r.choice(ok)); c = self.hand[s]
                self.elixir -= COST[c]
                self.hand[s] = self.queue.pop(0); self.queue.append(c)
                lane = int(r.choice([2, 9]))
                if c < 6:
                    self.units.append(dict(team="a", card=c, r=13.0, c=lane, hp=1.0, v=0.28 if c in (0, 2, 4) else 0.4))
                play = (s, [int(r.integers(4, 8)), lane])
        if self.i % 9 == 0 and self.enemy >= 3:
            self.enemy -= 3
            c = int(r.choice([0, 1, 3, 5]))
            self.units.append(dict(team="e", card=c, r=2.0, c=int(r.choice([2, 9])), hp=1.0, v=0.3))
        for u in self.units:
            u["r"] += -u["v"] if u["team"] == "a" else u["v"]
            u["hp"] -= float(r.uniform(0, 0.05))
        self.units = [u for u in self.units if u["hp"] > 0.05 and 2.0 <= u["r"] <= 13.5][:12]
        self.win = float(np.clip(self.win + r.normal(0, 0.025), 0.05, 0.95))
        return play

    def messages(self, play):
        ts = self.i * 500
        grid = np.zeros((14, 16, 12), np.float32)
        for u in self.units:
            ch = KIND[u["card"]] + (0 if u["team"] == "a" else 6)
            grid[ch, int(round(u["r"])), u["c"]] = u["hp"]
        for k, (rr, cc) in TOWERS.items():
            grid[12, rr, cc] = self.hp[k]
        grid[13, 8:, :] = 1.0
        g = np.zeros(20, np.float32)
        g[0] = self.elixir / 10; g[1] = min(1.0, ts / 180000); g[2] = 1.0 if ts >= 120000 else 0.0
        g[4:8] = self.hand; g[8:12] = [COST[c] / 10 for c in self.hand]; g[12] = self.queue[0]
        mask = [1] + [1 if COST[c] <= self.elixir else 0 for c in self.hand]
        slot, zone = play
        zone = zone or [4, 5]
        heat = np.zeros((8, 12))
        for rr in range(8):
            for cc in range(12):
                heat[rr, cc] = np.exp(-(((rr - zone[0]) / 1.4) ** 2 + ((cc - zone[1]) / 1.6) ** 2))
        heat /= heat.sum()
        p = np.sort(self.rng.dirichlet([4, 2, 1]))[::-1]
        top = [dict(card=CARDS[self.hand[(max(slot, 0) + n) % 4]], zone=[int(zone[0]), int(np.clip(zone[1] + n * 2 - 2, 0, 11))], prob=float(p[n])) for n in range(3)]
        vision = dict(schema_version="1.0.0", timestamp_ms=ts, source="local_sim",
                      spatial_grid_b64=base64.b64encode(grid.tobytes()).decode(), global_vector=[float(x) for x in g],
                      legal_card_mask=mask, legal_tile_mask_b64=base64.b64encode(np.ones((8, 12), np.uint8).tobytes()).decode())
        policy = dict(schema_version="1.0.0", timestamp_ms=ts, action_card_slot=slot + 1, action_zone_xy=zone,
                      heatmap_8x12=heat.tolist(), top3_plays=top, win_prob=self.win,
                      est_enemy_elixir=float(self.enemy), inference_ms=float(3.5 + self.rng.gamma(2, 0.8)))
        return dict(vision_to_policy=vision, policy_to_executor_and_ui=policy)


async def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=8766); ap.add_argument("--hz", type=float, default=2.0)
    a = ap.parse_args()
    from websockets.asyncio.server import broadcast, serve
    clients = set(); sim = Sim()

    async def handler(ws):
        clients.add(ws)
        try:
            async for _ in ws:
                pass
        finally:
            clients.discard(ws)

    async with serve(handler, "127.0.0.1", a.port):
        print(f"[realistic-mock] ws://127.0.0.1:{a.port} at {a.hz} Hz", flush=True)
        nxt = time.monotonic()
        while True:
            play = sim.step()
            if clients:
                broadcast(list(clients), json.dumps(sim.messages(play)))
            nxt += 1 / a.hz
            await asyncio.sleep(max(0, nxt - time.monotonic()))

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
