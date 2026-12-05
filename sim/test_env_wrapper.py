"""python -m pytest sim/test_env_wrapper.py"""
import numpy as np
import pytest

pytest.importorskip("royalesim")
from contracts import validators as v
from sim.domain_rand import DomainRandomizationWrapper
from sim.env_wrapper import CARDS, ClashEnv, zone_to_engine, TILE
from sim.scripted_opponents import BridgeSpamBot, HeavyBeatdownBot, PassiveBot, RandomBot


class RandomLegal:
    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)

    def act(self, o):
        slot = int(self.rng.choice(np.flatnonzero(o["legal_card_mask"])))
        ok = np.ones((8, 12)) if slot and CARDS[int(o["global_vector"][3 + slot])]["is_spell"] else o["legal_tile_mask"]
        return {"action_card_slot": slot, "action_zone_xy": list(self.rng.choice(np.argwhere(ok)))}


def check(o):
    v.validate_spatial_grid(o["spatial_grid"])
    v.validate_global_vector(o["global_vector"])
    v.validate_legal_tile_mask(o["legal_tile_mask"])
    v.check_card_mask_consistency(v.validate_legal_card_mask(o["legal_card_mask"]), o["global_vector"])


def play(seed):
    env, me = ClashEnv(RandomLegal(seed + 1)), RandomLegal(seed)
    o, _ = env.reset(seed=seed)
    trace, done, info = [], False, {}
    while not done:
        check(env.obs[0]), check(env.obs[1])
        o, r, done, _, info = env.step(me.act(o))
        assert not info["illegal"] and not info["opponent_illegal"]
        ok = {None, "GAME_OVER"} if done else {None}  # a play in the step that ends the match comes too late
        assert {info["refused"], info["opponent_refused"]} <= ok, "mask offered a tile the engine refuses"
        trace.append(np.r_[o["spatial_grid"].ravel(), o["global_vector"], r])
        assert len(trace) < 800
    return np.array(trace), info


@pytest.mark.parametrize("seed", range(20))
def test_full_matches_obey_contract(seed):
    trace, info = play(seed)
    assert trace[:, :12 * 192].any(), "no troop was ever drawn"
    assert len(trace) > 60 and info["outcome"] in (-1, 0, 1)


def test_same_seed_same_match():
    assert np.array_equal(play(3)[0], play(3)[0])


def test_troop_lands_in_the_aimed_zone_for_both_sides():
    for team in (0, 1):
        env = ClashEnv()
        env.reset(seed=0)
        slot = next(i for i in range(1, 5) if not CARDS[int(env.obs[team]["global_vector"][3 + i])]["is_spell"]
                    and env.obs[team]["legal_card_mask"][i])
        act = {"action_card_slot": slot, "action_zone_xy": [5, 1]}
        wait = {"action_card_slot": 0, "action_zone_xy": [0, 0]}
        env.opponent = type("One", (), {"act": lambda self, o: act if team else wait})()
        env.step(wait if team else act)
        mine, other = env.obs[team]["spatial_grid"], env.obs[1 - team]["spatial_grid"]
        rows, cols = np.nonzero(mine[:6].any(0))
        assert len(rows) and (abs(rows - 10.5) <= 1.5).all() and (cols <= 3).all(), (rows, cols)
        assert np.array_equal(np.argwhere(other[6:12].any(0)), np.argwhere(mine[:6].any(0)[::-1, ::-1]))
        assert not mine[6:12].any()


def test_illegal_action_is_a_wait():
    env = ClashEnv()
    env.reset(seed=0)
    before = env.state["players"][0]["elixir_milli"]
    slot = next(i for i in range(1, 5) if not CARDS[int(env.obs[0]["global_vector"][3 + i])]["is_spell"])
    *_, info = env.step({"action_card_slot": slot, "action_zone_xy": [0, 0]})
    assert info["illegal"] and env.state["players"][0]["elixir_milli"] >= before


def test_zone_geometry():
    assert zone_to_engine(0, 7, 0) == (int(.75 * TILE), 2 * TILE - 1)
    assert zone_to_engine(1, 7, 0) == (int(17.25 * TILE), 30 * TILE + 1)


@pytest.mark.parametrize("bot", [PassiveBot(), RandomBot(7), BridgeSpamBot(), HeavyBeatdownBot()], ids=lambda b: type(b).__name__)
def test_scripted_bots_play_legally_under_domain_randomization(bot):
    env, me, plays = DomainRandomizationWrapper(ClashEnv(bot), seed=0), RandomLegal(0), 0
    for seed in range(3):
        o, _ = env.reset(seed=seed)
        done = False
        while not done:
            check(o)
            before = env.unwrapped.last_play[1]
            o, _, done, _, info = env.step(me.act(o))
            plays += env.unwrapped.last_play[1] != before
            assert not info["opponent_illegal"] and info["opponent_refused"] in (None, "GAME_OVER")
    assert plays
