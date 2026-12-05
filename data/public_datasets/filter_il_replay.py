"""Pull IL_Replay_1115 matches where one player's deck shares 6+ cards with our locked deck.

Dataset: https://huggingface.co/datasets/A1A2CV3/IL_Replay_1115 (Apache-2.0, plain replay data, not a policy).
Run where Hugging Face is reachable (Muse or Colab):

    pip install huggingface_hub pyarrow
    python data/public_datasets/filter_il_replay.py --out data/public_datasets/il_replay_locked.jsonl

Each output line is one (replay, player side) whose deck matches 6+ locked cards:
    replay_tag, side, result, deck_match_count, deck, plays
where each play is {t (seconds), card_id (schema id 0..7 or -1 if not a locked card), card_key, cell_x, cell_y}.
cell_x/cell_y are the dataset's 18x32 arena cells. Mapping them to the schema's 96 tactical zones and
recovering the hand slot (not in this dataset) is left to the encoder.
"""
import argparse
import json
import re

import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

REPO = "A1A2CV3/IL_Replay_1115"
LOCKED = ["knight", "archers", "giant", "musketeer", "valkyrie", "minions", "fireball", "arrows"]
CARD_ID = {name: i for i, name in enumerate(LOCKED)}
MIN_MATCH = 6


def base_card(key):
    # "valkyrie-hero" / "musketeer-ev1" -> "valkyrie" / "musketeer"
    return re.sub(r"-(ev\d+|hero)$", "", key or "")


def matching_sides(payload):
    for side in ("team", "opponent"):
        for player in payload["battle"][side]["players"]:
            deck = [base_card(c["card_key"]) for c in player["deck"]]
            count = len(set(deck) & set(LOCKED))
            if count >= MIN_MATCH:
                yield side, deck, count


def plays_for(payload, side):
    out = []
    for ev in payload.get("events", []):
        if ev.get("side") != side or ev.get("kind") != "play_card":
            continue
        card = base_card(ev.get("card_key"))
        cell = ev.get("coordinates", {}).get("grid_cell_floor", {})
        out.append({
            "t": ev.get("time_seconds"),
            "card_id": CARD_ID.get(card, -1),
            "card_key": card,
            "cell_x": cell.get("x"),
            "cell_y": cell.get("y"),
        })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/public_datasets/il_replay_locked.jsonl")
    args = ap.parse_args()

    files = [f for f in HfApi().list_repo_files(REPO, repo_type="dataset")
             if f.startswith("replays/") and f.endswith(".parquet")]
    seen = kept = 0
    with open(args.out, "w") as fh:
        for name in sorted(files):
            path = hf_hub_download(REPO, name, repo_type="dataset")
            table = pq.read_table(path, columns=["replay_tag", "result", "payload_json"])
            for tag, result, raw in zip(*(table.column(c).to_pylist() for c in table.column_names)):
                seen += 1
                payload = json.loads(raw)
                if isinstance(payload, str):  # some rows are double-encoded
                    payload = json.loads(payload)
                for side, deck, count in matching_sides(payload):
                    kept += 1
                    fh.write(json.dumps({
                        "replay_tag": tag,
                        "side": side,
                        "result": result if side == "team" else {"victory": "defeat", "defeat": "victory"}.get(result, result),
                        "deck_match_count": count,
                        "deck": deck,
                        "plays": plays_for(payload, side),
                    }) + "\n")
            print(f"{name}: {seen} replays read, {kept} matching decks so far")
    print(f"DONE: {kept} matching player-decks out of {seen} replays -> {args.out}")


if __name__ == "__main__":
    main()
