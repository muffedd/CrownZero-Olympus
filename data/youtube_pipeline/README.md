# YouTube pipeline manifest

`manifest.json` lists 26 Clash Royale videos that use the locked deck
(knight, archers, giant, musketeer, valkyrie, minions, fireball, arrows).

## How each video was checked
- **Speed:** the player's `playbackRate` was 1 and the footage plays in real time.
- **Resolution:** the highest stream YouTube offers is at least 720p. `resolution` is the short side of that stream.
- **Frames:** 12 frames per video, spread over the whole length. On every gameplay frame the hand bar and elixir bar were cropped and looked at.
- **Facecam:** none of the 26 videos has a facecam or overlay on the hand bar, elixir bar or towers.
- **Deck:** `deck_match_count` is how many of the 8 locked cards were actually seen in the hand bar. For TV Royale replays it was also read from the replay's deck line. The minimum is 6 of 8.

## Caveats for Instinct
- **Not pro matches.** Pro players don't use this starter deck. Only 4 of about 900 RoyaleTube pro replays matched 6/8, and one of those was 608p.
- **Where they come from.** 3 videos are TV Royale replays. The other 23 are new-account walkthroughs and "playing from scratch" videos, which use this deck early on.
- **Uncut means uncut matches.** Every match is a full match at 1x. But walkthroughs hold several matches, with menu, chest and loading screens in between. Instinct should split at non-arena frames.
- **Mixed decks.** Some videos change one or two cards between matches. Mini P.E.K.K.A in place of Valkyrie is the most common.

## Rejected after checking
- v1MtekZ4I0w (2v2 mode)
- GBzj23Dvhxw (608p)
- vqCt2VNQ9GU, Vp1062UPptc, Tw35OXG8fGI (fewer than 6 locked cards seen)
- ZbFyme6cQtM, nAerccojFQ4 (other decks)
- umm76Z0tk7A (540p)

## Other public datasets (extra data, not a replacement)
These are plain data, not trained policies, so the Forbidden rule allows them. Never use anyone's trained gameplay policy or checkpoint (for example KataCR's policy weights).

| Dataset | What it has | License | Fit with `state_schema.json` |
|---|---|---|---|
| Hugging Face `chrisrca/clash-royale-tv-replays` | TV Royale frames, about 10 fps, 540x960, all arenas, about 1.9 TB | MIT | Good for the perception side (unit grid, hand, elixir). No actions and no deck labels, so we must filter by deck and infer actions ourselves. |
| Hugging Face `A1A2CV3/IL_Replay_1115` | About 156k top-ladder replays: card played, tile and time for both players, plus decks and results | Apache-2.0 | Maps to the action heads (card + zone). No frames or hand order, and top-ladder decks rarely match ours, so filter to replays with 6+ locked cards first. |
| GitHub `wty-yy/KataCR` detection set | Labelled boxes for units, towers and elixir | MIT (detection data only) | Training data for the frame-to-state detector. Its replay set has no license and uses another deck; skip it. |
| Kaggle battle-log dumps | Deck, trophies and result per match, millions of matches | Check each dataset's own license before use | No frames or actions. Useful only for win-rate stats of the locked deck. |

Plan: keep the 26 YouTube videos as the locked-deck behaviour-cloning set, use the TV-replay frames and KataCR boxes to train the state extractor, and treat IL_Replay rows that pass the deck filter as extra action labels.

### IL_Replay deck filter
`data/public_datasets/filter_il_replay.py` keeps only player decks with 6+ locked cards and writes their card plays (card id, time, arena cell) as JSONL. Run it on Muse or Colab, because it downloads the 563 MB dataset from Hugging Face. Expect very few rows: a server-side check on part of the data found no match where knight, archers, giant, musketeer, valkyrie and minions all appear.
