# Behavioral-cloning data format

One `.npz` file per match, in a single folder (`data_dir` in `ml/configs/bc.yaml`). `T` is the number of decision frames in the match (2 Hz).
Load it with `np.load(path, allow_pickle=False)`. `ml/bc_data.validate_npz` checks every rule below and raises an error naming the file and the array.

| array | shape | dtype | meaning |
|---|---|---|---|
| `spatial` | `[T, 56, 16, 12]` | float32 | 4 stacked frames × 14 channels, **oldest frame first** (channels 42..55 = current frame). Channel meaning per `contracts/state_schema.json`. |
| `global_vec` | `[T, 20]` | float32 | the 20 global fields from `state_schema.json`, current frame |
| `card_label` | `[T]` | int64 | action taken: `0` = wait, `1..4` = hand slots 0..3 |
| `zone_label` | `[T]` | int64 | `0..95` on the 8×12 tactical grid (`zone = row * 12 + col`). **Ignored when `card_label == 0`** (store 0). |
| `card_mask` | `[T, 5]` | bool | True = legal at that frame. Index 0 (wait) must be True. |
| `zone_mask` | `[T, 96]` | bool | True = legal **troop** placement for the frame. Spells ignore it: a hand slot whose id in `global_vec[4..7]` is a spell may target all 96 zones (same rule as `serve/policy_server.legality`). The loader expands it to a per-card `[T, 5, 96]` mask. |
| `win_label` | `[T]` | float32 | match outcome from our side, `1.0` = win, `0.0` = loss, same value on every frame |
| `enemy_elixir` | `[T]` | float32 | enemy elixir **/ 10**, so 0.0..1.0. Same normalisation as `global_vec[0]` (`elixir_norm`). |

Rules:
- Every array has the same `T`, and `T > 0`.
- The labelled action has to be legal: `card_mask[t, card_label[t]]` must be True. On a troop play `zone_mask[t, zone_label[t]]` must be True too; a spell play may use any zone.
- `global_vec[4..7]` (hand card ids) must be whole numbers in `-1..7`, since they decide which slots are spells.
- No NaN or inf values.
- Mirroring, augmentation and wait/play balancing happen **upstream** (`data/augment.py`), not in this repo's trainer. The trainer only reweights card classes (`class_balance: true`).
- Train/val is split **by match file**, so keep one match per file.

## Switching from synthetic to real data

In `ml/configs/bc.yaml`, set `synthetic: false` and `data_dir: <folder of .npz matches>`. Nothing else changes.
`make_synthetic` produces data in this exact format, so it is a working template.
