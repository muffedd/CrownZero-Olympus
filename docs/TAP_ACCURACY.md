# Tap accuracy: navin_tc_01

Target: at least 85% of 20 marked taps matched to an inferred play (`data/state_action_inferrer.py`, `ACCURACY_TARGET, ACCURACY_MARKS = 0.85, 20`, from `docs/AGENT_MASTER_SPEC.md`).

Result on `data/dataset_store/human_matches/navin_tc_01/`: **14 of 20 = 70%**, below the target. Every matched play has the same zone as its tap.

Command (states and taps from PR #57, commit 5ca8d7c):

```
python -m data.state_action_inferrer states.jsonl --taps taps.jsonl --accuracy
```

## Cause of the 6 misses

- **3 misses (marks 4, 11, 16): mini_pekka.** The match was played with Mini P.E.K.K.A., which is not in the locked deck in `contracts/state_schema.json`. The extractor writes hand id -1 for it, so the inferrer cannot see those plays.
- **1 miss (mark 1): tap before capture.** The first tap was logged 8.9 s before the first captured state, so no state covers it.
- **2 misses (marks 19, 20): dropped frames.** Near the end of the match the capture fell to about 0.67 Hz, with gaps of about 1.5 s, over the inferrer's 1.0 s window (`MAX_GAP_MS`), so those plays were not detected.

The schema is not changed.

## Recommendation

Re-record a match with the locked deck, starting the tap logger and state capture together and keeping capture at 2 Hz to the end, then re-run the command above.
