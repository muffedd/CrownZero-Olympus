# Phone states

`states_180.jsonl`: 180 `vision_to_policy` messages (schema 1.1.0) from two live Training Camp matches at 2 Hz.
Lines 1-109 are match 1 (54 s, cards played by hand). Lines 110-180 are match 2 (35 s).

- Troop channels 0-11 are all zeros. There is no troop detector yet, so do not train on them as "no troops".
- The old deck was used. Cards outside the locked deck are id -1, cost 0.
- All 180 pass the 1.1.0 validator. `next_card_id` is -1 in 140 of them, because that card is not in the locked deck.
- The states were recomputed from the recorded frames with the current extractor.
