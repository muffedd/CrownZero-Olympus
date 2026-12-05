"""Append every orchestrator decision (without the spatial grid) to a JSONL file: python scripts/decision_logger.py runs/live_decisions.jsonl"""
import asyncio, json, sys, time
import websockets

async def main(path):
    while True:
        try:
            async with websockets.connect("ws://127.0.0.1:8765", max_size=2**22) as ws:
                with open(path, "a", encoding="utf-8") as f:
                    async for raw in ws:
                        m = json.loads(raw)
                        if "meta" not in m:
                            continue
                        v = dict(m["vision_to_policy"]); v.pop("spatial_grid_b64", None); v.pop("legal_tile_mask_b64", None)
                        p = dict(m["policy_to_executor_and_ui"]); p.pop("heatmap_8x12", None)
                        f.write(json.dumps({"t": time.time(), "meta": m["meta"], "v": v, "p": p}) + "\n"); f.flush()
        except Exception as e:
            print("logger reconnect:", e, flush=True)
            await asyncio.sleep(1)

asyncio.run(main(sys.argv[1]))
