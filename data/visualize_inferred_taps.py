"""Draw inferred taps on match frames for a quick human check."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import action_inferrer


class TapVisualizer:
    """Export labeled frames with a red crosshair on each inferred tap."""

    @staticmethod
    def export(npz_path, out_dir, samples=20, seed=0, schema_path=None) -> list:
        npz_path = Path(npz_path)
        out_dir = Path(out_dir)
        if not npz_path.is_file():
            raise FileNotFoundError(npz_path)
        data = np.load(npz_path)
        out_dir.mkdir(parents=True, exist_ok=True)
        for old in out_dir.glob("sample_*.png"):
            old.unlink()
        if int(data["accepted"]) != 1:
            return []
        count = int(data["card_id"].shape[0])
        take = min(max(0, int(samples)), count)
        if take == 0:
            return []
        if take == count:
            chosen = list(range(count))
        else:
            rng = np.random.default_rng(seed)
            chosen = sorted(int(index) for index in rng.choice(count, size=take, replace=False))
        match_dir = Path(str(data["match_dir"].item()))
        frames, _meta, error = action_inferrer.ActionInferrer.load_match(match_dir)
        if error or not frames:
            raise FileNotFoundError(match_dir)
        names = TapVisualizer._card_names(schema_path)
        paths = []
        for rank, index in enumerate(chosen):
            evidence = int(data["evidence_frame"][index])
            image = frames[evidence].copy()
            x = int(round(float(data["tap_x"][index])))
            y = int(round(float(data["tap_y"][index])))
            TapVisualizer._draw_crosshair(image, x, y)
            card_id = int(data["card_id"][index])
            name = names.get(card_id, str(card_id))
            label = (
                f"f{int(data['frame_index'][index])} {name} "
                f"{int(data['grid_row'][index])},{int(data['grid_col'][index])}"
            )
            image = TapVisualizer._draw_label(image, label)
            path = out_dir / f"sample_{rank:02d}.png"
            Image.fromarray(image).save(path)
            paths.append(path)
        return paths

    @staticmethod
    def main(argv=None) -> int:
        parser = argparse.ArgumentParser(description="Draw red crosshairs on inferred taps.")
        parser.add_argument("--samples", type=int, default=20)
        parser.add_argument("--npz", default="/tmp/test_taps.npz")
        parser.add_argument("--out-dir", default="/tmp/inferred_tap_viz")
        parser.add_argument("--seed", type=int, default=0)
        parser.add_argument("--schema", default=None)
        args = parser.parse_args(argv)
        try:
            paths = TapVisualizer.export(
                args.npz, args.out_dir, samples=args.samples, seed=args.seed, schema_path=args.schema
            )
        except FileNotFoundError as exc:
            print(f"missing input {exc}", file=sys.stderr)
            return 1
        data = np.load(args.npz)
        if int(data["accepted"]) != 1:
            reason = data["reject_reason"].item()
            print(f"clip rejected, reason={reason}, wrote 0 labeled frames")
            return 0
        print(f"wrote {len(paths)} labeled frames to {args.out_dir}")
        return 0

    @staticmethod
    def _card_names(schema_path) -> dict:
        path = schema_path or action_inferrer.ActionInferrer.default_schema()
        schema = action_inferrer.ActionInferrer.load_schema(path)
        return {card["id"]: card["name"] for card in schema["cards"]}

    @staticmethod
    def _draw_crosshair(image, x: int, y: int) -> None:
        height, width = image.shape[:2]
        arm = max(8, width // 16)
        red = np.array([255, 0, 0], dtype=np.uint8)
        for offset in range(-arm, arm + 1):
            for thick in (-1, 0, 1):
                xx = x + offset
                yy = y + thick
                if 0 <= xx < width and 0 <= yy < height:
                    image[yy, xx] = red
                xx = x + thick
                yy = y + offset
                if 0 <= xx < width and 0 <= yy < height:
                    image[yy, xx] = red

    @staticmethod
    def _draw_label(image, label: str):
        width = image.shape[1]
        canvas = Image.fromarray(image)
        draw = ImageDraw.Draw(canvas)
        size = max(12, min(18, width // 10))
        font = ImageFont.load_default(size=size)
        draw.text((5, 3), label, fill=(0, 0, 0), font=font)
        draw.text((4, 2), label, fill=(255, 255, 255), font=font)
        return np.array(canvas, dtype=np.uint8)


if __name__ == "__main__":
    raise SystemExit(TapVisualizer.main())
