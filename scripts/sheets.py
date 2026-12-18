"""Contact sheets for judging the engine by eye: for every prompt, eager fp32 (the reference), eager bf16 and Flare.

    python scripts/sheets.py OUT_DIR --conditions cond.pt student-5-step.safetensors [more.safetensors]

cond.pt holds real text-encoder outputs: `tokens` [P, 64, D], `mask` [P, 64], `pool` [P, D] and, for the labels,
`prompts`. Needs Pillow. Each prompt gets three rows of `--seeds` sprites; row i of every method starts from the same
noise. Also prints the pixel differences per model.
"""
import argparse
from pathlib import Path

import torch
from PIL import Image, ImageDraw

from solstice_flare import Engine, eager_sample, load, seeded_noise
from solstice_flare.check import sprite_diff
from solstice_flare.engine import schedule


def rgba8(x):
    """Model space -> uint8 RGBA as generate.to_images: binary alpha, colour zero where transparent."""
    x = x.float().clamp(-1, 1)
    opaque = x[:, 3:4] > 0
    rgb = ((x[:, :3] + 1) * 127.5).round().clamp(0, 255) * opaque
    return torch.cat([rgb, opaque * 255.0], 1).to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()


def sheet(path, rows, prompts, scale=3, per_file=8):
    """rows: [(label, [P, S, 4, 32, 32])]; the first is the reference, the others sit under it for each prompt."""
    S = rows[0][1].shape[1]
    cell, pad, left = 32 * scale, 2, 150
    files = []
    for f0 in range(0, len(prompts), per_file):
        ps = range(f0, min(f0 + per_file, len(prompts)))
        band = len(rows) * (cell + pad) + 16
        img = Image.new("RGB", (left + S * (cell + pad), len(ps) * band), "white")
        d = ImageDraw.Draw(img)
        for k, p in enumerate(ps):
            y0 = k * band
            d.text((4, y0), f"{p}: {prompts[p][:100]}", fill="black")
            for r, (label, lat) in enumerate(rows):
                y = y0 + 14 + r * (cell + pad)
                d.text((4, y + cell // 2 - 6), label, fill="black" if r == 0 else (160, 0, 0))
                for s, im in enumerate(rgba8(lat[p])):
                    bg = Image.new("RGBA", (cell, cell), (235, 235, 235, 255))
                    bg.alpha_composite(Image.fromarray(im, "RGBA").resize((cell, cell), Image.NEAREST))
                    img.paste(bg.convert("RGB"), (left + s * (cell + pad), y))
        name = Path(f"{path}_{f0 // per_file}.png")
        img.save(name)
        files.append(name)
    return files


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("checkpoint", nargs="+")
    ap.add_argument("--conditions", required=True)
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--guidance", type=float, default=4.0)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    d = torch.load(a.conditions, map_location="cuda")
    tokens, mask, pool = d["tokens"].float(), d["mask"], d["pool"].float()
    P = tokens.shape[0]
    prompts = d.get("prompts") or [f"prompt {i}" for i in range(P)]
    w = torch.full((P,), a.guidance, device="cuda")
    for ck in a.checkpoint:
        name = Path(ck).stem
        model, steps = load(ck, "cuda")
        engine, times = Engine(model, steps=steps), schedule(steps)
        cols = {"eager fp32": [], "eager bf16": [], "flare": []}
        for s in range(a.seeds):        # one batch of all prompts per seed, every row from the same noise
            x = seeded_noise(a.seed + s, 1).expand(P, -1, -1, -1).contiguous()
            cols["eager fp32"].append(eager_sample(model, x, pool, tokens, mask, w, times, autocast=False).cpu())
            cols["eager bf16"].append(eager_sample(model, x, pool, tokens, mask, w, times).cpu())
            cols["flare"].append(engine.sample(x, tokens, mask, pool, a.guidance).cpu())
        rows = [(k, torch.stack(v, 1)) for k, v in cols.items()]
        files = sheet(a.out / name, rows, prompts)
        flat = {k: v.flatten(0, 1) for k, v in rows}
        for x, y in (("flare", "eager bf16"), ("flare", "eager fp32"), ("eager bf16", "eager fp32")):
            off, flips = sprite_diff(flat[x], flat[y])
            print(f"{name:18s} {x:10s} vs {y:10s}: {off:7.3%} of pixels more than 8 levels apart, {flips:5.2f} alpha changes per sprite")
        print(f"{name:18s} sheets: {', '.join(f.name for f in files)}")
        del engine, model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
