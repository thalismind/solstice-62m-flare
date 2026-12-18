"""Draw through the model repository's own sampler (generate.sample) with the engine as its backend, and compare with
its PyTorch backend: plain text to image, batches, image to image and the palette modes.

    python scripts/parity.py RELEASE_DIR OUT_DIR --conditions cond.pt student-5-step.safetensors [more.safetensors]

RELEASE_DIR is a checkout of ThalisAI/solstice-62m-pixel-art (generate.py, palette.py, model.py, configs/). Rows of
the sheets: generate.py's backend in eager bf16 (the reference), then the engine under it. scripts/sheets.py prints
how far eager bf16 is from fp32, for scale. Needs Pillow.
"""
import argparse
import sys
from pathlib import Path

import torch

from solstice_flare import Engine
from solstice_flare.check import levels, sprite_diff


class FlareBackend:
    """What generate.sample needs from a backend, answered by the engine."""
    guided, self_cond, sc_input, sampler = True, False, False, "euler"

    def __init__(self, torch_backend):
        self.device, self.steps = torch_backend.device, torch_backend.steps
        self.engine = Engine(torch_backend.model, steps=self.steps)
        self.call = self.engine.call


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("release", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("checkpoint", nargs="+")
    ap.add_argument("--conditions", required=True)
    ap.add_argument("--guidance", type=float, default=4.0)
    a = ap.parse_args()
    sys.path.insert(0, str(a.release))
    sys.path.insert(0, str(Path(__file__).parent))
    import generate as G
    from sheets import sheet
    a.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    d = torch.load(a.conditions, map_location=device)
    P = d["tokens"].shape[0]
    conds = [(d["tokens"][i:i + 1].float(), d["mask"][i:i + 1], d["pool"][i:i + 1].float()) for i in range(P)]
    prompts = d.get("prompts") or [f"prompt {i}" for i in range(P)]
    bad = []
    for ck in a.checkpoint:
        name = Path(ck).stem
        ref = G.TorchBackend(Path(ck), device)
        flare = FlareBackend(ref)
        steps = ref.steps
        inits = [G.sample(ref, c, c, steps, a.guidance, 500 + i).clamp(-1, 1) for i, c in enumerate(conds)]

        def run(backend, **kw):
            """[P, 4, 4, 32, 32]: every prompt, four sprites (one batch of 4, seeds 0..3)."""
            rows = []
            for i, c in enumerate(conds):
                extra = {k: (v(i) if callable(v) else v) for k, v in kw.items()}
                rows.append(G.sample(backend, c, c, steps, a.guidance, 0, batch=4, **extra).float().cpu())
            return torch.stack(rows)

        cases = {
            "text to image": {},
            "image to image 0.6": {"init": lambda i: inits[(i + 1) % P], "strength": 0.6},
            "image to image 0.3": {"init": lambda i: inits[(i + 1) % P], "strength": 0.3},
            "palette lock pico8": {"palette": lambda i: G.make_palette("pico8", "lock")},
            "palette guide pico8": {"palette": lambda i: G.make_palette("pico8", "guide")},
            "palette scheme": {"palette": lambda i: G.make_palette("#c0392b,#2980b9", "scheme")},
        }
        for case, kw in cases.items():
            try:
                want, got = run(ref, **kw), run(flare, **kw)
            except Exception as e:      # a case this model or release does not have is reported, not hidden
                print(f"{name:18s} {case:22s} FAILED: {type(e).__name__}: {e}")
                bad.append((name, case))
                continue
            off, flips = sprite_diff(got.flatten(0, 1), want.flatten(0, 1))
            same = float((levels(got.flatten(0, 1)) == levels(want.flatten(0, 1))).flatten(1).all(1).float().mean())
            print(f"{name:18s} {case:22s} {off:7.3%} of pixels more than 8 levels apart, {flips:5.2f} alpha changes per sprite, "
                  f"{same:5.1%} of sprites identical")
            sheet(a.out / f"{name}_{case.replace(' ', '-')}", [("generate.py bf16", want), ("flare", got)], prompts, scale=3, per_file=16)
        # one sprite at a time against the same seed as a row of a batch of 4: batched kernels round differently, so
        # the two differ a little in any backend; the reference's own figure is the scale
        for label, backend in (("generate.py", ref), ("flare", flare)):
            one = torch.cat([G.sample(backend, c, c, steps, a.guidance, 2).float().cpu() for c in conds])
            off, flips = sprite_diff(one, run(backend)[:, 2])
            print(f"{name:18s} {label + ' batch 1 vs row of 4':30s} {off:7.3%} of pixels more than 8 levels apart, {flips:5.2f} alpha changes per sprite")
        del flare, ref
        torch.cuda.empty_cache()
    if bad:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
