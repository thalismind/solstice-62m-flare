"""Time the Flare engine against a CUDA graph per step on this card.

    python -m solstice_flare.bench student-5-step.safetensors [more.safetensors] [--conditions cond.pt] [--json out.json]

Three ways to draw the same sprites, sampler only (no text encoder), bf16:

    graph per step   the model's own forward in a CUDA graph per step, as `generate.py --cuda-graph` runs it
    flare call       `Engine.call` once per step from a Python loop: what step-by-step samplers get
    flare sample     `Engine.sample`: the whole sampler in one graph

Each timing is the median over repeats after a warm-up, with the sprites left on the card. The first use of a batch
size (kernel compile, graph capture) is timed apart, and so is the card memory each engine graph holds.

Timings from a shared card mean nothing, so the run stops when the card is doing other work. A process that only
holds memory (0% use) is listed and allowed. `--allow-busy` runs anyway and marks every row as contended.
"""
import argparse
import gc
import json
import os
import statistics
import subprocess
import time

import torch

from .check import conditions
from .engine import Engine, load, schedule, seeded_noise, unsupported

REPEATS = {1: 30, 4: 20, 16: 12, 64: 8, 256: 5}
BUSY = 5        # percent use by others that stops a timing
CALL_MAX = 1024  # `flare call` times within a few percent of `flare sample`; above this batch only the sample is timed


def _smi(*query):
    out = subprocess.run(["nvidia-smi", *query, "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30)
    return [[c.strip() for c in row.split(",")] for row in out.stdout.strip().splitlines() if row.strip()]


def card_state(device, samples=5):
    """-> (other processes holding memory on this card, highest use in percent over `samples` half-second reads).
    Call it while this process is idle: its own work counts as use."""
    uuid = str(torch.cuda.get_device_properties(device).uuid)
    uuid = uuid if uuid.startswith("GPU-") else "GPU-" + uuid
    others = [f"{name.rsplit('/', 1)[-1]} ({mem} MiB)" for pid, gpu, mem, name in
              (r for r in _smi("--query-compute-apps=pid,gpu_uuid,used_memory,process_name") if len(r) == 4)
              if gpu == uuid and int(pid) != os.getpid()]
    use = 0
    for _ in range(samples):
        time.sleep(0.5)
        rows = [r for r in _smi("--query-gpu=uuid,utilization.gpu") if r[0] == uuid]
        use = max(use, int(rows[0][1]) if rows and rows[0][1].isdigit() else 0)
    return others, use


def graph_per_step(model, example):
    """One CUDA graph of the model's forward under bf16 autocast, replayed once per step with a copy of its output."""
    def forward(x, tt, pool, tokens, mask, w):
        with torch.autocast("cuda", torch.bfloat16):
            return model(x, tt, pool, tokens, mask, w, sc=None).float()
    static = [v.detach().clone().contiguous() for v in example]
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):
            forward(*static)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = forward(*static)

    def call(x, t, pool, tokens, mask, w):
        for dst, src in zip(static, (x, torch.full_like(static[1], t), pool, tokens, mask, w)):
            dst.copy_(src)
        graph.replay()
        return out.clone()
    return call


def timed(fn, repeats, budget=15.0):
    """-> (median, min, max) ms over up to `repeats` calls, fewer when one call is long (about `budget` seconds of
    timing per cell, at least 3 calls) after one or three warm-up calls."""
    t0 = time.perf_counter()
    fn()
    torch.cuda.synchronize()
    one = time.perf_counter() - t0
    ts = [] if one < 0.5 else [one]      # a long call is already warm (fn ran once before): it counts
    for _ in range(2 if one < 0.5 else 0):
        fn()
    torch.cuda.synchronize()
    for _ in range(max(3, min(repeats, int(budget / max(one, 1e-6)))) - len(ts)):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    return 1000 * statistics.median(ts), 1000 * min(ts), 1000 * max(ts)


def held(device):
    """Card memory this process holds, MiB, beyond what PyTorch's allocator could hand back."""
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    free, total = torch.cuda.mem_get_info(device)
    return (total - free) / 2 ** 20


@torch.no_grad()
def bench(checkpoint, cond_file, batches, guidance, device):
    model, steps = load(checkpoint, device)
    times = schedule(steps)
    rows = []
    for b in batches:
        tokens, mask, pool = conditions(cond_file, model, b, device)
        x = seeded_noise(0, b, device)
        w = torch.full((b,), guidance, device=device)
        row = {"batch": b}

        # each method is built, timed and freed before the next, so large batches fit: one method's graphs at a time
        def per_step():
            step = graph_per_step(model, (x, torch.full((b,), 1.0, device=device), pool, tokens, mask, w))

            def run():
                y = x
                for t0, t1 in zip(times, times[1:]):
                    y = y + (t1 - t0) * step(y, t0, pool, tokens, mask, w)
                return y
            return run

        def flare_call():
            engine = Engine(model, steps=steps)

            def run():
                y = x
                for t0, t1 in zip(times, times[1:]):
                    y = y + (t1 - t0) * engine.call(y, t0, (tokens, mask, pool), guidance)
                return y
            return run

        def flare_sample():
            engine = Engine(model, steps=steps)
            return lambda: engine.sample(x, tokens, mask, pool, guidance)

        for name, build in (("graph per step", per_step), ("flare call", flare_call), ("flare sample", flare_sample)):
            if name == "flare call" and b > CALL_MAX:
                row[name] = "not timed"
                continue
            fn = None
            try:
                before = held(device)
                t0 = time.perf_counter()
                fn = build()
                fn()
                torch.cuda.synchronize()
                first = time.perf_counter() - t0
                grown = held(device) - before
                med, lo, hi = timed(fn, REPEATS.get(b, 3))
                row[name] = {"batch_ms": round(med, 3), "sprite_ms": round(med / b, 4), "sprites_per_s": round(1000 * b / med, 1),
                             "min_ms": round(lo, 3), "max_ms": round(hi, 3), "first_use_s": round(first, 2),
                             "memory_mib": round(grown)}
                print(f"    batch {b:5d} {name:15s} {med:10.2f} ms  (first use {first:.1f} s, {grown:.0f} MiB)", flush=True)
            except torch.OutOfMemoryError:
                row[name] = "out of memory"
                print(f"    batch {b:5d} {name:15s} out of memory", flush=True)
            del fn
            gc.collect()
            torch.cuda.empty_cache()
        rows.append(row)
    return steps, rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("checkpoint", nargs="+")
    ap.add_argument("--conditions")
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 64, 256, 1024])
    ap.add_argument("--guidance", type=float, default=4.0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--json")
    ap.add_argument("--allow-busy", action="store_true")
    a = ap.parse_args(argv)
    device = torch.device(a.device)
    import triton
    cap = torch.cuda.get_device_capability(device)
    card = f"{torch.cuda.get_device_name(device)} (capability {cap[0]}.{cap[1]}), torch {torch.__version__}, triton {triton.__version__}"
    print(card)
    gate = unsupported(device=device)
    if gate:
        print("note:", gate, "- timing anyway")
    others, use = card_state(device)
    if others:
        print("also on this card:", "; ".join(others))
    contended = use > BUSY
    if contended and not a.allow_busy:
        raise SystemExit(f"the card is {use}% busy with other work; timings would mean nothing (--allow-busy to run anyway)")
    report = {"card": card, "others_on_card": others, "use_before_percent": use, "when_utc": time.strftime("%Y-%m-%d %H:%M", time.gmtime()),
              "guidance": a.guidance, "models": {}}
    for ck in a.checkpoint:
        name = os.path.basename(ck).rsplit(".", 1)[0]
        print(f"{name}: timing", flush=True)
        steps, rows = bench(ck, a.conditions, a.batches, a.guidance, device)
        _, after = card_state(device, samples=3) if others else ([], 0)
        contended = contended or after > BUSY
        report["models"][name] = {"steps": steps, "use_after_percent": after, "rows": rows}
        report["contended"] = contended
        if a.json:      # after every model, so a stopped run keeps what it measured
            with open(a.json, "w") as f:
                json.dump(report, f, indent=1)
        print(f"\n{name} ({steps} steps){'   CONTENDED: do not quote' if contended else ''}")
        print(f"  {'batch':>5s}  {'graph per step':>22s}  {'flare call':>22s}  {'flare sample':>22s}  {'gain':>6s}  first use, memory (flare sample)")
        for r in rows:
            ks = ("graph per step", "flare call", "flare sample")
            cells = "  ".join(f"{r[k]['batch_ms']:11.2f} / {r[k]['sprite_ms']:8.3f}" if isinstance(r[k], dict) else f"{r[k]:>22s}" for k in ks)
            f, g = r["flare sample"], r["graph per step"]
            tail = (f"{g['batch_ms'] / f['batch_ms']:5.2f}x" if isinstance(g, dict) and isinstance(f, dict) else "     -") + \
                   (f"  {f['first_use_s']:.1f} s, {f['memory_mib']} MiB" if isinstance(f, dict) else "")
            print(f"  {r['batch']:5d}  {cells}  {tail}")
    report["contended"] = contended
    if a.json:
        with open(a.json, "w") as f:
            json.dump(report, f, indent=1)
    print("\nms per batch / ms per sprite; gain = graph per step over flare sample.")
    if contended:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
