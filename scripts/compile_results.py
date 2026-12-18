"""Compile `python -m solstice_flare.bench --json` results from several cards into one Markdown report.

    python scripts/compile_results.py OUT.md CARD=PRICE_PER_HOUR:bench.json[+more.json] [CARD=PRICE:bench.json ...]

A .log file (the bench's printed progress) stands in for the JSON of a run stopped before it finished.

PRICE_PER_HOUR is what one card of that kind costs to rent (US dollars), used for sprites per dollar:
sprites per second x 3600 / price. Setup, downloads and first-use compile are not included.
"""
import json
import sys
from pathlib import Path

METHODS = ("graph per step", "flare call", "flare sample")


def fmt_int(n):
    if n >= 1e6:
        return f"{n / 1e6:.1f} M"
    if n >= 1e3:
        return f"{n / 1e3:.0f} k"
    return f"{n:.0f}"


def from_log(path):
    """A bench report rebuilt from its printed progress lines, for a run stopped before it wrote its JSON."""
    import re
    text = Path(path).read_text()
    d = {"card": text.splitlines()[0], "when_utc": "?", "models": {}, "from_log": True}
    model = None
    for line in text.splitlines():
        m = re.match(r"^(\S+): timing$", line)
        if m:
            model = d["models"].setdefault(m.group(1), {"rows": []})
            continue
        m = re.match(r"^\s+batch\s+(\d+) (graph per step|flare call|flare sample)\s+([\d.]+) ms\s+\(first use ([\d.]+) s(?:, (\d+) MiB)?\)", line)
        if m and model is not None:
            b, name, ms = int(m.group(1)), m.group(2), float(m.group(3))
            rows = model["rows"]
            if not rows or rows[-1]["batch"] != b:
                rows.append({"batch": b})
            rows[-1][name] = {"batch_ms": ms, "sprite_ms": ms / b, "sprites_per_s": 1000 * b / ms, "first_use_s": float(m.group(4)),
                              "memory_mib": int(m.group(5) or 0)}
    return d


def load(path):
    if path.endswith(".log"):
        return from_log(path)
    return json.loads(Path(path).read_text())


def main():
    out, specs = Path(sys.argv[1]), sys.argv[2:]
    cards = []
    for spec in specs:
        label, rest = spec.split("=", 1)
        price, path = rest.split(":", 1)
        merged = None
        for part in path.split("+"):        # several reports of one card (fast and slow models) joined with +
            d = load(part)
            if merged is None:
                merged = d
            else:
                merged["models"].update(d["models"])
                merged["contended"] = merged.get("contended") or d.get("contended")
        cards.append((label, float(price), merged))
    models = []
    for _, _, d in cards:
        models += [m for m in d["models"] if m not in models]
    lines = ["# Solstice 62M Flare across Blackwell cards", "",
             "Sampler only (no text encoder), bf16, real prompts, median of repeats after warm-up. `graph per step` is the",
             "model's own forward in a CUDA graph per step, as `generate.py --cuda-graph` runs it; `flare` is `Engine.sample`,",
             "the whole sampler in one graph. Sprites per dollar = sprites per second x 3600 / the card's hourly price,",
             "without setup or first-use compile.", "", "| Card | $/h | Measured | Notes |", "|---|---|---|---|"]
    for label, price, d in cards:
        notes = "CONTENDED: do not quote" if d.get("contended") else ("others held memory, idle" if d.get("others_on_card") else "")
        notes += "; from the progress log (run stopped early)" if d.get("from_log") else ""
        lines.append(f"| {label} | {price:.2f} | {d['when_utc']} UTC | {d['card'].split(', torch')[0]}; {notes} |")
    lines += ["", "## Summary", "",
              "Per card and model: one sprite's latency, and the batch with the most sprites per second.", "",
              "| Model | Card | Batch 1, ms | graph per step, batch 1, ms | Best batch | Sprites/s there | Sprites per $ there | Gain there |",
              "|---|---|---|---|---|---|---|---|"]
    for m in models:
        for label, price, d in cards:
            if m not in d["models"]:
                continue
            rows = [r for r in d["models"][m]["rows"] if isinstance(r.get("flare sample"), dict)]
            one = next((r for r in rows if r["batch"] == 1), None)
            best = max(rows, key=lambda r: r["flare sample"]["sprites_per_s"])
            f, g = best["flare sample"], best.get("graph per step")
            g1 = one.get("graph per step") if one else None
            lines.append(f"| {m} | {label} | {one['flare sample']['batch_ms']:.2f} | {g1['batch_ms']:.2f} | {best['batch']} | "
                         f"{f['sprites_per_s']:,.0f} | {fmt_int(f['sprites_per_s'] * 3600 / price)} | "
                         f"{(g['batch_ms'] / f['batch_ms']) if isinstance(g, dict) else float('nan'):.2f}x |"
                         if one and isinstance(g1, dict) else f"| {m} | {label} | - | - | {best['batch']} | {f['sprites_per_s']:,.0f} | - | - |")
    for m in models:
        lines += ["", f"## {m}", "",
                  "| Card | Batch | graph per step, ms per sprite | Flare, ms per sprite | Gain | Flare sprites/s | Flare sprites per $ | First use | Graph memory |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for label, price, d in cards:
            if m not in d["models"]:
                continue
            for r in d["models"][m]["rows"]:
                g, f = r.get("graph per step"), r.get("flare sample")
                gs = f"{g['sprite_ms']:.3f}" if isinstance(g, dict) else (g or "-")
                if isinstance(f, dict):
                    gain = f"{g['batch_ms'] / f['batch_ms']:.2f}x" if isinstance(g, dict) else "-"
                    lines.append(f"| {label} | {r['batch']} | {gs} | **{f['sprite_ms']:.3f}** | {gain} | {f['sprites_per_s']:,.0f} | "
                                 f"{fmt_int(f['sprites_per_s'] * 3600 / price)} | {f['first_use_s']:.1f} s | {f['memory_mib']:,} MiB |")
                else:
                    lines.append(f"| {label} | {r['batch']} | {gs} | {f or r.get('failed', '-')} | - | - | - | - | - |")
    out.write_text("\n".join(lines) + "\n")
    print(out.read_text())


if __name__ == "__main__":
    main()
