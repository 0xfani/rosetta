"""Regenerate the results section of README.md from web/results.json."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main():
    d = json.loads((ROOT / "docs" / "results.json").read_text())
    g = d["groups"]
    total_runs = sum(v["runs"] for v in g.values())

    rows = ["| channel | words | unique messages | listener acc. (held-out) | same top-concept | random |",
            "|---|---|---|---|---|---|"]
    for name in sorted(g, key=lambda k: g[k]["capacity"]):
        v = g[name]
        rows.append(f"| {name[1:].replace('l', ' × ')} | {v['capacity']:,} | {v['unique_msgs_mean']} "
                    f"| {v['val_acc_mean']*100:.1f}% ± {v['val_acc_std']*100:.1f} | "
                    f"{v['top1_agree']*100:.0f}% | {v['top1_random']*100:.0f}% |")
    table = "\n".join(rows)

    demo = json.loads((ROOT / "docs" / "demo.json").read_text()) if (ROOT / "docs" / "demo.json").exists() else {}
    best = d["runs"].get(demo.get("best_run")) if demo else None
    detail = ""
    if best:
        tops = best["tops"]
        lines = []
        for s, t in enumerate(tops[:8]):
            if best["usage"][s] < 0.003:
                continue
            lines.append(f"- **#{s}** — " + ", ".join(f"{x['concept']} ({x['effect']:+.1f}σ)" for x in t[:3]))
        if lines:
            detail = "\n".join(lines)

    block = f"""Numbers below are from {total_runs} independent populations (different random seeds, never sharing weights), trained on 5,000 COCO images. Listener accuracy is a 32-way forced choice on held-out images; chance is 3.1%.

{table}

Example dictionary entries from the best 1,024-word run:

{detail}
"""
    md = (ROOT / "README.md").read_text()
    a, b = "<!--RESULTS:START-->", "<!--RESULTS:END-->"
    if a in md and b in md:
        pre, rest = md.split(a, 1)
        _, post = rest.split(b, 1)
        (ROOT / "README.md").write_text(pre + a + "\n" + block + b + post)
        print("README results updated")
    else:
        print("markers not found")


if __name__ == "__main__":
    main()
