"""Decode the invented language: symbol<->concept map, universals, charts.

Groups runs by communication bandwidth (vocab x length) so conditions stay comparable.
"""
import argparse, json, glob
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

CONCEPTS = [
    "a dog", "a cat", "a bird", "a horse", "a cow", "a sheep", "an elephant", "a bear", "a zebra",
    "a giraffe", "a fish", "a penguin", "a kitten", "a puppy",
    "a car", "a truck", "a bus", "a train", "a motorcycle", "a bicycle", "an airplane", "a boat",
    "a traffic light", "a fire hydrant", "a parking meter", "a stop sign",
    "a pizza", "a cake", "a sandwich", "a hot dog", "an apple", "a banana", "an orange",
    "broccoli", "a donut", "a bowl of food", "a wine glass", "a coffee cup", "a beer bottle",
    "a living room", "a kitchen", "a bedroom", "a bathroom", "a restaurant", "an office",
    "a classroom", "a church", "a museum", "a shop", "a hotel room", "a library",
    "a street", "a beach", "a snowy field", "a forest", "a mountain", "a flower field",
    "the sky", "water", "a night scene", "a sunset", "a city skyline", "a train station",
    "a stadium", "a road", "a park", "a farm",
    "a person", "a group of people", "a crowd", "a child", "an athlete", "a chef",
    "a musician", "a bride and groom", "a baby", "people playing sports",
    "a laptop", "a phone", "a television", "a book", "a clock", "an umbrella", "a bench",
    "a chair", "a table", "a couch", "a bed", "a toilet", "a sink", "a refrigerator",
    "a microwave", "an oven", "a suitcase", "a backpack", "a handbag", "a bottle",
    "text", "a sign", "a poster", "a painting", "a statue", "a bathroom mirror",
    "something red", "something blue", "something green", "something yellow", "something black",
    "something white", "something colorful", "something small", "something large",
    "something old", "something new", "something bright", "something dark", "close-up",
    "a wide shot", "something blurry",
]


def text_embeddings(device, model_name="openai/clip-vit-base-patch32"):
    from transformers import CLIPTextModelWithProjection, CLIPTokenizer
    m = CLIPTextModelWithProjection.from_pretrained(model_name).to(device).eval()
    tok = CLIPTokenizer.from_pretrained(model_name)
    enc = tok([f"a photo of {c}" for c in CONCEPTS], padding=True, truncation=True,
              return_tensors="pt").to(device)
    with torch.no_grad():
        emb = m(**enc).text_embeds
    emb = emb / emb.norm(dim=-1, keepdim=True)
    return emb.float().cpu().numpy()


def symbol_tables(msgs, S, V):
    """msgs: (N,L) ints, S: (N,C) z-scored concept scores."""
    effects = np.zeros((V, S.shape[1]), dtype=np.float32)
    usage = np.zeros(V)
    for s in range(V):
        act = (msgs == s).any(1)
        usage[s] = act.mean()
        if act.sum() < 20 or (~act).sum() < 20:
            continue
        effects[s] = S[act].mean(0) - S[~act].mean(0)
    tops = []
    for s in range(V):
        order = np.argsort(-np.abs(effects[s]))[:6]
        tops.append([{"concept": CONCEPTS[i], "effect": round(float(effects[s, i]), 2)} for i in order])
    return effects, tops, usage


def universals(effects_by_run, n_perm=100, seed=0):
    """Do independent populations give the same meaning to matched words?

    Effects are z-scored per concept first, so no single dominant concept drives similarity.
    Null: permute concept labels of run B (breaks meaning alignment, keeps the rest).
    """
    rng = np.random.default_rng(seed)
    runs = list(effects_by_run)
    matched, base, top1, top1_null = [], [], [], []
    for i in range(len(runs)):
        for j in range(i + 1, len(runs)):
            A, B = effects_by_run[runs[i]], effects_by_run[runs[j]]
            Az = (A - A.mean(0)) / (A.std(0) + 1e-6)
            Bz = (B - B.mean(0)) / (B.std(0) + 1e-6)
            An = Az / (np.linalg.norm(Az, axis=1, keepdims=True) + 1e-6)
            Bn = Bz / (np.linalg.norm(Bz, axis=1, keepdims=True) + 1e-6)
            sim = An @ Bn.T
            r, c = linear_sum_assignment(-sim)
            matched.append(float(sim[r, c].mean()))

            nulls = []
            for _ in range(n_perm):
                Bp = Bz[:, rng.permutation(Bz.shape[1])]
                Bpn = Bp / (np.linalg.norm(Bp, axis=1, keepdims=True) + 1e-6)
                s2 = An @ Bpn.T
                r2, c2 = linear_sum_assignment(-s2)
                nulls.append(float(s2[r2, c2].mean()))
            base.append(float(np.mean(nulls)))

            tA, tB = np.abs(A).argmax(1), np.abs(B).argmax(1)
            top1.append(float(np.mean(tA[r] == tB[c])))
            top1_null.append(float(np.mean(tA[r] == tB[rng.permutation(len(tB))][c])))
    return matched, base, top1, top1_null


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs/*")
    ap.add_argument("--out", default="docs")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    run_dirs = sorted(Path(p) for p in glob.glob(a.runs) if (Path(p) / "messages.npz").exists())
    assert run_dirs, "no runs found"
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    T = text_embeddings(a.device)
    feats = np.load(Path("data") / f"feats_clip-vit-base-patch32_{a.limit or 'all'}.npz", allow_pickle=True)
    F, paths = feats["feats"], list(feats["paths"])
    S = F @ T.T
    S = (S - S.mean(0, keepdims=True)) / (S.std(0, keepdims=True) + 1e-6)

    groups, metas = defaultdict(list), {}
    for d in run_dirs:
        m = json.loads((d / "meta.json").read_text())
        metas[d.name] = m
        groups[f"v{m['args']['vocab']}l{m['args']['length']}"].append(d)

    results, group_summary, effects_by_run = {}, {}, {}
    for gname, dirs in sorted(groups.items()):
        eff = {}
        for d in dirs:
            m = metas[d.name]
            msgs = np.load(d / "messages.npz", allow_pickle=True)["msgs"]
            V = int(m["args"]["vocab"])
            E, tops, usage = symbol_tables(msgs, S, V)
            eff[d.name] = E
            effects_by_run[d.name] = E
            counts = np.bincount(msgs[:, 0], minlength=V) / len(msgs)
            msg_ent = float(-(counts * np.log(counts + 1e-9)).sum())
            uniq = len({tuple(x) for x in msgs})
            results[d.name] = {"meta": m, "tops": tops,
                               "usage": [round(float(u), 4) for u in usage],
                               "msg_entropy": round(msg_ent, 3),
                               "unique_msgs": uniq,
                               "capacity": V ** int(m["args"]["length"])}
        matched, base, t1, t1n = universals(eff)
        accs = [results[d.name]["meta"]["val_acc"] for d in dirs]
        group_summary[gname] = {
            "runs": len(dirs),
            "capacity": results[dirs[0].name]["capacity"],
            "val_acc_mean": round(float(np.mean(accs)), 4),
            "val_acc_std": round(float(np.std(accs)), 4),
            "val_acc_best": round(float(np.max(accs)), 4),
            "chance": 0.03125,
            "unique_msgs_mean": int(np.mean([results[d.name]["unique_msgs"] for d in dirs])),
            "universal_match": round(float(np.mean(matched)), 3),
            "universal_random": round(float(np.mean(base)), 3),
            "top1_agree": round(float(np.mean(t1)), 3),
            "top1_random": round(float(np.mean(t1n)), 3),
            "universal_pairs": len(matched),
        }

    # ---- charts
    plt.style.use("dark_background")
    colors = {"v8l1": "#f4a261", "v32l1": "#a3d977", "v16l2": "#8ecae6", "v32l2": "#ff5d8f"}
    fig, ax = plt.subplots(figsize=(9, 4.4), dpi=170)
    for gname, dirs in sorted(groups.items()):
        curves = [json.loads((d / "history.json").read_text()) for d in dirs]
        for c, d in zip(curves, dirs):
            m = results[d.name]["meta"]
            if not c or c[-1]["step"] < m["args"]["steps"]:
                c.append({"step": m["args"]["steps"], "val_acc": m["val_acc"]})
        steps = [r["step"] for r in min(curves, key=len)]
        acc = np.array([[r["val_acc"] for r in c[:len(steps)]] for c in curves])
        ax.plot(steps, acc.mean(0), lw=2, color=colors.get(gname), label=f"{gname}  ({group_summary[gname]['capacity']} words)")
        ax.fill_between(steps, acc.mean(0) - acc.std(0), acc.mean(0) + acc.std(0), alpha=0.18,
                        color=colors.get(gname), lw=0)
    ax.axhline(0.03125, ls="--", c="#777", lw=1)
    ax.text(steps[0], 0.037, "chance (32-way)", color="#999", fontsize=8)
    ax.set_xlabel("training step"); ax.set_ylabel("listener accuracy")
    n_seeds = group_summary[sorted(groups)[0]]["runs"]
    ax.set_title(f"More bandwidth = finer language (mean ± sd over {n_seeds} independent populations)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(out / "accuracy.png"); plt.close(fig)

    main_group = "v32l2" if "v32l2" in groups else sorted(groups)[-1]
    best = max((d.name for d in groups[main_group]), key=lambda k: results[k]["meta"]["val_acc"])
    E = effects_by_run[best]
    used = [s for s in range(E.shape[0]) if results[best]["usage"][s] > 0.003]
    order_c = np.argsort(-np.abs(E[used]).max(0))[:14]
    fig, ax = plt.subplots(figsize=(12.5, 5.6), dpi=170)
    im = ax.imshow(E[np.ix_(used, order_c)].T, aspect="auto", cmap="RdBu_r", vmin=-1.4, vmax=1.4)
    ax.set_yticks(range(len(order_c))); ax.set_yticklabels([CONCEPTS[i] for i in order_c], fontsize=7)
    ax.set_xticks(range(len(used))); ax.set_xticklabels([f"#{s}" for s in used], fontsize=7)
    ax.set_xlabel("symbol"); ax.set_title(f"Rosetta stone: what each word means  (run {best})")
    fig.colorbar(im, fraction=0.02, label="z-score shift when the word is used")
    fig.tight_layout(); fig.savefig(out / "dictionary.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 3.6), dpi=170)
    names = sorted(groups)
    x = np.arange(len(names)); w = 0.36
    ax.bar(x - w/2, [group_summary[n]["top1_agree"] for n in names], w, label="matched words", color="#ff5d8f")
    ax.bar(x + w/2, [group_summary[n]["top1_random"] for n in names], w, label="random pairing", color="#555")
    ax.set_xticks(x); ax.set_xticklabels([f"{n}\n({group_summary[n]['capacity']} words)" for n in names])
    ax.set_ylabel("share of matched words with the same top concept")
    ax.set_ylim(0, 1)
    ax.set_title("Independent populations converge on the same meanings")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(out / "universals.png"); plt.close(fig)

    (out / "results.json").write_text(json.dumps({"groups": group_summary, "runs": results}, indent=1))

    # ---- demo sample
    rng = np.random.default_rng(0)
    best_dir = next(d for d in groups[main_group] if d.name == best)
    msgs_best = np.load(best_dir / "messages.npz", allow_pickle=True)["msgs"]
    pick = rng.choice(len(paths), size=min(240, len(paths)), replace=False)
    demo = [{"img": Path(paths[i]).name, "msg": msgs_best[i].tolist(),
             "tops": [results[best]["tops"][s][:2] for s in msgs_best[i]]} for i in pick]
    (out / "demo.json").write_text(json.dumps({
        "best_run": best, "group": main_group,
        "vocab": int(results[best]["meta"]["args"]["vocab"]),
        "length": int(results[best]["meta"]["args"]["length"]),
        "items": demo}, indent=1))
    print(json.dumps({"groups": group_summary, "best": best}, indent=1))


if __name__ == "__main__":
    main()
