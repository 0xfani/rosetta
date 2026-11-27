"""Train one population (sender+receiver) on cached CLIP features."""
import argparse, json, time
from pathlib import Path
import numpy as np
import torch, torch.nn.functional as F
from .models import Sender, Receiver, sample_message, usage_entropy
from .data import extract_features


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--vocab", type=int, default=32)
    p.add_argument("--length", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--entropy", type=float, default=0.3)
    p.add_argument("--tau0", type=float, default=2.0)
    p.add_argument("--tau1", type=float, default=0.5)
    p.add_argument("--eval_every", type=int, default=500)
    p.add_argument("--out", type=str, default="runs/run0")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


@torch.no_grad()
def evaluate(sender, receiver, feats, val_idx, pool_idx=None, k=32, bs=256, seed=1234):
    """Fixed 32-way protocol: each image vs 31 random others. Comparable across vocabulary sizes."""
    sender.eval(); receiver.eval()
    g = torch.Generator(device="cpu").manual_seed(seed)
    pool = pool_idx if pool_idx is not None else val_idx
    correct = total = 0
    msgs = []
    for i in range(0, len(val_idx), bs):
        b = val_idx[i:i + bs]
        n = len(b)
        neg = pool[torch.randint(len(pool), (n, k - 1), generator=g)]
        cand = torch.cat([b.unsqueeze(1), neg], 1)                     # n,k
        lg = sender(feats[b])
        oh, ids = sample_message(lg, training=False)
        logits = receiver(oh, feats[cand])                              # n,k
        correct += (logits.argmax(-1) == 0).sum().item()
        total += n
        msgs.append(ids.cpu())
    sender.train(); receiver.train()
    return correct / max(total, 1), torch.cat(msgs)


def main():
    a = get_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = a.device
    feats_np, paths = extract_features(limit=a.limit, device=dev)
    feats = torch.tensor(feats_np, device=dev)
    N = len(feats)
    perm = torch.randperm(N, device=dev)
    n_val = max(256, int(N * 0.1))
    val_idx, train_idx = perm[:n_val], perm[n_val:]

    sender = Sender(vocab=a.vocab, length=a.length).to(dev)
    receiver = Receiver(vocab=a.vocab, length=a.length).to(dev)
    params = list(sender.parameters()) + list(receiver.parameters())
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.1)

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    hist = []
    t0 = time.time()
    for step in range(1, a.steps + 1):
        tau = a.tau0 + (a.tau1 - a.tau0) * min(step / max(1, a.steps * 0.7), 1.0)
        b = train_idx[torch.randint(len(train_idx), (a.batch,), device=dev)]
        x = feats[b]
        lg = sender(x)
        oh, _ = sample_message(lg, tau=tau, training=True)
        logits = receiver(oh, x)
        ce = F.cross_entropy(logits, torch.arange(len(b), device=dev))
        ent = usage_entropy(oh)
        loss = ce - a.entropy * ent
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); sched.step()

        if step % a.eval_every == 0 or step == 1:
            acc, _ = evaluate(sender, receiver, feats, val_idx, pool_idx=train_idx)
            rec = {"step": step, "loss": round(loss.item(), 4), "ce": round(ce.item(), 4),
                   "entropy": round(ent.item(), 3), "val_acc": round(acc, 4),
                   "chance": 0.03125, "sec": round(time.time() - t0, 1)}
            hist.append(rec)
            print(json.dumps(rec), flush=True)

    acc, _ = evaluate(sender, receiver, feats, val_idx, pool_idx=train_idx)
    if not hist or hist[-1]["step"] != a.steps:
        hist.append({"step": a.steps, "val_acc": round(acc, 4), "ce": None, "entropy": None})
    _, msgs_all = evaluate(sender, receiver, feats, torch.arange(N, device=dev), bs=512)
    torch.save({"sender": sender.state_dict(), "receiver": receiver.state_dict()}, out / "model.pt")
    meta = {"args": vars(a), "N": N, "val_acc": acc, "chance": 0.03125,
            "entropy_final": hist[-1]["entropy"] if hist else None}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    (out / "history.json").write_text(json.dumps(hist))
    np.savez(out / "messages.npz", msgs=msgs_all.cpu().numpy(), paths=np.array(paths))
    print("DONE", json.dumps({"run": str(out), "val_acc": round(acc, 4), "n": N, "sec": round(time.time()-t0, 1)}))


if __name__ == "__main__":
    main()
