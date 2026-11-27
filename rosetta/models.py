"""Two agents, one discrete channel."""
import torch, torch.nn as nn, torch.nn.functional as F


class Sender(nn.Module):
    def __init__(self, d_in=512, hidden=512, vocab=32, length=2, dropout=0.1):
        super().__init__()
        self.length, self.vocab = length, vocab
        self.net = nn.Sequential(
            nn.Linear(d_in, hidden), nn.GELU(), nn.LayerNorm(hidden), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.GELU(), nn.LayerNorm(hidden),
            nn.Linear(hidden, vocab * length),
        )

    def forward(self, x):
        return self.net(x).view(-1, self.length, self.vocab)


class Receiver(nn.Module):
    def __init__(self, d_img=512, d=256, vocab=32, length=2):
        super().__init__()
        self.sym = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(length, d)
        self.proj = nn.Linear(d_img, d)

    def forward(self, msg_onehot, img_feats):
        # msg_onehot: (B, L, V); img_feats: (N, d_img) for in-batch negatives, or (B, K, d_img)
        w = msg_onehot.unsqueeze(-1) * self.sym.weight.unsqueeze(0).unsqueeze(0)  # B,L,V,d
        m = w.sum(2) + self.pos.weight.unsqueeze(0)                                # B,L,d
        m = F.normalize(m.sum(1), dim=-1)                                          # B,d
        if img_feats.dim() == 3:
            v = F.normalize(self.proj(img_feats), dim=-1)                          # B,K,d
            return (m.unsqueeze(1) * v).sum(-1)                                    # B,K
        v = F.normalize(self.proj(img_feats), dim=-1)
        return m @ v.t()                                                           # B,N


def sample_message(logits, tau=1.0, hard=True, training=True):
    if not training:
        idx = logits.argmax(-1)
        return F.one_hot(idx, logits.size(-1)).float(), idx
    B, L, V = logits.shape
    y = F.gumbel_softmax(logits.reshape(-1, V), tau=tau, hard=hard).view(B, L, V)
    return y, y.argmax(-1)


def usage_entropy(msg_onehot):
    """Entropy of the marginal symbol distribution (nats)."""
    p = msg_onehot.mean(0) + 1e-9                                   # L,V
    return -(p * p.log()).sum(-1).mean()
