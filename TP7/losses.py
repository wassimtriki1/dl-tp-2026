"""TP7 : fonctions de coût de la séance (notations du cours)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def nt_xent(z1, z2, tau: float = 0.2):
    """InfoNCE / NT-Xent. z1, z2 : (N, D), projections des deux vues d'un même batch."""
    n = z1.size(0)
    z = F.normalize(torch.cat([z1, z2]), dim=1)                  # (2N, D)
    logits = z @ z.T / tau                                     # (2N, 2N) : s_ik / τ
    eye = torch.eye(2 * n, dtype=torch.bool, device=z.device)
    logits = logits.masked_fill(eye, float("-inf"))            # exclure k = i
    targets = torch.cat([torch.arange(n, 2 * n),               # la vue i a pour positif i + N
                         torch.arange(0, n)]).to(z.device)       # et réciproquement
    return F.cross_entropy(logits, targets)


def batch_hard_triplet(emb, labels, margin: float = 0.2):
    """Triplet batch-hard (Hermans et al., 2017), distances sans carré.
    Renvoie la perte et la proportion d'ancres actives (coût non nul)."""
    z = F.normalize(emb, dim=1)
    d = (2 - 2 * z @ z.T).clamp_min(1e-12).sqrt()               # (N, N), d² = 2 − 2s
    same = labels[:, None] == labels[None, :]                  # même classe ?
    eye = torch.eye(len(z), dtype=torch.bool, device=z.device)
    d_ap = d.masked_fill(~same | eye, float("-inf")).amax(dim=1)   # positif le plus loin
    d_an = d.masked_fill(same, float("inf")).amin(dim=1)           # négatif le plus proche
    losses = F.relu(d_ap - d_an + margin)
    return losses.mean(), (losses > 0).float().mean()


class ArcFaceHead(nn.Module):
    """ArcFace (Deng et al., 2019) : un prototype par classe, marge additive m sur l'angle.
    À appeler HORS autocast, sur des embeddings en float32."""

    def __init__(self, dim: int, n_classes: int, s: float = 30.0, m: float = 0.3):
        super().__init__()
        self.W = nn.Parameter(torch.empty(n_classes, dim))
        nn.init.xavier_uniform_(self.W)
        self.s, self.m = s, m

    def forward(self, emb, labels):
        cos = F.linear(F.normalize(emb, dim=1), F.normalize(self.W, dim=1))   # (N, C) : cos θ_c
        theta = torch.acos(cos.clamp(-1 + 1e-7, 1 - 1e-7))                   # éviter acos(±1)
        target = F.one_hot(labels, cos.size(1)).bool()
        logits = torch.where(target, torch.cos(theta + self.m), cos)
        return F.cross_entropy(self.s * logits, labels)                       # s = 1/τ
