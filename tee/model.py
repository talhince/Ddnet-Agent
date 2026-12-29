"""Politika ağı: taklit öğrenme (Faz 8) ve PPO (Faz 9) aynı ağı kullanır.

    from model import Policy, load_policy
    net = load_policy("runs/bc/main/best.pt")
    action = net.act(obs, temperature=1.0)      # obs: env.TeeEnv gözlemi -> int [n, 4]

Girdi: tile ızgarası (kategori gömme -> CNN; ayrıca tee'nin yakın çevresi doğrudan) + durum vektörü.
Çıktı: yön (3), zıplama (2), hook (2), nişan (n_aim) logitleri. Değer başlığı PPO için; BC eğitmez.
"""
import numpy as np
import torch
from torch import nn

import env as E
from teesim import CAT

LOCAL = 9  # yakın çevre kare kenarı [tile]; eski kayıtlar ve taklit modeli. PPO bunu genişletir (sharpen)


class Policy(nn.Module):
    def __init__(self, grid=E.GRID, n_aim=E.N_AIM, channels=16, hidden=256, embed=8, local=LOCAL, hist=0):
        super().__init__()
        self.config = dict(grid=tuple(grid), n_aim=n_aim, channels=channels, hidden=hidden, embed=embed, local=local, hist=hist)
        self.heads = (3, 2, 2, n_aim)
        c = channels
        self.embed = nn.Embedding(CAT.NUM, embed)
        self.conv = nn.Sequential(nn.Conv2d(embed, c, 3, 2, 1), nn.ReLU(), nn.Conv2d(c, 2 * c, 3, 2, 1), nn.ReLU(),
                                  nn.Conv2d(2 * c, 2 * c, 3, 2, 1), nn.ReLU(), nn.Flatten())
        with torch.no_grad():
            flat = self.conv(torch.zeros(1, embed, *grid)).shape[1]
        self.far = nn.Sequential(nn.Linear(flat, 128), nn.ReLU())
        self.near = nn.Sequential(nn.Linear(local * local * embed, 128), nn.ReLU())
        self.trunk = nn.Sequential(nn.Linear(256 + E.VEC_DIM + hist * E.HIST_SLOT, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.pi = nn.Linear(hidden, sum(self.heads))
        self.value = nn.Linear(hidden, 1)
        with torch.no_grad():  # başta bütün aksiyonlar yaklaşık eşit olasılıklı
            self.pi.weight *= 0.01
            self.pi.bias.zero_()

    def forward(self, grid, vec):
        """grid long [n, h, w], vec float [n, VEC_DIM] -> ([logit]*4, değer [n]).

        Ağın görüşünden geniş ızgara ortadan kırpılır: eski (dar görüşlü) modeller de çalışır.
        """
        dh, dw = grid.shape[1] - self.config["grid"][0], grid.shape[2] - self.config["grid"][1]
        if dh or dw:
            assert dh >= 0 and dw >= 0 and dh % 2 == 0 and dw % 2 == 0, "ızgara ağın görüşüne uymuyor"
            grid = grid[:, dh // 2:grid.shape[1] - dh // 2, dw // 2:grid.shape[2] - dw // 2].contiguous()
        if torch.is_grad_enabled() and grid.device.type == "cpu":
            # nn.Embedding'in CPU'daki geri geçişi çok yavaş; aynı sonucu veren matris çarpımı güncellemeyi
            # ~2 kat hızlandırıyor. Gradyansız çıkarımda ise doğrudan gömme daha hızlı.
            onehot = torch.zeros(grid.numel(), CAT.NUM).scatter_(1, grid.reshape(-1, 1), 1.0)
            x = (onehot @ self.embed.weight).view(*grid.shape, -1)
        else:
            x = self.embed(grid)
        h, w, r = grid.shape[1] // 2, grid.shape[2] // 2, self.config['local'] // 2
        near = x[:, h - r:h + r + 1, w - r:w + r + 1].flatten(1)
        far = self.conv(x.permute(0, 3, 1, 2))
        z = self.trunk(torch.cat([self.far(far), self.near(near), vec], dim=1))
        return torch.split(self.pi(z), self.heads, dim=1), self.value(z)[:, 0]

    @torch.inference_mode()
    def act(self, obs, temperature=1.0):
        """temperature=0: en olası aksiyon."""
        device = self.value.weight.device
        logits, _ = self(*(t.to(device) for t in tensors(obs)))
        if temperature <= 0:
            out = [l.argmax(dim=1) for l in logits]
        else:
            out = [torch.multinomial(torch.softmax(l / temperature, dim=1), 1)[:, 0] for l in logits]
        return torch.stack(out, dim=1).cpu().numpy()


def widen_tensor(t, net, grid):
    """`far` girişinin ağırlığını [128, eski] -> [128, yeni] yapar; yeni kenar sütunları sıfır."""
    channels = 2 * net.config["channels"]

    def size(n):
        for _ in range(3):
            n = (n + 1) // 2
        return n

    old_h, old_w = (size(n) for n in net.config["grid"])
    new_h, new_w = (size(n) for n in grid)
    out = t.new_zeros(t.shape[0], channels, new_h, new_w)
    left = (new_w - old_w) // 2
    out[..., left:left + old_w] = t.view(t.shape[0], channels, old_h, old_w)
    return out.flatten(1)


def widen(net, grid):
    """Ağın görüşünü yatayda genişletir; öğrenilenler korunur. Yeni bir Policy döner.

    Genişlik farkı 16'nın katı olmalı (üç adet 2'lik adım: her yanda tam bir evrişim sütunu).
    """
    old_h, old_w = net.config["grid"]
    assert grid[0] == old_h and grid[1] >= old_w and (grid[1] - old_w) % 16 == 0, (net.config["grid"], grid)
    out = Policy(**{**net.config, "grid": tuple(grid)})
    state = net.state_dict()
    state["far.0.weight"] = widen_tensor(state["far.0.weight"], net, grid)
    out.load_state_dict(state)
    return out


def near_tensor(t, net, local, fill=0.0):
    """`near` girişinin ağırlığını [128, eski] -> [128, yeni] yapar; eski kare yeni karenin ortasına oturur."""
    old, embed = net.config["local"], net.config["embed"]
    out = t.new_empty(t.shape[0], local, local, embed)
    out[:] = fill.view(-1, 1, 1, 1) if torch.is_tensor(fill) else fill
    a = (local - old) // 2
    out[:, a:a + old, a:a + old] = t.view(t.shape[0], old, old, embed)
    return out.flatten(1)


def memorize(net, hist):
    """Gözleme son `hist` kararın hızı ve aksiyonu eklenir (hafıza). Yeni girdi ağırlıkları sıfır: çıktılar aynen korunur."""
    old = net.config.get("hist", 0)
    assert hist >= old, (old, hist)
    if hist == old:
        return net
    out = Policy(**{**net.config, "hist": hist})
    state = net.state_dict()
    w = state["trunk.0.weight"]
    state["trunk.0.weight"] = torch.cat([w, w.new_zeros(w.shape[0], (hist - old) * E.HIST_SLOT)], dim=1)
    out.load_state_dict(state)
    return out


def sharpen(net, local):
    """Tam ayrıntıyla görülen yakın çevreyi büyütür. Yeni ağırlıklar sıfır: çıktılar aynen korunur."""
    assert local >= net.config["local"] and (local - net.config["local"]) % 2 == 0, (net.config["local"], local)
    out = Policy(**{**net.config, "local": local})
    state = net.state_dict()
    state["near.0.weight"] = near_tensor(state["near.0.weight"], net, local)
    out.load_state_dict(state)
    return out


def tensors(obs):
    return torch.from_numpy(obs["grid"].astype(np.int64)), torch.from_numpy(obs["vec"])


def save_policy(net, path, **extra):
    torch.save({"config": net.config, "model": net.state_dict(), **extra}, path)


def load_policy(path):
    d = torch.load(path, map_location="cpu", weights_only=True)
    net = Policy(**d["config"])
    net.load_state_dict(d["model"])
    return net.eval()
