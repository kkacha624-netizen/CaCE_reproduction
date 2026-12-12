import torch
from torch import nn


def pairs(n, seed):
    rng = torch.Generator().manual_seed(seed)
    y = torch.arange(n) % 2
    pos = torch.randint(16, (n,), generator=rng)
    i = torch.arange(n)
    mask = torch.zeros(n, 16, 16)
    mask[i[y == 0], pos[y == 0], :] = 1
    mask[i[y == 1], :, pos[y == 1]] = 1
    red = torch.zeros(n, 3, 16, 16)
    green = torch.zeros_like(red)
    red[:, 0] = green[:, 1] = mask
    return red, green, y


def classifier(width, side=16, classes=2):
    return nn.Sequential(nn.Flatten(), nn.Linear(3 * side * side, width), nn.ReLU(),
                         nn.Linear(width, width), nn.ReLU(), nn.Linear(width, classes))


def train(model, seed, horizontal, vertical):
    red, green, y = pairs(512, seed)
    rng = torch.Generator().manual_seed(seed + 1)
    is_red = torch.zeros(len(y), dtype=torch.bool)
    for label, probability in enumerate((horizontal, vertical)):
        subset = torch.where(y == label)[0]
        order = torch.randperm(len(subset), generator=rng)
        is_red[subset[order[:round(len(subset) * probability)]]] = True
    x = torch.where(is_red[:, None, None, None], red, green)
    opt = torch.optim.Adam(model.parameters(), lr=.003)
    model.train()
    for _ in range(20):
        opt.zero_grad()
        nn.functional.cross_entropy(model(x), y).backward()
        opt.step()
    model.eval()
    return [int(is_red[y == k].sum()) for k in range(2)]
