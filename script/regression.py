"""Matched feed-forward regressors for the material-property experiments."""
import copy
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def fit_network(x, y, xv, yv, seed, device):
    torch.manual_seed(seed)
    y = np.asarray(y, dtype=np.float64).reshape(len(x), -1)
    yv = np.asarray(yv, dtype=np.float64).reshape(len(xv), -1)
    center, scale = y.mean(0), y.std(0)
    assert (scale > 0).all()
    def tensor(a):
        return torch.as_tensor(a, dtype=torch.float32, device=device)
    xt, yt = tensor(x), tensor((y-center)/scale)
    vx, vy = tensor(xv), tensor((yv-center)/scale)
    # Let the same seeded DataLoader shuffle row indices for every input width.
    rows = DataLoader(torch.arange(len(x)), batch_size=128, shuffle=True,
                      generator=torch.Generator().manual_seed(seed))
    net = nn.Sequential(nn.Linear(x.shape[1],128), nn.ReLU(), nn.Linear(128,64),
                        nn.ReLU(), nn.Linear(64,y.shape[1])).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    loss = nn.MSELoss()
    best = np.inf
    for epoch in range(1,251):
        net.train()
        for indices in rows:
            indices = indices.to(device)
            opt.zero_grad()
            loss(net(xt[indices]), yt[indices]).backward()
            opt.step()
        net.eval()
        with torch.inference_mode():
            score = np.sqrt(loss(net(vx), vy).item())
        if y.shape[1] == 1:
            score *= scale[0]
        if score < best - 1e-5:
            best, best_epoch, weights = score, epoch, copy.deepcopy(net.state_dict())
        if epoch-best_epoch >= 25:
            break
    net.load_state_dict(weights)
    return net, center, scale, best_epoch


@torch.inference_mode()
def predict(fit, x):
    net, center, scale, _ = fit
    device = next(net.parameters()).device
    return net(torch.as_tensor(x, dtype=torch.float32, device=device)).cpu().numpy()*scale + center
