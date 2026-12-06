"""ForestNet 2: initial grid -> for each tree, when it catches fire

The network looks at the forest once. For each cell it gives a probability for every time interval
of config.LAST_STEPS, and one for "never". Adding these up gives the counts for any N.
"""
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ml.dataset import FIRE, TREE
from ml2 import config

N_CLASSES = len(config.LAST_STEPS) + 1   # the time intervals, then "never"
NEVER_CLASS = N_CLASSES - 1


def conv_block(in_ch, out_ch):
    """three 3x3 convolutions: each cell looks at its neighbors, three times"""
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(),
        nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(),
        nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(),
    )


class ForestNet2(nn.Module):
    """a U-Net: zoom out to see far, then zoom back in to answer for each cell"""

    def __init__(self, channels=config.CHANNELS):
        super().__init__()
        self.first = conv_block(3, channels[0])
        # zooming out: each level sees the grid at half the size of the level before
        self.down = nn.ModuleList(conv_block(a, b) for a, b in zip(channels, channels[1:]))
        # zooming in: combine the far view with the detailed view of the same size
        self.up = nn.ModuleList(conv_block(a + b, a) for a, b in zip(channels, channels[1:]))
        # last layer: one score per time interval (and "never") for each cell
        self.last = nn.Conv2d(channels[0], N_CLASSES, 1)
        self.multiple = 2 ** (len(channels) - 1)

    def forward(self, grid):
        """one-hot grid (B, 3, H, W) -> scores (B, N_CLASSES, H, W)"""
        h, w = grid.shape[2:]
        # halving needs sizes like 16, 32, 48: add cells with no state, removed at the end
        x = F.pad(grid, (0, -w % self.multiple, 0, -h % self.multiple))
        x = self.first(x)
        views = [x]
        for block in self.down:
            x = block(F.max_pool2d(x, 2))
            views.append(x)
        for i in reversed(range(len(self.up))):
            x = F.interpolate(x, scale_factor=2)
            x = self.up[i](torch.cat([views[i], x], dim=1))
        return self.last(x)[:, :, :h, :w]


def encode_grids(grids):
    """grids (B, H, W) of state numbers -> one-hot (B, 3, H, W)"""
    return F.one_hot(torch.as_tensor(grids).long(), 3).permute(0, 3, 1, 2).float()


def burn_histogram(model, grids):
    """(B, number of intervals): how many trees the network expects to catch fire in each one"""
    grids = torch.as_tensor(grids)
    with torch.no_grad():
        probabilities = model(encode_grids(grids)).softmax(dim=1)[:, :NEVER_CLASS]
        trees = (grids == TREE).unsqueeze(1)   # only trees can catch fire
        return (probabilities * trees).sum(dim=(2, 3)).numpy().astype(float)


def counts_at(histogram, grid, n):
    """expected EMPTY, TREE and FIRE counts at step n for one grid"""
    steps = np.array([0, *config.LAST_STEPS])
    burned = np.concatenate([[0], np.cumsum(histogram)])   # trees burned up to each step

    def burned_until(step):
        return np.interp(float(step), steps, burned)

    initial = np.bincount(np.ravel(grid), minlength=3)
    fire = initial[FIRE] if n == 0 else burned_until(n) - burned_until(n - 1)
    tree = initial[TREE] - burned_until(n)
    return np.array([grid.size - tree - fire, tree, fire])


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


def save_model(model, channels, path):
    torch.save({"state_dict": model.state_dict(), "channels": list(channels)}, path)


def load_model(path=config.MODEL_PATH):
    saved = torch.load(path, weights_only=True)
    model = ForestNet2(saved["channels"])
    model.load_state_dict(saved["state_dict"])
    model.eval()
    return model
