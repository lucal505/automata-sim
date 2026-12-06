"""ForestNet: initial grid + N -> fraction of EMPTY, TREE and FIRE cells at step N"""
import torch
from torch import nn

from ml import config


class ForestNet(nn.Module):
    def __init__(self, channels=config.CONV_CHANNELS, hidden=config.HIDDEN,
                 n_states=config.N_STATES):
        super().__init__()
        # convolutions: 3x3 windows slide over the grid and learn local patterns
        # ("a fire next to a tree", "a dense group of trees"); every extra layer lets a cell
        # see one cell further in each direction
        layers, in_ch = [], n_states
        for out_ch in channels:
            layers += [nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1), nn.ReLU()]
            in_ch = out_ch
        self.conv = nn.Sequential(*layers)

        # global average pooling: each pattern map becomes one number, "how present is this
        # pattern in the whole grid"; this also makes the network work for any grid size
        self.pool = nn.AdaptiveAvgPool2d(1)

        # fully connected layers: combine the pattern numbers with N into the answer
        # Softmax: every cell is in exactly one state, so the 3 fractions must be between
        # 0 and 1 and sum to 1
        self.fc = nn.Sequential(
            nn.Linear(in_ch + 1, hidden), nn.ReLU(),
            nn.Linear(hidden, n_states),
            nn.Softmax(dim=1),
        )

    def forward(self, grid, n):
        """grid (B, 3, H, W) and n (B, 1) -> fractions (B, 3)"""
        x = self.pool(self.conv(grid)).flatten(1)
        x = torch.cat([x, n], dim=1)
        return self.fc(x)


def count_parameters(model):
    """how many numbers the network learns"""
    return sum(p.numel() for p in model.parameters())


def save_model(model, channels, hidden, path):
    """save the weights and the sizes needed to rebuild the network"""
    torch.save({"state_dict": model.state_dict(), "channels": list(channels),
                "hidden": hidden, "n_max": config.N_MAX}, path)


def load_model(path=config.MODEL_PATH):
    """rebuild a trained network from its file"""
    saved = torch.load(path, weights_only=True)
    model = ForestNet(saved["channels"], saved["hidden"])
    model.load_state_dict(saved["state_dict"])
    model.eval()
    return model
