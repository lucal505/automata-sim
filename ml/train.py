"""train ForestNet and keep the version with the lowest validation loss

python -m ml.train
python -m ml.train --channels 32 64 64 --tag _big   (compare another size)
"""
import argparse
import json
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from ml import config
from ml.dataset import ForestDataset, load_data
from ml.model import ForestNet, count_parameters, save_model


def train_one_epoch(model, loader, loss_fn, optimizer):
    """show every training batch to the network once, return the mean loss"""
    model.train()
    total = 0.0
    for grid, n, target in loader:
        prediction = model(grid, n)            # forward: guess
        loss = loss_fn(prediction, target)     # how wrong is the guess
        optimizer.zero_grad()
        loss.backward()                        # how each weight influenced the error
        optimizer.step()                       # small correction of every weight
        total += loss.item() * len(target)
    return total / len(loader.dataset)


def validate(model, loader, loss_fn, n_cells):
    """mean loss and mean absolute error in cells for each state, without learning"""
    model.eval()
    total, abs_error = 0.0, torch.zeros(config.N_STATES)
    with torch.no_grad():
        for grid, n, target in loader:
            prediction = model(grid, n)
            total += loss_fn(prediction, target).item() * len(target)
            abs_error += (prediction - target).abs().sum(dim=0)
    size = len(loader.dataset)
    mae = abs_error / size * n_cells
    return total / size, dict(zip(config.STATE_NAMES, mae.tolist()))


def train(epochs, channels, model_path, history_path):
    torch.manual_seed(config.SEED)
    data = load_data()
    n_cells = data["grids"][0].size
    train_loader = DataLoader(ForestDataset(data, "train"), config.BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(ForestDataset(data, "val"), config.BATCH_SIZE)

    model = ForestNet(channels)
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.LR)
    print(f"channels {list(channels)}, {count_parameters(model)} parameters, "
          f"{len(train_loader.dataset)} training and {len(val_loader.dataset)} validation instances")

    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    Path(history_path).parent.mkdir(parents=True, exist_ok=True)
    history, best = [], float("inf")
    start = time.time()
    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer)
        val_loss, val_mae = validate(model, val_loader, loss_fn, n_cells)
        history.append({"epoch": epoch, "train_loss": train_loss,
                        "val_loss": val_loss, "val_mae": val_mae})
        note = ""
        if val_loss < best:
            best, note = val_loss, "  <- best, saved"
            save_model(model, channels, config.HIDDEN, model_path)
        mae_text = " ".join(f"{name} {mae:.2f}" for name, mae in val_mae.items())
        print(f"epoch {epoch:3d}  train loss {train_loss:.6f}  val loss {val_loss:.6f}  "
              f"val MAE (cells): {mae_text}{note}", flush=True)

    result = {"channels": list(channels), "parameters": count_parameters(model),
              "best_val_loss": best, "seconds": round(time.time() - start), "epochs": history}
    Path(history_path).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"best val loss {best:.6f} in {result['seconds']} s, model saved to {model_path}")


def main():
    parser = argparse.ArgumentParser(description="train ForestNet")
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    parser.add_argument("--channels", type=int, nargs="+", default=config.CONV_CHANNELS)
    parser.add_argument("--tag", default="", help="added to the output file names, for comparisons")
    args = parser.parse_args()
    train(args.epochs, args.channels,
          config.MODEL_PATH.replace(".pt", f"{args.tag}.pt"),
          config.HISTORY_PATH.replace(".json", f"{args.tag}.json"))


if __name__ == "__main__":
    main()
