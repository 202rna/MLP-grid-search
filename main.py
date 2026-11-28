from train import train_val_model
from itertools import product

import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from data import get_data
from pathlib import Path

from model import MLP
from test import create_kaggle_submission_for_test


# ДАННЫЕ
d = get_data()
train_loader = d["train_loader"]
val_loader = d["val_loader"]

# ПАРАМЕТРЫ МОДЕЛИ
USE_BATCHNORM = True
INPUT_LAYER_SIZE = d["input_size"]
HIDDEN_LAYER_SIZE = [
    INPUT_LAYER_SIZE // 2,
    INPUT_LAYER_SIZE // 4,
    INPUT_LAYER_SIZE,
]
OUTPUT_LAYER_SIZE = 2
NETWORK_DEPTH = [1, 2, 3]
ACTIVATE_FUNCS = [F.relu, torch.sigmoid, torch.tanh]

# ПАРАМЕТРЫ ОБУЧЕНИЯ
LEARNING_RATE = 0.01
CRITERION = nn.CrossEntropyLoss()
OPTIMIZER_CLASS = torch.optim.AdamW
OPTIMIZER_KWARGS = dict(lr=LEARNING_RATE, weight_decay=1e-2)

RUN_DIR = Path(__file__).parent / "checkpoints" / f"{OPTIMIZER_CLASS.__name__}_{LEARNING_RATE}"

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(device)

# ПАПКА ДЛЯ СОХРАНЕНИЯ РЕЗУЛЬТАТОВ
RUN_DIR = Path(__file__).parent / "checkpoints" / f"{OPTIMIZER_CLASS.__name__}_{LEARNING_RATE}"
RUN_DIR.mkdir(parents=True, exist_ok=True)

def configs():
    for in_size, hid_size, out_size, depth, in_act in product(
        [INPUT_LAYER_SIZE],
        HIDDEN_LAYER_SIZE,
        [OUTPUT_LAYER_SIZE],
        NETWORK_DEPTH,
        ACTIVATE_FUNCS,
    ):
        for hidden_activate_func_combination in product(ACTIVATE_FUNCS, repeat=depth):
            yield {
                "input_size": in_size,
                "hidden_size": hid_size,
                "output_size": out_size,
                "network_depth": depth,
                "input_activate_func": in_act,
                "hidden_activate_func": list(hidden_activate_func_combination),
                "use_batchnorm": USE_BATCHNORM,
            }


if __name__ == "__main__":
    best_model_val_loss = float("inf")
    best_model_epoch = None
    best_model_config = None
    best_model = None
    results = []

    all_cfgs = list(configs())
    print("всего моделей:", len(all_cfgs))

    for i, cfg in enumerate(all_cfgs):
        torch.manual_seed(0)
        model = MLP(**cfg)
        optimizer = OPTIMIZER_CLASS(model.parameters(), **OPTIMIZER_KWARGS)
        train_losses, val_losses, best_val, best_epoch = train_val_model(
            model,
            CRITERION,
            optimizer,
            train_loader,
            val_loader,
            max_epochs=50,
            device=device,
        )

        results.append((best_val, best_epoch, cfg))
        print(f"{i + 1}/{len(all_cfgs)}  val={best_val:.4f}  epoch={best_epoch}")

        if best_val < best_model_val_loss:
            best_model_val_loss = best_val
            best_model_epoch = best_epoch
            best_model_config = cfg
            best_model = model

    cfg_saved = dict(best_model_config)
    cfg_saved["input_activate_func"] = cfg_saved["input_activate_func"].__name__
    cfg_saved["hidden_activate_func"] = [
        f.__name__ for f in cfg_saved["hidden_activate_func"]
    ]

    checkpoint = {
        "state_dict": best_model.state_dict(),
        "best_epoch": best_model_epoch,
        "best_val": best_model_val_loss,
        "cfg": cfg_saved,
    }
    torch.save(checkpoint, RUN_DIR / "best.pt")

    rows = []
    for best_val, best_epoch, cfg in results:
        rows.append(
            {
                "val": best_val,
                "epoch": best_epoch,
                "input_size": cfg["input_size"],
                "hidden_size": cfg["hidden_size"],
                "output_size": cfg["output_size"],
                "depth": cfg["network_depth"],
                "in_act": cfg["input_activate_func"].__name__,
                "hid_acts": "-".join(f.__name__ for f in cfg["hidden_activate_func"]),
            }
        )

    pd.DataFrame(rows).to_csv(RUN_DIR / "results.csv", index=False)

    create_kaggle_submission_for_test(RUN_DIR)
