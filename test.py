from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F

from data import get_data
from model import MLP

def create_kaggle_submission_for_test(base_path):
    BASE = base_path
    CKPT_PATH = BASE / "best.pt"
    OUT_PATH = BASE / "submission.csv"

    ACT = {"relu": F.relu, "sigmoid": torch.sigmoid, "tanh": torch.tanh}

    d = get_data()
    test_loader = d["test_loader"]
    test_ids = d["test_ids"]

    checkpoint = torch.load(CKPT_PATH, map_location="cpu")
    cfg = dict(checkpoint["cfg"])
    cfg["input_activate_func"] = ACT[cfg["input_activate_func"]]
    cfg["hidden_activate_func"] = [ACT[n] for n in cfg["hidden_activate_func"]]

    model = MLP(**cfg)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    preds = []
    with torch.no_grad():
        for (X,) in test_loader:
            preds.append(model(X).argmax(dim=1))
    preds = torch.cat(preds).numpy().astype(bool)

    pd.DataFrame({"PassengerId": test_ids, "Transported": preds}).to_csv(
        OUT_PATH, index=False
    )
    print("сохранено:", OUT_PATH, "| строк:", len(preds), "из", len(test_ids))
