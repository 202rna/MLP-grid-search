import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from data import feature_engineering, load_fe, make_preprocessor
from model import MLP
from train import train_val_model

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
ACT = {"relu": F.relu, "sigmoid": torch.sigmoid, "tanh": torch.tanh}

TRAIN_PATH = "./data/Titanic/train.csv"
TEST_PATH = "./data/Titanic/test.csv"
FOLDER = "checkpoints/AdamW_0.01_batchnorm"
USE_BATCHNORM = True
FLAGS = dict(with_clipping=True, add_boundary_features=True,
             log_positive_numeric_features=False)


def make_opt(p):
    return torch.optim.AdamW(p, lr=0.01, weight_decay=1e-2)


def make_loader(X, y_, shuffle):
    ds = TensorDataset(torch.tensor(X, dtype=torch.float32),
                       torch.tensor(y_.values, dtype=torch.long))
    return DataLoader(ds, batch_size=32, shuffle=shuffle, drop_last=shuffle)


def top_cfgs(csv_path, k=5, use_batchnorm=True):
    df = pd.read_csv(csv_path).sort_values("val").head(k)
    cfgs = []
    for _, r in df.iterrows():
        cfgs.append(dict(
            input_size=int(r["input_size"]),
            hidden_size=int(r["hidden_size"]),
            output_size=int(r["output_size"]),
            network_depth=int(r["depth"]),
            input_activate_func=ACT[r["in_act"]],
            hidden_activate_func=[ACT[n] for n in r["hid_acts"].split("-")],
            use_batchnorm=use_batchnorm,
        ))
    return cfgs, df["val"].tolist()


def cross_validate(cfg, fe, y, new, epochs=50):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores, best_epochs = [], []
    oof = np.zeros(len(y))

    for tr_idx, va_idx in cv.split(fe, y):
        prep = make_preprocessor(new)
        X_tr = prep.fit_transform(fe.iloc[tr_idx])
        X_va = prep.transform(fe.iloc[va_idx])

        torch.manual_seed(0)
        model = MLP(**dict(cfg, input_size=X_tr.shape[1]))
        optimizer = make_opt(model.parameters())

        _, _, best_val, best_ep = train_val_model(
            model, nn.CrossEntropyLoss(), optimizer,
            make_loader(X_tr, y.iloc[tr_idx], True),
            make_loader(X_va, y.iloc[va_idx], False),
            max_epochs=epochs, device=device)
        scores.append(best_val)
        best_epochs.append(best_ep)

        model.eval()
        with torch.no_grad():
            xb = torch.tensor(X_va, dtype=torch.float32).to(device)
            oof[va_idx] = torch.softmax(model(xb), dim=1)[:, 1].cpu().numpy()

    return np.mean(scores), np.std(scores), best_epochs, oof


def find_threshold(y, oof):
    thresholds = np.arange(0.30, 0.71, 0.01)
    accs = [accuracy_score(y, (oof > t).astype(int)) for t in thresholds]
    best_t = float(thresholds[int(np.argmax(accs))])
    acc_05 = accuracy_score(y, (oof > 0.5).astype(int))
    return best_t, max(accs), acc_05


def fit_full_and_predict(cfg, fe, y, new, n_epochs, test_fe, seeds=(0, 1, 2)):
    prep = make_preprocessor(new)
    X_all = prep.fit_transform(fe)
    X_test = prep.transform(test_fe)
    xt = torch.tensor(X_test, dtype=torch.float32).to(device)

    all_probs = []
    for seed in seeds:
        torch.manual_seed(seed)
        model = MLP(**dict(cfg, input_size=X_all.shape[1])).to(device)
        opt = make_opt(model.parameters())
        crit = nn.CrossEntropyLoss()
        loader = make_loader(X_all, y, True)

        for _ in range(n_epochs):
            model.train()
            for xb, yb in loader:
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad()
                crit(model(xb), yb).backward()
                opt.step()

        model.eval()
        with torch.no_grad():
            all_probs.append(torch.softmax(model(xt), dim=1)[:, 1].cpu().numpy())

    return np.mean(all_probs, axis=0)


if __name__ == "__main__":
    fe, y, new = load_fe(TRAIN_PATH, **FLAGS)

    cfgs, old_vals = top_cfgs(f"{FOLDER}/results.csv", k=5, use_batchnorm=USE_BATCHNORM)

    rows, oofs, epochs_all = [], [], []
    for i, (cfg, old) in enumerate(zip(cfgs, old_vals)):
        mean, std, best_epochs, oof = cross_validate(cfg, fe, y, new)
        oofs.append(oof)
        epochs_all.append(best_epochs)
        rows.append(dict(model=i, old_val=old, cv_mean=mean, cv_std=std,
                         depth=cfg["network_depth"], width=cfg["hidden_size"]))
        print(rows[-1])

    table = pd.DataFrame(rows).sort_values("cv_mean")
    print(table)

    win = int(table.iloc[0]["model"])
    win_cfg, win_oof = cfgs[win], oofs[win]
    n_epochs = int(round(np.mean(epochs_all[win]))) + 1
    print("победитель:", win, "| эпох:", n_epochs)

    best_t, acc_best, acc_05 = find_threshold(y, win_oof)
    print(f"accuracy при 0.5: {acc_05:.4f} | лучший порог {best_t:.2f}: {acc_best:.4f}")

    test_df = pd.read_csv(TEST_PATH)
    test_fe, _ = feature_engineering(test_df, **FLAGS)

    probs = fit_full_and_predict(win_cfg, fe, y, new, n_epochs, test_fe)
    preds = probs > best_t

    pd.DataFrame({"PassengerId": test_df["PassengerId"], "Transported": preds}) \
      .to_csv("submission.csv", index=False)
    print("сохранено submission.csv | строк:", len(preds), "| доля True:", round(preds.mean(), 3))
