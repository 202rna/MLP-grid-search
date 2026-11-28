import copy
from itertools import product

import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from model import MLP


def train_val_model(
    model,
    criterion,
    optimizer,
    train_loader,
    val_loader,
    max_epochs=100,
    device="cpu",
    patience=10,
):
    model.to(device)

    best_val = float("inf")
    best_epoch = 0
    best_state = None
    train_losses = []
    val_losses = []

    for epoch in range(max_epochs):
        # ----- TRAIN -----
        model.train()
        total_train_loss = 0

        for X_batch, Y_batch in train_loader:
            X_batch = X_batch.to(device)
            Y_batch = Y_batch.to(device)

            optimizer.zero_grad()

            pred = model(X_batch)
            loss = criterion(pred, Y_batch)

            loss.backward()
            optimizer.step()

            total_train_loss += loss.item() * X_batch.size(0)

        avg_train_loss = total_train_loss / len(train_loader.dataset)
        train_losses.append(avg_train_loss)

        # ----- VALIDATION -----
        model.eval()
        total_val_loss = 0

        with torch.no_grad():
            for X_batch, Y_batch in val_loader:
                X_batch = X_batch.to(device)
                Y_batch = Y_batch.to(device)

                pred = model(X_batch)
                loss = criterion(pred, Y_batch)

                total_val_loss += loss.item() * X_batch.size(0)

        avg_val_loss = total_val_loss / len(val_loader.dataset)
        val_losses.append(avg_val_loss)

        if avg_val_loss < best_val:
            best_val = avg_val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    return train_losses, val_losses, best_val, best_epoch
