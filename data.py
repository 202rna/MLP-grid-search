import numpy as np
import pandas as pd
import torch
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch.utils.data import DataLoader, TensorDataset

SPEND_COLS = ["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]
CLIP_LIMITS = {"Spa": 4200, "RoomService": 4000, "VRDeck": 5100, "FoodCourt": 17000}

def ds(X, y=None):
    tensors = [torch.tensor(X, dtype=torch.float32)]
    if y is not None:
        tensors.append(torch.tensor(y.values, dtype=torch.long))
    return TensorDataset(*tensors)


def feature_engineering(df, with_clipping=False, add_boundary_features=False,
                        log_positive_numeric_features=False):
    df = df.copy()
    new = {"numeric": ["Group_Size", "Cabin_Num"],
           "binary": ["Is_Alone"],
           "categorical": ["Cabin_Desk", "Cabin_Side"]}

    df["Group_Id"] = df["PassengerId"].str.split("_").str[0]
    df["Group_Size"] = df.groupby("Group_Id")["Group_Id"].transform("count")
    df["Is_Alone"] = (df["Group_Size"] == 1).astype(int)

    df["HomePlanet"] = df["HomePlanet"].fillna("Unknown")
    df["CryoSleep"] = df["CryoSleep"].fillna(df["CryoSleep"].mode()[0])

    df[["Cabin_Desk", "Cabin_Num", "Cabin_Side"]] = df["Cabin"].str.split("/", expand=True)
    df["Cabin_Desk"] = df["Cabin_Desk"].fillna("Unknown")
    df["Cabin_Side"] = df["Cabin_Side"].fillna("Unknown")
    df["Cabin_Num"] = df["Cabin_Num"].fillna(-1).astype(int)

    df[SPEND_COLS] = df[SPEND_COLS].fillna(0)

    if add_boundary_features:
        for col, limit in CLIP_LIMITS.items():
            df[f"{col}_Over_{limit}"] = (df[col] > limit).astype(int)
            new["binary"].append(f"{col}_Over_{limit}")

    if with_clipping:
        cols = list(CLIP_LIMITS)
        df[cols] = df[cols].clip(upper=pd.Series(CLIP_LIMITS), axis=1)

    if log_positive_numeric_features:
        for col in ["Age"] + SPEND_COLS:
            df[col] = np.log1p(df[col])

    df = df.drop(columns=["Name", "PassengerId", "Cabin"])
    return df, new


def get_data(train_path="./data/Titanic/train.csv", test_path="./data/Titanic/test.csv",
             with_clipping=True, add_boundary_features=True,
             log_positive_numeric_features=False, batch_size=32, seed=42):
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    flags = dict(with_clipping=with_clipping,
                 add_boundary_features=add_boundary_features,
                 log_positive_numeric_features=log_positive_numeric_features)
    train_fe, new = feature_engineering(train_df, **flags)
    test_fe, _ = feature_engineering(test_df, **flags)

    continuous = ["Age"] + SPEND_COLS + new["numeric"]
    binary = new["binary"]
    categorical = ["HomePlanet", "CryoSleep", "Destination", "VIP"] + new["categorical"]

    preprocessor = ColumnTransformer([
        ("continuous", Pipeline([("imputer", SimpleImputer(strategy="median")),
                                 ("scaler", StandardScaler())]), continuous),
        ("binary", SimpleImputer(strategy="constant", fill_value=0), binary),
        ("category", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                               ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical),
    ])

    y = train_fe.pop("Transported").astype(int)
    X_train, X_val, y_train, y_val = train_test_split(
        train_fe, y, test_size=0.2, random_state=seed, stratify=y)

    X_train_np = preprocessor.fit_transform(X_train)
    X_val_np = preprocessor.transform(X_val)
    X_test_np = preprocessor.transform(test_fe)

    return {
        "train_loader": DataLoader(ds(X_train_np, y_train), batch_size=batch_size, shuffle=True),
        "val_loader": DataLoader(ds(X_val_np, y_val), batch_size=batch_size),
        "test_loader": DataLoader(ds(X_test_np), batch_size=batch_size),
        "input_size": X_train_np.shape[1],
        "test_ids": test_df["PassengerId"],
        "preprocessor": preprocessor,
    }


def load_fe(data_path, with_clipping=True, add_boundary_features=True,
            log_positive_numeric_features=False):
    """ Load data from data path and applies feature_engineering.
    """
    df = pd.read_csv(data_path)
    fe, new = feature_engineering(
        df, with_clipping=with_clipping,
        add_boundary_features=add_boundary_features,
        log_positive_numeric_features=log_positive_numeric_features)
    y = fe.pop("Transported").astype(int)
    return fe, y, new

def make_preprocessor(new):
    continuous = ["Age"] + SPEND_COLS + new["numeric"]
    binary = new["binary"]
    categorical = ["HomePlanet", "CryoSleep", "Destination", "VIP"] + new["categorical"]
    return ColumnTransformer([
        ("continuous", Pipeline([("imputer", SimpleImputer(strategy="median")),
                                 ("scaler", StandardScaler())]), continuous),
        ("binary", SimpleImputer(strategy="constant", fill_value=0), binary),
        ("category", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                               ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical),
    ])
