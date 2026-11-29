import matplotlib.pyplot as plt
import pandas as pd

df = pd.read_csv("checkpoints/AdamW_0.01_batchnorm/results.csv")

df["first_hid"] = df["hid_acts"].str.split("-").str[0]
df["last_hid"] = df["hid_acts"].str.split("-").str[-1]

df.boxplot(column="val", by="depth")
plt.show()

df.boxplot(column="val", by="hidden_size")
plt.show()


fig, ax = plt.subplots(1, 3, figsize=(14, 4), sharey=True)

for a, col in zip(ax, ["in_act", "first_hid", "last_hid"]):
    df.boxplot(column="val", by=col, ax=a)
    a.set_title(col)
    a.set_xlabel("")
plt.suptitle("")
plt.show()


top = df.sort_values("val").head(20)
print(top[["val", "epoch", "depth", "hidden_size", "in_act", "hid_acts"]])
