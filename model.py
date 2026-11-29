import torch
import torch.nn as nn
import torch.nn.functional as F


ACT = {"relu": F.relu, "sigmoid": torch.sigmoid, "tanh": torch.tanh}


class MLP(nn.Module):
    def __init__(
        self,
        input_size,
        hidden_size,
        output_size=2,
        network_depth=1,
        input_activate_func=F.relu,
        hidden_activate_func: list | None = None,
        use_batchnorm: bool | None = None,
    ):
        super().__init__()

        if hidden_activate_func is None:
            hidden_activate_func = [F.relu] * network_depth
        if len(hidden_activate_func) != network_depth:
            raise ValueError(
                "hidden_activate_func must have length equal to network_depth"
            )

        self.input_activate_func = input_activate_func
        self.hidden_activate_func = hidden_activate_func
        self.input_layer = nn.Linear(input_size, hidden_size)
        self.hidden_layers = nn.ModuleList(
            [nn.Linear(hidden_size, hidden_size) for _ in range(network_depth)]
        )
        self.use_batchnorm = use_batchnorm
        if use_batchnorm:
            self.input_bn = nn.BatchNorm1d(hidden_size)
            self.hidden_bns = nn.ModuleList(
                [nn.BatchNorm1d(hidden_size) for _ in range(network_depth)]
            )
            
        self.output_layer = nn.Linear(hidden_size, output_size)

    # x → input_layer → act_in → hidden1 → act1 → hidden2 →
    #     act2 → ... → hidden_n → act_n → output_layer → ответ

    def forward(self, x):
        if self.use_batchnorm:
            x = self.input_activate_func(self.input_bn(self.input_layer(x)))
            for layer, bn, act in zip(self.hidden_layers, self.hidden_bns,
                                    self.hidden_activate_func, strict=True):
                x = act(bn(layer(x)))
            return self.output_layer(x)
        else:
            x = self.input_activate_func(self.input_layer(x))
            for layer, act in zip(self.hidden_layers,
                                    self.hidden_activate_func, strict=True):
                x = act(layer(x))
            return self.output_layer(x)

    @staticmethod
    def load_model(path="best.pt"):
        ckpt = torch.load(path, weights_only=False)
        model = MLP(**ckpt["cfg"])
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        return model, ckpt

    @staticmethod
    def get_model_cnf(path):
        ckpt = torch.load(path, map_location='cpu')
        return ckpt["cnf"], ckpt["best_epoch"], ckpt["best_val"]
