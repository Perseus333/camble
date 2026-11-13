import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

device = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------- Data ----------------
class ArithmeticDataset(Dataset):
    def __init__(self, path, in_dim, out_dim):
        arr = pd.read_csv(path, header=None).values.astype("float32")
        self.X = torch.from_numpy(arr[:, :in_dim])
        self.Y = torch.from_numpy(arr[:, in_dim : in_dim + out_dim])

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        return self.X[i], self.Y[i]


# ---------------- Model ----------------
class CalculatorMLP(nn.Module):
    def __init__(self, in_dim, out_dim, hidden_dims=(14,), act=nn.ReLU):
        super().__init__()
        layers, prev = [], in_dim
        for h in hidden_dims:
            layers += [nn.Linear(prev, h), act()]
            prev = h
        layers += [nn.Linear(prev, out_dim)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


# ---------------- Train ----------------
def train(model, loader, epochs, lr, loss_fn):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    for ep in range(epochs):
        total = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            loss = loss_fn(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(xb)
        print(f"epoch {ep:3d}  loss {total / len(loader.dataset):.6f}")


# ---------------- Eval ----------------
@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    preds, targets = [], []
    for xb, yb in loader:
        preds.append(model(xb.to(device)).cpu())
        targets.append(yb)
    return torch.cat(preds), torch.cat(targets)


if __name__ == "__main__":
    IN_DIM = 14  # <- confirm against your column layout
    OUT_DIM = 5

    ds = ArithmeticDataset("training_data.csv", IN_DIM, OUT_DIM)
    loader = DataLoader(ds, batch_size=256, shuffle=True)

    model = CalculatorMLP(IN_DIM, OUT_DIM, hidden_dims=(14, 14)).to(device)

    loss_fn = nn.MSELoss()  # <- your call; see note below
    train(model, loader, epochs=50, lr=1e-3, loss_fn=loss_fn)

    p, t = evaluate(model, loader)
    # print(p[:5]); print(t[:5])  # eyeball first
