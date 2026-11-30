import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from .dataloader import *
from .model_selection import *

ROOT: Path = Path(__file__).resolve().parents[2]
DATA_ROOT: Path = ROOT / "database"
DATA: Path = DATA_ROOT / "zinc250k.csv"
ED_PATH: Path = DATA_ROOT / "word_dict.json"

IGNORE_ID: int = -100


def train(
    train_loader: DataLoader,
    val_loader: DataLoader,
    model: any,
    optimizer: optim,
    loss_fn: any,
    n_epochs: int = 1000,
    lr: float = 0.01,
    device: torch.device | str = "cpu",
    save_name: str = "best_ckpt.pt",
    verbose: bool = True,
    check_interval: int = 10,
):

    checkpoint = {
        "model_state_dict": None,
        "optimizer_state_dict": None,
        "epoch": None,
        "train_loss": None,
        "val_loss": None,
    }

    train_losses: list[float] = []
    val_losses: list[float] = []

    min_val_loss: float = float("inf")
    min_val_epoch: int = -100

    if not verbose:
        pbar = tqdm(range(n_epochs), desc="Training smiles")
    else:
        pbar = range(n_epochs)

    for epoch in pbar:
        model.train()
        train_loss: float = 0.0
        count: int = 0
        for X_train, y_train in train_loader:
            X, y = X_train.to(device), y_train.to(device)
            optimizer.zero_grad()

            yhat: torch.Tensor = model(X)
            y_true: torch.Tensor = y.view(-1)
            n_valid = y_true != IGNORE_ID
            loss = loss_fn(yhat, y_true)
            n_valid = n_valid.sum().item()
            train_loss += n_valid * loss.item()
            count += n_valid
            loss.backward()
            # clipping need to fix the gradient explode issue
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), max_norm=1.0
            )  # new concept so I need to remember and utilize this. I did not know this.
            optimizer.step()
        train_loss = train_loss / count
        train_losses.append(train_loss)

        model.eval()
        val_loss: float = 0.0
        count: int = 0
        for X_val, y_val in val_loader:
            X, y = X_val.to(device), y_val.to(device)
            with torch.inference_mode():
                yhat: torch.Tensor = model(X)
                y_true = y.view(-1)
                loss = loss_fn(yhat, y_true)
                n_valid = y_true != IGNORE_ID
                n_valid = n_valid.sum().item()
                val_loss += n_valid * loss.item()
                count += n_valid

        val_loss = val_loss / count
        val_losses.append(val_loss)

        if val_loss <= min_val_loss:
            min_val_loss = val_loss
            min_val_epoch = epoch
            checkpoint["model_state_dict"] = model.state_dict()
            checkpoint["optimizer_state_dict"] = optimizer.state_dict()
            checkpoint["train_loss"] = train_loss
            checkpoint["val_loss"] = val_loss
            checkpoint["epoch"] = epoch
            torch.save(checkpoint, save_name)

        if verbose:
            if (epoch + 1) % check_interval == 0:
                logger.info(
                    f"{epoch} has train loss: {train_loss:.4f}, val loss: {val_loss:.4f}, min validation loss epoch : {min_val_epoch}"
                )


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(42)
    input_size: int = 65
    hidden_size: int = 128
    model_type: list[str] = ["RNN", "GRU", "LSTM"]
    lr: float = 0.01
    n_epochs: int = 10
    smiles: list[str] = database_loader(input_file=DATA)
    data: dict[str, int] = parsing_json(ED_PATH)
    input_array = input_tokenizer(input_list=smiles, word_dict=data)
    output_array = output_tokenizer(input_list=smiles, word_dict=data)
    train_loader, val_loader = make_dataset(input_array, output_array)

    for m in model_type:
        if m == "RNN":
            model = RNN(input_size=input_size, hidden_size=hidden_size).to(device)
            optimizer: optim.Adam = optim.Adam(model.parameters(), lr=lr)
            loss_fn: nn.CrossEntropyLoss = nn.CrossEntropyLoss(
                reduction="mean", ignore_index=IGNORE_ID
            )
        elif m == "GRU":
            model = GRU(input_size=input_size, hidden_size=hidden_size).to(device)
            optimizer: optim.Adam = optim.Adam(model.parameters(), lr=lr)
            loss_fn: nn.CrossEntropyLoss = nn.CrossEntropyLoss(
                reduction="mean", ignore_index=IGNORE_ID
            )

        elif m == "LSTM":
            model = LSTM(input_size=input_size, hidden_size=hidden_size).to(device)
            optimizer: optim.Adam = optim.Adam(model.parameters(), lr=lr)
            loss_fn: nn.CrossEntropyLoss = nn.CrossEntropyLoss(
                reduction="mean", ignore_index=IGNORE_ID
            )

        train(
            train_loader=train_loader,
            val_loader=val_loader,
            model=model,
            optimizer=optimizer,
            loss_fn=loss_fn,
            n_epochs=n_epochs,
            lr=lr,
            device=device,
            check_interval=1,
            save_name=f"best_{m}.pt",
            verbose=True,
        )


if __name__ == "__main__":
    main()
