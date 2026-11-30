"""Training loop for the SMILES RNN / GRU / LSTM language models.

``python -m smiles_rnn.train`` (or ``pixi run train``) trains RNN, GRU and LSTM
sequentially on ZINC250k (70/30 split) with Adam + CrossEntropyLoss
(``ignore_index=-100``) and gradient-norm clipping (max_norm=1.0).
The best-validation checkpoint of each model is saved as ``best_{MODEL}.pt``
in the current working directory.
"""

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
    model: nn.Module,
    optimizer: optim.Optimizer,
    loss_fn: nn.Module,
    n_epochs: int = 1000,
    lr: float = 0.01,
    device: torch.device | str = "cpu",
    save_name: str = "best_ckpt.pt",
    verbose: bool = True,
    check_interval: int = 10,
) -> None:
    """Train a model and save the checkpoint with the lowest validation loss.

    Per epoch:
        a. train: forward ``X: [B, L, V] -> yhat: [B*L, V]`` vs ``y.view(-1): [B*L]``
           -> backward -> clip_grad_norm_(max_norm=1.0) -> optimizer.step()
        b. validate under ``torch.inference_mode()``
        c. if ``val_loss <= min_val_loss``: overwrite ``save_name`` with
           ``{model_state_dict, optimizer_state_dict, epoch, train_loss, val_loss}``

    Reported losses are token-weighted averages: each batch mean loss is
    multiplied by its number of non-ignored targets (``y != -100``).

    Args:
        train_loader: Shuffled training DataLoader yielding ``(X, y)``.
        val_loader: Validation DataLoader yielding ``(X, y)``.
        model: Model returning flattened logits ``[B*L, V]``.
        optimizer: Optimizer bound to ``model.parameters()``.
        loss_fn: Loss with ``ignore_index=IGNORE_ID``.
        n_epochs: Number of epochs.
        lr: Unused; the learning rate is set on ``optimizer``. Kept for API compat.
        device: Device to move each batch to (model must already be on it).
        save_name: Output checkpoint path.
        verbose: If True, log losses every ``check_interval`` epochs;
            if False, show a tqdm progress bar instead.
        check_interval: Logging interval in epochs.
    """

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
            n_valid: torch.Tensor = y_true != IGNORE_ID  # [B*L] bool
            loss: torch.Tensor = loss_fn(yhat, y_true)
            n_valid: int = n_valid.sum().item()
            train_loss += n_valid * loss.item()
            count += n_valid
            loss.backward()
            # clip global grad norm to 1.0 to prevent exploding gradients (BPTT)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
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


def main() -> None:
    """Train RNN, GRU, LSTM sequentially with shared data and hyperparameters.

    Hyperparameters: input_size=65, hidden_size=128, lr=0.01, n_epochs=10,
    batch_size=32, seed=42. The released checkpoints in ``chkpt/`` were produced
    from ``training_example/smiles_rnn.ipynb`` instead
    (lr=1e-3, epochs RNN/GRU/LSTM = 10/30/50).
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(42)
    input_size: int = 65
    hidden_size: int = 128
    model_type: list[str] = ["RNN", "GRU", "LSTM"]
    lr: float = 1e-3
    n_epochs: int = 10
    smiles: list[str] = database_loader(input_file=DATA)
    data: dict[str, int] = parsing_json(ED_PATH)
    input_array = input_tokenizer(input_list=smiles, word_dict=data)
    output_array = output_tokenizer(input_list=smiles, word_dict=data)
    train_loader, val_loader = make_dataset(input_array, output_array)

    for m in model_type:
        if m == "RNN":
            lr = 10
            model = RNN(input_size=input_size, hidden_size=hidden_size).to(device)
            optimizer: optim.Adam = optim.Adam(model.parameters(), lr=lr)
            loss_fn: nn.CrossEntropyLoss = nn.CrossEntropyLoss(
                reduction="mean", ignore_index=IGNORE_ID
            )
        elif m == "GRU":
            lr = 30
            model = GRU(input_size=input_size, hidden_size=hidden_size).to(device)
            optimizer: optim.Adam = optim.Adam(model.parameters(), lr=lr)
            loss_fn: nn.CrossEntropyLoss = nn.CrossEntropyLoss(
                reduction="mean", ignore_index=IGNORE_ID
            )

        elif m == "LSTM":
            lr = 50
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
            save_name=f"best_smiles_{m}.pt",
            verbose=True,
        )


if __name__ == "__main__":
    main()
