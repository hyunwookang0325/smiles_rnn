"""Dataset construction for character-level SMILES language modeling.

Pipeline:
    zinc250k.csv -> database_loader() -> list[str]
        -> input_tokenizer()  -> X: [N, L, V] one-hot (BOS + tokens + PAD)
        -> output_tokenizer() -> y: [N, L]    token ids (tokens + EOS + IGNORE)
        -> make_dataset()     -> (train_loader, val_loader)

where N = number of molecules, L = max SMILES string length + 2, V = vocab size (65).
Input and target are shifted by one step (teacher forcing):

    position :  0     1     2    ...  n      n+1   ...
    X        :  BOS   t0    t1   ...  t_n-1  PAD   ...
    y        :  t0    t1    t2   ...  EOS    -100  ...
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from loguru import logger
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from .encoder import parsing_json, smi_tokenizer

ROOT: Path = Path(__file__).resolve().parents[2]
DATA_ROOT: Path = ROOT / "database"
DATA: Path = DATA_ROOT / "zinc250k.csv"
ED_PATH: Path = DATA_ROOT / "word_dict.json"


def database_loader(input_file: Path) -> list[str]:
    """Load SMILES strings from a CSV file.

    Args:
        input_file: CSV path that contains a ``smiles`` column.

    Returns:
        Whitespace-stripped SMILES strings (ZINC250k entries end with ``\n``).
    """
    df: pd.DataFrame = pd.read_csv(input_file)
    logger.info("The database is successfully imported")
    smiles: list[str] = df["smiles"].str.strip().tolist()
    logger.info(f"Sample smiles: {smiles[0]}")

    return smiles


def input_tokenizer(input_list: list[str], word_dict: dict[str, int]) -> np.ndarray:
    """Encode SMILES into one-hot model inputs prefixed with BOS.

    Layout per molecule: ``[BOS, t0, ..., t_{n-1}, PAD, ..., PAD]``.

    Note:
        ``max_length`` is computed from the string length (not token count), so it
        is an upper bound; multi-char tokens such as ``Cl`` or ``[C@@H]`` leave
        extra PAD positions at the end.

    Args:
        input_list: SMILES strings, N molecules.
        word_dict: Token -> index mapping (``word_dict.json``), size V.

    Returns:
        One-hot array of shape ``[N, L, V]`` (float32), L = max string length + 2.
    """
    max_length: int = max([len(i) for i in input_list]) + 2
    tmp_list: list[np.ndarray] = [
        np.zeros(shape=(max_length, len(word_dict)), dtype=np.float32)
        for _ in range(len(input_list))
    ]
    input_array: np.ndarray = np.array(tmp_list, dtype=np.float32)
    logger.info(f"Shape of the array: {input_array.shape}")
    for i, smi in enumerate(input_list):
        # BOS
        input_array[i][0][1] = 1
        # check for the code: logger.info(input_array[i][0])
        tokens: list[str] = smi_tokenizer(smi)
        for j, token in enumerate(tokens):
            num: int = word_dict[token]
            input_array[i][j + 1][num] = 1
        for j in range(j + 2, max_length):
            num = word_dict["PAD_ID"]
            input_array[i][j][num] = 1
    return input_array


def output_tokenizer(input_list: list[str], word_dict: dict[str, int]) -> np.ndarray:
    """Encode SMILES into next-token targets terminated with EOS.

    Layout per molecule: ``[t0, ..., t_{n-1}, EOS, -100, ..., -100]``.
    ``-100`` matches ``nn.CrossEntropyLoss(ignore_index=-100)`` so padded
    positions do not contribute to the loss.

    Args:
        input_list: SMILES strings, N molecules (same order as ``input_tokenizer``).
        word_dict: Token -> index mapping (``word_dict.json``).

    Returns:
        Integer target array of shape ``[N, L]`` (int64).
    """
    max_length: int = max([len(i) for i in input_list]) + 2
    tmp_list: list[np.ndarray] = [
        np.zeros(shape=(max_length,), dtype=np.float32) for _ in range(len(input_list))
    ]
    output_array: np.ndarray = np.array(tmp_list, dtype=np.int64)
    for i, smi in enumerate(input_list):
        tokens: list[str] = smi_tokenizer(smi)
        for j, token in enumerate(tokens):
            num: int = word_dict[token]
            output_array[i][j] = num
        num = word_dict["EOS_ID"]
        output_array[i][j + 1] = num
        for n in range(j + 2, max_length):
            num = -100  # replace IGNORE_ID as typical ID
            output_array[i][n] = num

    return output_array


def make_dataset(
    input_array: np.ndarray,
    output_array: np.ndarray,
    batch_size: int = 32,
    ratio: float = 0.3,
    seed: int = 42,
) -> tuple[DataLoader, DataLoader]:
    """Split arrays into train / validation sets and wrap them in DataLoaders.

    Args:
        input_array: One-hot inputs ``[N, L, V]``.
        output_array: Target ids ``[N, L]``.
        batch_size: Mini-batch size B.
        ratio: Validation fraction passed to ``train_test_split``.
        seed: Random state for the split.

    Returns:
        ``(train_loader, val_loader)``; each batch yields
        ``X: [B, L, V] float32`` and ``y: [B, L] int64``. Only train is shuffled.
    """
    X_train, X_val, y_train, y_val = train_test_split(
        input_array, output_array, test_size=ratio, random_state=seed
    )
    # convert numpy to torch
    X_train: torch.Tensor = torch.as_tensor(X_train, dtype=torch.float32)
    y_train: torch.Tensor = torch.as_tensor(y_train, dtype=torch.int64)
    X_val: torch.Tensor = torch.as_tensor(X_val, dtype=torch.float32)
    y_val: torch.Tensor = torch.as_tensor(y_val, dtype=torch.int64)

    train_data: TensorDataset = TensorDataset(X_train, y_train)
    val_data: TensorDataset = TensorDataset(X_val, y_val)

    train_loader: DataLoader = DataLoader(
        train_data, batch_size=batch_size, shuffle=True
    )
    val_loader: DataLoader = DataLoader(val_data, batch_size=batch_size)
    return train_loader, val_loader


if __name__ == "__main__":
    smiles: list[str] = database_loader(input_file=DATA)
    data: dict[str, int] = parsing_json(ED_PATH)
    # logger.info(data)
    input_array = input_tokenizer(input_list=smiles[:10], word_dict=data)
    # logger.info(input_array[0])
    output_array = output_tokenizer(input_list=smiles[:10], word_dict=data)
    # logger.info(output_array[0])
    train_loader, val_loader = make_dataset(input_array, output_array)
    logger.info(f"train: {train_loader} val: {val_loader}")
