import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from loguru import logger
from tqdm import tqdm

from .model_selection import *

ROOT: Path = Path(__file__).resolve().parents[2]
CHKPT_ROOT: Path = ROOT / "chkpt"
DATA_ROOT: Path = ROOT / "database"
EXAMPLE_ROOT: Path = ROOT / "example_result"


def _loading_checkpoint(
    model_type: str, input_size: int, hidden_size: int, device: str
) -> any:

    if model_type == "RNN":
        model: RNN = RNN(input_size=input_size, hidden_size=hidden_size)
    elif model_type == "GRU":
        model: GRU = GRU(input_size=input_size, hidden_size=hidden_size)
    elif model_type == "LSTM":
        model: LSTM = LSTM(input_size=input_size, hidden_size=hidden_size)

    checkpoint_path: Path = CHKPT_ROOT / f"best_smiles_{model_type.upper()}.pt"
    checkpoint: dict[str, any] = torch.load(
        str(checkpoint_path), weights_only=True, map_location=torch.device(device)
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    # logger.info(model.state_dict)

    return model


def _sampling(
    temperature: float,
    model_type: str,
    input_size: int,
    hidden_size: int,
    device: str,
    num_layers: int,
):
    model = _loading_checkpoint(
        model_type=model_type,
        input_size=input_size,
        hidden_size=hidden_size,
        device=device,
    )
    BOS_input: np.ndarray = np.eye(input_size, 1, k=-1).reshape(
        input_size,
    )
    test_text: list[int] = [BOS_input]  # input bos
    # logger.info(test_text) # this if for checking

    with open(DATA_ROOT / "num_dict.json", "r") as f:
        num_to_dict = json.load(f)

    num_to_dict = {int(k): v for k, v in num_to_dict.items()}

    EOS_ID: int = 2
    made_word: str = ""

    for _ in range(hidden_size):
        tmp: np.narray = np.array(test_text, dtype=np.float32)
        test_torch: torch.Tensor = torch.as_tensor(tmp, dtype=torch.float32)

        with torch.inference_mode():
            output_array: torch.Tensor = model(test_torch)
            output_array /= temperature
            probs: torch.Tensor = F.softmax(output_array[-1], dim=-1)
            num = torch.multinomial(probs, num_samples=1)
            if num == EOS_ID:
                break
            letter: str = num_to_dict[int(num)]
            made_word += letter
            input_array: np.narray = np.eye(input_size, 1, k=-num).reshape(
                input_size,
            )
            test_text.append(input_array)
    return made_word


def sampling(
    num_samples: int = 20,
    temperature: float = 0.7,
    model_type: str = "RNN",
    input_size: int = 65,
    hidden_size: int = 128,
    device: str = "cpu",
    num_layers: int = 1,
):
    smiles_list: list[str] = []
    for _ in tqdm(range(num_samples), desc=f"{model_type} sample generation"):
        smi = _sampling(
            temperature=temperature,
            model_type=model_type,
            input_size=input_size,
            hidden_size=hidden_size,
            device=device,
            num_layers=num_layers,
        )
        smiles_list.append(smi)
    return smiles_list


if __name__ == "__main__":
    for model_type in ["RNN", "GRU", "LSTM"]:
        smiles = sampling(num_samples=1000, model_type=model_type)
        output_root: Path = EXAMPLE_ROOT / f"{model_type}_result.txt"
        words: str = ""
        for i in smiles:
            words += f"{i}\n"
        output_root.write_text(words)
