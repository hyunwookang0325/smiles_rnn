"""Autoregressive SMILES sampling from trained RNN / GRU / LSTM checkpoints.

``python -m smiles_rnn.inference`` samples 1000 SMILES per model (temperature 0.7)
from ``chkpt/best_smiles_{MODEL}.pt`` and writes them to
``example_result/{MODEL}_result.txt`` (one SMILES per line).
"""

import json
from pathlib import Path
from typing import Any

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
) -> nn.Module:
    """Build a model and load weights from ``chkpt/best_smiles_{MODEL}.pt``.

    Args:
        model_type: ``"RNN"``, ``"GRU"`` or ``"LSTM"`` (uppercase).
        input_size: Vocabulary size V.
        hidden_size: Hidden state dim H (must match the checkpoint).
        device: ``map_location`` for ``torch.load``.

    Returns:
        Model with loaded ``model_state_dict``. It is left in train mode, which
        does not change the output since the models have no dropout / batchnorm.
    """

    if model_type == "RNN":
        model: RNN = RNN(input_size=input_size, hidden_size=hidden_size)
    elif model_type == "GRU":
        model: GRU = GRU(input_size=input_size, hidden_size=hidden_size)
    elif model_type == "LSTM":
        model: LSTM = LSTM(input_size=input_size, hidden_size=hidden_size)

    checkpoint_path: Path = CHKPT_ROOT / f"best_smiles_{model_type.upper()}.pt"
    checkpoint: dict[str, Any] = torch.load(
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
) -> str:
    """Sample one SMILES string token-by-token.

    Steps:
        a. load checkpoint (re-loaded on every call)
        b. start from a one-hot BOS vector ``[V]``
        c. loop: feed the whole prefix ``[T, V]`` (unbatched) -> logits ``[T, V]``
           -> divide by temperature -> softmax on the last step ``[V]``
           -> multinomial sample -> stop at EOS, else append the token and repeat

    Note:
        The maximum generation length is bounded by ``hidden_size`` (loop range),
        not by a dedicated ``max_length`` parameter. Each step re-runs the whole
        prefix instead of carrying the hidden state, so generation is O(T^2).

    Args:
        temperature: Softmax temperature (<1 sharper, >1 more random).
        model_type: ``"RNN"``, ``"GRU"`` or ``"LSTM"``.
        input_size: Vocabulary size V.
        hidden_size: Hidden state dim H (also the max number of steps).
        device: Device for checkpoint loading.
        num_layers: Unused (models are single-layer).

    Returns:
        Generated SMILES without BOS/EOS (may be chemically invalid).
    """
    model = _loading_checkpoint(
        model_type=model_type,
        input_size=input_size,
        hidden_size=hidden_size,
        device=device,
    )
    # one-hot BOS (index 1): [V]
    BOS_input: np.ndarray = np.eye(input_size, 1, k=-1).reshape(
        input_size,
    )
    test_text: list[np.ndarray] = [BOS_input]  # prefix of one-hot vectors, each [V]
    # logger.info(test_text) # this if for checking

    with open(DATA_ROOT / "num_dict.json", "r") as f:
        num_to_dict: dict[str, str] = json.load(f)

    num_to_dict: dict[int, str] = {int(k): v for k, v in num_to_dict.items()}

    EOS_ID: int = 2
    made_word: str = ""

    for _ in range(hidden_size):
        tmp: np.ndarray = np.array(test_text, dtype=np.float32)  # [T, V]
        test_torch: torch.Tensor = torch.as_tensor(tmp, dtype=torch.float32)

        with torch.inference_mode():
            output_array: torch.Tensor = model(test_torch)  # [T, V]
            output_array /= temperature
            probs: torch.Tensor = F.softmax(output_array[-1], dim=-1)  # [V]
            num: torch.Tensor = torch.multinomial(probs, num_samples=1)  # [1]
            if num == EOS_ID:
                break
            letter: str = num_to_dict[int(num)]
            made_word += letter
            # one-hot of the sampled token: [V]
            input_array: np.ndarray = np.eye(input_size, 1, k=-num).reshape(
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
) -> list[str]:
    """Generate ``num_samples`` SMILES strings from a trained checkpoint.

    Args:
        num_samples: Number of SMILES to generate.
        temperature: Softmax temperature.
        model_type: ``"RNN"``, ``"GRU"`` or ``"LSTM"``.
        input_size: Vocabulary size V.
        hidden_size: Hidden state dim H.
        device: Device for checkpoint loading.
        num_layers: Unused (models are single-layer).

    Returns:
        List of generated SMILES (validity not checked).
    """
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
