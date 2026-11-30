"""Single-layer character-level recurrent language models (RNN / GRU / LSTM).

All three models share the same interface:

    X: [B, T, V] one-hot -> recurrent cell -> [B, T, H] -> Linear -> [B, T, V]
       -> view -> logits: [B*T, V]

V = vocab size (``input_size``, default 65), H = ``hidden_size`` (default 128).
An unbatched input ``[T, V]`` (used in ``inference``) yields logits ``[T, V]``.
The final hidden (and cell) state of the last forward pass is stored on the module.
"""

import torch
import torch.nn as nn


class RNN(nn.Module):
    """Single-layer vanilla ``nn.RNN`` (tanh) followed by a linear token classifier.

    Args:
        input_size: Vocabulary size V (one-hot input dim and output logit dim).
        hidden_size: Hidden state dim H.
        batch_first: If True, input is ``[B, T, V]``.
    """
    def __init__(
        self,
        input_size: int = 65,
        hidden_size: int = 128,
        batch_first: bool = True,
    ) -> None:
        super().__init__()
        self.input_size: int = input_size
        self.hidden_size: int = hidden_size
        self.batch_first: bool = batch_first

        # torch.manual_seed(seed)
        self.rnn: nn.RNN = nn.RNN(
            input_size=input_size, hidden_size=hidden_size, batch_first=batch_first
        )
        self.classifier: nn.Linear = nn.Linear(
            in_features=hidden_size, out_features=input_size
        )

        self.hidden: torch.Tensor | None = None

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        """Compute next-token logits for every position.

        Args:
            X: One-hot sequence ``[B, T, V]`` (or unbatched ``[T, V]``).

        Returns:
            Logits ``[B*T, V]`` (or ``[T, V]``), flattened to match
            ``y.view(-1)`` for ``nn.CrossEntropyLoss``.
        """
        output, self.hidden = self.rnn(X)  # output: [B, T, H]
        out: torch.Tensor = self.classifier(output)  # [B, T, V]
        logits: torch.Tensor = out.view(-1, self.input_size)  # [B*T, V]
        return logits


class GRU(nn.Module):
    """Single-layer ``nn.GRU`` followed by a linear token classifier.

    Args:
        input_size: Vocabulary size V (one-hot input dim and output logit dim).
        hidden_size: Hidden state dim H.
        batch_first: If True, input is ``[B, T, V]``.
    """
    def __init__(
        self,
        input_size: int = 65,
        hidden_size: int = 128,
        batch_first: bool = True,
    ) -> None:
        super().__init__()
        self.input_size: int = input_size
        self.hidden_size: int = hidden_size
        self.batch_first: bool = batch_first

        # torch.manual_seed(seed)
        self.gru: nn.GRU = nn.GRU(
            input_size=input_size, hidden_size=hidden_size, batch_first=batch_first
        )
        self.classifier: nn.Linear = nn.Linear(
            in_features=hidden_size, out_features=input_size
        )

        self.hidden: torch.Tensor | None = None

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        """Compute next-token logits for every position.

        Args:
            X: One-hot sequence ``[B, T, V]`` (or unbatched ``[T, V]``).

        Returns:
            Logits ``[B*T, V]`` (or ``[T, V]``), flattened to match
            ``y.view(-1)`` for ``nn.CrossEntropyLoss``.
        """
        output, self.hidden = self.gru(X)  # output: [B, T, H]
        out: torch.Tensor = self.classifier(output)  # [B, T, V]
        logits: torch.Tensor = out.view(-1, self.input_size)  # [B*T, V]
        return logits


class LSTM(nn.Module):
    """Single-layer ``nn.LSTM`` followed by a linear token classifier.

    Args:
        input_size: Vocabulary size V (one-hot input dim and output logit dim).
        hidden_size: Hidden state dim H.
        batch_first: If True, input is ``[B, T, V]``.
    """
    def __init__(
        self,
        input_size: int = 65,
        hidden_size: int = 128,
        batch_first: bool = True,
    ) -> None:
        super().__init__()
        self.input_size: int = input_size
        self.hidden_size: int = hidden_size
        self.batch_first: bool = batch_first

        # torch.manual_seed(seed)
        self.lstm: nn.LSTM = nn.LSTM(
            input_size=input_size, hidden_size=hidden_size, batch_first=batch_first
        )
        self.classifier: nn.Linear = nn.Linear(
            in_features=hidden_size, out_features=input_size
        )

        self.hidden: torch.Tensor | None = None
        self.cell: torch.Tensor | None = None

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        """Compute next-token logits for every position.

        Args:
            X: One-hot sequence ``[B, T, V]`` (or unbatched ``[T, V]``).

        Returns:
            Logits ``[B*T, V]`` (or ``[T, V]``), flattened to match
            ``y.view(-1)`` for ``nn.CrossEntropyLoss``.
        """
        output, (self.hidden, self.cell) = self.lstm(X)  # output: [B, T, H]
        out: torch.Tensor = self.classifier(output)  # [B, T, V]
        logits: torch.Tensor = out.view(-1, self.input_size)  # [B*T, V]
        return logits


def model_selection(
    model_type: str = "rnn",
    input_size: int = 65,
    hidden_size: int = 128,
    batch_first: bool = True,
) -> nn.Module:
    """Build a model by name.

    Args:
        model_type: One of ``"rnn"``, ``"gru"``, ``"lstm"`` (lowercase).
        input_size: Vocabulary size V.
        hidden_size: Hidden state dim H.
        batch_first: If True, input is ``[B, T, V]``.

    Returns:
        An untrained ``RNN`` / ``GRU`` / ``LSTM`` instance.

    Raises:
        ValueError: If ``model_type`` is not supported.
    """
    if model_type == "rnn":
        model = RNN(
            input_size=input_size, hidden_size=hidden_size, batch_first=batch_first
        )
    elif model_type == "gru":
        model = GRU(
            input_size=input_size, hidden_size=hidden_size, batch_first=batch_first
        )
    elif model_type == "lstm":
        model = LSTM(
            input_size=input_size, hidden_size=hidden_size, batch_first=batch_first
        )
    else:
        raise ValueError(
            f"Invalid type of model, we currently not support: {model_type}"
        )
    return model
