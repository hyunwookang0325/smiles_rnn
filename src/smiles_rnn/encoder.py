"""SMILES tokenizer and vocabulary loader used by the training / inference pipeline."""

import json
import re
from pathlib import Path

from loguru import logger

ROOT: Path = Path(__file__).resolve().parents[2]
DATA_ROOT: Path = ROOT / "database"
ED_PATH: Path = DATA_ROOT / "word_dict.json"
DD_PATH: Path = DATA_ROOT / "num_dict.json"
DICT_PATH: Path = DATA_ROOT / "word_dict.json"


def smi_tokenizer(smi: str) -> list[str]:
    """Tokenize a SMILES molecule or reaction with a regex.

    Bracket atoms (``[C@@H]``, ``[NH3+]``), two-letter halogens (``Br``, ``Cl``)
    and ring-closure ``%NN`` are kept as single tokens.

    Args:
        smi: Input SMILES to tokenize.

    Returns:
        List of tokens whose concatenation equals ``smi``.

    Raises:
        AssertionError: If the regex fails to cover every character of ``smi``.
    """
    pattern: str = r"(\[[^\]]+]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\|\/|:|~|@|\?|>|\*|\$|\%[0-9]{2}|[0-9])"
    regex: re.Pattern = re.compile(pattern)
    tokens: list[str] = [token for token in regex.findall(smi)]
    assert smi == "".join(tokens), f"{tokens}, {''.join(tokens)}, {smi}"
    # return " ".join(tokens)
    return tokens


def parsing_json(input_file: Path) -> dict[str, int]:
    """Load a vocabulary JSON file.

    Args:
        input_file: Path to ``word_dict.json`` (token -> index).

    Returns:
        Parsed dictionary. Note that for ``num_dict.json`` the keys are strings
        of integers (JSON keys are always strings) and must be cast by the caller.
    """
    with open(input_file, "r") as f:
        data: dict[str, int] = json.load(f)
    return data


if __name__ == "__main__":
    data: dict[str, int] = parsing_json(DICT_PATH)
    logger.info(f"dictionary from database {data}")
    logger.info(f"length of dictionary: {len(list(data.keys()))}")
