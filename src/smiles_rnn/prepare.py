"""One-off vocabulary builder for ZINC250k.

Run once (``python -m smiles_rnn.prepare``) to create:
    database/word_dict.json : token -> index (encoder, used for training)
    database/num_dict.json  : index -> token (decoder, used for sampling)

Index 0/1/2 are reserved for PAD_ID / BOS_ID / EOS_ID; the remaining tokens are
sorted alphabetically and numbered from 3 (total vocab size = 65).
"""

import json
import re
from pathlib import Path

import pandas as pd
from loguru import logger

ROOT: Path = Path(__file__).resolve().parents[2]
DATA: Path = ROOT / "database" / "zinc250k.csv"
DATA_ROOT: Path = ROOT / "database"
DICT_PATH: Path = DATA_ROOT / "word_dict.json"


def smi_tokenizer(smi: str) -> list[str]:
    """Tokenize a SMILES molecule or reaction with a regex.

    Duplicate of ``encoder.smi_tokenizer``; kept here so the script is standalone.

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
    """Load a vocabulary JSON file (token -> index).

    Args:
        input_file: Path to ``word_dict.json``.

    Returns:
        Parsed dictionary.
    """
    with open(input_file, "r") as f:
        data: dict[str, int] = json.load(f)
    return data


def prepare_dictionary() -> None:
    """Scan every SMILES in ZINC250k and write the encoder ``word_dict.json``.

    Steps:
        a. read ``database/zinc250k.csv`` and log the first 10 rows (sanity check)
        b. tokenize all SMILES and collect the union of tokens
        c. reserve PAD_ID=0, BOS_ID=1, EOS_ID=2, then assign sorted tokens from 3
        d. dump to ``database/word_dict.json``
    """
    # ROOT: Path = Path(__file__).resolve().parents[2]
    # DATA: Path = ROOT / "database" / "zinc250k.csv"
    # DATA_ROOT: Path = ROOT / "database"
    # DICT_PATH: Path = DATA_ROOT / "word_dict.json"

    smiles: str = "CC(=O)OC1=CC=CC=C1C(=O)O"  # aspirin smiles
    tokenized_smiles: list[str] = smi_tokenizer(smiles)
    logger.info(f"Current root: {ROOT}")
    df: pd.DataFrame = pd.read_csv(DATA)
    logger.info(f"lenght of the database: {len(df)}")

    # get data from dataframe
    count = 10
    for i, row in df.iterrows():
        if i == count:
            break
        smi = str(row["smiles"].strip())
        logp = row["logP"]
        qed = row["qed"]
        sas = row["SAS"]
        logger.info(f"smiles: {smi} logP: {logp} Q.E.D: {qed} SAS: {sas}")
        logger.info(f"tokenized smiles: {smi_tokenizer(smi)}")
    smiles_list: list[str] = df["smiles"].str.strip().tolist()
    logger.info(f"The length of the list: {len(smiles_list)}")
    dict_set: set[str] = set()

    logger.info(smiles_list[0])
    for smi in smiles_list:
        tokens: set[str] = set(smi_tokenizer(smi))
        dict_set = dict_set | tokens

    word_dict: dict[str, int] = {
        "PAD_ID": 0,
        "BOS_ID": 1,
        "EOS_ID": 2,
    }

    # "IGNORE_ID": -1,
    logger.info(f"Total length of the dictionary: {len(dict_set)}")
    logger.info(f"Dictionary keys: {dict_set}")
    dict_keys: list[str] = list(dict_set)
    dict_keys.sort()

    cnt: int = 3
    for word in dict_keys:
        word_dict[word] = cnt
        cnt += 1

    with open(str(DICT_PATH), "w") as f:
        json.dump(word_dict, f, indent=4)


def prepare_decoder() -> None:
    """Invert ``word_dict.json`` into the decoder ``num_dict.json`` (index -> token).

    The integer keys are serialized as strings by ``json.dump``.
    """
    data: dict[str, int] = parsing_json(DICT_PATH)
    logger.info(f"dictionary from database: {data}")
    decode_dict: dict[int, str] = {int(v): k for k, v in data.items()}
    decode_dict_path: Path = DATA_ROOT / "num_dict.json"
    with open(str(decode_dict_path), "w") as f:
        json.dump(decode_dict, f, indent=4)


if __name__ == "__main__":
    prepare_dictionary()
    prepare_decoder()
