"""Validity check of generated SMILES.

Reads ``{RNN,GRU,LSTM}_result.txt`` in this directory and prints the fraction of
lines that RDKit can parse (``Chem.MolFromSmiles`` returns a non-None Mol).

Usage: python example_result/configure.py
"""

from pathlib import Path

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")


def _validity_check(smiles: str) -> bool:
    """Return True if RDKit parses ``smiles`` into a molecule.

    Args:
        smiles: SMILES string to check.

    Returns:
        False if parsing returns None or raises, True otherwise.
    """
    try:
        mol: Chem.Mol | None = Chem.MolFromSmiles(smiles)
        if mol is None:
            return False
        return True
    except:
        return False


def main() -> None:
    """Print validity (%) for each model result file."""
    ROOT: Path = Path(__file__).resolve().parent
    models: list[str] = ["RNN", "GRU", "LSTM"]
    for model in models:
        txt_file: Path = ROOT / f"{model}_result.txt"
        contents: list[str] = txt_file.read_text().splitlines()
        smiles_set: list[bool] = [_validity_check(smi) for smi in contents]
        sum_: int = sum(smiles_set)
        validity: float = sum_ / len(smiles_set)
        print(f"{model} has {validity * 100:.2f} %")


if __name__ == "__main__":
    main()
