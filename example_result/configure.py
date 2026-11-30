from pathlib import Path

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")


def _validity_check(smiles: str) -> bool:
    try:
        mol: Chem.Mol = Chem.MolFromSmiles(smiles)
        return True
    except:
        return False


def main():
    ROOT: Path = Path(__file__).resolve().parent
    models: list[str] = ["RNN", "GRU", "LSTM"]
    for model in models:
        txt_file: Path = ROOT / f"{model}_result.txt"
        contents: list[str] = txt_file.read_text().splitlines()
        smiles_set: list[bool] = [_validity_check(smi) for smi in contents]
        sum_ = sum(smiles_set)
        validity = sum_ / len(smiles_set)
        print(f"{model} has {validity * 100:.2f} %")


if __name__ == "__main__":
    main()
