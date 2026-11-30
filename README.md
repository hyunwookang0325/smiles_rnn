# smiles_rnn

단일 layer RNN / GRU / LSTM 으로 SMILES 를 token 단위 생성하는 언어 모델 프로젝트임.
ZINC250k 로 학습하고, 생성한 분자의 RDKit validity 로 세 cell 을 비교함.

## Results

모델당 1000 개 생성 (temperature 0.7), `Chem.MolFromSmiles` 파싱 성공 비율 기준임.

| Model | 학습 epoch | best epoch | val loss | validity |
|-------|-----------:|-----------:|---------:|---------:|
| RNN   | 10 | 7  | 0.815 | 63.1 % |
| GRU   | 30 | 29 | 0.695 | 92.9 % |
| LSTM  | 50 | 49 | 0.670 | 96.1 % |

- 수치 출처: `chkpt/best_smiles_*.pt` 메타데이터, `example_result/configure.py` 출력.
- 학습 epoch 수가 모델마다 다르므로 동일 budget 비교는 아님.

## Setup

```bash
pixi install            # CPU
pixi install -e cuda    # GPU (linux-64, CUDA 12.9)
```

conda 사용 시 `conda env create -f environment.yml`.
validity 계산에는 RDKit 이 별도로 필요함.

## Usage

```bash
python -m smiles_rnn.prepare      # vocab 생성 (database/ 에 이미 있음)
python -m smiles_rnn.train        # 학습
python -m smiles_rnn.inference    # SMILES 생성 → example_result/
python example_result/configure.py  # validity 출력
```

```python
from smiles_rnn.inference import sampling
smiles = sampling(num_samples=10, model_type="LSTM")
```

## Method

- **Tokenizer**: regex 기반. bracket atom, `Br`, `Cl` 을 단일 token 으로 처리함.
  special token PAD/BOS/EOS = 0/1/2 포함 vocab 65.
- **Data**: input 은 `BOS + tokens + PAD` one-hot `[N, L, 65]`,
  target 은 `tokens + EOS` 뒤를 -100 으로 채운 `[N, L]`. train/val = 7:3.
- **Model**: one-hot → RNN/GRU/LSTM (hidden 128) → Linear → logits `[B*L, 65]`.
- **Training**: Adam, CrossEntropy (ignore -100), grad clipping 1.0, val loss 최소 시 저장.
  `chkpt/` 는 Colab notebook (`training_example/smiles_rnn.ipynb`, lr 1e-3) 으로 학습함.
- **Sampling**: BOS 부터 temperature softmax + multinomial 로 EOS 까지 생성함.

## Notes

- `train.py` 저장 경로 (`best_{MODEL}.pt`) 와 `inference.py` 로드 경로
  (`chkpt/best_smiles_{MODEL}.pt`) 가 다르므로, 새 학습 결과는 직접 옮겨야 함.
- `train.py` 기본값 (lr 0.01, 10 epoch) 은 notebook 설정과 다름.
- 생성 최대 길이는 `hidden_size` (128) 로 제한해둠. (생성 크기 때문에 추후에 256, 512, 1024까지 업데이트 할 예정.)
