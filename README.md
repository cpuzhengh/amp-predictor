# AMP Predictor v1.0.5

This repository reproduces the CNN and Transformer sequence scores from AMP Predictor v1.0.5. Its model revision is `fb624fa3797699dcaa1eed3a3537eb39e0ec72b9`. The standalone CLI uses the archived model architectures, residue encoding and model parameters.

## Included files

| File | Purpose |
| --- | --- |
| `predict.py` | CPU inference CLI with FASTA and text input, CSV output and asset verification |
| `models.py` | CNN and Transformer architectures |
| `features.py` | Residue encoding, BLOSUM62 and AAindex feature preparation |
| `requirements.txt` | Python dependencies for CPU inference |
| `examples/example.fasta` | Six synthetic inputs for use as an unlabeled smoke test |
| `assets.sha256` | SHA-256 checksums and required paths for the two checkpoints and the AAindex table |

## Required model assets

Download the two original checkpoints, the AAindex feature table and their SHA-256 manifest from [release v1.0.5](https://github.com/cpuzhengh/amp-predictor/releases/tag/v1.0.5). Verify them with `sha256sum -c SHA256SUMS` in the download directory, then place them in the layout below. The AAindex table is a residue-feature lookup used by both models.

```text
model_bundle/
├── cnn/best_model_weights.pth
├── transformer/best_hybrid_transformer_model.pth
└── features/aaindex6.xlsx
```

| Checkpoint | SHA-256 |
| --- | --- |
| CNN `best_model_weights.pth` | `e857126d0cbff3d5cdddf0bd159afd051118144c2e8355708272f505153a246c` |
| Transformer `best_hybrid_transformer_model.pth` | `4a7a5f96deb6606c97dec52200ce089b1bad6ca5eafba495979f9825e983a8f1` |

## Run locally

The dependency pins were tested on Linux x86_64 with Python 3.10 and CPU PyTorch. From this folder, use a Python 3.10 environment and set `AMP_ASSETS` to the original `model_bundle` directory.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
AMP_ASSETS=/path/to/model_bundle
manifest="$PWD/assets.sha256"
(cd "$AMP_ASSETS" && sha256sum -c "$manifest")
python predict.py examples/example.fasta --assets "$AMP_ASSETS" --model both --output predictions.csv
```

Use `--model cnn` or `--model transformer` for one model and `--threads` to set the CPU thread count. Omit `--output` to print the CSV to standard output. An output file must have a new name. The CLI verifies the checksum of each required asset before loading it.

Input accepts the 20 standard amino acids, with 1–50 residues per peptide and up to 10,000 records. FASTA record order and duplicate sequences are retained. An AMP call requires a raw score **strictly greater than 0.5**. The CSV represents dual-model agreement with `consensus_positive=1` when both scores meet this rule. The scores have no probability calibration for experimental activity.

## External benchmark

The [external benchmark](benchmark/README.md) contains the 160-peptide literature panel, raw prediction scores, descriptor values, provenance and a script to reproduce the reported tables. The six local CLI examples are synthetic.

## Local verification

On the v1.0.5 Linux CPU runtime with Python 3.10.22, all six example records produced identical raw scores and class calls to the archived inference code in CNN-only, Transformer-only and dual-model mode. Local checks also covered the exact 0.5 boundary, plain-text input, CSV file output, missing model assets and checksum failures.
