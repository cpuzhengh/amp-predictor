"""Run the AMP Predictor v1.0.5 models locally on a CPU."""

import argparse
import csv
import hashlib
import sys
from codecs import encode
from pathlib import Path

import numpy as np
import torch

from features import AMINO_ACIDS, BLOSUM62, load_aa_index_features, preprocess_sequence
from models import HybridCNN, HybridTransformer


ROOT = Path(__file__).resolve().parent
WEIGHT_FILES = {
    "cnn": "cnn/best_model_weights.pth",
    "transformer": "transformer/best_hybrid_transformer_model.pth",
}
FEATURE_FILE = "features/aaindex6.xlsx"
CNN_PARAMETERS = {
    "embed_dim": 64,
    "dropout_rate": 0.3301055670379744,
    "num_filters1": 128,
    "num_filters2": 256,
    "num_filters3": 256,
}
MODEL_REVISION = "fb624fa3797699dcaa1eed3a3537eb39e0ec72b9"
ALPHABET = AMINO_ACIDS.removesuffix("X")
MIN_LENGTH = 1
MAX_LENGTH = 50
MAX_RECORDS = 10_000
BATCH_SIZE = 512
CUTOFF = 0.5
PREDICTION_MODES = {"cnn": ("cnn",), "transformer": ("transformer",), "both": ("cnn", "transformer")}


def verify_assets(directory, selected_models):
    expected = {
        relative: checksum
        for checksum, relative in (
            line.split(maxsplit=1)
            for line in (ROOT / "assets.sha256").read_text(encoding="utf-8").splitlines()
        )
    }
    for relative in (FEATURE_FILE, *(WEIGHT_FILES[name] for name in selected_models)):
        filename = directory / relative
        if not filename.is_file():
            raise ValueError(f"Missing required model asset: {filename}")
        checksum = hashlib.sha256(filename.read_bytes()).hexdigest()
        if checksum != expected[relative]:
            raise ValueError(f"SHA-256 mismatch for model asset: {filename}")


class Predictor:
    def __init__(self, directory, mode="both", threads=2):
        self.model_names = PREDICTION_MODES[mode]
        verify_assets(directory, self.model_names)
        if threads < 1:
            raise ValueError("The number of CPU threads must be positive.")
        torch.set_num_threads(threads)
        self.device = torch.device("cpu")

        features, aa_dim = load_aa_index_features(directory / FEATURE_FILE)
        blosum_dim = len(BLOSUM62["A"])
        encoded = [preprocess_sequence(aa, features, blosum_dim, aa_dim) for aa in AMINO_ACIDS]
        self.residue_features = {
            key: torch.cat([item[key][:, 0] for item in encoded]) for key in encoded[0]
        }
        residue_ids = dict(zip(AMINO_ACIDS.encode("ascii"), range(len(AMINO_ACIDS)), strict=True))
        self.residue_ids = bytes(residue_ids.get(value, residue_ids[ord("X")]) for value in range(256))

        models = []
        for name in self.model_names:
            checkpoint_path = directory / WEIGHT_FILES[name]
            if name == "cnn":
                model = HybridCNN(len(AMINO_ACIDS), blosum_dim, aa_dim, **CNN_PARAMETERS)
                state = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
            else:
                # The pinned checkpoint stores float64 and int64 NumPy scalars in its metadata.
                numpy_metadata = [np.core.multiarray.scalar, np.dtype, np.dtypes.Float64DType, np.dtypes.Int64DType, encode]
                original_globals = list(torch.serialization.get_safe_globals())
                torch.serialization.add_safe_globals(numpy_metadata)
                try:
                    checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
                finally:
                    torch.serialization.clear_safe_globals()
                    torch.serialization.add_safe_globals(original_globals)
                params = checkpoint["params"]
                model = HybridTransformer(
                    len(AMINO_ACIDS), 16, blosum_dim, aa_dim,
                    num_heads=params["num_heads"], ff_dim=params["ff_dim"],
                    num_layers=params["num_layers"], dropout=params["dropout"],
                )
                if model.feature_fusion[0].in_features != model.embedding.embedding_dim + blosum_dim + aa_dim:
                    raise ValueError("Incompatible Transformer and feature dimensions.")
                state = checkpoint["model_state_dict"]
            model.load_state_dict(state, strict=True)
            models.append(model.eval())
        self.models = tuple(models)

    @torch.inference_mode()
    def scores(self, sequences):
        unique = list(dict.fromkeys(sequences))
        results = {}
        for start in range(0, len(unique), BATCH_SIZE):
            chunk = unique[start:start + BATCH_SIZE]
            packed = b"".join(
                seq.ljust(MAX_LENGTH, "X").encode("ascii") for seq in chunk
            )
            codes = np.frombuffer(packed.translate(self.residue_ids), dtype=np.uint8)
            indices = torch.from_numpy(codes.astype(np.int64)).reshape(-1, MAX_LENGTH)
            batch = {key: features[indices] for key, features in self.residue_features.items()}
            columns = [torch.softmax(model(batch), dim=1)[:, 1].tolist() for model in self.models]
            results.update(zip(chunk, zip(*columns), strict=True))
        return [results[seq] for seq in sequences]


def parse_input(text):
    """Parse peptide records, normalize sequence whitespace/case, and validate.

    FASTA identifiers, record order, and duplicate records are preserved.
    Sequence characters are normalized to uppercase after whitespace removal.
    """
    if not isinstance(text, str):
        raise ValueError("Input must be UTF-8 text containing peptide sequences.")

    lines = [line.strip() for line in text.removeprefix("\ufeff").splitlines() if line.strip()]
    if not lines:
        raise ValueError("Provide at least one peptide sequence.")

    records = []
    if lines[0].startswith(">"):
        name = None
        fragments = []
        for line in lines:
            if line.startswith(">"):
                if name is not None:
                    records.append((name, "".join(fragments)))
                name = line[1:].strip()
                if not name or len(name) > 80 or not name.isprintable():
                    raise ValueError("Give each FASTA record a printable name of 1–80 characters.")
                fragments = []
            else:
                fragments.append(line)
        records.append((name, "".join(fragments)))
    else:
        if any(line.startswith(">") for line in lines):
            raise ValueError("Put a FASTA header before the first sequence, or use one peptide per line.")
        records = [(f"peptide_{i}", line) for i, line in enumerate(lines, start=1)]

    if len(records) > MAX_RECORDS:
        raise ValueError(f"Submit up to {MAX_RECORDS} peptides at a time.")

    normalized = []
    for i, (name, raw_sequence) in enumerate(records, start=1):
        # Remove whitespace anywhere within a sequence and accept lowercase input.
        sequence = "".join(raw_sequence.split())
        if not sequence.isascii() or any(aa.upper() not in ALPHABET for aa in sequence):
            raise ValueError(f"Record {i} must contain only the 20 standard amino-acid letters (case-insensitive).")
        sequence = sequence.upper()

        if not MIN_LENGTH <= len(sequence) <= MAX_LENGTH:
            raise ValueError(
                f"Record {i} has {len(sequence)} residues. Submit {MIN_LENGTH}–{MAX_LENGTH}."
            )
        if any(aa not in ALPHABET for aa in sequence):
            raise ValueError(
                f"Record {i} must contain only the 20 standard amino-acid letters "
                "(case-insensitive; ambiguous residues and modification symbols are not supported)."
            )
        normalized.append((name, sequence))

    return normalized


def write_scores(output, records, model_names, scores):
    columns = ["id", "sequence", "length"]
    for name in model_names:
        columns.extend((f"{name}_score", f"{name}_class"))
    if len(model_names) == 2:
        columns.append("consensus_positive")
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(columns)
    for (name, sequence), row_scores in zip(records, scores, strict=True):
        calls = [score > CUTOFF for score in row_scores]
        row = [name, sequence, len(sequence)]
        for score, active in zip(row_scores, calls, strict=True):
            row.extend((score, "AMP" if active else "Non-AMP"))
        if len(model_names) == 2:
            row.append(int(all(calls)))
        writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="FASTA or UTF-8 text with one peptide per line.")
    parser.add_argument("--assets", type=Path, required=True, help="Directory containing the required model assets.")
    parser.add_argument("--model", choices=PREDICTION_MODES, default="both")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--output", type=Path, help="CSV destination. Defaults to the terminal's standard output.")
    args = parser.parse_args()

    try:
        records = parse_input(args.input.read_text(encoding="utf-8"))
        predictor = Predictor(args.assets, args.model, args.threads)
        scores = predictor.scores([sequence for _, sequence in records])
        if args.output is None:
            write_scores(sys.stdout, records, predictor.model_names, scores)
        else:
            with args.output.open("x", encoding="utf-8", newline="") as output:
                write_scores(output, records, predictor.model_names, scores)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(2, f"Prediction error: {error}\n")


if __name__ == "__main__":
    main()
