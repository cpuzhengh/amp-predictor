# External benchmark of 160 literature peptides

This benchmark contains 100 experimentally active peptides and 60 peptides for which the source study did not detect activity under its assay conditions. Lengths range from 10 to 48 residues. The five cohorts comprise APEX-selected fragments (69), scoring-function-selected fragments (15), human-proteome fragments (39), goat gut microbiota peptides (16), and Zhang 2025 Figure 3A peptides (21). Source studies used different assay conditions and activity criteria. Row-level study, DOI, assay and label information are in `panel.tsv`, and full citations are in `references.tsv`.

| File | Contents |
| --- | --- |
| `panel.fasta` | Frozen external panel in original evaluation order |
| `panel.tsv` | Source IDs, sequences, experimental labels, citations, assay notes and maximum normalized edit similarities against the three development splits |
| `scores.tsv` | Full-precision scores from all four models, five physicochemical descriptors calculated with free termini, and Scanner reference overlap flags |
| `scanner_reference_overlap.tsv` and `scanner_reference_summary.json` | Two-reference-set overlap audit for AMP Scanner v2 February 2020 |
| `provenance.json` | Evaluation environment, model identity, model asset checksums and cohort sizes |
| `expected/` | Frozen performance and physicochemical post-filter tables |
| `recompute.py` | Dependency-free Python 3.10+ script to regenerate and verify both tables |
| `SHA256SUMS` | Package integrity manifest |

## Recompute the tables

From the repository root, run:

```bash
(cd benchmark && sha256sum -c SHA256SUMS)
python3 benchmark/recompute.py --out benchmark-results
```

The output directory must be new. The script checks 30 metric rows and 36 post-filter rows against the frozen results. AUROC uses the pairwise ranking definition, giving exact ties half credit. Output may differ from the archived scikit-learn results in the last decimal places. Verification uses an absolute tolerance of 1e-12 for floating-point values and compares counts exactly.

Raw scores strictly greater than 0.5 are called AMP. The intersection requires both scores above 0.5 and uses the smaller score for AUROC. G1 requires a net charge of at least +2.0 at pH 7.4. G1 + G2 also requires a full-length Eisenberg hydrophobic moment of at least 0.20 at 100 degrees per residue. A filtered model-positive becomes a negative call while the experimental denominators stay fixed.

## Scope and provenance

The 160 peptides passed exact-match, full-query substring and normalized edit similarity screens against the archived AMP Predictor training, validation and holdout splits. Two Torres cohort sequences were retained in the frozen panel with Scanner overlap flags (`EXT133` and `EXT137`). The February 2020 reference archive does not give per-record model fitting assignments. Training-set membership for ampir was not verified. The Scanner reference archive URL and checksum are recorded in `scanner_reference_summary.json`.

The AMP Predictor scores were produced with the v1.0.4 benchmark image. The [v1.0.5 inference release](https://github.com/cpuzhengh/amp-predictor/releases/tag/v1.0.5) uses the same model revision and weight files. To score the FASTA locally with AMP Predictor, follow the repository README, then run:

```bash
python predict.py benchmark/panel.fasta --assets model_bundle --model both --output amp-predictor-scores.csv
```

`recompute.py` uses the archived numeric outputs for all four methods. A full rerun of the original scorers requires the versioned Scanner and ampir models listed in `provenance.json`. This package contains only the frozen primary external evaluation records.
