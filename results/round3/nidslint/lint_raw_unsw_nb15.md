# nidslint report
Checklist items follow 'Evaluation Choices and Hidden Measurement Errors in Zero-Day Network Intrusion Detection' (Section 5).

## Dataset: unsw_nb15.parquet (257673 rows, 196 numeric features)

- **[FAIL]** (checklist 2) exact duplicates: 66034 rows (30.4% of the rows left after conflict removal) repeat an earlier row with the same label. Remove duplicates before any split and report the count.
- **[WARN]** (checklist 2) label conflicts: 40400 rows share their feature vector with a row of another label; 1758 (0.68%) with a row of the opposite binary label. Resolve before the split (attack-vs-attack sharing is not a conflict for a binary detector).
- **[WARN]** (checklist 3) identifier-like fields present: ['sttl', 'dttl', 'ct_state_ttl']. Report results with and without them.
- **[PASS]** (checklist 3) no identifier field separates attack traffic or any single family from benign on its own.
- **[FAIL]** (checklist 5) family 'Fuzzers': 82% of its held-out rows score no higher than the 95th percentile of benign rows on behavioural features (identifiers excluded) - label-noise suspect; check before training on it.
- **[WARN]** (checklist 5) family 'Worms': 20% of its held-out rows score no higher than the 95th percentile of benign rows on behavioural features (identifiers excluded) - label-noise suspect; check before training on it.
- **[WARN]** (checklist 2) release provenance cannot be checked automatically: name the dataset release (original or corrected) in the paper.
- **[WARN]** (checklist 4) fold hygiene cannot be checked from data alone: confirm feature selection, model selection and threshold tuning run inside each fold without the held-out family.
