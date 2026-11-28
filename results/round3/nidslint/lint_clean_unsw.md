# nidslint report
Checklist items follow 'Evaluation Choices and Hidden Measurement Errors in Zero-Day Network Intrusion Detection' (Section 5).

## Dataset: unsw_clean.parquet (151239 rows, 70 numeric features)

- **[PASS]** (checklist 2) exact duplicates: 0 rows (0.0% of the rows left after conflict removal) repeat an earlier row with the same label. Remove duplicates before any split and report the count.
- **[PASS]** (checklist 2) label conflicts: 0 rows share their feature vector with a row of another label; 0 (0.00%) with a row of the opposite binary label. Resolve before the split (attack-vs-attack sharing is not a conflict for a binary detector).
- **[WARN]** (checklist 3) identifier-like fields present: ['sttl', 'dttl', 'ct_state_ttl']. Report results with and without them.
- **[FAIL]** (checklist 3) identifier fields that alone separate single families from benign (AUROC > 0.95): [('Analysis', 'sttl', 0.961)]. A model can learn the family's port or window instead of its behaviour.
- **[WARN]** (checklist 5) family 'Backdoor': 26% of its held-out rows score no higher than the 95th percentile of benign rows on behavioural features (identifiers excluded) - label-noise suspect; check before training on it.
- **[FAIL]** (checklist 5) family 'Fuzzers': 78% of its held-out rows score no higher than the 95th percentile of benign rows on behavioural features (identifiers excluded) - label-noise suspect; check before training on it.
- **[WARN]** (checklist 2) release provenance cannot be checked automatically: name the dataset release (original or corrected) in the paper.
- **[WARN]** (checklist 4) fold hygiene cannot be checked from data alone: confirm feature selection, model selection and threshold tuning run inside each fold without the held-out family.
