# nidslint report
Checklist items follow 'Evaluation Choices and Hidden Measurement Errors in Zero-Day Network Intrusion Detection' (Section 5).

## Dataset: ids2018_clean.parquet (11310799 rows, 70 numeric features)

- **[PASS]** (checklist 2) exact duplicates: 0 rows (0.0% of the rows left after conflict removal) repeat an earlier row with the same label. Remove duplicates before any split and report the count.
- **[PASS]** (checklist 2) label conflicts: 0 rows share their feature vector with a row of another label; 0 (0.00%) with a row of the opposite binary label. Resolve before the split (attack-vs-attack sharing is not a conflict for a binary detector).
- **[WARN]** (checklist 3) identifier-like fields present: ['Dst Port', 'Protocol', 'Init Fwd Win Byts', 'Init Bwd Win Byts']. Report results with and without them.
- **[FAIL]** (checklist 3) identifier fields that alone separate attack from benign (depth-3 tree, held-out AUROC > 0.9): [('Dst Port', 0.913)]. Shortcut candidates: report results without them.
- **[FAIL]** (checklist 3) identifier fields that alone separate single families from benign (AUROC > 0.95): [('Botnet', 'Dst Port', 0.998), ('Botnet', 'Init Bwd Win Byts', 0.994), ('BruteForce', 'Dst Port', 0.999), ('BruteForce', 'Init Fwd Win Byts', 1.0), ('BruteForce', 'Init Bwd Win Byts', 1.0), ('DoS', 'Init Fwd Win Byts', 0.999)]. A model can learn the family's port or window instead of its behaviour.
- **[FAIL]** (checklist 5) family 'Infiltration': 54% of its held-out rows score no higher than the 95th percentile of benign rows on behavioural features (identifiers excluded) - label-noise suspect; check before training on it.
- **[WARN]** (checklist 2) release provenance cannot be checked automatically: name the dataset release (original or corrected) in the paper.
- **[WARN]** (checklist 4) fold hygiene cannot be checked from data alone: confirm feature selection, model selection and threshold tuning run inside each fold without the held-out family.
