# nidslint report
Checklist items follow 'Evaluation Choices and Hidden Measurement Errors in Zero-Day Network Intrusion Detection' (Section 5).

## Dataset: cic2017i_clean.parquet (1832231 rows, 83 numeric features)

- **[PASS]** (checklist 2) exact duplicates: 0 rows (0.0% of the rows left after conflict removal) repeat an earlier row with the same label. Remove duplicates before any split and report the count.
- **[PASS]** (checklist 2) label conflicts: 0 rows share their feature vector with a row of another label; 0 (0.00%) with a row of the opposite binary label. Resolve before the split (attack-vs-attack sharing is not a conflict for a binary detector).
- **[WARN]** (checklist 3) identifier-like fields present: ['Dst Port', 'Protocol', 'FWD Init Win Bytes', 'Bwd Init Win Bytes']. Report results with and without them.
- **[FAIL]** (checklist 3) identifier fields that alone separate attack from benign (depth-3 tree, held-out AUROC > 0.9): [('Dst Port', 0.944)]. Shortcut candidates: report results without them.
- **[FAIL]** (checklist 3) identifier fields that alone separate single families from benign (AUROC > 0.95): [('Botnet', 'Dst Port', 0.999), ('Botnet', 'Bwd Init Win Bytes', 0.991), ('BruteForce', 'Dst Port', 0.998), ('DDoS', 'Bwd Init Win Bytes', 0.999), ('DoS', 'Bwd Init Win Bytes', 0.994), ('InfilPortscan', 'Dst Port', 0.983), ('InfilPortscan', 'FWD Init Win Bytes', 0.993), ('PortScan', 'Dst Port', 0.97), ('WebAttack', 'Bwd Init Win Bytes', 0.994)]. A model can learn the family's port or window instead of its behaviour.
- **[INFO]** (checklist 3) strong single behavioural features (not counted as shortcuts): [('Total Length of Bwd Packet', 0.979), ('Bwd Packet Length Mean', 0.977), ('Bwd Segment Size Avg', 0.977), ('Bwd Packet Length Max', 0.969), ('Packet Length Max', 0.966), ('Packet Length Std', 0.965), ('Packet Length Variance', 0.965), ('Packet Length Mean', 0.959)]
- **[WARN]** (checklist 2) release provenance cannot be checked automatically: name the dataset release (original or corrected) in the paper.
- **[WARN]** (checklist 4) fold hygiene cannot be checked from data alone: confirm feature selection, model selection and threshold tuning run inside each fold without the held-out family.
