# nidslint report
Checklist items follow 'Evaluation Choices and Hidden Measurement Errors in Zero-Day Network Intrusion Detection' (Section 5).

## Dataset: cic2017_original.parquet (2827876 rows, 78 numeric features)

- **[WARN]** (checklist 2) exact duplicates: 324542 rows (11.5% of the rows left after conflict removal) repeat an earlier row with the same label. Remove duplicates before any split and report the count.
- **[WARN]** (checklist 2) label conflicts: 6790 rows share their feature vector with a row of another label; 6790 (0.24%) with a row of the opposite binary label. Resolve before the split (attack-vs-attack sharing is not a conflict for a binary detector).
- **[WARN]** (checklist 3) identifier-like fields present: ['Destination Port', 'Init_Win_bytes_forward', 'Init_Win_bytes_backward']. Report results with and without them.
- **[FAIL]** (checklist 3) identifier fields that alone separate single families from benign (AUROC > 0.95): [('Bot', 'Destination Port', 0.98), ('DoS slowloris', 'Init_Win_bytes_forward', 0.957), ('FTP-Patator', 'Destination Port', 0.999), ('FTP-Patator', 'Init_Win_bytes_forward', 0.955), ('PortScan', 'Destination Port', 0.951), ('PortScan', 'Init_Win_bytes_backward', 0.975), ('SSH-Patator', 'Destination Port', 0.998), ('SSH-Patator', 'Init_Win_bytes_forward', 0.965), ('SSH-Patator', 'Init_Win_bytes_backward', 0.998), ('Web Attack ï¿½ Brute Force', 'Init_Win_bytes_backward', 0.986), ('Web Attack ï¿½ XSS', 'Init_Win_bytes_forward', 0.953), ('Web Attack ï¿½ XSS', 'Init_Win_bytes_backward', 0.982)]. A model can learn the family's port or window instead of its behaviour.
- **[INFO]** (checklist 3) strong single behavioural features (not counted as shortcuts): [('Total Length of Bwd Packets', 0.937), ('Subflow Bwd Bytes', 0.937), ('Packet Length Std', 0.936), ('Packet Length Variance', 0.936), ('Average Packet Size', 0.928), ('Bwd Packet Length Mean', 0.922), ('Packet Length Mean', 0.922), ('Avg Bwd Segment Size', 0.922)]
- **[WARN]** (checklist 2) release provenance cannot be checked automatically: name the dataset release (original or corrected) in the paper.
- **[WARN]** (checklist 4) fold hygiene cannot be checked from data alone: confirm feature selection, model selection and threshold tuning run inside each fold without the held-out family.
