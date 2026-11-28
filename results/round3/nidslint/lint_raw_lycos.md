# nidslint report
Checklist items follow 'Evaluation Choices and Hidden Measurement Errors in Zero-Day Network Intrusion Detection' (Section 5).

## Dataset: lycos.csv (1789954 rows, 79 numeric features)

- **[WARN]** (checklist 2) exact duplicates: 319639 rows (17.9% of the rows left after conflict removal) repeat an earlier row with the same label. Remove duplicates before any split and report the count.
- **[PASS]** (checklist 2) label conflicts: 0 rows share their feature vector with a row of another label; 0 (0.00%) with a row of the opposite binary label. Resolve before the split (attack-vs-attack sharing is not a conflict for a binary detector).
- **[WARN]** (checklist 3) identifier-like fields present: ['timestamp']. Report results with and without them.
- **[FAIL]** (checklist 3) identifier fields that alone separate attack from benign (depth-3 tree, held-out AUROC > 0.9): [('timestamp', 0.949)]. Shortcut candidates: report results without them.
- **[FAIL]** (checklist 3) identifier fields that alone separate single families from benign (AUROC > 0.95): [('bot', 'timestamp', 0.989), ('ddos', 'timestamp', 0.995), ('dos_goldeneye', 'timestamp', 0.998), ('dos_hulk', 'timestamp', 0.995), ('dos_slowhttptest', 'timestamp', 0.994), ('dos_slowloris', 'timestamp', 0.993), ('ftp_patator', 'timestamp', 0.956), ('portscan', 'timestamp', 0.997), ('ssh_patator', 'timestamp', 0.967), ('webattack_bruteforce', 'timestamp', 0.987), ('webattack_xss', 'timestamp', 0.998)]. A model can learn the family's port or window instead of its behaviour.
- **[INFO]** (checklist 3) strong single behavioural features (not counted as shortcuts): [('bwd_pkt_len_mean', 0.977), ('bwd_pkt_len_tot', 0.974), ('pkt_len_mean', 0.971), ('bwd_pkt_len_max', 0.966), ('bwd_subflow_bytes_mean', 0.966), ('pkt_len_max', 0.965), ('fwd_pkt_len_max', 0.957), ('pkt_len_var', 0.956)]
- **[WARN]** (checklist 2) release provenance cannot be checked automatically: name the dataset release (original or corrected) in the paper.
- **[WARN]** (checklist 4) fold hygiene cannot be checked from data alone: confirm feature selection, model selection and threshold tuning run inside each fold without the held-out family.
