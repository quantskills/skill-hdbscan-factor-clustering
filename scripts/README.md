# Scripts

Install dependencies with `python -m pip install -r requirements.txt`. Run `run_hdbscan.py` from the repository root:

```bash
python scripts/run_hdbscan.py \
  --curves /path/to/train_curves.csv \
  --min-cluster-size 5 \
  --min-samples 5 \
  --output-dir /path/to/output \
  --train-start 2020-01-01 \
  --train-end 2023-12-31
```

The command writes a registered ranked factor set together with cluster assignments, method metadata, method-specific arrays and audit receipts. Assignments include membership probabilities; noise factors are labeled -1 without representatives. Outputs belong outside the repository or under an ignored output directory.
