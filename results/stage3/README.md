# Stage-3 results: evaluation on the test sets

| File | Content |
|---|---|
| `test_conditions.json` | The 1,250 test conditions (5 scenario types × 250), with their seeds. |
| `test_subgroups.json` | For the uneven-ground trials: the height of each bump above the nominal foot path and the contact-subgroup flag, computed before simulation. |
| `test_metrics.json.gz` | Per-trial outcomes of every simulation (4 controllers and 3 ablations of GS-I-LQR × 1,250 trials), compressed. |
| `test_stats.json` | The pre-specified statistical analysis (`scripts/s3_stats.py`). |
| `test_summary.csv` | Every outcome, scenario and comparison in one table (`scripts/s3_tables.py`). |
| `example_*.json` | Time histories of the representative trial of each scenario: the trial with the median tracking RMSE under GS-I-LQR, taken from the contact subgroup for uneven ground. |
| `tables/` | LaTeX tables and number macros used in the paper. |

## Compressed metrics file

`test_metrics.json` is written by `scripts/s3_evaluate.py`. It is stored compressed because of
its size (3.9 MB). To restore it, run:

```
gunzip -k results/stage3/test_metrics.json.gz
```

Its SHA-256 checksum after decompression is
`70c2510bfa05ddd1a4548d25475b779f3199c3cc9341110bb2b0888e034d1377`.

`scripts/s3_evaluate.py` regenerates the same file in about a minute (`bash run_all.sh` does
this).
