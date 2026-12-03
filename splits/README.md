# splits/

Generated once by `python data_prep/make_file_lists.py --data $DATA --out splits` on CCR, then committed.
All lists come from train splits, so no val image shapes the estimator.

| File | Images | Used in |
|---|---|---|
| `oracle_coco_stuff.txt` | 1,000 COCO-Stuff train | Phase 3 oracle study |
| `oracle_ade20k.txt` | 1,000 ADE20K train | Phase 3 oracle study |
| `estimator_train.txt` | 19,000 COCO-Stuff train | Phase 4 training |
| `estimator_val.txt` | 1,000 COCO-Stuff train | Phase 4 model selection |

`README.json` records the seed and a hash of each file. Never regenerate with a different seed.
