#!/bin/bash
# Gain logging (+ estimator features) on every COCO-Stuff train image not already in splits/
# (oracle_coco_stuff, estimator_train, estimator_val): ~97k images, one array task per shard.
# Each task downloads train2017.zip + stuffthingmaps_trainval2017.zip to node-local scratch,
# extracts only its shard's images, converts the labels (182 ids -> 171 train ids, same table as
# MMSeg's coco_stuff164k.py), runs gain_logging/run.py --stream and deletes nothing in $PROJ.
# Only results/phase4/coco_extra_<i>/ (windows.csv + emb.npy) is written to project storage.
#   sbatch --array=0-9%4 slurm/phase5_coco_extra.sbatch 10
#SBATCH --job-name=grace-coco-extra
#SBATCH --partition=general-compute
#SBATCH --qos=general-compute
#SBATCH --account=shamsadp
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gpus-per-node=1
#SBATCH --constraint="A100|V100"
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%A_%a.out

set -euo pipefail
cd "$HOME/grace"
source envs/env_vars.sh
source "$PROJ/envs/miniforge/bin/activate" "$PROJ/envs/grace"
export PACKED="${PACKED:-$PROJ/data/_packed}"
N=${1:-10}
I=${SLURM_ARRAY_TASK_ID:?run as an array}
S=${SLURMTMPDIR:?}
df -h "$S" | tail -1
t0=$SECONDS; step() { echo "=== $1 ($(( (SECONDS-t0)/60 )) min)"; }

step download
wget -c -q -O "$S/train2017.zip" http://images.cocodataset.org/zips/train2017.zip
wget -c -q -O "$S/stuff.zip" http://calvin.inf.ed.ac.uk/wp-content/uploads/data/cocostuffdataset/stuffthingmaps_trainval2017.zip
ls -l "$S"/*.zip

step "select + extract + convert"
python - "$S" "$N" "$I" "$PROJ/tools/mmsegmentation/tools/dataset_converters/coco_stuff164k.py" <<'EOF'
import ast, os, sys, zipfile
from pathlib import Path
import numpy as np
from PIL import Image
S, N, I, conv = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
# MMSeg's id table, read from the converter source (no mmengine import needed)
tree = ast.parse(Path(conv).read_text())
table = next(ast.literal_eval(n.value) for n in tree.body
             if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "clsID_to_trID")
lut = np.arange(256, dtype=np.uint8)        # ids not in the table stay as they are, as in MMSeg
for k, v in table.items():
    lut[k] = v
zi, za = zipfile.ZipFile(S / "train2017.zip"), zipfile.ZipFile(S / "stuff.zip")
img = {Path(n).stem: n for n in zi.namelist() if n.endswith(".jpg")}
ann = {Path(n).stem: n for n in za.namelist() if n.startswith("train2017/") and n.endswith(".png")}
used = set()
for f in ("oracle_coco_stuff", "estimator_train", "estimator_val"):
    used |= set(Path(f"splits/{f}.txt").read_text().split())
pool = sorted((img.keys() & ann.keys()) - used)
print(f"train pool {len(img.keys() & ann.keys())}, unused {len(pool)}, shards {N}", flush=True)
tmp = Path(f"splits/.coco_extra.{I}.tmp")
tmp.write_text("\n".join(pool) + "\n")
os.replace(tmp, "splits/coco_extra.txt")                       # every task writes the same list
mine = pool[I::N]
D = S / "coco_stuff164k"
(D / "images/train2017").mkdir(parents=True, exist_ok=True)
(D / "annotations/train2017").mkdir(parents=True, exist_ok=True)
for k in mine:
    (D / "images/train2017" / f"{k}.jpg").write_bytes(zi.read(img[k]))
    m = np.array(Image.open(za.open(ann[k])))
    Image.fromarray(lut[m]).save(D / "annotations/train2017" / f"{k}_labelTrainIds.png")
if I == 0:   # self-check against the labels Phase 1 converted with MMSeg (packed train subset)
    import subprocess, tarfile
    ref = sorted(set(Path("splits/estimator_val.txt").read_text().split()))[:20]
    mem = [f"coco_stuff164k/annotations/train2017/{k}_labelTrainIds.png" for k in ref]
    (S / "chk").mkdir(exist_ok=True)
    subprocess.run(["tar", "-xf", os.environ["PACKED"] + "/coco_stuff164k_train_subset.tar", "-C", str(S / "chk")] + mem,
                   check=True)
    for k, m in zip(ref, mem):
        a = np.array(Image.open(S / "chk" / m))
        b = lut[np.array(Image.open(za.open(ann[k])))]
        assert np.array_equal(a, b), k
    print("label conversion matches Phase 1 on 20 images", flush=True)
(S / "shard.txt").write_text("\n".join(mine) + "\n")
print(f"shard {I}: {len(mine)} images extracted", flush=True)
EOF
rm -f "$S"/*.zip

step "gain logging"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python gain_logging/run.py --dataset coco_stuff --data "$S" --split "$S/shard.txt" \
  --features --stream --out "$PROJ/results/phase4/coco_extra_$I"
step done
