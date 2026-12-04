#!/bin/bash
# More labelled ADE20K training images for the ADE estimator (Phase 4 learning curve still rising).
# Downloads ADEChallengeData2016.zip to node-local scratch (nothing kept in $RAW), picks N train
# images not in splits/oracle_ade20k.txt (seed 0), writes splits/ade20k_<name>.txt and packs
# $PACKED/ade20k_train_$NAME.tar (images + annotations). Scratch is wiped with the job.
#   sbatch slurm/phase5_ade_extra.sbatch 9000                 # -> splits/ade20k_extra.txt, ade20k_train_extra.tar
#   sbatch slurm/phase5_ade_extra.sbatch all extra2           # every remaining image -> ..._extra2
# Images already in splits/oracle_ade20k.txt and splits/ade20k_extra*.txt are never picked again.
#SBATCH --job-name=grace-ade-extra
#SBATCH --partition=general-compute
#SBATCH --qos=general-compute
#SBATCH --account=shamsadp
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail
cd "$HOME/grace"
source data_prep/paths.sh
N=${1:-9000}
NAME=${2:-extra}
S=${SLURMTMPDIR:?}
A=ade/ADEChallengeData2016
wget -c -q -O "$S/ade.zip" http://data.csail.mit.edu/places/ADEchallenge/ADEChallengeData2016.zip
ls -l "$S/ade.zip"
mkdir -p "$S/ade"
python3 - "$S/ade.zip" "$S/ade" <<'EOF'   # no unzip on compute nodes
import sys, zipfile
z = zipfile.ZipFile(sys.argv[1])
z.extractall(sys.argv[2], [n for n in z.namelist() if "/training/" in n])
EOF
rm -f "$S/ade.zip"
python3 - "$S/$A" "$N" "$NAME" <<'EOF'
import random, sys
from pathlib import Path
root, n, name = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
img = {p.stem for p in (root / "images/training").glob("*.jpg")}
ann = {p.stem for p in (root / "annotations/training").glob("*.png")}
used = set(Path("splits/oracle_ade20k.txt").read_text().split())
for p in Path("splits").glob("ade20k_extra*.txt"):
    if p.name != f"ade20k_{name}.txt":
        used |= set(p.read_text().split())
pool = sorted((img & ann) - used)
print(f"train pool {len(img & ann)}, after removing images already used {len(pool)}")
pick = pool if n == "all" else sorted(random.Random(0).sample(pool, int(n)))
Path(f"splits/ade20k_{name}.txt").write_text("\n".join(pick) + "\n")
EOF
cd "$S"
{ sed -e "s#^#$A/images/training/#" -e 's#$#.jpg#' "$HOME/grace/splits/ade20k_$NAME.txt"
  sed -e "s#^#$A/annotations/training/#" -e 's#$#.png#' "$HOME/grace/splits/ade20k_$NAME.txt"; } > list
tar -cf "$PACKED/ade20k_train_$NAME.tar.tmp" -T list
mv "$PACKED/ade20k_train_$NAME.tar.tmp" "$PACKED/ade20k_train_$NAME.tar"
ls -lh "$PACKED/ade20k_train_$NAME.tar"
wc -l "$HOME/grace/splits/ade20k_$NAME.txt"; sha1sum "$HOME/grace/splits/ade20k_$NAME.txt"
