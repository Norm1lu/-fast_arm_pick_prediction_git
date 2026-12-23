#!/usr/bin/env bash
# Run on private copies of both data stores. Keep the supplied weights unchanged.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# -ne 1 ]]; then
  echo '用法：bash tools/train.sh runs/新目录名' >&2
  exit 2
fi
data="$PWD/data/recordings"
dataset="$PWD/data/stem_learning/training.sqlite3"
for file in "$data/samples.sqlite3" "$dataset"; do
  [[ -f "$file" ]] || { echo "缺少训练数据副本 $file" >&2; exit 2; }
done
[[ ! -e "$1" ]] || { echo "输出目录已存在 $1" >&2; exit 2; }
touch "$data/.learner.lock"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec "${TRAIN_PYTHON:-python3}" tools/train_scene_batch.py \
  --data "$data" --dataset "$dataset" --output "$1" --no-deploy
