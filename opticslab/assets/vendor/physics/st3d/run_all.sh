#!/bin/bash
# On the box: runs every study on one GPU (default GPU 1, so GPU 0 stays free for the render queue), logs GPU time.
cd /share/project/qhj/physics3d/st3d
export CUDA_VISIBLE_DEVICES=${GPU:-1}
for s in "$@"; do
  t0=$(date +%s)
  echo "== $s start $(date)" >> run.log
  nice -n 5 python3 -u studies.py $s >> run.log 2>&1
  echo "== $s done $(date) gpu_s=$(( $(date +%s) - t0 )) on GPU $CUDA_VISIBLE_DEVICES" >> run.log
done
