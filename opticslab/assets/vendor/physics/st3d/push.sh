#!/bin/bash
# Push st3d to the render box: bash physics/st3d/push.sh   (results stay in /share/project/qhj/physics3d/st3d/results)
set -e
cd ~/workspace/brain/physics/st3d
tar czf - *.py *.sh dist.json courtney_fix.json | ../../render_local/a100/ssh_a100 \
  'mkdir -p /share/project/qhj/physics3d/st3d && tar xzf - -C /share/project/qhj/physics3d/st3d && ls /share/project/qhj/physics3d/st3d'
