#!/bin/bash
# Pull study results from the render box into st3d/results
cd ~/workspace/brain/physics/st3d && mkdir -p results
../../render_local/a100/ssh_a100 'cd /share/project/qhj/physics3d/st3d/results && tar czf - *.json *.npz 2>/dev/null' | tar xzf - -C results
../../render_local/a100/ssh_a100 'grep "gpu_s=" /share/project/qhj/physics3d/st3d/run.log' > results/gpu.log
