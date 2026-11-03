#!/bin/bash
#PJM -L rscgrp=share-debug
#PJM -L gpu=1
#PJM -L jobenv=singularity
#PJM -L elapse=0:05:00
#PJM -j
ulimit -a
cat /sys/fs/cgroup/pids/pids.max 2>/dev/null; cat /proc/self/cgroup | head -5
for d in $(cat /proc/self/cgroup | awk -F: '$2=="pids"{print $3}'); do cat /sys/fs/cgroup/pids$d/pids.max /sys/fs/cgroup/pids$d/pids.current 2>/dev/null; done
nproc
