#!/usr/bin/env bash
# Run a heavy command so that the laptop stays usable: lowest priority, four threads left
# free, and killed if it needs more than MEM of memory (no swapping, which froze the machine
# on 2026-12-20).   MEM=8G scripts/gentle.sh COMMAND...
# nproc obeys OMP_NUM_THREADS: with it set to 1 (as our scripts do) everything landed on one core.
n=$(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc)
free=$((n > 8 ? n - 4 : n))
exec systemd-run --user --scope --quiet -p MemoryMax="${MEM:-8G}" -p MemorySwapMax=0 \
  nice -n 19 taskset -c "0-$((free - 1))" "$@"
