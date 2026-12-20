#!/usr/bin/env bash
# Run a heavy command so that the laptop stays usable: lowest priority, four threads left
# free, and killed if it needs more than MEM of memory (no swapping, which froze the machine
# on 2026-12-20).   MEM=8G scripts/gentle.sh COMMAND...
free=$(($(nproc) > 8 ? $(nproc) - 4 : $(nproc)))
exec systemd-run --user --scope --quiet -p MemoryMax="${MEM:-8G}" -p MemorySwapMax=0 \
  nice -n 19 taskset -c "0-$((free - 1))" "$@"
