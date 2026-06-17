#!/usr/bin/env bash
# Download only missing direction .pth files.
set -uo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
BASE_URL="https://agingmultiverse.cs.unc.edu/download"
LIST="$DIR/missing_pth.txt"
LOG="$DIR/download_missing.log"

cd "$DIR"
total=$(wc -l < "$LIST")
ok=0
fail=0

echo "[$(date)] Downloading $total missing files..." | tee "$LOG"

while IFS= read -r fname; do
  if [[ -f "$fname" && $(stat -c%s "$fname" 2>/dev/null || echo 0) -gt 1000000 ]]; then
    ((++ok)) || true
    continue
  fi
  if wget -q -c "$BASE_URL/$fname" -O "$fname.tmp" 2>>"$LOG"; then
    mv -f "$fname.tmp" "$fname"
    ((++ok)) || true
    echo "[$(date)] OK $fname" >> "$LOG"
  else
    rm -f "$fname.tmp"
    ((++fail)) || true
    echo "[$(date)] FAIL $fname" | tee -a "$LOG"
  fi
done < "$LIST"

echo "[$(date)] Done: ok=$ok fail=$fail / $total" | tee -a "$LOG"
