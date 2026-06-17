#!/usr/bin/env bash
# Parallel download of aging direction .pth files (8 workers).
set -uo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
BASE_URL="https://agingmultiverse.cs.unc.edu/download"
LIST="$DIR/pth_filelist.txt"
LOG="$DIR/download.log"
JOBS=8

cd "$DIR"
total=$(wc -l < "$LIST")
echo "[$(date)] Start parallel download: $total files, $JOBS workers -> $DIR" | tee "$LOG"

download_one() {
  local fname="$1"
  if [[ -f "$fname" && $(stat -c%s "$fname" 2>/dev/null || echo 0) -gt 1000000 ]]; then
    return 0
  fi
  wget -q -c "$BASE_URL/$fname" -O "$fname.tmp" && mv -f "$fname.tmp" "$fname"
}

export -f download_one
export BASE_URL
export DIR

# GNU parallel if available, else xargs
if command -v parallel >/dev/null 2>&1; then
  parallel -j "$JOBS" --bar download_one :::: "$LIST" 2>>"$LOG"
else
  cat "$LIST" | xargs -P "$JOBS" -I {} bash -c 'download_one "$@"' _ {} 2>>"$LOG"
fi

ok=$(find "$DIR" -maxdepth 1 -name '*.pth' -size +1M | wc -l)
echo "[$(date)] Done. Valid .pth files: $ok / $total" | tee -a "$LOG"
