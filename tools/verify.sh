#!/usr/bin/env bash
# Use a clean copy of the original starter, including its Makefile and timer.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
upstream=${1:?Usage: tools/verify.sh /path/to/asst1 [data.dat]}
rev=05e602d3445123eab76ae1d0f81c370c34441e13
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
git -C "$upstream" archive "$rev" common prog6_kmeans | tar -x -C "$work"
mv "$work/prog6_kmeans" "$work/starter"
cp -r "$work/starter" "$work/current"
cp "$root/kmeansThread.cpp" "$work/current/"
for v in starter current; do
    make -s -C "$work/$v"
    (cd "$work/$v" && g++ -O3 -march=native "$root/tools/check.cpp" \
        objs/utils.o objs/kmeansThread.o -pthread -o check)
done

if [[ -n ${2:-} ]]; then
    test -f "$2"
    ln -s "$(realpath "$2")" "$work/data.dat"
else
    (cd "$work" && g++ -O3 -march=native -Icommon "$root/tools/generate.cpp" \
        starter/objs/utils.o starter/objs/kmeansThread.o -pthread -o generate && ./generate)
fi
cd "$work"
sha256sum data.dat
for v in starter current; do ln -s ../data.dat "$v/data.dat"; done

for v in starter current current starter starter current; do
    echo "$v"
    (cd "$v" && ./kmeans) | tee -a "$v/times.txt"
done
for v in starter current; do (cd "$v" && ./check); done
cmp starter/full.bin current/full.bin
echo "All labels and centroid coordinates match."
python3 - <<'PY'
import re
from pathlib import Path
from statistics import median

def total(name):
    output = Path(name, 'times.txt').read_text()
    values = re.findall(r'\[Total Time\]: ([\d.]+) ms', output)
    assert len(values) == 3
    return median(map(float, values))

a, b = total('starter'), total('current')
print(f'{a:.3f} ms / {b:.3f} ms = {a / b:.2f}x')
PY
