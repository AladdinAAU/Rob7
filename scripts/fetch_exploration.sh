#!/usr/bin/env bash
# Fetch the TARE exploration planner and CMU terrain analysis (BSD) into src/third_party at pinned commits.
# Run once before colcon build. third_party/ is not committed. Needs git and network.
set -euo pipefail
dest="$(cd "$(dirname "$0")/.." && pwd)/src/third_party"
tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"' EXIT
mkdir -p "$dest"

fetch() {  # repo branch commit -> clone at $tmp/$4
  git clone --quiet -b "$2" "$1" "$tmp/$4"
  git -C "$tmp/$4" checkout --quiet "$3"
}

# TARE (Cao et al., RSS 2021); repo layout is src/tare_planner. The planner ships a ~137MB Linux x86_64 or-tools.
fetch https://github.com/caochao39/tare_planner.git humble-jazzy b6760adb4280b379567c76f4e684ce628e28ef71 tare
# terrain_map / terrain_map_ext, the traversability inputs TARE reads.
fetch https://github.com/HongbiaoZ/autonomous_exploration_development_environment.git jazzy 8313dfed10533787582be8a6044483fe3299622f aede

for p in "tare/src/tare_planner" "aede/src/terrain_analysis" "aede/src/terrain_analysis_ext"; do
  rm -rf "$dest/$(basename "$p")"; cp -r "$tmp/$p" "$dest/"
done
# git on Windows turns the libortools symlinks into tiny text files: keep one real copy under the soname and link to that.
lib="$dest/tare_planner/or-tools/lib"
mv "$lib"/libortools.so.9.8.3296 "$lib"/libortools.so.9; rm -f "$lib"/libortools.so
sed -i 's#or-tools/lib/libortools\.so)#or-tools/lib/libortools.so.9)#' "$dest/tare_planner/CMakeLists.txt"
[ "$(uname -m)" = x86_64 ] || echo "WARNING: TARE's bundled libortools.so is x86_64 only; on $(uname -m) install or-tools for this arch and edit tare_planner/CMakeLists.txt" >&2
echo "fetched into $dest: tare_planner terrain_analysis terrain_analysis_ext"
