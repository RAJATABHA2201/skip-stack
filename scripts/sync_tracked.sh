#!/usr/bin/env bash
# Make git track exactly the files listed in TRACKED_FILES.txt (an allowlist; there is no .gitignore).
#
#   scripts/sync_tracked.sh                 stage every listed file, untrack everything else (files stay on disk)
#   scripts/sync_tracked.sh --check         show what would change, change nothing (exit 1 if out of sync)
#   scripts/sync_tracked.sh --check-staged  used by the pre-commit hook: refuse staged files outside the list
#
# Running it once also installs the pre-commit hook and hides untracked files from `git status`, so
# `git status` only shows changes to listed files.
set -euo pipefail

ROOT=$(git rev-parse --show-toplevel)
cd "$ROOT"
LIST=TRACKED_FILES.txt
MODE=${1:-sync}

# Licensed foundry PDK material must never enter git, whatever the list says.
BLOCK_RE='(^|/)pdk\.local\.scs$|^sim/spectre/pdk/|LAB_ONLY'

# TRACKED_FILES.txt -> git pathspecs: comments and blanks dropped, '!x' -> exclude, everything as a glob.
specs=()
while IFS= read -r line; do
  line=${line%%#*}
  line=$(printf '%s' "$line" | sed -e 's/[[:space:]]*$//' -e 's/^[[:space:]]*//')
  [ -z "$line" ] && continue
  if [ "${line:0:1}" = "!" ]; then specs+=(":(exclude,glob)${line:1}"); else specs+=(":(glob)$line"); fi
done < "$LIST"

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

# Wanted = listed files that exist on disk (tracked or not).
git ls-files -z -c -o -- "${specs[@]}" | sort -zu | while IFS= read -r -d '' f; do
  [ -f "$f" ] && printf '%s\0' "$f"
done > "$tmp/wanted"

if tr '\0' '\n' < "$tmp/wanted" | grep -E "$BLOCK_RE" > "$tmp/blocked"; then
  echo "REFUSED: these match the PDK block rule and will not be tracked:" >&2
  cat "$tmp/blocked" >&2
  exit 2
fi

if [ "$MODE" = "--check-staged" ]; then
  git diff --cached -z --name-only --diff-filter=ACMR | sort -zu > "$tmp/staged"
  comm -z -23 "$tmp/staged" "$tmp/wanted" | tr '\0' '\n' > "$tmp/extra"
  grep -E "$BLOCK_RE" "$tmp/staged" -z -q 2>/dev/null && { echo "REFUSED: a PDK file is staged." >&2; exit 1; }
  if [ -s "$tmp/extra" ]; then
    echo "Commit refused: these staged files are not in $LIST:" >&2
    sed 's/^/  /' "$tmp/extra" >&2
    echo "Add them to $LIST (then run scripts/sync_tracked.sh) or unstage them." >&2
    exit 1
  fi
  exit 0
fi

git ls-files -z -c | sort -zu > "$tmp/tracked"
comm -z -23 "$tmp/tracked" "$tmp/wanted" > "$tmp/remove"   # tracked but not wanted
comm -z -13 "$tmp/tracked" "$tmp/wanted" > "$tmp/add"      # wanted but not tracked
n_remove=$(tr -cd '\0' < "$tmp/remove" | wc -c)
n_add=$(tr -cd '\0' < "$tmp/add" | wc -c)
n_wanted=$(tr -cd '\0' < "$tmp/wanted" | wc -c)

if [ "$MODE" = "--check" ]; then
  echo "listed files on disk: $n_wanted; to start tracking: $n_add; to stop tracking: $n_remove"
  [ "$n_add" -gt 0 ] && { echo "-- would add:"; tr '\0' '\n' < "$tmp/add" | sed 's/^/  + /'; }
  [ "$n_remove" -gt 0 ] && { echo "-- would untrack:"; tr '\0' '\n' < "$tmp/remove" | sed 's/^/  - /'; }
  [ "$n_add" -eq 0 ] && [ "$n_remove" -eq 0 ]
  exit $?
fi

[ "$n_remove" -gt 0 ] && git --literal-pathspecs rm -q --cached --pathspec-from-file="$tmp/remove" --pathspec-file-nul
[ "$n_wanted" -gt 0 ] && git --literal-pathspecs add -f --pathspec-from-file="$tmp/wanted" --pathspec-file-nul

# Pre-commit hook: block commits of files outside the list. Untracked files are hidden from `git status`.
hook=$(git rev-parse --git-path hooks)/pre-commit
# Branches without the script (older ones) are not checked.
printf '#!/usr/bin/env bash\ns="$(git rev-parse --show-toplevel)/scripts/sync_tracked.sh"\n[ -x "$s" ] || exit 0\nexec "$s" --check-staged\n' > "$hook"
chmod +x "$hook"
git config status.showUntrackedFiles no

echo "tracking $n_wanted files (started tracking $n_add, stopped tracking $n_remove). Review with: git status"
