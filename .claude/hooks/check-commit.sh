#!/bin/bash
# Blocks git commits that would not look like Askar's own:
# wrong author email or Claude co-author / session trailers.
input=$(cat)
cmd=$(printf '%s' "$input" | python3 -c 'import sys,json; print(json.load(sys.stdin).get("tool_input",{}).get("command",""))' 2>/dev/null)
case "$cmd" in
  *"git commit"*|*"git -c"*commit*|*"git -C"*commit*) ;;
  *) exit 0 ;;
esac
if printf '%s' "$cmd" | grep -qiE 'co-authored-by|claude-session|generated with \[?claude'; then
  echo "Blocked: commit message has a Claude co-author/session/generated line. Remove it, commits must look like Askar's own." >&2
  exit 2
fi
want="253550642+Askaaarrr@users.noreply.github.com"
email=$(git config user.email 2>/dev/null)
if [ "$email" != "$want" ] && ! printf '%s' "$cmd" | grep -q "$want"; then
  echo "Blocked: git user.email is '$email'. Run: git config user.name Askaaarrr && git config user.email $want" >&2
  exit 2
fi
exit 0
