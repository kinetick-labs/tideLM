#!/usr/bin/env bash
# deploy/prod/check.sh [PORT] [MODEL]: /health 200, /v1/models 200 with MODEL, one short chat with a
# non-empty answer, one budget check (reasoning capped at 1025, the answer within max_tokens).
# Exit 0 only if all pass.
set -uo pipefail
port=${1:-8083} model=${2:-GLM-5.3-Flash} u=http://127.0.0.1:${1:-8083}
h=$(curl -s -o /dev/null -w '%{http_code}' -m 5 "$u/health")
m=$(curl -s -o /tmp/tlm-models.json -w '%{http_code}' -m 5 "$u/v1/models")
echo "health $h models $m"
[[ $h == 200 && $m == 200 ]] || exit 1
grep -q "\"$model\"" /tmp/tlm-models.json || { echo "model $model not listed: $(head -c 300 /tmp/tlm-models.json)"; exit 1; }
python3 - "$u" "$model" <<'PY'
import json, sys, urllib.request
u, model = sys.argv[1:3]
def chat(content, max_tokens):
    body = {"model": model, "messages": [{"role": "user", "content": content}], "max_tokens": max_tokens, "temperature": 0}
    r = urllib.request.Request(u + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=300) as f:
        return json.load(f)
d = chat("Dis seulement Bonjour.", 64)
a = (d["choices"][0]["message"].get("content") or "").strip()
print("chat", repr(a[:60]), d.get("usage", {}).get("completion_tokens"))
if not a:
    sys.exit("chat: empty answer")
d = chat("Prove that there are infinitely many primes of the form 4k+3, step by step.", 128)
u_ = d.get("usage", {}); rt = (u_.get("completion_tokens_details") or {}).get("reasoning_tokens"); ct = u_.get("completion_tokens")
a = (d["choices"][0]["message"].get("content") or "").strip()
print("budget rt", rt, "ct", ct, "answer_chars", len(a))
if rt is None or rt > 1025 or ct - rt > 128 or not a:
    sys.exit("budget: reasoning not capped or answer over max_tokens")
PY
