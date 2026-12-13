#!/usr/bin/env bash
# deploy/prod/hermes.sh apply|restore|ping|show: point the Hermes agent (hermes-agent.service, Docker,
# config ~/Documents/Docker/Hermes/.hermes/config.yaml) at the prod GLM server's context.
#   apply   back up config.yaml (config.yaml.bak-tidelm-<time>), record the glm provider's current
#           context_length, set it to HERMES_GLM_CONTEXT (default: the profile's GLM_MAX_SEQ) and
#           restart hermes-agent
#   ping    one request through Hermes' glm provider (expects OK)
#   restore put back the recorded context_length (TensorFold's, 262144) and restart hermes-agent
# Only custom_providers[name=glm].models["GLM-5.3-Flash"].context_length is touched; base_url
# (http://127.0.0.1:8083/v1), the model id and the API key stay, the server keeps them.
set -euo pipefail
cfg=${HERMES_CONFIG:-$HOME/Documents/Docker/Hermes/.hermes/config.yaml}
state=$HOME/.config/tidelm-prod/hermes-glm-context.prev
model=${HERMES_GLM_MODEL:-GLM-5.3-Flash}
[[ -f $cfg ]] || { echo "hermes: no $cfg"; exit 1; }
edit() { # NEW -> prints the previous value
    python3 - "$cfg" "$model" "$1" <<'PY'
import re, sys
path, model, new = sys.argv[1:4]
s = open(path).read()
m = re.search(r"(?m)^  - name: glm\n(?:    .*\n|      .*\n|        .*\n)*?        context_length: (\d+)\n", s)
if not m or f"model: {model}" not in m.group(0):
    sys.exit("hermes: custom_providers glm / %s context_length not found" % model)
old = m.group(1)
block = m.group(0)
s = s.replace(block, block[: block.rfind("context_length: ")] + f"context_length: {new}\n", 1)
open(path, "w").write(s)
print(old)
PY
}
restart() {
    systemctl --user restart hermes-agent.service
    for i in $(seq 30); do systemctl --user is-active -q hermes-agent.service && docker ps --format '{{.Names}}' | grep -qx hermes-agent && { echo "hermes: restarted"; return 0; }; sleep 2; done
    echo "hermes: NOT active after restart"; return 1
}
case "${1:-}" in
    apply)
        new=${HERMES_GLM_CONTEXT:-$(sed -nE 's/^GLM_MAX_SEQ=([0-9]+).*/\1/p' "$HOME/.config/tidelm-prod/glm53-tidelm.env" | tail -1)}
        [[ $new =~ ^[0-9]+$ ]] || { echo "hermes: no context length"; exit 1; }
        bak="$cfg.bak-tidelm-$(date +%Y%m%d-%H%M%S)"; cp -p "$cfg" "$bak"; echo "hermes: backup $bak"
        old=$(edit "$new"); mkdir -p "$(dirname "$state")"
        [[ -f $state ]] || echo "$old" > "$state"   # keep the first (TensorFold) value across re-applies
        echo "hermes: glm context_length $old -> $new"; restart ;;
    restore)
        prev=$(cat "$state" 2>/dev/null || echo 262144)
        bak="$cfg.bak-tidelm-restore-$(date +%Y%m%d-%H%M%S)"; cp -p "$cfg" "$bak"
        old=$(edit "$prev"); rm -f "$state"
        echo "hermes: glm context_length $old -> $prev"; restart ;;
    ping)   # one Hermes request through the glm provider (the agent's own client, its config)
        out=$(timeout 300 docker exec -u 1000 -e HERMES_HOME=/opt/data hermes-agent /opt/hermes/bin/hermes \
              -z "Reponds seulement: OK" --provider custom:glm -m "$model" --ignore-rules 2>&1 | tail -3)
        echo "hermes ping: $out"; grep -q "OK" <<< "$out" ;;
    show) grep -n -A6 '^  - name: glm$' "$cfg" ;;
    *) echo "usage: $0 apply|restore|ping|show"; exit 2 ;;
esac
