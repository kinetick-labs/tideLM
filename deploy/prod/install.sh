#!/usr/bin/env bash
# deploy/prod/install.sh: put the tideLM prod unit and its profile in place. Starts NOTHING and
# enables nothing: TensorFold stays the prod service until deploy/prod/switch-to-tidelm.sh.
#   deploy/prod/install.sh            unit -> ~/.config/systemd/user/glm53-tidelm.service
#                                     profile -> ~/.config/tidelm-prod/glm53-tidelm.env (kept if present)
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
unitd=$HOME/.config/systemd/user cfgd=$HOME/.config/tidelm-prod
mkdir -p "$unitd" "$cfgd"
install -m 644 "$here/glm53-tidelm.service" "$unitd/glm53-tidelm.service"
if [[ -f "$cfgd/glm53-tidelm.env" ]]; then
    echo "kept $cfgd/glm53-tidelm.env (diff against the example: diff $here/glm53-tidelm.env.example $cfgd/glm53-tidelm.env)"
else
    install -m 644 "$here/glm53-tidelm.env.example" "$cfgd/glm53-tidelm.env"
    echo "wrote $cfgd/glm53-tidelm.env: check TIDELM_PROD_REPO, RUST_BIN and the model paths"
fi
systemctl --user daemon-reload
# shellcheck disable=SC1090
(set -a; source "$cfgd/glm53-tidelm.env"; set +a
 [[ -x "$RUST_BIN" ]] || echo "WARNING: RUST_BIN=$RUST_BIN missing (docs/deploy-prod.md, Build)"
 [[ -x "$TIDELM_PROD_REPO/scripts/tide.sh" ]] || echo "WARNING: TIDELM_PROD_REPO=$TIDELM_PROD_REPO has no scripts/tide.sh"
 grep -q TIDELM_THINKING_BUDGET "$TIDELM_PROD_REPO/scripts/rust-up.sh" 2>/dev/null || echo "WARNING: $TIDELM_PROD_REPO/scripts/rust-up.sh does not forward the thinking budget"
 grep -q TIDELM_ADAPT_ASYNC_TTFT "$TIDELM_PROD_REPO/scripts/rust-up.sh" 2>/dev/null || echo "WARNING: $TIDELM_PROD_REPO/scripts/rust-up.sh does not forward TIDELM_ADAPT_ASYNC_TTFT (PR #14)"
 grep -q GLM_DRAFT_VOCAB_EXL3 "$TIDELM_PROD_REPO/scripts/rust-up.sh" 2>/dev/null || echo "WARNING: $TIDELM_PROD_REPO/scripts/rust-up.sh does not forward GLM_DRAFT_VOCAB_EXL3 (PR #17)"
 grep -q TIDELM_SHARED_PREFIX_KDA "$TIDELM_PROD_REPO/scripts/rust-up.sh" 2>/dev/null || echo "WARNING: $TIDELM_PROD_REPO/scripts/rust-up.sh does not forward TIDELM_SHARED_PREFIX_KDA (PR #19)"
 [[ "${TIDELM_SHARED_PREFIX_KDA:-0}" != 1 || -z "${TIDELM_PREFIX_CACHE_DIR:-}" ]] || mkdir -p "$TIDELM_PREFIX_CACHE_DIR")
echo "installed (not started, not enabled). Switch: $here/switch-to-tidelm.sh"
