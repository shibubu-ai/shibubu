"""τ² の CLI に tau_murasaki_v0 を登録して実行する (runner 65)。使い方: run_tau.py tau2 の引数そのまま (--agent tau_murasaki_v0)。"""
import sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from tau2.registry import registry
from murasaki_agent import create_murasaki_agent
registry.register_agent_factory(create_murasaki_agent, "tau_murasaki_v0")
import os, sys
if os.environ.get("MV0_DEBUG"):
    import tau2.utils.llm_utils as _lu
    _orig = _lu.completion
    def _wrap(*a, **k):
        try:
            return _orig(*a, **k)
        except Exception as e:
            ms = k.get("messages") or []
            print(f"[mv0-dbg] FAIL model={k.get('model')} api_base={k.get('api_base')} nmsg={len(ms)} ntools={len(k.get('tools') or [])} "
                  f"last_role={ms[-1].get('role') if ms else None} exc={str(e)[:120]}", file=sys.stderr, flush=True)
            raise
    _lu.completion = _wrap
from tau2.cli import main
main()
