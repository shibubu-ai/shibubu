"""tau_murasaki_v0: τ²-bench 用の murasaki あり腕 (runner 65)。τ² の方針文 (policy) は触らない。
3 つの外側の層だけを LLMAgent にかぶせる (MCPMark の腕と同じ考え):
 1. 紙めくり: 道具の長い結果は先頭 PAGE 文字だけ返し、続きは next_page(result_id) で読む (全文は agent が持つ)。
 2. 書き込み前の問い直し: 取り消せない書き込み (予約の変更・取り消し等) の前に、同じ予約を 1 回だけ読み直した現在値を見せる。
    見せた後に同じ呼び出しを繰り返せば実行される (対象ごと 1 回だけ)。
 3. 同じ失敗の繰り返し止め: 同じ道具・同じ引数が 2 回失敗したら 3 回目は実行せず別の道を促す。
内部で返した分 (読み直し・繰り返し止め・next_page) は env に行かず、往復には数えない。
"""
import json
from typing import Optional

from tau2.agent.llm_agent import LLMAgent, LLMAgentState
from tau2.data_model.message import AssistantMessage, ToolMessage
from tau2.environment.tool import as_tool
from tau2.utils.llm_utils import generate

PAGE = 1200
WRITE_TOOLS = {
    "cancel_reservation": "reservation_id",
    "update_reservation_flights": "reservation_id",
    "update_reservation_passengers": "reservation_id",
    "update_reservation_baggages": "reservation_id",
}
MAX_INTERNAL = 6


def next_page(result_id: str) -> str:
    """Read the next page of a long tool result that was cut off.

    Args:
        result_id: The id shown in the "[... more pages ...]" note of the cut-off result.
    """
    return ""


class MurasakiAgent(LLMAgent):
    def __init__(self, tools, domain_policy, llm, llm_args=None, **kw):
        super().__init__(tools=tools, domain_policy=domain_policy, llm=llm, llm_args=llm_args, **kw)
        self.env_tools = {t.name: t for t in tools}
        self.tools = list(tools) + [as_tool(next_page)]
        self.full = {}        # result_id -> 全文
        self.cursor = {}      # result_id -> 次の位置
        self.call_key = {}    # call id -> (name, args json)
        self.fails = {}       # key -> 失敗回数
        self.verified = set() # 読み直し済みの対象
        self.stats = dict(paged=0, next_page=0, reread=0, repeat_stop=0)

    # --- 紙めくり
    def _page_text(self, rid, start):
        text = self.full[rid]
        chunk = text[start:start + PAGE]
        end = start + len(chunk)
        self.cursor[rid] = end
        if end < len(text):
            chunk += f"\n[... {len(text) - end} more characters. Call next_page(result_id=\"{rid}\") for the next page ...]"
        return chunk

    def _cut(self, tm: ToolMessage):
        c = tm.content or ""
        key = self.call_key.get(tm.id)
        if key and tm.error:
            self.fails[key] = self.fails.get(key, 0) + 1
        if len(c) > PAGE and not tm.error:
            self.full[tm.id] = c
            self.stats["paged"] += 1
            tm.content = self._page_text(tm.id, 0)
        return tm

    def _internal(self, call, text, state):
        """assistant の呼び出しに対し env へ行かず内部の結果を返して履歴に積む。"""
        state.messages.append(AssistantMessage(role="assistant", tool_calls=[call], content=None))
        state.messages.append(ToolMessage(id=call.id, role="tool", content=text, error=False))

    def _reread(self, name, args):
        rid = args.get(WRITE_TOOLS[name])
        t = self.env_tools.get("get_reservation_details")
        if t is None or rid is None:
            return rid, None
        try:
            r = t(reservation_id=rid)
            return rid, r.model_dump_json() if hasattr(r, "model_dump_json") else str(r)
        except Exception as e:  # noqa
            return rid, f"Error: {e}"

    def generate_next_message(self, message, state):
        from tau2.data_model.message import MultiToolMessage
        if isinstance(message, MultiToolMessage):
            message.tool_messages = [self._cut(m) for m in message.tool_messages]
        elif isinstance(message, ToolMessage):
            message = self._cut(message)
        if isinstance(message, MultiToolMessage):
            state.messages.extend(message.tool_messages)
        else:
            state.messages.append(message)
        for _ in range(MAX_INTERNAL):
            import sys, time
            t0 = time.time()
            am = generate(model=self.llm, tools=self.tools, messages=state.system_messages + state.messages,
                          call_name="agent_response", **self.llm_args)
            print(f"[mv0] gen {time.time()-t0:.0f}s msgs={len(state.messages)} calls={[c.name for c in (am.tool_calls or [])]} "
                  f"text={len(am.content or '')} stats={self.stats}", file=sys.stderr, flush=True)
            calls = am.tool_calls or []
            if len(calls) != 1:
                break
            c = calls[0]
            key = (c.name, json.dumps(c.arguments, sort_keys=True))
            if c.name == "next_page":
                rid = str(c.arguments.get("result_id"))
                self.stats["next_page"] += 1
                if rid in self.full and self.cursor[rid] < len(self.full[rid]):
                    out = self._page_text(rid, self.cursor[rid])
                elif rid in self.full:
                    out = "No more pages."
                else:
                    out = f"Unknown result_id {rid}."
                self._internal(c, out, state)
                continue
            if self.fails.get(key, 0) >= 2:
                self.stats["repeat_stop"] += 1
                self._internal(c, "NOT EXECUTED: this exact call already failed twice. Do not repeat it; "
                                  "choose a different approach or tell the user what blocks you.", state)
                self.fails[key] = -99
                continue
            if c.name in WRITE_TOOLS:
                rid = c.arguments.get(WRITE_TOOLS[c.name])
                if rid is not None and rid not in self.verified:
                    self.verified.add(rid)
                    _, cur = self._reread(c.name, c.arguments)
                    if cur is not None:
                        self.stats["reread"] += 1
                        self._internal(c, "NOT EXECUTED YET. Before changing it, re-check the current state of reservation "
                                          f"{rid}: {cur}\nIf this still matches the user's request and the policy, "
                                          "repeat the same call and it will be executed.", state)
                        continue
            break
        self.call_key.update({cc.id: (cc.name, json.dumps(cc.arguments, sort_keys=True)) for cc in (am.tool_calls or [])})
        state.messages.append(am)
        return am, state


def create_murasaki_agent(tools, domain_policy, **kwargs):
    return MurasakiAgent(tools=tools, domain_policy=domain_policy, llm=kwargs.get("llm"),
                         llm_args=kwargs.get("llm_args"),
                         additional_stop_tool_names=kwargs.get("additional_stop_tool_names", frozenset()))
