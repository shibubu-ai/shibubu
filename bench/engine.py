"""計測台が使う llama-server の起動と呼び出し。全試作で同じエンジン・同じ設定を使う。

環境変数:
  BENCH_LLAMA_SERVER  llama-server のパス (既定 ~/w/llama.cpp/build/bin/llama-server)
  BENCH_ENGINE_ARGS   追加の引数 (4090 では "-ngl 99")
  BENCH_THREADS       CPU スレッド数 (既定: 論理コア数)
試作は engine_env = {...} でエンジンだけに環境変数を渡せる (例: 専門家キャッシュの先読み LLAMA_MOE_CACHE_PREFETCH)。
"""
import json, os, shlex, subprocess, time, urllib.request

# サンプリングの設定。既定は温度 0・種 0。--repeat で「何回解いても通る割合 (pass^k)」を測るときだけ run.py が書き換える。
SAMPLING = {"temperature": 0, "seed": 0}

DEFAULT_SERVER = os.path.expanduser("~/w/llama.cpp/build/bin/llama-server")


class Engine:
    def __init__(self, model, port=8190, ctx=16384, extra=(), env=None):
        self.model = model
        self.url = "http://127.0.0.1:%d" % port
        server = os.environ.get("BENCH_LLAMA_SERVER", DEFAULT_SERVER)
        threads = os.environ.get("BENCH_THREADS", str(os.cpu_count()))
        args = [server, "-m", model, "-t", threads, "-c", str(ctx), "--port", str(port), "--parallel", "1",
                "--jinja", "--no-webui"] + list(extra) + shlex.split(os.environ.get("BENCH_ENGINE_ARGS", ""))
        self.args = args
        self.env = dict(os.environ, **(env or {}))
        self._start()

    def _start(self):
        args = self.args
        _log = open(os.environ["BENCH_ENGINE_LOG"], "ab") if os.environ.get("BENCH_ENGINE_LOG") else subprocess.DEVNULL
        self.proc = subprocess.Popen(args, stdout=_log, stderr=_log, start_new_session=True,
                                     env=self.env)
        for _ in range(900):
            try:
                if json.loads(urllib.request.urlopen(self.url + "/health", timeout=1).read()).get("status") == "ok":
                    return
            except Exception:
                pass
            if self.proc.poll() is not None:
                raise RuntimeError("llama-server exited: %s" % " ".join(args))
            time.sleep(0.2)
        raise RuntimeError("llama-server did not start")

    def post(self, path, body, timeout=1800):
        r = urllib.request.Request(self.url + path, data=json.dumps(body).encode(),
                                   headers={"Content-Type": "application/json"})
        return json.loads(urllib.request.urlopen(r, timeout=timeout).read())

    def restart(self):
        """止まったエンジンを捨てて立て直す。SIGTERM が効かないことがあった (文法つきの生成が 10 分進まなかった回) ので SIGKILL まで送る。"""
        for sig in (15, 9):
            try:
                os.killpg(self.proc.pid, sig)
                self.proc.wait(10)
                break
            except Exception:
                pass
        self._start()

    def complete(self, prompt, n_predict=256, grammar=None, **kw):
        """生のプロンプトで生成。timings (prompt_n, predicted_n, prompt_ms, predicted_ms) を返す。"""
        body = {"prompt": prompt, "n_predict": n_predict, "cache_prompt": True, **SAMPLING}
        if grammar:
            body["grammar"] = grammar
        body.update(kw)
        # 1 回の生成の時間の上限 (秒)。文法つきの生成で llama.cpp が進まなくなった回があった (language 2 の 87 問、parallel_multiple_195)。
        # 上限を超えたらエンジンを立て直し、TimeoutError を上げる (計測台はその問題を不正解として数え、error に残す)。
        limit = float(os.environ.get("BENCH_GEN_TIMEOUT", "600"))
        try:
            return self.post("/completion", body, timeout=limit)
        except Exception as ex:
            if "timed out" not in repr(ex):
                raise
            self.restart()
            raise TimeoutError("generation over %gs; engine restarted" % limit)

    def chat(self, messages, tools=None, max_tokens=512, **kw):
        """OpenAI 互換の chat (今のエージェントの普通の使い方)。思考は既定で切る。"""
        body = {"messages": messages, "max_tokens": max_tokens, **SAMPLING,
                "chat_template_kwargs": {"enable_thinking": False}}
        if tools:
            body["tools"] = tools
        body.update(kw)
        return self.post("/v1/chat/completions", body)

    def tokenize(self, text):
        return self.post("/tokenize", {"content": text})["tokens"]

    def apply_template(self, messages, tools=None):
        body = {"messages": messages, "chat_template_kwargs": {"enable_thinking": False}}
        if tools:
            body["tools"] = tools
        return self.post("/apply-template", body)["prompt"]

    def stop(self):
        try:
            os.killpg(self.proc.pid, 15)
            self.proc.wait(10)
        except Exception:
            pass
