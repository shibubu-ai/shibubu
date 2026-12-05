"""kvserve (C の常駐プロセス) を Python から呼ぶ。計測 12 の自前課題と、共通計測台 (bench/) の両方から使う。"""
import json, os, subprocess, threading

HERE = os.path.dirname(os.path.abspath(__file__))


class KV:
    def __init__(self, model, binary=None, env=None):
        e = dict(os.environ, LLAMA_ALLOW_POS_GAPS="1")
        e.update(env or {})
        self.p = subprocess.Popen([binary or os.path.join(HERE, "kvserve"), model], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE, env=e)
        seen = []
        line = self.p.stderr.readline()
        while line and b"ready" not in line:
            seen.append(line); line = self.p.stderr.readline()
        if not line:
            raise RuntimeError("kvserve did not start (rc %s): %s" % (self.p.wait(), b"".join(seen[-10:]).decode(errors="replace")))
        self.err = []
        threading.Thread(target=lambda: [self.err.append(l) for l in self.p.stderr], daemon=True).start()  # 詰まらないように読み捨てる

    def ask(self, mode, head, docs, tail):
        parts = [head] + list(docs) + [tail]
        buf = [("Q %s\n%d\n" % (mode, len(parts))).encode()]
        for s in parts:
            b = s.encode()
            buf.append(b"%d\n" % len(b)); buf.append(b)
        self.p.stdin.write(b"".join(buf)); self.p.stdin.flush()
        line = self.p.stdout.readline()
        if not line:
            raise RuntimeError("kvserve died: %s" % b"".join(self.err[-20:]).decode(errors="replace"))
        return json.loads(line.decode(errors="replace"))

    def clear(self):
        self.p.stdin.write(b"CLEAR\n"); self.p.stdin.flush(); self.p.stdout.readline()

    def close(self):
        self.p.kill()
