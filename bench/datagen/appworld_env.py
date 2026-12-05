"""AppWorld の環境 (Env の 1 つ)。AppWorld の入った python で動かす。公式の ReAct の手順は appworld_run.py をそのまま借りる。"""
import contextlib, hashlib, importlib.util, json, os

from .solve import REPO

_RUN = os.path.join(REPO, "experiments", "person-yardstick", "appworld_run.py")


def _load_run():
    spec = importlib.util.spec_from_file_location("appworld_run", _RUN)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class AppWorldEnv:
    def __init__(self, prompt_file=None, experiment="datagen", seed=100):
        self.run = _load_run()
        self.experiment, self.seed = experiment, seed
        self.template = open(prompt_file, encoding="utf-8").read() if prompt_file else self.run.SHORT_PROMPT
        self.prompt_sha = hashlib.sha256(self.template.encode()).hexdigest()[:12]
        self._gt = {}

    def gt_calls(self, task_id):
        """お手本の解が呼ぶ API の一覧 (穴の検査用)。取れなければ None。"""
        if task_id not in self._gt:
            try:
                from appworld import AppWorld
                with AppWorld(task_id=task_id, experiment_name=self.experiment + "_gt", random_seed=self.seed, ground_truth_mode="full") as w:
                    self._gt[task_id] = list(w.task.ground_truth.api_calls)
            except Exception:
                self._gt[task_id] = None
        return self._gt[task_id]

    @contextlib.contextmanager
    def open(self, task_id):
        from appworld import AppWorld
        gt = self.gt_calls(task_id)
        with AppWorld(task_id=task_id, experiment_name=self.experiment, random_seed=self.seed, raise_on_extra_parameters=True) as w:
            log = os.path.join(w.output_logs_directory, "api_calls.jsonl")

            def _lines():
                return [json.loads(l) for l in open(log) if l.strip()] if os.path.exists(log) else []
            base = len(_lines())  # 同じ実験名で回し直すと、前の試行の呼び出しが同じログに残る。開いた時点の長さから先だけを今の試行とみなす

            class S:
                messages0 = self.run.text_to_messages(self.run.render(self.template, w.task) + "\n\n")
                execute = staticmethod(w.execute)
                completed = staticmethod(w.task_completed)

                @staticmethod
                def evaluate():
                    ev = w.evaluate().to_dict()  # failures の trace には正解が入る。solve 側で requirement 名だけに絞る
                    ev["passes"] = [p.get("requirement", "") for p in ev.get("passes", [])]
                    ev["failures"] = [f.get("requirement", "") for f in ev.get("failures", [])]
                    ev["pass_count"], ev["num_tests"] = len(ev["passes"]), ev.get("num_tests")
                    return ev

                @staticmethod
                def api_calls():
                    ls = _lines()
                    return ls[base:] if len(ls) >= base else ls

                gt_api_calls = staticmethod(lambda: gt)
            yield S
            w.save_logs()
