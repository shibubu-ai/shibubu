"""検査用のモデル: AppWorld のお手本の解をそのまま答える (4B の通過率が低くても、公式採点・穴の検査・書き出しの通しを実データで確かめるため)。
**学習には使わない**: 記録の source.test_only=true で、export が既定で落とす。
mode=replay  : 解のコードを 1 歩で出す。
mode=repeat  : 完了宣言を除いた解を 1 歩目、同じ解 (完了宣言つき) を 2 歩目に出す = 書き込みの繰り返しで公式を通れる課題の穴を作る。
"""
import re


def solution_code(task_id, experiment="datagen_oracle", seed=100):
    from appworld import AppWorld
    with AppWorld(task_id=task_id, experiment_name=experiment, random_seed=seed, ground_truth_mode="full") as w:
        return w.task.ground_truth.compiled_solution_code_body


def make_chat(task_id, mode="replay"):
    body = solution_code(task_id)
    no_complete = re.sub(r"^.*complete_task\(.*$", "", body, flags=re.M)
    replies = [body] if mode == "replay" else [no_complete, body]
    it = iter(replies)
    return lambda messages: {"content": "```python\n%s\n```" % next(it), "usage": {"prompt_tokens": 0, "completion_tokens": 0}}
