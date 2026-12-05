"""AppWorld に似た長いエージェントの会話を作る (1 件 40 往復、道具の結果は JSON)。
調整用 (agentlong_dev: メールと予定表) と評価用 (agentlong_test: ファイル、支払い、音楽) で、道具も中身も別にする。
  python3 make_agent_long.py OUT_DIR
"""
import json, random, sys
out = sys.argv[1]
def tools_block(tools):
    return "\n".join(json.dumps({"type": "function", "function": {"name": n, "description": d, "parameters": {"type": "object", "properties": {a: {"type": "string"} for a in args}, "required": list(args)}}}) for n, d, args in tools)
def episode(seed, task, tools, steps):
    r = random.Random(seed)
    s = "<|im_start|>system\nYou are an agent that completes tasks for the user by calling tools.\n\n# Tools\n\n<tools>\n" + tools_block(tools) + "\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags.<|im_end|>\n"
    s += f"<|im_start|>user\n{task}<|im_end|>\n"
    for i in range(steps):
        name, d, args = r.choice(tools)
        a = {k: (str(r.randint(100, 999)) if 'id' in k else r.choice(['alice', 'bob', 'carol', 'dave', 'erin', 'frank']) if 'name' in k or k in ('to', 'person') else r.choice(['2026-12-0%d' % r.randint(1, 9), 'invoice', 'weekly sync', 'rent', 'jazz', 'report.pdf'])) for k in args}
        s += "<|im_start|>assistant\n<think>\n" + r.choice(["I need more information first.", "Next I will check the result.", "That worked, continue with the next item.", "The previous call returned an error, retry with a different argument."]) + "\n</think>\n\n<tool_call>\n" + json.dumps({"name": name, "arguments": a}) + "\n</tool_call><|im_end|>\n"
        res = {"status": r.choice(["ok", "ok", "ok", "error"]), "items": [{"id": r.randint(1000, 9999), "title": r.choice(["Invoice #%d" % r.randint(1, 500), "Team sync", "Dinner", "Song %d" % r.randint(1, 80), "notes.txt", "Payment to %s" % r.choice(["Acme", "Globex", "Initech"])]), "amount": round(r.uniform(5, 900), 2), "date": "2026-11-%02d" % r.randint(1, 30)} for _ in range(r.randint(0, 4))]}
        s += "<|im_start|>user\n<tool_response>\n" + json.dumps(res) + "\n</tool_response><|im_end|>\n"
    s += "<|im_start|>assistant\nAll done. I completed the task.<|im_end|>\n"
    return s
dev_tools = [("search_email", "Search the user's mailbox.", ("query",)), ("read_email", "Read one email by id.", ("email_id",)),
             ("send_email", "Send an email.", ("to", "subject", "body")), ("list_events", "List calendar events on a date.", ("date",)),
             ("create_event", "Create a calendar event.", ("title", "date", "person")), ("delete_event", "Delete an event.", ("event_id",))]
test_tools = [("list_files", "List files in a folder.", ("folder",)), ("read_file", "Read a file.", ("file_id",)),
              ("pay", "Send a payment.", ("to", "amount")), ("list_payments", "List recent payments.", ("date",)),
              ("search_songs", "Search songs.", ("query",)), ("add_to_playlist", "Add a song to a playlist.", ("song_id", "playlist_name"))]
open(f"{out}/agentlong_dev.txt", "w").write(episode(1, "Find every email about an unpaid invoice this month, reply to each sender, and put a reminder on my calendar.", dev_tools, 40))
open(f"{out}/agentlong_test.txt", "w").write(episode(2, "Pay everyone I owe from the shared expenses file, then make a playlist of jazz songs for the trip.", test_tools, 40))
