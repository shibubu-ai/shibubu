"""画面-2 の反対側: OSWorld (xlang-ai/OSWorld の evaluation_examples/examples/*/*.json) を、
count_guicli.py と同じ決まりで数える。モデルは回さない。課題の文面は写さない。
使い方: python3 count_osworld.py <OSWorld>/evaluation_examples/examples
OSWorld の確かめは「何を取ってくるか (evaluator.result.type)」で決まるので、それで分ける。"""
import json, sys, glob, os, collections

T1_TEXT = {".json", ".txt", ".js", ".csv", ".xcu", ".html", ".py", ".dat", ".bib", ".yml", ".css", ".tex",
           ".code-workspace", ".sqlite", ""}
T1 = {"vm_command_line", "vm_terminal_output", "vm_command_error", "list_directory", "shortcuts_on_desktop",
      "default_video_player", "vm_wallpaper", "vm_screen_size", "find_unpacked_extension_path",
      "find_installed_extension_name", "python_test_suite_result", "content_from_vm_file", "cache_file",
      "googledrive_file", "cloud_file", "vlc_config", "gimp_config_file", "vscode_config", "bookmarks", "history",
      "cookie_data", "profile_name", "enable_safe_browsing", "default_search_engine", "new_startup_page",
      "chrome_font_size", "data_delete_automacally", "enable_do_not_track"}
T2 = {"audio_in_slide", "background_image_in_slide"}
T3 = {"active_url_from_accessTree", "active_tab_html_parse", "active_tab_url_parse", "active_tab_url_and_body_text",
      "active_tab_info", "open_tabs_info", "page_info", "url_dashPart", "url_path_parse", "vlc_playing_info"}
S = {"accessibility_tree", "chrome_appearance_mode_ui"}  # 画面に出ているもの (操作の木) そのものを確かめる
ORDER = {"T1": 0, "T2": 1, "T3": 2, "S": 3, "?": 4}


def one(d):
    t = d.get("type")
    if t == "vm_file":
        p = d.get("path") or ""
        p = p if isinstance(p, str) else (p[0] if p else "")
        return "T1" if os.path.splitext(p)[1].lower() in T1_TEXT else "T2"
    for k, s in (("T1", T1), ("T2", T2), ("T3", T3), ("S", S)):
        if t in s:
            return k
    return "?"


def main(root):
    per_task, per_dom = collections.Counter(), collections.defaultdict(collections.Counter)
    files = sorted(glob.glob(os.path.join(root, "*", "*.json")))
    for f in files:
        e = json.load(open(f))["evaluator"]
        fs = e.get("func"); fs = fs if isinstance(fs, list) else [fs]
        r = e.get("result"); r = r if isinstance(r, list) else ([r] if r else [])
        if "infeasible" in fs:
            k = "できない課題"
        else:
            cs = [one(d) for d in r if isinstance(d, dict)]
            k = max(cs, key=ORDER.get) if cs else "?"
        per_task[k] += 1
        per_dom[os.path.basename(os.path.dirname(f))][k] += 1
    n = len(files)
    print(f"課題 {n} 件")
    print({k: f"{v} ({100 * v / n:.1f}%)" for k, v in per_task.most_common()})
    for d in sorted(per_dom):
        print(f"  {d:20s}", dict(per_dom[d]))


if __name__ == "__main__":
    main(sys.argv[1])
