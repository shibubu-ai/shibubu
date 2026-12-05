"""E13 段 3 の腕 B3: 腕 B2 (規則の不足を直した版) に、llama-server の文法 (GBNF) で出力の形を縛る。

返事 = 説明の文 (自由) + ```isa の塊 1 つ。塊の中は、命令 (import / from / call / set / eval / ret / break / continue / pass / for / while / if / elif / else / end)
の行だけが書ける。for / while / if は end で閉じる入れ子を文法が持つ (閉じ忘れ・end の過不足が書けない)。set の変数の次に「=」で始まる式は書けない
(`set x = 5` や `x = 5` の行が書けない)。引数・式の中身は 1 行の自由な文字列 (意味の正しさは縛らない)。
文法は依頼の本体 (rewrite_body) に足す。指示文と会話は変えない。
"""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
import pager_h23_isa2 as B2

GRAMMAR = r'''root ::= prose "```isa\n" prog "```"
prose ::= [^`]*
ws ::= [ \t]*
prog ::= (ws stmt)*
stmt ::= simple | block
line ::= [^\n]+
tgt ::= [A-Za-z_] [A-Za-z0-9_.,\[\]'"]*
api ::= [A-Za-z_] [A-Za-z0-9_]* "." [A-Za-z_] [A-Za-z0-9_]*
expr ::= [^= \t\n] [^\n]*
simple ::= "import " line "\n" | "from " line "\n" | "call " tgt " " api ( " " line )? "\n" | "set " tgt " " expr "\n" | "eval " line "\n" | "ret" ( " " line )? "\n" | "break\n" | "continue\n" | "pass\n"
block ::= "for " line "\n" prog ws "end\n" | "while " line "\n" prog ws "end\n" | "if " line "\n" prog ( ws "elif " line "\n" prog )* ( ws "else\n" prog )? ws "end\n"
'''


class Variant(B2.Variant):
    name = "pager_h23_isa3"
    layer = "言語 (pager_h23 + アセンブリ風、規則を直し、文法で出力の形を縛る)"
    about = "E13 段 3 の腕 B3: 腕 B2 に GBNF の文法を足す (命令の行しか書けない・end の入れ子を文法が持つ・代入は set だけ)"

    def rewrite_body(self, body):
        body = super().rewrite_body(body)
        body["grammar"] = GRAMMAR
        return body
