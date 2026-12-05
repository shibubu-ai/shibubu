"""残った腕を重ねる (SPEC P19 の次の段)。部品の試作を同じエンジンで作り、会話の書き換えとコードの書き換えを順に通す。

部品は parts に名前で並べる。会話もコードも parts の順に通す (コードは apifilter → endtype → pager の順なら、
endtype が complete_task を直した後に、pager の前置きが頭に付く)。
"""
import importlib, os, sys
sys.path.insert(0, os.path.dirname(__file__))
from shape import Variant as Shape


class Stack(Shape):
    parts = []

    def __init__(self, engine):
        super().__init__(engine)
        self._parts = [importlib.import_module(n).Variant(engine) for n in self.parts]

    def rewrite_messages(self, messages):
        for p in self._parts:
            messages = p.rewrite_messages(messages)
        return messages

    def rewrite_code(self, code):
        for p in self._parts:
            code = p.rewrite_code(code)
        return code
