"""serve/test_cc_keep_list.py - an engine that takes keep=N,M,... gets Anthropic requests' message boundaries as well as
the client's last cache breakpoint (Service.turn_keeps beside Service.cache_keep), with Qwen 4's real tokenizer and
template: its own effort turn comes first, so the end of the client's system prompt needs a point of its own.

    STRATA_QWEN4_TOKENIZER=<the model's tokenizer folder> python -m unittest serve.test_cc_keep_list -v
"""
from __future__ import annotations

import json
import os
import sys
import types
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from serve.frontend import ChatTemplate, anthropic_to_messages  # noqa: E402
from serve.server import Service, StrataEngine  # noqa: E402

TOK = Path(os.environ.get("STRATA_QWEN4_TOKENIZER", "/work/qwen4/q35-data/prep-qwen4/tokenizer"))


def qwen_tok():
    import strata_tokenizer as ST
    vocab = json.loads((TOK / "vocab.json").read_text())
    tokens = [None] * len(vocab)
    for t, i in vocab.items():
        tokens[i] = t
    tc = json.loads((TOK / "tokenizer.json").read_text())
    return ST.Tokenizer(tokens, (TOK / "merges.txt").read_text().split("\n"), json.loads((TOK / "token_type.json").read_text()),
                        tc.get("pre") or "qwen35", tc.get("special_ids") or None)


@unittest.skipUnless((TOK / "vocab.json").exists() and (TOK / "chat_template.jinja").exists(), "no Qwen 4 tokenizer folder")
class KeepList(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = qwen_tok()
        tpl = ChatTemplate(str(TOK / "chat_template.jinja"))
        cls.svc = types.SimpleNamespace(tok=cls.tok, KEEP_MIN=Service.KEEP_MIN, KEEP_TAIL=Service.KEEP_TAIL)
        cls.render = lambda self, m, t, k: tpl.render(m, tools=t, add_generation_prompt=True, **k)

    def ids(self, lines, instruction, history=()):
        system = [{"type": "text", "text": "You are a security monitor.\n" + "Rule: block what is risky.\n" * 400}]
        content = [{"type": "text", "text": "<transcript>\n" + "".join(json.dumps(x) + "\n" for x in lines) + "</transcript>\n"},
                   {"type": "text", "text": instruction}]
        req = {"system": system, "messages": list(history) + [{"role": "user", "content": content}]}
        msgs, tools, kw = anthropic_to_messages(req, False)
        return self.tok.encode(self.render(msgs, tools, kw), parse_special=True)

    def test_the_system_prompt_end(self):
        ids = self.ids([{"Bash": "curl example.com"}], "Begin with <block>.")
        keeps = Service.turn_keeps(self.svc, ids)
        self.assertEqual(len(keeps), 1)                 # one user message: its start is the system prompt's end
        self.assertTrue(self.tok.decode(ids[keeps[0]:]).startswith("<|im_start|>user\n<transcript>"))
        self.assertTrue(self.tok.decode(ids[:keeps[0]]).endswith("Rule: block what is risky.\n<|im_end|>\n"))
        other = self.ids([{"Bash": "rm -rf build"}, {"Bash": "make"}], "Use <thinking>.")   # another session, same checker
        self.assertEqual(other[:keeps[0]], ids[:keeps[0]])

    def test_the_last_user_message(self):
        hist = [{"role": "user", "content": "first question " * 200}, {"role": "assistant", "content": "an answer " * 200}]
        ids = self.ids([{"Bash": "ls"}], "Begin with <block>.", hist)
        keeps = Service.turn_keeps(self.svc, ids)
        self.assertEqual(len(keeps), 2)
        self.assertTrue(self.tok.decode(ids[keeps[0]:]).startswith("<|im_start|>user\nfirst question"))
        self.assertTrue(self.tok.decode(ids[keeps[1]:]).startswith("<|im_start|>user\n<transcript>"))

    def test_short_prompts_and_other_tokenizers(self):
        ids = self.tok.encode("<|im_start|>system\nhi<|im_end|>\n<|im_start|>user\nyo<|im_end|>\n<|im_start|>assistant\n",
                              parse_special=True)
        self.assertEqual(Service.turn_keeps(self.svc, ids), [])
        other = types.SimpleNamespace(tok=types.SimpleNamespace(encode=lambda s, parse_special=False: list(s.encode())),
                                      KEEP_MIN=1024, KEEP_TAIL=8)
        self.assertEqual(Service.turn_keeps(other, list(range(5000))), [])

    def test_close_points_merge(self):
        svc = types.SimpleNamespace(KEEP_TAIL=Service.KEEP_TAIL)
        self.assertEqual(Service.merge_keeps(svc, [21684, 21682]), [21684])      # breakpoint 2 tokens before the boundary
        self.assertEqual(Service.merge_keeps(svc, [30215, 1500, 30171]), [1500, 30171, 30215])   # 44 apart: both stay
        self.assertEqual(Service.merge_keeps(svc, [5000, 2000, 2000]), [2000, 5000])

    def test_keys(self):
        self.assertIn(" keep=1100,30000", StrataEngine.sampling_keys({"_strata_keep": [30000, 1100, 30000]}))
        self.assertIn(" keep=4321", StrataEngine.sampling_keys({"_strata_keep": 4321}))
        self.assertNotIn("keep=", StrataEngine.sampling_keys({"_strata_keep": [True]}))


if __name__ == "__main__":
    unittest.main()
