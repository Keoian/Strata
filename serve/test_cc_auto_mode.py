"""serve/test_cc_auto_mode.py - /v1/messages as Claude Code's auto mode uses it (mock engine, no GPU).

- "anthropic_thinking": "on_request": a request without "thinking" does not think, even with a config effort default
  (the safety check and session titles send none); "adaptive" / "enabled" / an effort still think.
- Service.cache_keep: the last "cache_control" breakpoint becomes the engine's keep= checkpoint, so the safety check's
  second stage and the next check start from the end of the transcript instead of the last 16K checkpoint.
- tool_use ids are toolu_..., and a thinking block ends with a non-empty signature.

    python -m unittest serve.test_cc_auto_mode -v
"""
from __future__ import annotations

import json
import sys
import unittest
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import CACHE_MARK, ChatTemplate, cache_breakpoints_marked  # noqa: E402
from serve.server import (THINKING_SIGNATURE, ByteTokenizer, MockEngine, Service, StrataEngine,  # noqa: E402
                          anthropic_collect, anthropic_tool_id, serve)

ROOT = Path(__file__).resolve().parents[1]
MSG = [{"role": "user", "content": "hello"}]


def classifier_request(lines: int, instruction: str) -> dict:
    """A safety-check-shaped request: a long system prompt with a breakpoint, then a transcript, one breakpoint per entry."""
    system = [{"type": "text", "text": "You are a security monitor.\n" + "Rule: keep the build small.\n" * 120,
               "cache_control": {"type": "ephemeral"}},
              {"type": "text", "text": "## Session Context\n- user: test"}]
    entries = [{"type": "text", "text": json.dumps({"Bash": f"echo {i}"}) + "\n", "cache_control": {"type": "ephemeral"}}
               for i in range(lines)]
    content = [{"type": "text", "text": "<transcript>\n"}] + entries + [{"type": "text", "text": "</transcript>\n"},
                                                                          {"type": "text", "text": instruction}]
    return {"model": "x", "max_tokens": 64, "system": system, "messages": [{"role": "user", "content": content}]}


class AutoMode(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = ByteTokenizer()
        cls.engine = MockEngine(cls.tok, "<think>\nhm\n</think>\n\n<block>no", max_context=65536)
        cls.svc = Service(cls.engine, cls.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        cls.svc.anthropic_think_unasked = False            # the config's "anthropic_thinking": "on_request"
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def setUp(self):
        self.svc.config_effort = "xhigh"                    # Swift's config default
        self.svc.shared = {}

    def post(self, body):
        req = urllib.request.Request(self.base + "/v1/messages", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.load(r)

    def prompt(self):
        return self.tok.decode(self.engine.last_prompt)

    # ---------------------------------------------------------------- 1. a missing "thinking" is no thinking
    def test_absent_thinking_is_off_despite_the_config_default(self):
        self.post({"model": "x", "max_tokens": 50, "messages": MSG})
        self.assertTrue(self.prompt().rstrip().endswith("</think>"), self.prompt()[-80:])

    def test_adaptive_enabled_and_effort_still_think(self):
        for extra in ({"thinking": {"type": "adaptive"}}, {"thinking": {"type": "enabled", "budget_tokens": 2000}},
                      {"thinking": {"type": "adaptive"}, "output_config": {"effort": "high"}}):
            with self.subTest(extra=extra):
                self.post({"model": "x", "max_tokens": 50, "messages": MSG, **extra})
                self.assertFalse(self.prompt().rstrip().endswith("</think>"), self.prompt()[-80:])

    def test_disabled_is_off(self):
        self.post({"model": "x", "max_tokens": 50, "messages": MSG, "thinking": {"type": "disabled"}})
        self.assertTrue(self.prompt().rstrip().endswith("</think>"))

    def test_the_model_default_mode_is_unchanged(self):
        self.svc.anthropic_think_unasked = True
        try:
            self.post({"model": "x", "max_tokens": 50, "messages": MSG})
            self.assertFalse(self.prompt().rstrip().endswith("</think>"))
        finally:
            self.svc.anthropic_think_unasked = False

    # ---------------------------------------------------------------- 2. the cache breakpoint becomes keep=
    def test_marks_only_blocks_with_cache_control(self):
        req = classifier_request(3, "Answer.")
        marked, n = cache_breakpoints_marked(req)
        self.assertEqual(n, 4)                              # the system block and three transcript entries
        self.assertNotIn(CACHE_MARK, json.dumps(req))       # the request itself is untouched
        self.assertTrue(marked["system"][0]["text"].endswith(CACHE_MARK))
        self.assertFalse(marked["system"][1]["text"].endswith(CACHE_MARK))

    def keep_of(self, req):
        req = self.svc.with_shared(req, "anthropic")
        from serve.frontend import anthropic_to_messages
        messages, tools, kw = anthropic_to_messages(dict(req), self.svc.anthropic_think_unasked)
        ids = self.svc.encode_prompt(messages, tools, kw, store=False)
        return ids, self.svc.cache_keep(req, tools, ids)

    def test_keep_is_the_end_of_the_transcript(self):
        ids, keep = self.keep_of(classifier_request(3, "Err on the side of blocking. Begin with <block>."))
        self.assertIsNotNone(keep)
        self.assertTrue(self.tok.decode(ids[:keep]).endswith('{"Bash": "echo 2"}\n'), self.tok.decode(ids[keep - 30:keep + 30]))
        # the next stage and the next check share the prompt up to that point
        ids2, keep2 = self.keep_of(classifier_request(3, "Review carefully. Use <thinking> before <block>."))
        ids3, keep3 = self.keep_of(classifier_request(4, "Err on the side of blocking. Begin with <block>."))
        self.assertEqual(ids2[:keep], ids[:keep])
        self.assertEqual(ids3[:keep], ids[:keep])
        self.assertEqual(keep2, keep)
        self.assertGreater(keep3, keep)

    def test_no_keep_without_breakpoints_short_prompts_or_at_the_end(self):
        req = classifier_request(3, "x")
        for b in req["system"]:
            b.pop("cache_control", None)
        for b in req["messages"][0]["content"]:
            b.pop("cache_control", None)
        self.assertIsNone(self.keep_of(req)[1])
        self.assertIsNone(self.keep_of({"model": "x", "max_tokens": 5, "messages": [{"role": "user", "content": [
            {"type": "text", "text": "short", "cache_control": {"type": "ephemeral"}}]}]})[1])
        req = classifier_request(3, "")                     # the last breakpoint right before the answer: no keep there
        req["messages"][0]["content"] = req["messages"][0]["content"][:-2]
        ids, keep = self.keep_of(req)
        self.assertLess(keep, len(ids) - 20)                # an earlier breakpoint (the second last entry) instead

    def test_the_engine_gets_keep(self):
        self.assertIn(" keep=4321", StrataEngine.sampling_keys({"_strata_keep": 4321}))
        self.assertNotIn("keep=", StrataEngine.sampling_keys({"_strata_keep": True}))
        self.assertNotIn("keep=", StrataEngine.sampling_keys({}))

    def test_a_client_cannot_send_keep(self):
        seen = []
        real = self.engine.generate

        def spy(ids, max_new, sampling, cancel, embeddings=None):
            seen.append(sampling.get("_strata_keep"))
            return real(ids, max_new, sampling, cancel, embeddings)
        self.engine.generate = spy
        try:
            self.post({"model": "x", "max_tokens": 5, "messages": MSG, "_strata_keep": 3})
            self.post(classifier_request(3, "Begin with <block>."))
        finally:
            self.engine.generate = real
        self.assertIsNone(seen[0])
        self.assertIsInstance(seen[1], int)

    # ---------------------------------------------------------------- 3. ids and signatures
    def test_tool_ids_and_signature(self):
        self.assertEqual(anthropic_tool_id("call_abc"), "toolu_abc")
        self.assertEqual(anthropic_tool_id("toolu_x"), "toolu_x")
        r = self.post({"model": "x", "max_tokens": 50, "messages": MSG, "thinking": {"type": "adaptive"}})
        think = [b for b in r["content"] if b["type"] == "thinking"]
        self.assertTrue(think and think[0]["signature"] == THINKING_SIGNATURE, r["content"])
        self.assertTrue(THINKING_SIGNATURE)

    def test_collect_reads_the_signature_delta(self):
        events = [("message_start", {"message": {"usage": {}}}),
                  ("content_block_start", {"content_block": {"type": "thinking", "thinking": "", "signature": ""}}),
                  ("content_block_delta", {"delta": {"type": "thinking_delta", "thinking": "hm"}}),
                  ("content_block_delta", {"delta": {"type": "signature_delta", "signature": "s"}}),
                  ("content_block_stop", {}),
                  ("message_delta", {"delta": {"stop_reason": "end_turn"}, "usage": {}})]
        self.assertEqual(anthropic_collect(events)["content"], [{"type": "thinking", "thinking": "hm", "signature": "s"}])


if __name__ == "__main__":
    unittest.main()
