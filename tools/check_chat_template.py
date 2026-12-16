#!/usr/bin/env python3
"""Compare `metal-g4 chat-template` (src/server/chat_template.cpp) with the model's chat_template.jinja.

usage: python3 tools/check_chat_template.py [--g4 build/metal-g4] [--template cache/hf/<org>/<repo>/chat_template.jinja]  (default: first in cache/hf)

Renders each case with jinja2 the way HF transformers does (trim_blocks, lstrip_blocks,
add_generation_prompt=True) and compares byte for byte. Cases ending with an assistant message are
continue / prefill requests, which the Jinja template has no mode for; their expectation is the
generation prompt for the earlier messages followed by the stripped assistant text.
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import tempfile

import jinja2
import jinja2.ext
from jinja2.sandbox import ImmutableSandboxedEnvironment

CASES = [
    ("single user", [{"role": "user", "content": "Hi there"}], False),
    ("system + turns", [
        {"role": "system", "content": "  You are Aria, a knight.\n"},
        {"role": "assistant", "content": "*Aria bows.* Greetings, traveller."},
        {"role": "user", "content": "Who are you?  "},
        {"role": "assistant", "content": "I am Aria."},
        {"role": "user", "content": "Tell me more."},
    ], False),
    ("thinking on", [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "2+2?"},
    ], True),
    ("thinking on, no system", [{"role": "user", "content": "2+2?"}], True),
    ("thinking stripped from history", [
        {"role": "user", "content": "Q1"},
        {"role": "assistant", "content": "<|channel>thought\nhmm<channel|>Answer one"},
        {"role": "user", "content": "Q2"},
    ], False),
    ("consecutive assistant messages", [
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": "part one"},
        {"role": "assistant", "content": "part two"},
        {"role": "user", "content": "next"},
    ], False),
    ("mid-chat system message", [
        {"role": "system", "content": "Main prompt"},
        {"role": "user", "content": "a"},
        {"role": "assistant", "content": "b"},
        {"role": "system", "content": "[Author's note: be dramatic]"},
        {"role": "user", "content": "c"},
    ], False),
    ("content parts", [
        {"role": "system", "content": [{"type": "text", "text": " sys A "}, {"type": "text", "text": "sys B"}]},
        {"role": "user", "content": [{"type": "text", "text": " hello "}, {"type": "text", "text": "world"}]},
    ], False),
    ("developer role", [{"role": "developer", "content": "dev rules"}, {"role": "user", "content": "x"}], False),
    ("unicode + newlines", [
        {"role": "user", "content": "Ünïcödé ✨ 日本語\n\nline two\n"},
    ], False),
    ("tool message dropped", [
        {"role": "user", "content": "a"},
        {"role": "tool", "content": "ignored"},
        {"role": "user", "content": "b"},
    ], False),
    # images (OpenAI image_url parts, and transformers-style "image" parts)
    ("image before text", [
        {"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
            {"type": "text", "text": " What is this? "}]},
    ], False),
    ("images between texts, two turns", [
        {"role": "system", "content": "You are Aria."},
        {"role": "user", "content": [
            {"type": "text", "text": "Look:"}, {"type": "image", "url": "data:image/png;base64,AAAA"},
            {"type": "text", "text": "and"}, {"type": "image_url", "image_url": "data:image/jpeg;base64,BBBB"}]},
        {"role": "assistant", "content": "Two pictures."},
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,CCCC"}}]},
    ], False),
    ("image in an array system prompt (dropped)", [
        {"role": "system", "content": [{"type": "text", "text": "sys"},
                                       {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]},
        {"role": "user", "content": "hi"},
    ], True),
    # prefill / continue cases
    ("prefill", [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "Write a story."},
        {"role": "assistant", "content": "Once upon a time "},
    ], False),
    ("prefill, thinking on", [
        {"role": "user", "content": "Write a story."},
        {"role": "assistant", "content": "Once upon"},
    ], True),
]


def render_jinja(tmpl, messages, thinking, gen=True):
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[jinja2.ext.loopcontrols])

    def raise_exception(msg):
        raise jinja2.exceptions.TemplateError(msg)

    env.globals["raise_exception"] = raise_exception
    out = env.from_string(tmpl).render(messages=messages, bos_token="<bos>", add_generation_prompt=gen,
                                       enable_thinking=thinking)
    assert out.startswith("<bos>")
    return out[len("<bos>"):]


def strip_thinking(text):
    out = ""
    for part in text.split("<channel|>"):
        out += part.split("<|channel>")[0] if "<|channel>" in part else part
    return out.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--g4", default="build/metal-g4")
    found = sorted(glob.glob(os.path.join(os.path.dirname(__file__), "..", "cache/hf/*/*/chat_template.jinja")))
    ap.add_argument("--template", default=found[0] if found else None,
                    help="chat_template.jinja of a Gemma 4 checkpoint (default: the first one in cache/hf)")
    a = ap.parse_args()
    tmpl = open(a.template).read()
    bad = 0
    with tempfile.TemporaryDirectory() as d:
        for name, msgs, think in CASES:
            if msgs[-1]["role"] == "assistant":
                want = render_jinja(tmpl, msgs[:-1], think) + strip_thinking(msgs[-1]["content"])
            else:
                want = render_jinja(tmpl, msgs, think)
            path = os.path.join(d, "m.json")
            with open(path, "w") as f:
                json.dump(msgs, f)
            cmd = [a.g4, "chat-template", "--messages", path] + (["--think"] if think else [])
            got = subprocess.run(cmd, capture_output=True, check=True).stdout.decode()
            ok = got == want
            bad += not ok
            print(f"{'ok  ' if ok else 'FAIL'} {name}")
            if not ok:
                print("  want:", repr(want))
                print("  got: ", repr(got))
    print(f"{len(CASES) - bad}/{len(CASES)} match")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
