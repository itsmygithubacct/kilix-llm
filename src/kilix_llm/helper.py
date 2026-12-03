"""`kilix-llm helper`: offline answers from the pinned Kilix, Pleb and Plebian-OS READMEs.

The helper is not a language model. It ranks README passages with BM25 and a
small question encoder trained from scratch, declines requests the documents
do not cover, and quotes the passages it found with their pinned line numbers.
It runs on the CPU with the standard library only and needs no download.
Built with Meta Llama 3: see helper/README.md for the generated training
questions and their licences.

The bundle ships in this checkout under helper/<name>/. Its manifest records
the SHA-256 of weights.json, and a bundle whose weights do not match it is
refused. The helper reads nothing from the machine and cannot see local state:
for questions about this machine it gives the documented way to find out.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys

from .paths import REPO_DIR
from .helper_retrieval import RetrievalConversation, RetrievalModel

DEFAULT_MODEL = "llama-3-help-r5b"
BUNDLE_DIR = os.path.join(REPO_DIR, "helper")
MANIFEST_LIMIT = 1024 * 1024
WEIGHTS_LIMIT = 64 * 1024 * 1024


class HelperError(Exception):
    pass


def _read(path: str, limit: int) -> bytes:
    if os.path.islink(path) or not os.path.isfile(path):
        raise HelperError(f"missing bundle file: {path}")
    with open(path, "rb") as handle:
        raw = handle.read(limit + 1)
    if len(raw) > limit:
        raise HelperError(f"bundle file is too large: {path}")
    return raw


def bundle_path(name: str, root: str | None = None) -> str:
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", name):
        raise HelperError("model names are 1-64 lowercase letters, digits, underscores or hyphens")
    return os.path.join(root or BUNDLE_DIR, name)


def load(name: str = DEFAULT_MODEL, root: str | None = None) -> tuple[RetrievalModel, dict]:
    directory = bundle_path(name, root)
    if not os.path.isdir(directory):
        raise HelperError(f"no helper bundle {name!r} in {os.path.dirname(directory)}; "
                          "the bundle ships in the kilix-llm checkout under helper/")
    manifest = json.loads(_read(os.path.join(directory, "manifest.json"), MANIFEST_LIMIT))
    raw = _read(os.path.join(directory, "weights.json"), WEIGHTS_LIMIT)
    if manifest.get("schema") != "kilix.helper.bundle/v1":
        raise HelperError("unknown helper manifest schema")
    if hashlib.sha256(raw).hexdigest() != manifest.get("weights_sha256"):
        raise HelperError("helper weights do not match the manifest's sha256")
    weights = json.loads(raw)
    if weights.get("schema") != "kilix.helper.retrieval/v1":
        raise HelperError("helper weights are not a retrieval bundle")
    return RetrievalModel(weights), manifest


def display(result: dict) -> None:
    print(result["answer"])
    for source in result["sources"]:
        print(f"Source: {source['project']}@{source['revision'][:12]} "
              f"{source['path']}:{source['start']}-{source['end']}")


def topics(model: RetrievalModel, query: str = "") -> None:
    for project, label in model.topics():
        if not query or query.casefold() in (label + " " + project).casefold():
            print(f"{label} ({project})")


def chat(model: RetrievalModel) -> None:
    conversation = RetrievalConversation(model)
    print("Kilix helper: ask about Kilix, Pleb or Plebian-OS. /topics, /sources, /reset, /exit")
    print("Answers come from the pinned READMEs; it cannot see or change this machine.")
    print("Built with Meta Llama 3 (see helper/README.md).")
    try:
        while True:
            question = input("You: ").strip()
            if question == "/exit":
                break
            if question == "/topics" or question.startswith("/topics "):
                topics(model, question[7:].strip())
            elif question == "/reset":
                conversation.reset()
                print("Conversation context cleared.")
            elif question == "/sources":
                refs = conversation.last_sources
                display({"answer": "Sources for the last answer:" if refs else "No current sources.",
                         "sources": refs})
            elif question == "/help":
                print("/topics [filter], /sources, /reset, /exit")
            elif question:
                try:
                    display(conversation.answer(question))
                except ValueError as error:
                    print(f"Please rephrase: {error}")
    except (EOFError, KeyboardInterrupt):
        print()


def cmd_helper(args: argparse.Namespace) -> int:
    try:
        model, manifest = load(args.model, args.bundle_root)
        if args.helper_command == "inspect":
            print(json.dumps(manifest, indent=2))
        elif args.helper_command == "topics":
            topics(model, args.filter)
        elif args.helper_command == "ask":
            result = model.answer(args.question)
            if args.json:
                print(json.dumps(result, ensure_ascii=False))
            else:
                display(result)
        else:
            chat(model)
    except (HelperError, ValueError, OSError, KeyError, TypeError) as error:
        print(f"kilix-llm helper: {error}", file=sys.stderr)
        return 2
    return 0


def add_parser(sub) -> None:
    parser = sub.add_parser(
        "helper",
        help="offline Kilix, Pleb and Plebian-OS answers from the pinned READMEs",
        description=__doc__.split("\n\n", 1)[1],
        formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="helper_command", required=True)
    for name, text in (("ask", "answer one question and exit"),
                       ("chat", "interactive questions with follow-ups"),
                       ("topics", "list the documented topics"),
                       ("inspect", "print the bundle manifest")):
        p = commands.add_parser(name, help=text)
        p.add_argument("--model", default=DEFAULT_MODEL, help=f"bundle name (default: {DEFAULT_MODEL})")
        p.add_argument("--bundle-root", default=None, help="directory holding bundles (default: helper/)")
        if name == "ask":
            p.add_argument("--json", action="store_true", help="print the full result as JSON")
            p.add_argument("question")
        if name == "topics":
            p.add_argument("filter", nargs="?", default="")
        p.set_defaults(func=cmd_helper)
