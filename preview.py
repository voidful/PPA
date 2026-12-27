"""Compare inputs to the PPA generators offline, before tokenization."""

import argparse
import json
import sys

from pool import POOL, build_messages, format_prompt


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--list", action="store_true", help="show the numbered templates")
    action.add_argument("--ids", nargs="+", type=int, metavar="N",
                        help=f"template numbers in comparison order (1-{len(POOL)})")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--question", help="one question to use for all selected templates")
    source.add_argument("--stdin", action="store_true", help="read the question from standard input")
    parser.add_argument("--json", action="store_true", help="write a JSON array to standard output")
    args = parser.parse_args()
    if args.list:
        if args.stdin or args.question is not None:
            parser.error("--list does not accept a question")
        rows = [{"id": i, "prompt": p} for i, p in enumerate(POOL, 1)]
    else:
        if any(i < 1 or i > len(POOL) for i in args.ids):
            parser.error(f"choose IDs from 1 to {len(POOL)} (see --list)")
        if len(set(args.ids)) != len(args.ids):
            parser.error("choose each ID only once")
        question = args.question
        if args.stdin:
            question = sys.stdin.read()
            if question.endswith("\n"):
                question = question[:-1]
        if not question or not question.strip():
            parser.error("supply a nonempty --question or use --stdin")
        rows = [{"id": i, "messages": build_messages(format_prompt(POOL[i-1], question))}
                for i in args.ids]
    if args.json:
        print(json.dumps(rows, ensure_ascii=False, indent=2))
    else:
        for row in rows:
            print(f"[{row['id']}]")
            if "prompt" in row:
                print(row["prompt"])
            else:
                for message in row["messages"]:
                    print(f"{message['role']}: {message['content']}")
            print()


if __name__ == "__main__":
    main()
