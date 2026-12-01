"""Check the staged tree or every commit tree reachable from refs being pushed."""

import subprocess
import sys
from pathlib import PurePosixPath


MAX_BYTES = 20_000_000
BLOCKED_SUFFIXES = {".tif", ".tiff", ".laz", ".las", ".ply", ".pth", ".pt", ".ckpt", ".safetensors"}


def git(*args, input_bytes=None):
    return subprocess.check_output(["git", *args], input=input_bytes)


def check_file(path, size, rejected):
    name = PurePosixPath(path).name.lower()
    if any(name.endswith(suffix) for suffix in BLOCKED_SUFFIXES):
        rejected.add(f"{path}: blocked file extension")
    if size > MAX_BYTES:
        rejected.add(f"{path}: {size:,} bytes (limit {MAX_BYTES:,})")


def check_trees(trees, rejected):
    for tree in sorted(trees):
        listing = git("ls-tree", "-r", "-l", "-z", tree)
        for entry in listing.split(b"\0"):
            if not entry:
                continue
            header, path = entry.split(b"\t", 1)
            _, kind, _, size = header.split()
            if kind == b"blob":
                check_file(path.decode("utf-8", errors="backslashreplace"), int(size), rejected)


def check_push(updates, rejected):
    commit_tips, trees = set(), set()
    for line in updates:
        ref, local_oid, _, _ = line.split()
        if not local_oid.strip("0"):
            continue
        obj = git("rev-parse", f"{local_oid}^{{}}").decode().strip()
        kind = git("cat-file", "-t", obj).strip()
        if kind == b"commit":
            commit_tips.add(obj)
        elif kind == b"tree":
            trees.add(obj)
        elif kind == b"blob":
            check_file(ref, int(git("cat-file", "-s", obj)), rejected)
    if commit_tips:
        payload = ("\n".join(sorted(commit_tips)) + "\n").encode("ascii")
        history = git("rev-list", "--format=%T", "--no-commit-header", "--stdin", input_bytes=payload)
        trees.update(history.decode().splitlines())
    check_trees(trees, rejected)


def main():
    rejected = set()
    try:
        if sys.argv[1:] == ["index"]:
            check_trees({git("write-tree").decode().strip()}, rejected)
        elif sys.argv[1:] == ["push"]:
            check_push(sys.stdin, rejected)
        else:
            raise ValueError("expected index or push")
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f"Git payload check failed: {error}", file=sys.stderr)
        return 1
    for reason in sorted(rejected):
        print(f"Git payload rejected: {reason}", file=sys.stderr)
    return int(bool(rejected))


if __name__ == "__main__":
    raise SystemExit(main())
