#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""What can be checked of the port without a graphics card.

  check.py                   all parts below
  check.py scripts docs      only these parts
  check.py --push            all parts, and the commits that main does not have yet

  scripts  the shell scripts parse, the Python files compile, and the setup deals
           with machines that lack something (test_setup.py)
  docs     the pages of the wiki, and every link between the port's documents
  origin   a license line in every source file, a note next to generated ones,
           and the version of Cargo.toml in the changelog
  rust     formatting of all crates, clippy for the three that need no CUDA, and
           the unit tests of two of them: those of the launcher need the server

GitHub runs this for every push (.github/workflows/rust-port.yml), and `wiki.py
push` runs it before one. It does not replace the tests with the cards.

`rust` uses the cargo of this machine. Without one, RUSTPORT_CHECK_HOST names a
machine to reach by ssh that has what rust/scripts/cargo-in-reference.sh needs.
It gets a copy of the tracked files in ~/.cache/rustport-check.
"""

import argparse
import os
import posixpath
import re
import shutil
import subprocess
import sys
from pathlib import Path

import wiki
from wiki import ROOT, Failed, git

# Everything of the port. The rest of the repository is the original's.
OURS = ("rust", "docs/rust-port", ".github")
# The original's file in there.
NOT_OURS = (".github/workflows/publish-image.yml",)
CODE = {".rs", ".py", ".sh", ".toml", ".cu", ".cuh", ".cpp", ".h", ".html", ".js", ".css", ".yml"}
# Written by Humming; the README next to them names origin and license.
GENERATED = re.compile(r"(.*/humming[\w-]*)/(?:kernels|shims)/")
# Mail addresses that are nobody's.
PUBLIC_MAIL = re.compile(r".*@(users\.noreply\.github\.com|example\.(com|org))|(noreply|git)@.*")


def ours(tree, *kinds):
    return sorted(
        name
        for name in tree.files
        if name.startswith(tuple(f"{top}/" for top in OURS))
        and name not in NOT_OURS
        and (not kinds or posixpath.splitext(name)[1] in kinds)
    )


def bash():
    """Git's own bash on Windows, where the first one found may be that of WSL."""
    if os.name == "nt":
        ours = Path(git("--exec-path").strip()).parents[2] / "bin" / "bash.exe"
        if ours.is_file():
            return str(ours)
    return "bash"


def scripts(tree):
    problems = []
    each = 'failed=0; for file; do bash -n "$file" || failed=1; done; exit $failed'
    done = subprocess.run(
        [bash(), "-c", each, "check", *ours(tree, ".sh")], cwd=ROOT, capture_output=True, check=False
    )
    if done.returncode:
        problems += done.stderr.decode("utf-8", "replace").strip().splitlines() or ["bash failed"]
    for name in ours(tree, ".py"):
        try:
            compile(tree.read(name), name, "exec", dont_inherit=True)
        except SyntaxError as why:
            problems.append(f"{name}:{why.lineno}: {why.msg}")
    tests = "rust/scripts/test_setup.py"
    done = subprocess.run(
        [sys.executable, "-X", "utf8", tests],
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    if done.returncode:
        print(done.stdout.decode("utf-8", "replace"))
        problems.append(f"{tests}: failed, see above")
    return problems


def docs(tree):
    problems = list(wiki.Wiki(tree).problems)
    for name in ours(tree, ".md"):
        # The pages have headings that they include from other files.
        if posixpath.dirname(name) == wiki.PAGES and name != f"{wiki.PAGES}/{wiki.NOT_A_PAGE}.md":
            continue
        text = "\n".join(line for line, is_text in wiki.lines_of(tree.read(name)) if is_text)
        text = "".join(wiki.VERBATIM.split(text)[::2])
        targets = [found[2] for found in wiki.LINK.finditer(text)]
        targets += [found[3] for found in wiki.ATTRIBUTE.finditer(text)]
        for target in targets:
            if re.match(r"[a-z]+:", target):
                continue
            path, _, anchor = target.partition("#")
            file = name
            if path:
                file = posixpath.normpath(posixpath.join(posixpath.dirname(name), path))
            if file not in tree.files and file not in tree.directories | {"."}:
                problems.append(f"{name}: links to {target}, which is not there")
            elif anchor and file.endswith(".md") and anchor not in wiki.anchors(tree.read(file)):
                problems.append(f"{name}: links to {target}, which has no such heading")
    return problems


def origin(tree):
    problems, generated = [], set()
    for name in ours(tree, *CODE):
        if made := GENERATED.match(name):
            generated.add(made[1])
        elif "SPDX-License-Identifier: Apache-2.0" not in tree.read(name)[:600]:
            problems.append(f"{name}: has no license line")
    for directory in sorted(generated):
        note = f"{directory}/README.md"
        if note not in tree.files or not re.search(r"Humming.*Apache-2\.0", tree.read(note), re.S):
            problems.append(f"{note}: does not name origin and license of the generated files")
    version = re.search(r'^version = "(.+)"$', tree.read("rust/Cargo.toml"), re.M)[1]
    if not re.search(rf"^## {re.escape(version)}$", tree.read("rust/CHANGELOG.md"), re.M):
        problems.append(f"rust/CHANGELOG.md: has no section on version {version}")
    return problems


def rust(_):
    without_cuda = ["--locked", "-p", "vllm-core", "-p", "vllm-text"]
    launcher = ["--locked", "-p", "vllm-launcher", "--lib", "--bins"]
    steps = (
        ["fmt", "--all", "--check"],
        ["clippy", *without_cuda, "--all-targets", "--", "-D", "warnings"],
        ["clippy", *launcher, "--", "-D", "warnings"],
        ["test", *without_cuda, "--lib"],
    )
    host = os.environ.get("RUSTPORT_CHECK_HOST")
    if shutil.which("cargo"):
        runs = [(step, ["cargo", *step]) for step in steps]
    elif host:
        copy_to(host)
        there = "cd ~/.cache/rustport-check/rust && RUSTPORT_GPUS=none scripts/cargo-in-reference.sh"
        runs = [(step, ["ssh", "-n", host, f"{there} {' '.join(step)}"]) for step in steps]
    else:
        return ["no cargo here, and RUSTPORT_CHECK_HOST names no machine that has it"]
    problems = []
    for step, command in runs:
        done = subprocess.run(
            command, cwd=ROOT / "rust", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False
        )
        if done.returncode:
            print(done.stdout.decode("utf-8", "replace"))
            problems.append(f"cargo {' '.join(step)}: failed, see above")
    return problems


def copy_to(host):
    """The tracked files as they are here, committed or not."""
    commit = git("stash", "create").strip() or "HEAD"
    files = subprocess.run(
        ["git", "archive", commit, "rust", "profiles"], cwd=ROOT, capture_output=True, check=True
    )
    # What was compiled stays; -m makes cargo look at every file again.
    unpack = (
        "set -e; there=~/.cache/rustport-check; mkdir -p $there/rust; cd $there; "
        "find . -mindepth 1 -maxdepth 1 ! -name rust -exec rm -rf {} +; "
        "find rust -mindepth 1 -maxdepth 1 ! -name target -exec rm -rf {} +; tar -xmf -"
    )
    done = subprocess.run(["ssh", host, unpack], input=files.stdout, check=False)
    if done.returncode:
        raise Failed(f"The files could not be copied to {host}.")


def commits(_):
    """Nothing private in what main gets: neither the author's address nor a machine's details."""
    problems = []
    name, _ = wiki.remote()
    wiki.identity()
    git("fetch", "--quiet", name, "main")
    new = f"{git('rev-parse', 'FETCH_HEAD').strip()}..HEAD"
    if git("rev-list", "--count", f"HEAD..{new.split('.')[0]}").strip() != "0":
        problems.append("main has commits that are not here: merge them first, never force a push")
    # The address of all other repositories, which this checkout must not use.
    done = subprocess.run(["git", "config", "--global", "user.email"], capture_output=True, check=False)
    mail = done.stdout.decode().strip().lower()
    if mail and not PUBLIC_MAIL.fullmatch(mail):
        for commit in git("rev-list", new).split():
            # Git may cut the heading of a hunk inside a character. The address is found all the same.
            whole = git(
                "show", "--format=raw", "--patch", "--no-ext-diff", "--text", commit, errors="replace"
            )
            if mail in whole.lower():
                problems.append(f"{commit[:10]}: holds the mail address of the global git settings")
    where = ""
    log = git("log", "--patch", "--no-ext-diff", "--format=commit %h", new, "--", *OURS)
    for line in log.split("\n"):
        if line.startswith("commit "):
            where = line[7:]
        elif line.startswith("+") and not line.startswith("+++"):
            for what, pattern in wiki.PRIVATE.items():
                # Without the diff's own "+", which would make an address of a decorator.
                for found in pattern.finditer(line[1:]):
                    if not PUBLIC_MAIL.fullmatch(found[0]):
                        problems.append(f"{where}: names {what}: {found[0]}")
    return problems


PARTS = {"scripts": scripts, "docs": docs, "origin": origin, "rust": rust}


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("part", nargs="*", help=", ".join(PARTS))
    parser.add_argument("--push", action="store_true", help="also check the new commits")
    args = parser.parse_args()
    if unknown := set(args.part) - set(PARTS):
        parser.error(f"no such part: {', '.join(sorted(unknown))}")
    chosen = [(name, run) for name, run in PARTS.items() if name in (args.part or PARTS)]
    if args.push:
        chosen.insert(0, ("commits", commits))
    tree = wiki.Tree()
    failed = False
    for name, run in chosen:
        problems = run(tree)
        print(f"{name}: " + ("ok" if not problems else f"{len(problems)} problems"), flush=True)
        for problem in problems:
            print(f"  {problem}")
        failed = failed or bool(problems)
    return int(failed)


if __name__ == "__main__":
    os.environ["GIT_TERMINAL_PROMPT"] = "0"
    try:
        sys.exit(main())
    except Failed as why:
        sys.exit(str(why))
