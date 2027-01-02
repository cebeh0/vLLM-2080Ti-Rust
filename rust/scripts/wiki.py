#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""The wiki on GitHub, written from docs/rust-port/wiki/ in this repository.

  wiki.py check              checks the pages of the working copy
  wiki.py build DIR          writes the finished pages into DIR
  wiki.py publish            writes the pages of the pushed main into the wiki
  wiki.py push               check.py --push, push HEAD to main, publish: the way to push main
  wiki.py release            prints the text for the release of this version on GitHub

`publish` takes the pages from the commit that is main on GitHub, never from the
working copy, so the wiki always says what the repository says. --dry-run shows
what would change. It stops if somebody has edited the wiki on the web since the
last time; --overwrite drops such edits.

A page is Markdown as GitHub shows it, with two additions:

- Links go to the files of this repository, relative as always. In the wiki they
  become links to its pages, to the files on GitHub, or to the raw images.
- `<!-- include FILE "Heading" -->` stands for that section of another file,
  without its heading. What the documents say already is not written twice.
"""

import argparse
import os
import posixpath
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PAGES = "docs/rust-port/wiki"
REPOSITORY = "cebeh0/vLLM-2080Ti-Rust"
WEB = f"https://github.com/{REPOSITORY}"
RAW = f"https://raw.githubusercontent.com/{REPOSITORY}/main"
# The line in the wiki's commits that names the commit of main they are from.
SOURCE = "Source-Commit"
# Explains the directory, is not a page.
NOT_A_PAGE = "README"
# Parts of every page rather than pages.
FRAME = ("_Sidebar", "_Footer")

INCLUDE = re.compile(r'^<!-- include (\S+) "([^"]+)" -->$')
HEADING = re.compile(r"^(#{1,6}) +(.*?) *#*$")
FENCE = re.compile(r"^ *(```+|~~~+)")
# Code and comments, in which nothing is a link.
VERBATIM = re.compile(r"(<!--.*?-->|``.+?``|`[^`\n]+`)", re.S)
LINK = re.compile(r"(\]\()([^()\s]+)(\))")
ATTRIBUTE = re.compile(r'(\b(href|src|srcset)=")([^"]+)(")')
PRIVATE = {
    "a home directory": re.compile(r"/home/\w+|C:\\\\?Users"),
    "an address of a local network": re.compile(
        r"\b(192\.168|10\.\d+|172\.(1[6-9]|2\d|3[01]))\.\d+\.\d+\b"
    ),
    "a mail address": re.compile(r"[\w.+-]+@[\w-]+\.[a-z]{2,}"),
}


class Failed(Exception):
    """Ends the program with a message."""


def git(*args, at=ROOT, errors="strict"):
    done = subprocess.run(["git", *args], cwd=at, capture_output=True, check=False)
    if done.returncode:
        said = done.stderr.decode("utf-8", "replace").strip()
        raise Failed(f"git {args[0]}: {said}")
    return done.stdout.decode("utf-8", errors)


class Tree:
    """The files of the repository, of the working copy or of a commit."""

    def __init__(self, commit=None):
        self.commit = commit
        if commit:
            listed = git("ls-tree", "-r", "-z", "--name-only", commit)
        else:
            listed = git("ls-files", "-z", "--cached", "--others", "--exclude-standard")
        self.files = {name for name in listed.split("\0") if name}
        if not commit:
            self.files = {name for name in self.files if (ROOT / name).is_file()}
        self.directories = {""}
        for name in self.files:
            while name := posixpath.dirname(name):
                self.directories.add(name)
        self.texts = {}

    def read(self, name):
        if name not in self.texts:
            if self.commit:
                text = git("show", f"{self.commit}:{name}")
            else:
                text = (ROOT / name).read_text(encoding="utf-8")
            self.texts[name] = text.replace("\r\n", "\n")
        return self.texts[name]


def slug(title):
    """The anchor GitHub gives a heading."""
    title = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", title)
    title = re.sub(r"<[^>]+>", "", title).strip().lower()
    return re.sub(r"[^\w\- ]", "", title).replace(" ", "-")


def lines_of(text):
    """Every line, and whether it is outside of code blocks."""
    fence = None
    for line in text.split("\n"):
        mark = FENCE.match(line)
        if fence:
            if mark and mark[1].startswith(fence) and not line.strip(" `~"):
                fence = None
            yield line, False
        elif mark:
            fence = mark[1]
            yield line, False
        else:
            yield line, True


def headings(text):
    """(line, level, title, anchor) of every heading."""
    found, seen = [], {}
    for number, (line, is_text) in enumerate(lines_of(text)):
        if is_text and (mark := HEADING.match(line)):
            anchor = slug(mark[2])
            again = seen.get(anchor, 0)
            seen[anchor] = again + 1
            found.append((number, len(mark[1]), mark[2], f"{anchor}-{again}" if again else anchor))
    return found


def anchors(text):
    named = re.findall(r'<a (?:name|id)="([^"]+)"', text)
    return {anchor for *_, anchor in headings(text)} | set(named)


class Wiki:
    """The pages, and what is wrong with them."""

    def __init__(self, tree):
        self.tree = tree
        self.problems = []
        # (file, anchor) of what a page includes, and where it stands there.
        self.places = {}
        self.pages = {}
        sources = {}
        for name in sorted(tree.files):
            page, kind = posixpath.splitext(posixpath.basename(name))
            if posixpath.dirname(name) == PAGES and kind == ".md" and page != NOT_A_PAGE:
                sources[page] = self.assemble(page, name)
        for page, parts in sources.items():
            whole = "\n".join(text for _, text in parts)
            own = anchors(whole)
            text = "\n".join(self.with_links(page, own, *part) for part in parts)
            self.pages[page] = re.sub(r"\n{3,}", "\n\n", text).strip() + "\n"
        self.check()

    def problem(self, where, what):
        self.problems.append(f"{where}: {what}")

    def assemble(self, page, name):
        """The page in parts (file, text): its own and those it includes."""
        # The license comments of the source are not for the reader.
        text = re.sub(r"\A(\s*<!--(?! include).*?-->)+\s*", "", self.tree.read(name), flags=re.S)
        parts, own, level, under = [], [], 1, None
        for line, is_text in lines_of(text):
            mark = INCLUDE.match(line) if is_text else None
            if not mark:
                if is_text and (heading := HEADING.match(line)):
                    level, under = len(heading[1]), slug(heading[2])
                own.append(line)
                continue
            parts.append((name, "\n".join(own)))
            own = []
            file = posixpath.normpath(posixpath.join(PAGES, mark[1]))
            section = self.section(page, file, mark[2], level, under)
            if section:
                parts.append((file, section))
        parts.append((name, "\n".join(own)))
        return parts

    def section(self, page, file, title, level, under):
        if file not in self.tree.files:
            return self.problem(page, f"includes {file}, which is not there")
        text = self.tree.read(file)
        found = headings(text)
        at = next((i for i, heading in enumerate(found) if heading[2] == title), None)
        if at is None:
            return self.problem(page, f'includes "{title}" of {file}, which has no such heading')
        first, own_level, _, anchor = found[at]
        inner = []
        end = None
        for number, its_level, _, its_anchor in found[at + 1 :]:
            if its_level <= own_level:
                end = number
                break
            inner.append(number)
            self.places.setdefault((file, its_anchor), (page, its_anchor))
        self.places.setdefault((file, anchor), (page, under))
        lines = text.split("\n")
        for number in inner:
            depth = len(lines[number]) - len(lines[number].lstrip("#"))
            lines[number] = "#" * (depth - own_level + level) + lines[number][depth:]
        body = "\n".join(lines[first + 1 : end])
        for named in re.findall(r'<a (?:name|id)="([^"]+)"', body):
            self.places.setdefault((file, named), (page, named))
        return "\n" + body.strip("\n") + "\n"

    def with_links(self, page, own, file, text):
        """The text with every link as the wiki needs it."""

        def outside_code(piece):
            piece = LINK.sub(lambda m: m[1] + self.link(page, own, file, m[2]) + m[3], piece)
            return ATTRIBUTE.sub(
                lambda m: m[1] + self.link(page, own, file, m[3], m[2] != "href") + m[4], piece
            )

        out, block = [], []

        def flush():
            if block:
                pieces = VERBATIM.split("\n".join(block))
                pieces[::2] = map(outside_code, pieces[::2])
                out.append("".join(pieces))
                block.clear()

        for line, is_text in lines_of(text):
            if is_text:
                block.append(line)
            else:
                flush()
                out.append(line)
        flush()
        return "\n".join(out)

    def link(self, page, own, file, target, is_image=False):
        if re.match(r"[a-z]+:", target):
            return target
        path, _, anchor = target.partition("#")
        name = posixpath.normpath(posixpath.join(posixpath.dirname(file), path)) if path else file
        name = "" if name == "." else name
        if name not in self.tree.files and name not in self.tree.directories:
            self.problem(page, f"links to {target} from {file}, which is not there")
            return target
        its_page, kind = posixpath.splitext(posixpath.basename(name))
        in_the_wiki = posixpath.dirname(name) == PAGES and kind == ".md" and its_page != NOT_A_PAGE
        if in_the_wiki:
            if its_page == page and anchor:
                if anchor not in own:
                    self.problem(page, f"links to #{anchor}, which it does not have")
                return f"#{anchor}"
            home = f"{WEB}/wiki" if its_page == "Home" else f"{WEB}/wiki/{its_page}"
            # The anchors of another page are known only when all are done.
            return f"{home}#{anchor}" if anchor else home
        if anchor and kind == ".md" and anchor not in anchors(self.tree.read(name)):
            self.problem(page, f"links to {target} from {file}, which has no such heading")
        if (name, anchor) in self.places:
            its_page, at = self.places[name, anchor]
            if its_page == page and at:
                return f"#{at}"
            return f"{WEB}/wiki/{its_page}" + (f"#{at}" if at else "")
        if is_image:
            return f"{RAW}/{name}"
        view = "blob" if name in self.tree.files else "tree"
        return f"{WEB}/{view}/main/{name}".rstrip("/") + (f"#{anchor}" if anchor else "")

    def check(self):
        for frame in ("Home", *FRAME):
            if frame not in self.pages:
                self.problem(PAGES, f"has no {frame}.md")
        own = {page: anchors(text) for page, text in self.pages.items()}
        for page, text in self.pages.items():
            if page not in FRAME:
                if not re.fullmatch(r"[A-Za-z0-9]+(-[A-Za-z0-9]+)*", page):
                    self.problem(page, "the name is the title: only letters, digits and dashes")
                if any(level == 1 for _, level, *_ in headings(text)):
                    self.problem(page, "has a heading of the first level; the wiki shows the name")
                address = f"{WEB}/wiki" + ("" if page == "Home" else f"/{page}")
                if f"({address})" not in self.pages.get("_Sidebar", ""):
                    self.problem(page, "is not in _Sidebar.md")
            for its_page, anchor in re.findall(rf"{re.escape(WEB)}/wiki/?([\w-]*)#([\w-]+)", text):
                if anchor not in own.get(its_page or "Home", ()):
                    self.problem(page, f"links to {its_page or 'Home'}#{anchor}, which is not there")
            if any(is_text and line.startswith("<!-- include") for line, is_text in lines_of(text)):
                self.problem(page, "has an include that is not understood")
            for what, pattern in PRIVATE.items():
                for found in pattern.finditer(text):
                    self.problem(page, f"names {what}: {found[0]}")

    def write(self, directory):
        for page, text in self.pages.items():
            note = f"<!-- Written by rust/scripts/wiki.py from {PAGES}/{page}.md: edit that file. -->\n"
            (directory / f"{page}.md").write_text(note + text, encoding="utf-8", newline="\n")


def built(tree):
    wiki = Wiki(tree)
    if wiki.problems:
        raise Failed("The pages are not right:\n" + "\n".join(f"  {p}" for p in wiki.problems))
    return wiki


def remote():
    """The name of this repository on GitHub among the remotes."""
    for line in git("remote", "-v").splitlines():
        name, url, kind = line.split()
        if kind == "(push)" and re.search(rf"[/:]{re.escape(REPOSITORY)}(\.git)?$", url):
            return name, url
    raise Failed(f"No remote of this checkout is {WEB}.")


def identity():
    """The author of the wiki's commits: the one of this checkout, never a private address."""
    name, mail = (git("config", f"user.{key}").strip() for key in ("name", "email"))
    if not mail.endswith("@users.noreply.github.com"):
        raise Failed("user.email of this checkout is no address of users.noreply.github.com.")
    return ["-c", f"user.name={name}", "-c", f"user.email={mail}"]


def publish(args):
    name, url = remote()
    author = identity()
    git("fetch", "--quiet", name, "main")
    commit = git("rev-parse", "FETCH_HEAD").strip()
    wiki = built(Tree(commit))
    with tempfile.TemporaryDirectory(prefix="rustport-wiki-", ignore_cleanup_errors=True) as top:
        there = Path(top) / "wiki"
        try:
            git("clone", "--quiet", re.sub(r"(\.git)?$", ".wiki.git", url, count=1), str(there))
        except Failed as why:
            raise Failed(
                f"{why}\nGitHub makes the wiki's repository with its first page: open {WEB}/wiki, "
                "choose 'Create the first page' and save it as it is. Then run this again."
            ) from None
        edits = edits_on_the_web(there)
        if edits and not (args.overwrite or args.dry_run):
            raise Failed(
                "Somebody has edited the wiki on the web. Take it over into "
                f"{PAGES}/, then run this with --overwrite:\n" + "\n".join(edits)
            )
        for old in there.glob("*.md"):
            old.unlink()
        wiki.write(there)
        git("add", "--all", at=there)
        changes = git("diff", "--cached", "--stat", at=there).rstrip()
        if not changes:
            print(f"The wiki is up to date with {commit[:10]}.")
            return
        print(changes)
        if args.dry_run:
            print("".join(f"Edited on the web: {edit}\n" for edit in edits), end="")
            print(f"Not published; this is what {commit[:10]} would change.")
            return
        subject = f"Pages of {commit[:10]}"
        trailers = [f"--trailer={SOURCE}: {commit}", *(f"--trailer={t}" for t in args.trailer)]
        git(*author, "commit", "--quiet", "-m", subject, *trailers, at=there)
        git("push", "--quiet", "origin", "HEAD", at=there)
    print(f"The wiki is at {commit[:10]}: {WEB}/wiki")


def edits_on_the_web(there):
    """The commits since the last one of this program."""
    form = f"%h %an, %as: %s%x00%(trailers:key={SOURCE},valueonly,separator=%x2C)"
    log = [line.split("\0") for line in git("log", f"--format={form}", at=there).splitlines()]
    since = next((i for i, (_, source) in enumerate(log) if source), None)
    if since is None and len(log) == 1 and [p.name for p in there.glob("*.md")] == ["Home.md"]:
        return []  # the first page, which GitHub asks for
    return [line for line, _ in log[:since]]


def push(args):
    if git("status", "--porcelain"):
        raise Failed("There are changes that are not committed.")
    name, _ = remote()
    # Not imported: check.py uses this file.
    done = subprocess.run([sys.executable, Path(__file__).with_name("check.py"), "--push"], check=False)
    if done.returncode:
        raise Failed("Not pushed.")
    git("push", name, "HEAD:main")
    print(f"Pushed {git('rev-parse', '--short=10', 'HEAD').strip()} to main.")
    publish(args)


def release_text(tree):
    """The changelog's section on the version in Cargo.toml, for the page of its release."""
    file = "rust/CHANGELOG.md"
    version = re.search(r'^version = "(.+)"$', tree.read("rust/Cargo.toml"), re.M)[1]
    tag = f"rust-v{version}"
    text = tree.read(file)
    found = [heading for heading in headings(text) if heading[1] <= 2]
    at = next((i for i, heading in enumerate(found) if heading[2] == version), None)
    if at is None:
        raise Failed(f"{file} has no section on version {version}.")
    end = found[at + 1][0] if at + 1 < len(found) else None
    body = "\n".join(text.split("\n")[found[at][0] + 1 : end]).strip()

    def fixed(mark):
        path, _, anchor = mark[2].partition("#")
        if re.match(r"[a-z]+:", mark[2]):
            return mark[0]
        name = posixpath.normpath(posixpath.join(posixpath.dirname(file), path)) if path else file
        if name not in tree.files:
            raise Failed(f"{file} links to {mark[2]}, which is not there.")
        return f"{mark[1]}{WEB}/blob/{tag}/{name}" + (f"#{anchor}" if anchor else "") + mark[3]

    raw = f"https://raw.githubusercontent.com/{REPOSITORY}/$TAG/rust/setup.sh"
    install = (
        "### Install it\n\n```bash\n"
        f"TAG={tag}\ncurl -fsSL {raw} | RUSTPORT_BRANCH=$TAG bash\n```\n\n"
        f"How to change an installation to this version is in the "
        f"[changelog]({WEB}/blob/{tag}/{file})."
    )
    return f"{LINK.sub(fixed, body)}\n\n{install}\n"


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check")
    commands.add_parser("release")
    commands.add_parser("build").add_argument("directory", type=Path)
    for command in ("publish", "push"):
        options = commands.add_parser(command)
        options.add_argument("--overwrite", action="store_true", help="drop edits made on the web")
        options.add_argument("--trailer", action="append", default=[], help="for the wiki's commit")
        options.set_defaults(dry_run=False)
        if command == "publish":
            options.add_argument("--dry-run", action="store_true", help="only show the changes")
    args = parser.parse_args()
    if args.command == "publish":
        publish(args)
    elif args.command == "push":
        push(args)
    elif args.command == "release":
        sys.stdout.buffer.write(release_text(Tree()).encode("utf-8"))
    else:
        wiki = built(Tree())
        if args.command == "build":
            args.directory.mkdir(parents=True, exist_ok=True)
            wiki.write(args.directory)
        print(f"{len(wiki.pages) - len(FRAME)} pages, all links are right.")


if __name__ == "__main__":
    os.environ["GIT_TERMINAL_PROMPT"] = "0"
    try:
        main()
    except Failed as why:
        sys.exit(str(why))
