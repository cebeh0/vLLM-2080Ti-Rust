#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""Checks the runtime image. Runs on the host and needs Docker; it is no part of a start.

    check.py image IMAGE          what is in the image: every file against SHA256SUMS and
                                  KERNELS, nothing besides, no Python, one program
    check.py container CONTAINER  what the processes of a running container have loaded:
                                  only files of the image, unchanged, and the driver's
"""

import hashlib
import re
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = "opt/rustport"
SERVER = f"{ROOT}/bin/rustport-server"
LOADER = "usr/lib/x86_64-linux-gnu/ld-linux-x86-64.so.2"
# Docker puts these into every container.
OF_DOCKER = {".dockerenv", "etc/hosts", "etc/hostname", "etc/resolv.conf", "etc/mtab", "dev/console"}
DRIVER = re.compile(r"/usr/lib/x86_64-linux-gnu/lib(cuda|nvidia-[a-z-]+)\.so\.([0-9.]+)$")


def docker(*args):
    return subprocess.run(["docker", *args], check=True, capture_output=True, text=True).stdout.strip()


def digest(file):
    return hashlib.file_digest(file, "sha256").hexdigest()


def parse_sums(text):
    return {name.lstrip("/"): value for value, name in (line.split("  ", 1) for line in text.splitlines())}


def program_header_names_a_loader(head):
    """An ELF file that can be started by itself has PT_INTERP."""
    if head[:4] != b"\x7fELF":
        return False
    offset = int.from_bytes(head[32:40], "little")
    size, count = int.from_bytes(head[54:56], "little"), int.from_bytes(head[56:58], "little")
    return any(head[offset + i * size : offset + i * size + 4] == b"\x03\0\0\0" for i in range(count))


def check_image(image):
    container = docker("create", "--network", "none", image)
    files, texts, programs = {}, {}, []
    try:
        export = subprocess.Popen(["docker", "export", container], stdout=subprocess.PIPE)
        with tarfile.open(fileobj=export.stdout, mode="r|") as tar:
            for entry in tar:
                if entry.isreg():
                    file = tar.extractfile(entry)
                    head = file.read(4096)
                    value = hashlib.sha256(head)
                    rest = [head]
                    while block := file.read(1 << 20):
                        value.update(block)
                        if entry.size < 1 << 22:
                            rest.append(block)
                    files[entry.name] = value.hexdigest()
                    if entry.name in (f"{ROOT}/SHA256SUMS", f"{ROOT}/KERNELS"):
                        texts[Path(entry.name).name] = b"".join(rest).decode()
                    if program_header_names_a_loader(head) or head[:2] == b"#!":
                        programs.append(entry.name)
                elif entry.islnk():
                    files[entry.name] = files[entry.linkname]
        if export.wait():
            sys.exit("docker export failed")
    finally:
        docker("rm", container)

    wrong = []
    sums = parse_sums(texts["SHA256SUMS"])
    of_kernels = {name for name in files if name.startswith(f"{ROOT}/kernels/")}
    for name, expected in sums.items():
        if files.get(name) != expected:
            wrong.append(f"{name}: SHA-256 {files.get(name)}, not {expected}")
    for name in files.keys() - sums.keys() - of_kernels - OF_DOCKER - {f"{ROOT}/SHA256SUMS"}:
        wrong.append(f"{name}: not in SHA256SUMS")
    routes = 0
    for line in texts["KERNELS"].splitlines():
        route, count, _, expected = line.split()
        top = f"{ROOT}/kernels/{route}/"
        names = sorted((Path(name[len(top) :]) for name in of_kernels if name.startswith(top)))
        listing = "".join(f"{files[top + str(name)]}  {name}\n" for name in names)
        if len(names) != int(count) or hashlib.sha256(listing.encode()).hexdigest() != expected:
            wrong.append(f"kernels of {route}: not those of KERNELS")
        of_kernels -= {top + str(name) for name in names}
        routes += 1
    wrong += [f"{name}: of no route" for name in sorted(of_kernels)]
    # The license texts of Python packages lie in a directory of that name.
    python = [n for n in files if "python" in n.lower() and not n.startswith(f"{ROOT}/licenses/")]
    wrong += [f"{name}: Python" for name in python]
    # glibc's libc.so.6 can be started, too: it prints its version.
    extra = set(programs) - {SERVER, LOADER, "usr/lib/x86_64-linux-gnu/libc.so.6"}
    wrong += [f"{name}: a program" for name in sorted(extra)]
    print(f"{image}: {len(files)} files, {routes} routes, programs: {', '.join(sorted(programs))}")
    return wrong


def check_container(container):
    pids = docker("top", container, "-eo", "pid,comm").splitlines()[1:]
    servers = [line.split()[0] for line in pids if line.split()[1].startswith("rustport-serv")]
    others = [line for line in pids if not line.split()[1].startswith(("rustport-serv", "docker-init", "tini"))]
    wrong = [f"another process: {line}" for line in others]
    if not servers:
        sys.exit(f"{container}: no rustport-server runs in it")
    checked = {}
    for pid in servers:
        root = Path("/proc", pid, "root")
        sums = parse_sums((root / ROOT / "SHA256SUMS").read_text())
        mounts = {line.split()[4] for line in Path("/proc", pid, "mountinfo").read_text().splitlines()}
        maps = Path("/proc", pid, "maps").read_text().splitlines()
        mapped = {line.split(maxsplit=5)[5] for line in maps if len(line.split(maxsplit=5)) == 6}
        for name in sorted(name for name in mapped if name.startswith("/")):
            if name.startswith(("/dev/", "/memfd:", "/anon_hugepage", "/SYSV")) or name in checked:
                continue
            if name.startswith(f"/{ROOT}/kernels/"):
                checked[name] = "kernel"
            elif name in mounts and DRIVER.match(name):
                checked[name] = "driver"
            elif name[1:] in sums:
                with open(root / name[1:], "rb") as file:
                    same = digest(file) == sums[name[1:]]
                checked[name] = "image"
                if not same:
                    wrong.append(f"{name}: changed")
            else:
                checked[name] = "unknown"
                wrong.append(f"{name}: neither of the image nor of the driver")
    count = {kind: list(checked.values()).count(kind) for kind in ("image", "driver", "kernel", "unknown")}
    driver = sorted(Path(name).name for name, kind in checked.items() if kind == "driver")
    print(f"{container}: {len(servers)} processes, files loaded: {count}; driver: {', '.join(driver)}")
    return wrong


def main():
    checks = {"image": check_image, "container": check_container}
    if len(sys.argv) != 3 or sys.argv[1] not in checks:
        sys.exit(__doc__)
    wrong = checks[sys.argv[1]](sys.argv[2])
    for line in wrong:
        print(f"WRONG {line}")
    sys.exit(1 if wrong else 0)


if __name__ == "__main__":
    main()
