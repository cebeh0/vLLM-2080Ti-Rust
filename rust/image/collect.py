#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""Packs the contents of the runtime image. build.sh runs it in the reference image.

    collect.py --build BUILD.jsonl --metadata METADATA.json --repo DIR --own DIR --out DIR ROUTE...

BUILD.jsonl is what `cargo build --message-format=json` says about the server,
METADATA.json is `cargo metadata`. The kernels of a route are mounted at
/kernels/ROUTE; every route also gets the cubins of rust/kernels from --own.
Three archives come out, each the same for the same input, so that Docker keeps
the layers that did not change:

libraries.tar  the libraries of libraries.txt, each checked against its
               SHA-256, and the few files a container needs in /etc
kernels.tar    the kernels of the routes; files with the same content are one
               file with several names (hard links)
server.tar     the server, the libraries that its build made, the license texts
               and SHA256SUMS over everything but the kernels, which are in
               KERNELS as one SHA-256 per route
"""

import argparse
import hashlib
import io
import json
import re
import sys
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = "opt/rustport"
SITE_PACKAGES = Path("/usr/local/lib/python3.12/dist-packages")
LICENSE_NAME = re.compile(r"(?i)^(licen[cs]e|copying|notice|unlicense|copyright|eula)")

# Python packages of the reference image that a library of libraries.txt or a
# kernel comes from; Debian packages likewise.
PACKAGES = """
apache_tvm_ffi flashinfer_python humming_kernels nvidia_cublas nvidia_cuda_cupti nvidia_cuda_nvrtc
nvidia_cuda_runtime nvidia_cudnn_cu13 nvidia_cufft nvidia_cufile nvidia_curand nvidia_cusparse
nvidia_cusparselt_cu13 nvidia_nccl_cu13 nvidia_nvjitlink nvidia_nvshmem_cu13 torch triton vllm
""".split()
# The one that keeps its license beside the library and not with its metadata.
LICENSE_BESIDE = {"nvidia_cusparselt_cu13": "nvidia/cusparselt"}
DEBIAN_PACKAGES = """
ca-certificates cuda-cudart-13-0 ibverbs-providers libc6 libgcc-s1 libibverbs1 libnl-3-200
libnl-route-3-200 libstdc++6 zlib1g
""".split()

# Files in /etc: certificates for image URLs, the order of name lookups, and
# what the NVIDIA runtime goes by when it puts the driver's libraries into the
# container and writes the loader's cache.
SYSTEM_FILES = ["etc/debian_version", "etc/nsswitch.conf", "etc/ssl/certs/ca-certificates.crt"]
LD_SO_CONF = b"/opt/rustport/lib\n/usr/lib/x86_64-linux-gnu\n"
# As Ubuntu has them; the loader's path is in every program.
LINKS = {
    "lib": "usr/lib",
    "lib64": "usr/lib64",
    "usr/lib64/ld-linux-x86-64.so.2": "../lib/x86_64-linux-gnu/ld-linux-x86-64.so.2",
}


def sha256(data):
    return hashlib.sha256(data).hexdigest()


class Archive:
    """A tar archive without times and owners. Directories come by themselves."""

    def __init__(self, path):
        self.tar = tarfile.open(path, "w", format=tarfile.GNU_FORMAT)
        self.directories = set()
        self.sums = {}

    def entry(self, name, kind, mode):
        info = tarfile.TarInfo(name)
        info.type, info.mode = kind, mode
        return info

    def directory(self, name, mode=0o755):
        if name in ("", ".") or name in self.directories:
            return
        self.directory(str(Path(name).parent))
        self.directories.add(name)
        self.tar.addfile(self.entry(name, tarfile.DIRTYPE, mode))

    def file(self, name, data, mode=0o644):
        self.directory(str(Path(name).parent))
        info = self.entry(name, tarfile.REGTYPE, mode)
        info.size = len(data)
        self.tar.addfile(info, io.BytesIO(data))
        self.sums[name] = sha256(data)

    def link(self, name, target, kind=tarfile.SYMTYPE):
        self.directory(str(Path(name).parent))
        info = self.entry(name, kind, 0o777 if kind == tarfile.SYMTYPE else 0o644)
        info.linkname = target
        self.tar.addfile(info)


def known_libraries():
    """(SHA-256, path in the reference image, path in this one) of libraries.txt."""
    lines = (HERE / "libraries.txt").read_text().splitlines()
    return [line.split() for line in lines if line and not line.startswith("#")]


def pack_libraries(path):
    archive = Archive(path)
    for name, target in LINKS.items():
        if name == "lib":  # what the links lead to
            archive.directory("usr/lib")
            archive.directory("usr/lib64")
        archive.link(name, target)
    for expected, source, target in known_libraries():
        data = Path(source).read_bytes()
        if sha256(data) != expected:
            sys.exit(f"{source}: SHA-256 {sha256(data)} is not the {expected} of libraries.txt")
        archive.file(target.lstrip("/"), data, 0o755)
    for name in SYSTEM_FILES:
        archive.file(name, Path("/", name).read_bytes())
    archive.file("etc/ld.so.conf", LD_SO_CONF)
    archive.directory("tmp", 0o1777)
    archive.tar.close()
    return archive.sums


def pack_kernels(path, routes, own):
    """Returns the lines of KERNELS: route, files, bytes, SHA-256 of its list of files.
    `own` has the cubins of rust/kernels, which every route gets as own/."""
    archive = Archive(path)
    first = {}  # content -> its first name
    lines = []
    files_all = bytes_all = bytes_kept = 0
    for route in routes:
        top = Path("/kernels", route)
        files = {
            file.relative_to(top): file
            for part in ("humming", "humming-fp16-sums", "triton")
            for file in (top / part).rglob("*")
            if file.is_file()
        }
        files |= {Path("own", file.name): file for file in own}
        if not (top / "triton/kernels.jsonl").is_file() or not (top / "humming/manifest.jsonl").is_file():
            sys.exit(f"the kernels of {route} are not complete: triton/ and humming/ of kernels-aot/build.sh")
        listing = hashlib.sha256()
        size = 0
        with ThreadPoolExecutor(8) as pool:
            for place, data in zip(sorted(files), pool.map(lambda place: files[place].read_bytes(), sorted(files))):
                digest = sha256(data)
                name = f"{ROOT}/kernels/{route}/{place}"
                listing.update(f"{digest}  {place}\n".encode())
                size += len(data)
                if digest in first:
                    archive.link(name, first[digest], tarfile.LNKTYPE)
                else:
                    first[digest] = name
                    archive.file(name, data)
                    bytes_kept += len(data)
        lines.append(f"{route} {len(files)} {size} {listing.hexdigest()}")
        files_all, bytes_all = files_all + len(files), bytes_all + size
    archive.tar.close()
    print(f"kernels: {files_all} files, {bytes_all / 1e6:.0f} MB; stored {len(first)}, {bytes_kept / 1e6:.0f} MB")
    return lines


def build_results(path):
    """The server's path and the libraries of the build script of vllm-sys, with their SHA-256."""
    server, libraries = None, {}
    for line in Path(path).read_text().splitlines():
        message = json.loads(line)
        if message["reason"] == "compiler-artifact" and message["target"]["name"] == "rustport-server":
            server = message["executable"] or server
        if message["reason"] == "build-script-executed" and "vllm-sys" in message["package_id"]:
            env = dict(message["env"])
            for name, value in env.items():
                if name.endswith("_LIBRARY"):
                    libraries[Path(value)] = env[name.removesuffix("_LIBRARY") + "_SHA256"]
            shim = Path(message["out_dir"], "lib/libvllm_shim.so")
            libraries[shim] = sha256(shim.read_bytes())  # linked, not opened by path
    if not server or len(libraries) < 2:
        sys.exit(f"{path} does not name the server and its libraries")
    return Path(server), libraries


def linked_crates(path):
    """The packages from elsewhere whose code is in the server."""
    metadata = json.loads(Path(path).read_text())
    packages = {package["id"]: package for package in metadata["packages"]}
    nodes = {node["id"]: node for node in metadata["resolve"]["nodes"]}
    todo = [key for key, package in packages.items() if package["name"] == "vllm-server"]
    seen = set(todo)
    while todo:
        for dependency in nodes[todo.pop()]["deps"]:
            normal = any(kind["kind"] is None for kind in dependency["dep_kinds"])
            if normal and dependency["pkg"] not in seen:
                seen.add(dependency["pkg"])
                todo.append(dependency["pkg"])
    return sorted((packages[key] for key in seen if packages[key]["source"]), key=lambda p: p["name"])


def licenses(repo, crates):
    """name below licenses/ -> text."""
    found = {}

    def take(group, directory):
        files = [file for file in sorted(directory.rglob("*")) if file.is_file() and LICENSE_NAME.match(file.name)]
        for file in files:
            found[f"{group}/{file.relative_to(directory)}"] = file.read_bytes()
        return bool(files)

    found["LICENSE"] = (repo / "LICENSE").read_bytes()
    for file in sorted((repo / "licenses").iterdir()):
        found[f"repository/{file.name}"] = file.read_bytes()
    without = []
    for name in PACKAGES:
        info = list(SITE_PACKAGES.glob(f"{name}-*.dist-info"))
        if len(info) != 1:
            sys.exit(f"the reference image has {len(info)} packages {name}")
        beside = LICENSE_BESIDE.get(name)
        if not take(f"python/{name}", SITE_PACKAGES / beside if beside else info[0]):
            sys.exit(f"no license text of {name}")
    for name in DEBIAN_PACKAGES:
        found[f"debian/{name}/copyright"] = Path("/usr/share/doc", name, "copyright").read_bytes()
    for file in sorted(Path("/usr/share/common-licenses").iterdir()):
        found[f"debian/common-licenses/{file.name}"] = file.read_bytes()
    listing = []
    for crate in crates:
        name = f"{crate['name']}-{crate['version']}"
        listing.append(f"{name}: {crate['license']}, {crate['repository']}\n")
        directory = Path(crate["manifest_path"]).parent
        if not take(f"rust/{name}", directory):
            without.append(name)
    found["rust/CRATES"] = "".join(listing).encode()
    print(f"licenses: {len(found)} texts; only the name of the license from {', '.join(without) or 'no crate'}")
    return found


NOTICE = """\
rustport-server, the Rust port of vLLM 2080 Ti Definitive Edition
(github.com/weicj/vLLM-2080Ti-Definitive), based on upstream vLLM
(github.com/vllm-project/vllm). Apache-2.0, see LICENSE.

The libraries and compiled kernels are those of the reference image
vllm-2080ti:0.3.5-post8-vllm0.34.0 or were built with its compilers; the
kernels of Muse Glimmer were built with those of v0.3.8 of the same project.
The kernels in the directories own/ are this port's own, under Apache-2.0, too.
The licenses of the libraries are in python/ and debian/, those of the Rust
crates in rust/.
NVIDIA's libraries are under NVIDIA's own terms: this image is for the machine
it was built on and must not be published.
"""


def pack_server(path, args, sums, kernels):
    server, libraries = build_results(args.build)
    archive = Archive(path)
    archive.file(f"{ROOT}/bin/rustport-server", server.read_bytes(), 0o755)
    for library, expected in sorted(libraries.items()):
        data = library.read_bytes()
        if sha256(data) != expected:
            sys.exit(f"{library}: changed since the build")
        archive.file(f"{ROOT}/lib/{library.name}", data, 0o755)
    for name, data in licenses(args.repo, linked_crates(args.metadata)).items():
        archive.file(f"{ROOT}/licenses/{name}", data)
    archive.file(f"{ROOT}/licenses/NOTICE", NOTICE.encode())
    archive.file(f"{ROOT}/KERNELS", "".join(line + "\n" for line in kernels).encode())
    everything = sorted((sums | archive.sums).items())
    archive.file(f"{ROOT}/SHA256SUMS", "".join(f"{s}  /{n}\n" for n, s in everything).encode())
    archive.tar.close()


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--build", required=True)
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--own", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("routes", nargs="+")
    args = parser.parse_args()
    sums = pack_libraries(args.out / "libraries.tar")
    kernels = pack_kernels(args.out / "kernels.tar", args.routes, sorted(args.own.glob("*.cubin")))
    print("\n".join(kernels))
    pack_server(args.out / "server.tar", args, sums, kernels)


if __name__ == "__main__":
    main()
