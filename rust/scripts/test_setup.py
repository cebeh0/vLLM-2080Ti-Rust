# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""How rust/setup.sh deals with machines that lack something, and which model
it takes for which answer.

The machines are pretended: a directory with the programs that they have, as
stand-ins that note what they are called with. Nothing is installed. `check.py
scripts` runs this; alone it is `python3 rust/scripts/test_setup.py`.
"""

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from check import bash

SETUP = Path(__file__).resolve().parents[1] / "setup.sh"

# Takes the place of the functions with which setup.sh looks at the machine.
PRETENDED = r"""
PATH=$(cd "$MACHINE/bin" && pwd):$PATH
# For the steps, which are processes of their own: this machine may have a driver.
command() {
    if [[ "$*" == "-v nvidia-smi" ]]; then [[ -e $MACHINE/bin/nvidia-smi ]]; else builtin command "$@"; fi
}
export -f command
has() { [[ -e $MACHINE/bin/$1 || " tar sha256sum awk " == *" $1 "* ]]; }
ubuntu() { printf '%s' "$UBUNTU"; }
cards_on_bus() { printf '%s' "$CARDS"; }
in_docker_group() { [[ -e $MACHINE/member ]]; }
has_runtime_set_up() { [[ -e $MACHINE/runtime ]]; }
docker_is_snap() { [[ -e $MACHINE/snap ]]; }
has_terminal() { [[ -n $ANSWER ]]; }
ask() { if (( yes )); then printf '%s' "$2"; else printf '%s' "$ANSWER"; fi; }
if [[ -n $ONLY_FETCHES ]]; then choose_model() { say "goes on"; exit 0; }; fi
main "$@"
"""

# In its place: what is chosen for --model, --route and the answer, and for
# which of the model directories below $MACHINE.
CHOICE = r"""
yes=0 model=$1 route=$2
ask() { printf '%s' "$ANSWER"; }
choose_model >&2
echo "$model $route $profile"
for directory in "$MACHINE"/models/*; do
    ! goes_with "$list" "$directory" 2>/dev/null || echo "model ${directory##*/}"
    ! goes_with "$draft_list" "$directory" 2>/dev/null || echo "draft ${directory##*/}"
done
"""

# In the place of the stand-in, for the tests of what is fetched.
REAL_GIT = """#!/usr/bin/env bash
PATH=${PATH#*:}
exec git "$@"
"""

PROGRAMS = {
    # Notes the command and what it is given, and gives the machine what it would install.
    "sudo": r"""
text=
[[ $1 != tee && $1 != gpg ]] || text=$(cat)
printf '%s\n' "$*" ${text:+"$text"} >>"$MACHINE/calls"
[[ -z $FAILS || "$*" != *"$FAILS"* ]] || exit 100
give() { cp "$MACHINE/all/$1" "$MACHINE/bin/$1"; }
case "$*" in
    *"apt-get install"*)
        for package; do
            case $package in
                git | curl) give "$package" ;;
                gnupg) give gpg ;;
                ubuntu-drivers-common) give ubuntu-drivers ;;
                docker-ce) give docker && touch "$MACHINE/service" ;;
                nvidia-container-toolkit) give nvidia-ctk ;;
            esac
        done
        ;;
    *"ubuntu-drivers install") [[ -n $NO_DRIVER ]] || give nvidia-smi ;;
    "usermod -aG docker "*) touch "$MACHINE/member" ;;
    "nvidia-ctk runtime configure --runtime=docker") touch "$MACHINE/runtime" ;;
    "systemctl enable --now docker") touch "$MACHINE/service" ;;
esac
""",
    "docker": r"""
[[ $1 != version ]] || { echo 29.10.1; exit; }
[[ -e $MACHINE/service ]] || { echo "Cannot connect to the Docker daemon." >&2; exit 1; }
[[ -e $MACHINE/session ]] || { echo "permission denied while trying to connect" >&2; exit 1; }
if [[ -e $MACHINE/runtime ]]; then echo '{"nvidia":{},"runc":{}}'; else echo '{"runc":{}}'; fi
""",
    "nvidia-smi": r"""
if [[ $1 == topo ]]; then
    printf ' \tGPU0\tGPU1\t\n GPU0\tX\tOK\t\n GPU1\tOK\tX\t\n'
else
    for card in 0 1; do echo "$card, NVIDIA GeForce RTX 2080 Ti, 22528, $VERSION"; done
fi
""",
    # What it fetches is a setup that notes how it is called.
    "git": r"""
printf 'git %s\n' "$1" >>"$MACHINE/calls"
mkdir -p "${@: -1}/rust"
cat >"${@: -1}/rust/setup.sh" <<'EOF'
#!/usr/bin/env bash
{ printf 'setup.sh, regrouped %s:' "$RUSTPORT_REGROUPED"; printf ' <%s>' "$@"; echo; } >>"$MACHINE/calls"
EOF
chmod +x "${@: -1}/rust/setup.sh"
""",
    "sg": r"""printf 'sg %s %s\n' "$1" "$2" >>"$MACHINE/calls"; exec sh -c "$3" """,
    "uname": r"""if [[ $1 == -sm ]]; then echo Linux x86_64; else echo 7.0.0; fi""",
    # Without Docker's source Ubuntu's docker.io still mentions docker-ce.
    "apt-cache": r"""
[[ $1 == policy ]] || exit 0
if [[ -e $MACHINE/sources ]]; then version=5:29.10.1; else version='(none)'; fi
printf '%s:\n  Installed: (none)\n  Candidate: %s\n  Version table:\n' "$2" "$version"
""",
    "curl": "echo a key",
    "gpg": "",
    "nvidia-ctk": "",
    "ubuntu-drivers": "",
}
NEW = {"sudo", "uname", "apt-cache", "curl", "sg"}
WITH_DOCKER = NEW | {"git", "gpg", "nvidia-smi", "docker"}
COMPLETE = WITH_DOCKER | {"nvidia-ctk"}


@unittest.skipIf(hasattr(os, "geteuid") and os.geteuid() == 0, "root needs no sudo")
class Setup(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.at = Path(directory.name)
        for name in ("bin", "all"):
            (self.at / name).mkdir()
        for name, text in PROGRAMS.items():
            path = self.at / "all" / name
            path.write_text(f"#!/usr/bin/env bash\n{text}\n", encoding="utf-8", newline="\n")
            path.chmod(0o755)
        self.write_setup(PRETENDED)

    def write_setup(self, ending):
        text = SETUP.read_text(encoding="utf-8")
        head, last = text.rstrip("\n").rsplit("\n", 1)
        self.assertEqual(last, 'main "$@"')
        (self.at / "setup.sh").write_text(head + ending, encoding="utf-8", newline="\n")

    def machine(self, programs, *states):
        for name in programs:
            shutil.copy(self.at / "all" / name, self.at / "bin" / name)
        for name in states:
            (self.at / name).touch()

    def run_setup(self, *arguments, answer="", **settings):
        """Status, output and the calls that change the machine."""
        calls = self.at / "calls"
        calls.write_text("")
        environment = {
            **os.environ,
            "HOME": self.at.as_posix(),
            "MACHINE": self.at.as_posix(),
            "UBUNTU": "resolute",
            "CARDS": "2",
            "VERSION": "580.196.07",
            "ANSWER": answer,
            "FAILS": "",
            "NO_DRIVER": "",
            "RUSTPORT_REGROUPED": "",
            "ONLY_FETCHES": "",
            **settings,
        }
        done = subprocess.run(
            [bash(), (self.at / "setup.sh").as_posix(), *arguments],
            cwd=self.at,
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=120,
            check=False,
        )
        output = done.stdout.decode("utf-8", "replace")
        return done.returncode, output, calls.read_text(encoding="utf-8").splitlines()

    def test_complete(self):
        self.machine(COMPLETE, "service", "session", "runtime")
        status, output, calls = self.run_setup("--check")
        self.assertEqual((status, calls), (0, []), output)
        self.assertIn("Everything the setup needs is there", output)

    def test_new_machine(self):
        """All of it at once, one question, one reboot."""
        self.machine(NEW)
        for arguments, answer in ((["--check"], "y"), ([], "n"), ([], ""), (["--yes"], "")):
            status, output, calls = self.run_setup(*arguments, answer=answer)
            self.assertEqual((status, calls), (1, []), output)
            for lacking in ("git is", "no NVIDIA driver", "Docker is", "no NVIDIA runtime"):
                self.assertIn(lacking, output)

        shown = output
        # --yes alone is no yes to this, and says what is.
        _, output, calls = self.run_setup("--yes", answer="y")
        self.assertEqual(calls, [])
        self.assertIn("With --install the setup runs them.", output)

        status, output, calls = self.run_setup(answer="y")
        self.assertEqual(status, 1, output)
        self.assertIn("sudo reboot", output)
        install = "env DEBIAN_FRONTEND=noninteractive apt-get install -y --no-remove"
        install += " -o DPkg::Lock::Timeout=600"
        expected = [
            "true",
            "apt-get update",
            f"{install} git ubuntu-drivers-common gnupg",
            "install -m 0755 -d /etc/apt/keyrings",
            "curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc",
            "chmod a+r /etc/apt/keyrings/docker.asc",
            "tee /etc/apt/sources.list.d/docker.sources",
            "Types: deb",
            "URIs: https://download.docker.com/linux/ubuntu",
            "Suites: resolute",
            "Components: stable",
            "Architectures: amd64",
            "Signed-By: /etc/apt/keyrings/docker.asc",
            "apt-get update",
            f"{install} docker-ce docker-ce-cli containerd.io docker-buildx-plugin",
            "systemctl enable --now docker",
            "gpg --batch --yes --dearmor -o"
            " /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg",
            "a key",
            "tee /etc/apt/sources.list.d/nvidia-container-toolkit.list",
            "deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg]"
            " https://nvidia.github.io/libnvidia-container/stable/deb/$(ARCH) /",
            "apt-get update",
            f"{install} nvidia-container-toolkit",
            "nvidia-ctk runtime configure --runtime=docker",
            "systemctl restart docker",
            "env DEBIAN_FRONTEND=noninteractive ubuntu-drivers install",
        ]
        group = [call for call in calls if call.startswith("usermod -aG docker ")]
        self.assertEqual(len(group), 1)
        # The two halves of a pipe note themselves in any order.
        self.assertEqual(sorted(calls), sorted(expected + group))
        self.assertEqual(calls[-1], expected[-1])
        # What it ran is what it had shown.
        for call in calls[1:]:
            if call != "a key":
                self.assertIn(call, shown)

        (self.at / "session").touch()
        status, output, calls = self.run_setup("--check")
        self.assertEqual((status, calls), (0, []), output)

    def test_goes_on_in_the_group(self):
        """Without a new driver no reboot is needed, only the group."""
        self.machine(NEW | {"git", "gpg", "nvidia-smi"}, "sources")
        arguments = ["--install", "--yes", "--home", "it's $HOME"]
        status, output, calls = self.run_setup(*arguments)
        self.assertEqual(status, 0, output)
        self.assertFalse([call for call in calls if "sources.list.d" in call])
        again = "".join(f" <{argument}>" for argument in arguments)
        self.assertEqual(
            calls[-3:], ["git clone", "sg docker -c", f"setup.sh, regrouped 1:{again}"], output
        )
        # Only once: if sg does not help, only a new login does.
        status, output, calls = self.run_setup("--yes", RUSTPORT_REGROUPED="1")
        self.assertEqual((status, calls), (1, []), output)
        self.assertIn("Log in again.", output)

    def test_versions(self):
        """A tag instead of the newest state, on a new and on an old installation."""
        source, there = self.at / "source", self.at / "home" / "vLLM-2080Ti-Rust"
        nobody = ["-c", "user.name=nobody", "-c", "user.email=nobody", "-c", "commit.gpgsign=false"]

        def git(*arguments, at=source):
            done = subprocess.run(
                ["git", *nobody, *arguments], cwd=at, capture_output=True, text=True, check=True
            )
            return done.stdout.strip()

        def commit(text):
            (source / "rust" / "state").write_text(text)
            git("add", ".")
            git("commit", "-q", "-m", text)

        def state():
            return (there / "rust" / "state").read_text()

        (source / "rust").mkdir(parents=True)
        git("init", "-q", "-b", "main")
        commit("first")
        git("tag", "rust-v0.1.0")
        commit("second")
        git("tag", "-a", "-m", "with a text of its own", "rust-v0.2.0")
        commit("newest")

        self.machine(COMPLETE, "service", "session", "runtime")
        (self.at / "bin" / "git").write_text(REAL_GIT, encoding="utf-8", newline="\n")

        def fetches(branch):
            settings = {"RUSTPORT_BRANCH": branch} if branch else {}
            address = source.resolve().as_uri()
            return self.run_setup(
                "--yes", "--home", "home", ONLY_FETCHES="1", RUSTPORT_REPOSITORY=address, **settings
            )[:2]

        status, output = fetches("rust-v0.1.0")
        self.assertEqual((status, state()), (0, "first"), output)
        self.assertIn("goes on", output)
        # The same line again, and the one without a version: what is there stays.
        for branch in ("rust-v0.1.0", None):
            status, output = fetches(branch)
            self.assertEqual((status, state()), (0, "first"), output)

        # Another version is not taken for the one that is there.
        status, output = fetches("rust-v0.2.0")
        self.assertEqual((status, state()), (1, "first"), output)
        self.assertNotIn("goes on", output)
        # What it says then, word for word.
        command = next(line for line in output.splitlines() if line.startswith("  git fetch"))
        for part in command.split("&&"):
            git(*part.split()[1:], at=there)
        status, output = fetches("rust-v0.2.0")
        self.assertEqual((status, state()), (0, "second"), output)

        # The documented way to the newest state, from a version and from main.
        git("pull", "-q", "origin", "main", at=there)
        self.assertEqual(state(), "newest")
        shutil.rmtree(there, onerror=lambda remove, path, _: (os.chmod(path, 0o700), remove(path)))
        fetches(None)
        commit("newer still")
        git("pull", "-q", "origin", "main", at=there)
        self.assertEqual(state(), "newer still")

    def test_only_what_is_lacking(self):
        self.machine(COMPLETE, "service", "runtime")
        _, output, calls = self.run_setup("--install", "--yes")
        self.assertEqual([call.split()[0] for call in calls], ["true", "usermod", "git", "sg", "setup.sh,"], output)

        self.machine([], "session")
        (self.at / "service").unlink()
        _, output, calls = self.run_setup("--check")
        self.assertIn("  sudo systemctl enable --now docker", output)
        self.assertNotIn("nvidia-ctk", output)
        self.assertEqual(calls, [])

        self.machine([], "service")
        (self.at / "runtime").unlink()
        _, output, calls = self.run_setup("--check")
        self.assertIn("  sudo nvidia-ctk runtime configure", output)
        self.assertIn("stops the containers that run now", output)
        self.assertNotIn("apt-get", output)

    def test_old_driver(self):
        self.machine(COMPLETE, "service", "session", "runtime")
        status, output, _ = self.run_setup("--check", VERSION="570.86.10")
        self.assertEqual(status, 1)
        self.assertIn("The driver 570.86.10 is too old", output)
        self.assertIn("ubuntu-drivers install", output)

    def test_failures(self):
        """A step that fails ends the setup, and is not called done."""
        self.machine(NEW)
        status, output, calls = self.run_setup("--install", "--yes", FAILS="docker-ce")
        self.assertEqual(status, 1)
        self.assertIn("FAILED", output)
        self.assertNotIn("sudo reboot\n", output)
        self.assertIn("docker-ce", calls[-1])
        # Also when it is not the last command of its step.
        status, output, calls = self.run_setup("--install", "--yes", FAILS="install -m 0755")
        self.assertEqual((status, calls[-1]), (1, "install -m 0755 -d /etc/apt/keyrings"), output)
        status, output, calls = self.run_setup("--install", "--yes", FAILS="true")
        self.assertEqual((status, calls), (1, ["true"]), output)

    def test_silent_failure_of_the_driver(self):
        self.machine(NEW)
        status, output, calls = self.run_setup("--install", "--yes", NO_DRIVER="1")
        self.assertEqual(status, 1)
        self.assertIn("FAILED", output)
        self.assertNotIn("Installed.", output)
        self.assertIn("ubuntu-drivers install", calls[-1])

    def test_cannot_install(self):
        """Other systems, too few cards and Docker's snap: it says so and offers nothing."""
        self.machine(NEW)
        for settings, said in (
            ({"UBUNTU": ""}, "https://docs.docker.com/engine/install/"),
            ({"CARDS": "1"}, "What the setup can install after that:"),
        ):
            status, output, calls = self.run_setup("--install", "--yes", **settings)
            self.assertEqual((status, calls), (1, []), output)
            self.assertIn(said, output)
            self.assertNotIn("These are the commands", output)
        self.machine(WITH_DOCKER, "service", "session", "snap")
        status, output, calls = self.run_setup("--install", "--yes")
        self.assertEqual((status, calls), (1, []), output)
        self.assertIn("is a snap", output)

    def test_choice(self):
        """Every way to a model leads to its profile, checkpoint and draft model."""
        self.write_setup(CHOICE)
        muse, draft = '"model_type": "muse_glimmer"', '"architectures": ["DFlash2DraftModel"]'
        nvfp4, int4 = ('"quantization_config": {"quant_method": "%s"}' % name
                       for name in ("modelopt", "fractional_q4"))
        for name, config in {
            "qwen4": f'"model_type": "qwen4_moe", {nvfp4}',
            "qwen4-draft": f'{draft}, "hidden_size": 2048',
            "muse": f"{muse}, {nvfp4}",
            "muse-draft": f'{draft}, "hidden_size": 6656, {nvfp4}',
            "museint4": f"{muse}, {int4}",
            "museint4-draft": f'{draft}, "hidden_size": 6656, {int4}',
        }.items():
            (self.at / "models" / name).mkdir(parents=True)
            (self.at / "models" / name / "config.json").write_text("{%s}" % config)
        kv = "2x22G/tp2/dflash2-fp8kv-1x1M-text-image"
        qwen4 = f"qwen4 fp8kv1x qwen4-35b-a3b/nvfp4_w4a16/{kv}"
        muse = f"muse muse muse15-30b/nvfp4_w4a16/{kv}"
        int4 = f"muse museint4 muse15-30b/int4_w4a8/{kv}"
        for model, route, answer, choice in (
            ("", "", "1", qwen4),
            ("", "", "2", muse),
            ("", "", "3", int4),
            ("qwen4", "", "", qwen4),
            ("muse", "", "", muse),
            ("muse", "museint4", "", int4),
            ("", "muse", "", muse),
            ("", "museint4", "", int4),
        ):
            with self.subTest(model=model, route=route, answer=answer):
                status, output, _ = self.run_setup(model, route, answer=answer)
                self.assertEqual(status, 0, output)
                self.assertIn(choice, output.splitlines())
                name = "qwen4" if choice == qwen4 else choice.split()[1]
                fitting = [line for line in output.splitlines() if line.startswith(("model ", "draft "))]
                self.assertEqual(fitting, [f"model {name}", f"draft {name}-draft"])
        for model, route, answer in (("", "", "4"), ("qwen4", "museint4", ""), ("other", "", "")):
            status, output, _ = self.run_setup(model, route, answer=answer)
            self.assertEqual(status, 1, output)


if __name__ == "__main__":
    unittest.main()
