# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""How rust/setup.sh deals with machines that lack something.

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
main "$@"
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
        text = SETUP.read_text(encoding="utf-8")
        head, last = text.rstrip("\n").rsplit("\n", 1)
        self.assertEqual(last, 'main "$@"')
        (self.at / "setup.sh").write_text(head + PRETENDED, encoding="utf-8", newline="\n")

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


if __name__ == "__main__":
    unittest.main()
