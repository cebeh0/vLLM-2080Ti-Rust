<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- markdownlint-disable MD013 -->

# Contributing

This is about the Rust port in [`rust/`](../rust/). It is a spare-time project on one machine with two RTX 2080 Ti: answers can take a while, and nearly every change has to be tested on its cards before it is merged.

Everything outside of `rust/`, `docs/rust-port/` and `.github/` belongs to the original. Take changes to it to [weicj/vLLM-2080Ti-Definitive](https://github.com/weicj/vLLM-2080Ti-Definitive); they come here with its next release.

## Something does not work

First look into [Troubleshooting](https://github.com/cebeh0/vLLM-2080Ti-Rust/wiki/Troubleshooting) in the wiki. Then open an [issue](https://github.com/cebeh0/vLLM-2080Ti-Rust/issues/new/choose); the form asks for what is needed. Security problems go another way, see [`SECURITY.md`](SECURITY.md).

Please do not ask weicj or the vLLM project about problems of the port.

## You want to change something

Open an issue before you write code. The port follows the original also where that is odd, so some things that look like a mistake are meant to be so.

1. Branch off `main`. Small commits, messages in English, one that says why.
2. Follow the rules on the [development page](https://github.com/cebeh0/vLLM-2080Ti-Rust/wiki/Development) of the wiki and in [`AGENTS.md`](../AGENTS.md): no number that is not measured, `unsafe` only in `vllm-sys`, origin and license in every file that comes from somewhere else.
3. Run what needs no graphics card, Python 3.10, git and Rust are enough for it:

   ```bash
   python3 rust/scripts/check.py
   ```

   GitHub runs the same for a pull request.
4. If you have the cards, also run the tests from [`rust/README.md`](../rust/README.md#building-and-checking). If not, say so in the pull request, then they run here.

Tools that write code are welcome, the port was written with one. You answer for what you send: understand it, and test it.

## License

The project is under the [Apache License 2.0](../LICENSE). What you contribute is under it, too, as its section 5 says.
