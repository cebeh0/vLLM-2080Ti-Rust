<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive), based on upstream vLLM (github.com/vllm-project/vllm). -->

# The pages of the wiki

These files are the source of the [wiki](https://github.com/cebeh0/vLLM-2080Ti-Rust/wiki). It is easier to read there: a line `<!-- include … -->` stands for a section of another document, which only the wiki shows in its place.

[`rust/scripts/wiki.py`](../../../rust/scripts/wiki.py) checks and publishes them. `main` is pushed with it, so that the wiki always belongs to the newest state of the repository:

```bash
python3 rust/scripts/wiki.py check             # links, headings, nothing private
python3 rust/scripts/wiki.py build /tmp/wiki   # the finished pages, to look at
python3 rust/scripts/wiki.py push              # check.py --push, push HEAD to main, publish the wiki
```

- **What another document says already** is included and not written again, so that a page cannot say something else than the document.
- **The name of a file** is the title of its page: `First-steps.md` is "First steps". A page has no heading of the first level, and it has to be in `_Sidebar.md`.
- **Links** go to files of the repository, as in every document here. The script turns them into those of the wiki.
- **Edits on the web** are not kept. If there are any, `publish` stops and names them.
