# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""Draws the graphics of .github/README.md, for light and dark pages, wide and narrow.

    python .github/assets/make.py

GitHub picks the light or the dark one when a page is loaded, and keeps it if
the reader changes the theme afterwards. So each has the page's color as its own
ground: it does not show on the page it is made for, and can be read on the other.

A new model gets a line in MODELS, a new measurement its numbers in SPEED and
AROUND. Everything here is drawn by this file; it needs nothing but Python.
"""
from pathlib import Path

HERE = Path(__file__).resolve().parent
FONT = "system-ui, -apple-system, 'Segoe UI', 'Noto Sans', Helvetica, Arial, sans-serif"

# What the numbers of SPEED are, for whoever sees the picture alone.
BENCHMARK = "Benchmark text: nearly every draft is right"

# 1 x 1M profiles, FP8 KV, `fast` with DFlash2 and 7 draft tokens, 2 x 260 W,
# the port with its new kernels: docs/rust-port/FINDINGS-KERNELS.md, section
# 10.1, INT4 weights FINDINGS-MUSE-INT4.md, section 15. Port, then original.
SPEED = [
    # prompt, remark, decode, prefill
    ("Qwen4-35B-A3B, NVFP4 weights", [
        ("4K prompt", "answers 1.25 × as fast", (529.2, 423.3), (6273, 6182)),
        ("32K prompt", "answers 1.24 × as fast", (511.6, 411.9), (5671, 5640)),
    ]),
    ("Muse Glimmer 1.5 30B, NVFP4 weights", [
        ("4K prompt", "answers 1.26 × as fast", (320.9, 254.7), (1595, 1602)),
        ("32K prompt", "answers 1.26 × as fast", (331.8, 262.7), (1491, 1497)),
    ]),
    ("Muse Glimmer 1.5 30B, INT4 weights", [
        ("4K prompt", "answers 1.20 × as fast", (319.3, 266.9), (3795, 3771)),
        ("32K prompt", "answers 1.20 × as fast", (322.4, 269.7), (3265, 3253)),
    ]),
]
# Qwen4 in `fast`. First token and CPU time are from the measurement of SPEED,
# start and RAM (with the table of n-grams on disk) from FINDINGS-PHASE6.md,
# section 24.5: the kernels change neither.
AROUND = [
    ("Start", "warm page cache", 20, 80, "s"),
    ("First token", "prompt of 128 tokens", 35, 93, "ms"),
    ("CPU time per token", "128 tokens in, 2 048 out", 0.4, 6.9, "ms"),
    ("RAM", "all processes", 3.6, 9.2, "GiB"),
]
# What a model goes through, and how far each one is: the number of finished
# stations, then the numbers of those being worked on.
STATIONS = ["Record", "Text", "Match", "Full speed", "Images", "Measure", "Release"]
MODELS = [
    ("Qwen4-35B-A3B", "NVFP4 and INT4, up to 1M tokens", "Ready to use", 7, ()),
    ("Muse Glimmer 1.5 30B", "NVFP4 and INT4, up to 1M tokens", "Ready to use", 7, ()),
    ("The next model", "when it comes out", "Planned", 0, ()),
]

# `surface` is the page in GitHub's themes "Light default" and "Dark default".
THEMES = {
    "light": dict(surface="#ffffff", ink="#1f1a17", ink2="#6b625c", axis="#c9c0b9",
                  port="#c9501a", other="#8d8580", wash="#faf1ec", on="#ffffff"),
    "dark": dict(surface="#0d1117", ink="#ece7e3", ink2="#a39b95", axis="#474d55",
                 port="#e8693a", other="#77716d", wash="#1f1714", on="#ffffff"),
}


class Drawing:
    MARGIN = 14

    def __init__(self, width, height, title, colors):
        self.size, self.title, self.c, self.parts = (width, height), title, colors, []

    def add(self, part):
        self.parts.append(part)

    def text(self, x, y, words, size=15, color="ink", weight=400, anchor="start"):
        self.add(f'<text x="{x:g}" y="{y:g}" font-size="{size}" font-weight="{weight}" '
                 f'text-anchor="{anchor}" fill="{self.c.get(color, color)}">{words}</text>')

    def box(self, x, y, w, h, fill="none", stroke=None, r=10, width=1.5):
        line = f' stroke="{self.c[stroke]}" stroke-width="{width}"' if stroke else ""
        self.add(f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" rx="{r}" '
                 f'fill="{self.c.get(fill, fill)}"{line}/>')

    def line(self, x1, y1, x2, y2, color="axis", width=1):
        self.add(f'<path d="M{x1:g} {y1:g}L{x2:g} {y2:g}" stroke="{self.c[color]}" stroke-width="{width}"/>')

    def bar(self, x, y, w, h, color):
        """From its base line at `x`, round at the end that shows the value."""
        r = min(4, w / 2)
        self.add(f'<path d="M{x:g} {y:g}h{w - r:.1f}q{r:g} 0 {r:g} {r:g}v{h - 2 * r:g}q0 {r:g} -{r:g} {r:g}'
                 f'h-{w - r:.1f}z" fill="{self.c[color]}"/>')

    def legend(self, x, y):
        for color, words in (("port", "Rust port"), ("other", "Original")):
            self.box(x, y - 11, 12, 12, color, r=3)
            self.text(x + 19, y, words, 14, "ink2")
            x += 105

    def save(self, name, style=""):
        w, h = self.size
        view = f"0 0 {w} {h}"
        ground = ""
        if "surface" in self.c:
            view = f"-{self.MARGIN} -{self.MARGIN} {w + 2 * self.MARGIN} {h + 2 * self.MARGIN}"
            ground = (f'<rect x="-{self.MARGIN}" y="-{self.MARGIN}" width="{w + 2 * self.MARGIN}" '
                      f'height="{h + 2 * self.MARGIN}" rx="12" fill="{self.c["surface"]}"/>\n')
        style = f"<style>{style}</style>" if style else ""
        (HERE / name).write_text(
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{view}" role="img" '
            f'aria-label="{self.title}" font-family="{FONT}">\n'
            f"<!-- SPDX-License-Identifier: Apache-2.0. Drawn by make.py -->\n{style}\n{ground}"
            + "\n".join(self.parts) + "\n</svg>\n", encoding="utf-8", newline="\n")


GLYPHS = {
    "v": "..... ..... #...# #...# #...# .#.#. ..#..",
    "L": "#.... #.... #.... #.... #.... #.... #####",
    "M": "#...# ##.## #.#.# #.#.# #...# #...# #...#",
    "2": ".###. #...# ....# ...#. ..#.. .#... #####",
    "0": ".###. #...# #...# #...# #...# #...# .###.",
    "8": ".###. #...# #...# .###. #...# #...# .###.",
    "T": "##### ..#.. ..#.. ..#.. ..#.. ..#.. ..#..",
    "i": "# . # # # # #",
    "R": "####. #...# #...# ####. #.#.. #..#. #...#",
    "U": "#...# #...# #...# #...# #...# #...# .###.",
    "S": ".#### #.... #.... .###. ....# ....# ####.",
    " ": ".. .. .. .. .. .. ..",
}


def cells(words, column, row):
    """The lit cells of `words`, five by seven each."""
    for letter in words:
        rows = GLYPHS[letter].split()
        for y, line in enumerate(rows):
            yield from ((column + x, row + y) for x, on in enumerate(line) if on == "#")
        column += len(rows[0]) + 1


def hero():
    """The name in the cells of a memory chip. One for both pages: it has its own ground."""
    pitch, columns, rows = 12, 73, 20
    c = dict(ground="#17110e", cell="#241b16", ink="#f6ede7", ink2="#c9b8ad")
    d = Drawing(columns * pitch + 4, rows * pitch + 4, "vLLM 2080 Ti Rust", c)
    w, h = d.size
    d.add(f'<defs><pattern id="cells" x="3" y="3" width="{pitch}" height="{pitch}" patternUnits="userSpaceOnUse">'
          f'<rect width="10" height="10" rx="2" fill="{c["cell"]}"/></pattern></defs>')
    d.box(0, 0, w, h, "ground", r=12)
    d.add(f'<rect x="3" y="3" width="{columns * pitch - 2}" height="{rows * pitch - 2}" fill="url(#cells)"/>')

    def cell(x, y, color, more=""):
        return f'<rect x="{3 + x * pitch}" y="{3 + y * pitch}" width="10" height="10" rx="2" fill="{color}"{more}/>'

    name = list(cells("vLLM 2080 Ti", 3, 2))
    rust = list(cells("RUST", 3, 11))
    # Room for the words, on whole cells
    d.add(f'<rect x="{29 * pitch + 1}" y="{11 * pitch + 1}" width="{41 * pitch}" height="{7 * pitch}" fill="{c["ground"]}"/>')
    # Neither there nor between the letters
    taken = {(x, y) for x in range(2, 70) for y in (*range(2, 9), *range(11, 18))}
    # A few cells at work: a fixed sequence, so that the file stays the same
    state, idle = 2080, []
    while len(idle) < 34:
        state = (state * 1103515245 + 12345) % 2**31
        at = (state // 7 % columns, state // 1009 % rows)
        if at not in taken:
            taken.add(at)
            idle.append(at)
    for number, (x, y) in enumerate(idle):
        d.add(cell(x, y, "#8a3a17", f' class="work" style="animation-delay:-{number * 0.37 % 6:.2f}s"'))
    d.add("".join(cell(x, y, c["ink"]) for x, y in name))
    heat = ["#ffc59a", "#ffa86f", "#fb8a4a", "#ef6d2e", "#d9561d", "#c24915", "#ab3f12"]
    d.add("".join(cell(x, y, heat[y - 11]) for x, y in rust))
    x = 30 * pitch + 6
    d.text(x, 13 * pitch + 10, "Large language models on two RTX 2080 Ti", 22, "ink", 600)
    d.text(x, 15 * pitch + 12, "A server in Rust, with GPU kernels made for these cards.", 17, "ink2")
    d.text(x, 17 * pitch + 10, "No Python at run time.", 17, "ink2")
    d.save("hero.svg", ".work{opacity:.55;animation:w 6s ease-in-out infinite}"
           "@keyframes w{0%,100%{opacity:.08}50%{opacity:.9}}"
           "@media (prefers-reduced-motion:reduce){.work{animation:none}}")


def speed(theme, colors):
    modes = sum(len(modes) for _, modes in SPEED)
    d = Drawing(880, 66 + modes * 74 + len(SPEED) * 42, "Decode and prefill of port and original in the mode fast, tokens per second", colors)
    d.legend(0, 18)
    d.text(876, 18, BENCHMARK, 14, "ink2", anchor="end")
    panels = [(190, "Writing: decode, tokens/s", 2, 570, 255), (540, "Reading: prefill, tokens/s", 3, 7000, 275)]
    for x, title, *_ in panels:
        d.text(x, 58, title, 15, weight=600)
    y = 70
    for model, modes in SPEED:
        d.line(0, y, 880, y)
        d.text(0, y + 24, model, 15, "ink2", 600)
        y += 42
        for x, *_ in panels:
            d.line(x, y - 4, x, y + len(modes) * 74 - 26)
        for mode in modes:
            d.text(0, y + 17, mode[0], 17, weight=600)
            d.text(0, y + 37, mode[1], 14, "ink2")
            for x, _, column, most, width in panels:
                for side, color in enumerate(("port", "other")):
                    value = mode[column][side]
                    length = value / most * width
                    d.bar(x, y + side * 22, length, 20, color)
                    d.text(x + length + 7, y + side * 22 + 15, f"{value:,.0f}".replace(",", "\u202f"), 14,
                           "ink" if side == 0 else "ink2", 600 if side == 0 else 400)
            y += 74
    d.save(f"speed-{theme}.svg")


def speed_narrow(theme, colors):
    part = 48 + sum(len(modes) * 58 + 34 for _, modes in SPEED)
    d = Drawing(420, 52 + 2 * part, "Decode and prefill of port and original in the mode fast, tokens per second", colors)
    d.legend(0, 16)
    d.text(0, 42, BENCHMARK, 14, "ink2")
    for at, (title, column, most, width) in enumerate((("Writing: decode, tokens/s", 2, 570, 250),
                                                       ("Reading: prefill, tokens/s", 3, 7000, 265))):
        y = 62 + at * part
        d.text(0, y + 18, title, 16, weight=600)
        y += 30
        for model, modes in SPEED:
            d.line(0, y, 420, y)
            d.text(0, y + 21, model, 14, "ink2", 600)
            y += 34
            d.line(104, y, 104, y + len(modes) * 58 - 14)
            for mode in modes:
                ratio = mode[column][0] / mode[column][1]
                d.text(0, y + 16, mode[0], 16, weight=600)
                d.text(0, y + 34, f"{ratio:.2f} ×" if ratio > 1.05 else "on par", 14, "ink2")
                for side, color in enumerate(("port", "other")):
                    value = mode[column][side]
                    length = value / most * width
                    d.bar(104, y + side * 20, length, 18, color)
                    d.text(104 + length + 6, y + side * 20 + 14, f"{value:,.0f}".replace(",", "\u202f"), 15,
                           "ink" if side == 0 else "ink2", 600 if side == 0 else 400)
                y += 58
    d.save(f"speed-narrow-{theme}.svg")


def around(theme, colors):
    d = Drawing(880, 196, "Start, first token, CPU time and RAM of port and original", colors)
    d.legend(0, 18)
    for at, (name, remark, port, other, unit) in enumerate(AROUND):
        x = at * 226
        d.text(x, 58, name, 15, weight=600)
        d.text(x, 77, remark, 13, "ink2")
        d.text(x, 120, f'{port:g}<tspan font-size="17" font-weight="400" dx="5">{unit}</tspan>', 38, weight=600)
        width = 132
        d.bar(x, 136, port / other * width, 18, "port")
        d.bar(x, 156, width, 18, "other")
        d.text(x + width + 7, 170, f"{other:g} {unit}", 14, "ink2")
        d.line(x, 132, x, 178)
    d.save(f"around-{theme}.svg")


def around_narrow(theme, colors):
    d = Drawing(420, 366, "Start, first token, CPU time and RAM of port and original", colors)
    d.legend(0, 16)
    for at, (name, remark, port, other, unit) in enumerate(AROUND):
        x, y = at % 2 * 216, 30 + at // 2 * 172
        d.text(x, y + 20, name, 16, weight=600)
        d.text(x, y + 40, remark, 14, "ink2")
        d.text(x, y + 82, f'{port:g}<tspan font-size="18" font-weight="400" dx="5">{unit}</tspan>', 36, weight=600)
        d.bar(x, y + 96, port / other * 126, 18, "port")
        d.bar(x, y + 116, 126, 18, "other")
        d.text(x + 133, y + 130, f"{other:g} {unit}", 15, "ink2")
        d.line(x, y + 92, x, y + 138)
    d.save(f"around-narrow-{theme}.svg")


WORKING = (".now{animation:n 2.4s ease-in-out infinite}@keyframes n{50%{opacity:.25}}"
           "@media (prefers-reduced-motion:reduce){.now{animation:none}}")


def way(d, first, pitch, y, done, working):
    """The stations of a model: passed, being worked on, ahead."""
    c = d.c
    reached = max([done - 1, *working]) if done else 0
    d.line(first, y, first + (len(STATIONS) - 1) * pitch, y, "axis", 3)
    if reached:
        d.line(first, y, first + reached * pitch, y, "port", 3)
    for at in range(len(STATIONS)):
        x = first + at * pitch
        if at < done:
            d.add(f'<circle cx="{x}" cy="{y:g}" r="12" fill="{c["port"]}"/>'
                  f'<path d="M{x - 5} {y + 0.5:g}l3.6 3.8 6.6 -7.8" fill="none" stroke="{c["on"]}" '
                  f'stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/>')
        elif at in working:
            d.add(f'<circle cx="{x}" cy="{y:g}" r="11" fill="{c["surface"]}" stroke="{c["port"]}" '
                  f'stroke-width="2.5"/><circle class="now" cx="{x}" cy="{y:g}" r="5" fill="{c["port"]}"/>')
        else:
            d.add(f'<circle cx="{x}" cy="{y:g}" r="9" fill="{c["surface"]}" stroke="{c["axis"]}" stroke-width="2.5"/>')


def models(theme, colors):
    height = 92
    d = Drawing(880, 52 + height * len(MODELS), "How far each model is on its way into the port", colors)
    first, pitch = 306, 88
    for at, station in enumerate(STATIONS):
        d.text(first + at * pitch, 22, station, 14, "ink2", 600, "middle")
    for row, (name, remark, state, done, working) in enumerate(MODELS):
        y = 40 + row * height
        d.box(0, y, 880, height - 14, "wash", r=12)
        d.text(18, y + 25, name, 17, weight=600)
        d.text(18, y + 45, remark, 13, "ink2")
        d.text(18, y + 65, state, 13, "ink", 600)
        way(d, first, pitch, y + (height - 14) / 2, done, working)
    d.save(f"models-{theme}.svg", WORKING)


def models_narrow(theme, colors):
    """With the stations' numbers, which the README explains."""
    height = 134
    d = Drawing(420, height * len(MODELS) - 12, "How far each model is on its way into the port", colors)
    for row, (name, remark, state, done, working) in enumerate(MODELS):
        y = row * height
        d.box(0, y, 420, height - 12, "wash", r=12)
        d.text(16, y + 27, name, 17, weight=600)
        d.text(404, y + 27, state, 14, "ink", 600, "end")
        d.text(16, y + 48, remark, 14, "ink2")
        way(d, 34, 58, y + 76, done, working)
        for at in range(len(STATIONS)):
            d.text(34 + at * 58, y + 109, at + 1, 14, "ink2", anchor="middle")
    d.save(f"models-narrow-{theme}.svg", WORKING)


def fan(d, x, y, r):
    blades = "".join(
        f'<path d="M0 -{r * 0.3:.1f}Q{r * 0.42:.1f} -{r * 0.62:.1f} {r * 0.16:.1f} -{r * 0.9:.1f}" '
        f'transform="rotate({turn * 40})"/>' for turn in range(9))
    d.add(f'<g transform="translate({x} {y})" fill="none" stroke="{d.c["other"]}" stroke-width="1.5">'
          f'<circle r="{r}"/><circle r="{r * 0.26:.1f}"/>{blades}</g>')


def parts(theme, colors):
    d = Drawing(880, 300, "A request goes through the Rust server, the new kernels and those of the original to two cards", colors)

    def arrow(x, y, to):
        d.line(x, y, to - 7, y, "other", 2)
        d.add(f'<path d="M{to - 9} {y - 5}l9 5 -9 5z" fill="{colors["other"]}"/>')

    d.box(1, 112, 92, 76, stroke="axis")
    d.text(47, 146, "Your app", 15, weight=600, anchor="middle")
    d.text(47, 166, "OpenAI API", 13, "ink2", anchor="middle")
    arrow(97, 150, 125)

    d.box(128, 20, 352, 260, "wash", "port", 14, 2)
    d.text(148, 50, "Server", 17, weight=600)
    d.text(460, 50, "new, in Rust", 14, "ink2", anchor="end")
    chips = [("Chat and tools", "templates, parsers"), ("Images", "load, resize"), ("Scheduler", "batches, prefix cache"),
             ("KV cache", "up to 1M tokens"), ("Model code", "both cards in step"), ("Drafts", "DFlash2, 7 tokens")]
    for at, (name, remark) in enumerate(chips):
        x, y = 146 + at % 2 * 162, 66 + at // 2 * 56
        d.box(x, y, 154, 48, "surface", "axis", 8, 1)
        d.text(x + 12, y + 20, name, 14, weight=600)
        d.text(x + 12, y + 38, remark, 13, "ink2")
    d.text(148, 258, "Launcher, status page, metrics", 14, "ink2")
    arrow(484, 150, 512)

    d.box(515, 34, 134, 106, "wash", "port", 14, 2)
    d.text(582, 62, "New kernels", 16, weight=600, anchor="middle")
    d.text(582, 82, "of the port", 13, "ink2", anchor="middle")
    d.text(582, 114, "for the answers", 14, anchor="middle")
    d.box(515, 160, 134, 106, stroke="other", r=14, width=2)
    d.text(582, 188, "Kernels", 16, weight=600, anchor="middle")
    d.text(582, 208, "of the original", 13, "ink2", anchor="middle")
    d.text(582, 240, "for all the rest", 14, anchor="middle")
    arrow(653, 150, 681)

    for number, y in enumerate((20, 170)):
        d.box(694, y, 182, 110, "wash", "other", 10, 2)
        d.line(688, y + 6, 688, y + 104, "other", 4)
        fan(d, 740, y + 46, 34)
        fan(d, 830, y + 46, 34)
        d.text(785, y + 101, "RTX 2080 Ti, 22 GB", 13, "ink2", anchor="middle")
    d.box(752, 132, 66, 36, "port", r=5)
    d.text(785, 155, "NVLink", 14, "on", 600, "middle")
    d.save(f"parts-{theme}.svg")


def main():
    hero()
    for theme, colors in THEMES.items():
        for draw in (speed, speed_narrow, around, around_narrow, models, models_narrow, parts):
            draw(theme, colors)


if __name__ == "__main__":
    main()
