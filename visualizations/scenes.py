"""Manim scenes illustrating the paper and the pretrained networks.

Black background and Computer Modern type (CMU Serif + LaTeX), in the style
of 3Blue1Brown. Needs ``pip install manim``, a LaTeX installation and the
CMU Serif font, and the data written by ``examples/make_examples.py``.

    python examples/make_examples.py --images data/BSDS500/data/images/test
    manim -qh visualizations/scenes.py Unfolding          # one scene, 1080p
    EXAMPLE=108036 manim -qh -s visualizations/scenes.py GalleryStill   # still image

``visualizations/make_presentation.sh`` renders the video, the GIFs and the gallery.
"""
import json
import os
from pathlib import Path

import numpy as np
from manim import *  # noqa: F403  (Manim's documented usage)
from PIL import Image

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE.parent / "examples" / "output"
FONT = "CMU Serif"
Text.set_default(font=FONT)
config.background_color = BLACK

LABELS = {
    "noisy": "Noisy",
    "DnCNN": "DnCNN",
    "unfolded_ISTA": "Deep-ISTA",
    "unfolded_FISTA": "Deep-FISTA",
    "unfolded_CP": "Deep-CP",
    "unfolded_ScCP": "Deep-ScCP",
    "clean": "Original",
}
COLORS = {
    "noisy": GREY_B,
    "DnCNN": RED_B,
    "unfolded_ISTA": GREEN_B,
    "unfolded_FISTA": TEAL_B,
    "unfolded_CP": BLUE_B,
    "unfolded_ScCP": YELLOW,
}
UNFOLDED = ["unfolded_ISTA", "unfolded_FISTA", "unfolded_CP", "unfolded_ScCP"]


def load_data():
    path = DATA_DIR / "data.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run examples/make_examples.py first")
    return json.loads(path.read_text())


def tile(path, width, crop=None, nearest=False):
    """An image file as an ImageMobject of the given width (optionally cropped)."""
    img = Image.open(path).convert("RGB")
    if crop is not None:
        img = img.crop(crop)
    mob = ImageMobject(np.asarray(img))
    if nearest:
        mob.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
    return mob.scale_to_fit_width(width)


def detail_box(clean_path, size=80):
    """Square of ``size`` px with the most texture in the clean image."""
    g = np.asarray(Image.open(clean_path).convert("L"), dtype=float)
    best, box = -1.0, (0, 0)
    for y in range(0, g.shape[0] - size + 1, 16):
        for x in range(0, g.shape[1] - size + 1, 16):
            w = g[y:y + size, x:x + size]
            score = np.abs(np.diff(w, axis=0)).mean() + np.abs(np.diff(w, axis=1)).mean()
            if score > best:
                best, box = score, (x, y)
    return box[0], box[1], box[0] + size, box[1] + size


def title(text):
    return Text(text, font_size=40).to_edge(UP, buff=0.4)


# --------------------------------------------------------------------------- #
class Unfolding(Scene):
    """From the optimisation problem to the unfolded network."""

    def construct(self):
        head = title("Unfolding a proximal algorithm")
        self.play(Write(head))

        problem = MathTex(
            r"\widehat{x} \;=\; \arg\min_{x}\; \tfrac12 \|x - z\|_2^2 \;+\; \|", r"D", r"x\|_1",
            font_size=44,
        )
        problem[1].set_color(YELLOW)
        noise = MathTex(r"z = x + n,\qquad n \sim \mathcal N(0, \delta^2 I)", font_size=34, color=GREY_B)
        VGroup(problem, noise).arrange(DOWN, buff=0.4).next_to(head, DOWN, buff=0.6)
        self.play(FadeIn(noise, shift=0.2 * DOWN))
        self.play(Write(problem))
        self.wait()

        algo_name = Text("Chambolle–Pock with strong convexity (ScCP), iteration k", font_size=26, color=GREY_A)
        upd_u = MathTex(
            r"u_{k+1} = \mathrm{HardTanh}\Big(u_k + ", r"\tau_k D", r"\big((1+\alpha_k)x_k - \alpha_k x_{k-1}\big)\Big)",
            font_size=36,
        )
        upd_x = MathTex(
            r"x_{k+1} = \frac{\sigma_k z + x_k - \sigma_k ", r"D^{\top}", r"u_{k+1}}{1+\sigma_k}",
            font_size=36,
        )
        algo = VGroup(algo_name, upd_u, upd_x).arrange(DOWN, buff=0.35).next_to(problem, DOWN, buff=0.7)
        self.play(FadeIn(algo_name))
        self.play(Write(upd_u), Write(upd_x))
        self.wait()

        learned_u = MathTex(r"D_1^{[k]}", color=YELLOW, font_size=36).move_to(upd_u[1])
        learned_x = MathTex(r"D_2^{[k]}", color=YELLOW, font_size=36).move_to(upd_x[1])
        note = Text("learn one pair of convolutions per iteration", font_size=26, color=YELLOW)
        note.next_to(algo, DOWN, buff=0.5)
        self.play(
            Transform(upd_u[1], learned_u), Transform(upd_x[1], learned_x),
            upd_u.animate.shift(0.0 * LEFT), FadeIn(note, shift=0.2 * UP),
        )
        self.wait(1.5)

        # --- the network ---------------------------------------------------
        self.play(*[FadeOut(m) for m in (problem, noise, algo, note)])
        n_show = 4
        boxes = VGroup()
        for i, lab in enumerate(["1", "2", "3", "K"]):
            box = RoundedRectangle(width=1.6, height=1.5, corner_radius=0.15, color=BLUE, fill_opacity=0.12)
            txt = MathTex(rf"\text{{layer }}{lab}", font_size=28)
            sub = MathTex(rf"D_1^{{[{lab}]}},\,D_2^{{[{lab}]}}", font_size=24, color=YELLOW)
            boxes.add(VGroup(box, VGroup(txt, sub).arrange(DOWN, buff=0.12).move_to(box)))
        dots = MathTex(r"\cdots", font_size=48)
        chain = VGroup(*boxes[:3], dots, boxes[3]).arrange(RIGHT, buff=0.55).shift(0.3 * DOWN)
        z_in = MathTex("z", font_size=44).next_to(chain, LEFT, buff=0.8)
        x_out = MathTex(r"\widehat{x}", font_size=44).next_to(chain, RIGHT, buff=0.8)

        arrows = VGroup(Arrow(z_in.get_right(), chain[0].get_left(), buff=0.1))
        for a, b in zip(chain[:-1], chain[1:]):
            arrows.add(Arrow(a.get_right(), b.get_left(), buff=0.08, max_tip_length_to_length_ratio=0.25))
        arrows.add(Arrow(chain[-1].get_right(), x_out.get_left(), buff=0.1))

        bus_y = chain.get_top()[1] + 0.7
        bus = Line([z_in.get_x(), z_in.get_top()[1] + 0.1, 0], [z_in.get_x(), bus_y, 0], color=GREY_B)
        bus_h = Line([z_in.get_x(), bus_y, 0], [boxes[3].get_x(), bus_y, 0], color=GREY_B)
        taps = VGroup(*[Arrow([b.get_x(), bus_y, 0], b.get_top(), buff=0.05, color=GREY_B,
                              max_tip_length_to_length_ratio=0.35, stroke_width=3) for b in boxes])
        skip_note = Text("the noisy image enters every layer", font_size=24, color=GREY_B).next_to(bus_h, UP, buff=0.15)

        self.play(FadeIn(z_in), LaggedStart(*[GrowFromCenter(m) for m in chain], lag_ratio=0.2))
        self.play(LaggedStart(*[GrowArrow(a) for a in arrows], lag_ratio=0.15), FadeIn(x_out))
        self.play(Create(bus), Create(bus_h), LaggedStart(*[GrowArrow(t) for t in taps], lag_ratio=0.1),
                  FadeIn(skip_note))
        facts = VGroup(
            MathTex(r"K = 13 \text{ layers},\quad |\mathcal F| = 21 \text{ features}", font_size=32),
            MathTex(r"\text{activation: } \mathrm{prox}_{\|\cdot\|_1^*} = \mathrm{HardTanh}", font_size=32),
            MathTex(r"14\,743 \text{ parameters, trained end-to-end on } \|x - f_\Theta(z)\|_2^2", font_size=32),
        ).arrange(DOWN, buff=0.25).next_to(chain, DOWN, buff=0.8)
        self.play(LaggedStart(*[FadeIn(f, shift=0.2 * UP) for f in facts], lag_ratio=0.4))
        self.wait(2)


# --------------------------------------------------------------------------- #
class HardTanh(Scene):
    """Proposition 1: the prox of the conjugate of the l1-norm is HardTanh."""

    def construct(self):
        head = title("Why HardTanh?")
        self.play(Write(head))
        eq = MathTex(
            r"\mathrm{prox}_{(\lambda\|\cdot\|_1)^*}(p)", r"=", r"\mathrm{proj}_{[-\lambda,\lambda]}(p)", r"=",
            r"\mathrm{HardTanh}_\lambda(p)", font_size=38,
        ).next_to(head, DOWN, buff=0.5)
        eq[4].set_color(YELLOW)
        self.play(Write(eq[:3]))
        self.play(Write(eq[3:]))

        axes = Axes(x_range=[-3, 3, 1], y_range=[-2, 2, 1], x_length=7, y_length=4,
                    axis_config={"color": GREY_B, "include_ticks": True}).scale(0.9).shift(0.75 * DOWN)
        lam = ValueTracker(1.0)
        graph = always_redraw(lambda: axes.plot(
            lambda p: float(np.clip(p, -lam.get_value(), lam.get_value())), x_range=[-3, 3, 0.01],
            color=YELLOW, stroke_width=5, use_smoothing=False))
        ident = axes.plot(lambda p: p, x_range=[-2, 2], color=GREY_D, stroke_width=2)
        lam_label = always_redraw(lambda: MathTex(rf"\lambda = {lam.get_value():.2f}", font_size=34)
                                  .next_to(axes, RIGHT, buff=0.3).shift(UP))
        self.play(Create(axes), Create(ident))
        self.play(Create(graph), FadeIn(lam_label))
        self.play(lam.animate.set_value(1.7), run_time=1.5)
        self.play(lam.animate.set_value(0.5), run_time=1.5)
        self.play(lam.animate.set_value(1.0), run_time=1)
        note = Tex(r"in the network, $\lambda$ is absorbed into the learned $D_1^{[k]}$, so $\lambda = 1$",
                   font_size=32, color=GREY_A)
        note.to_edge(DOWN, buff=0.35)
        self.play(FadeIn(note))
        self.wait(2)


# --------------------------------------------------------------------------- #
class LayerByLayer(Scene):
    """The image estimate after each layer, and PSNR versus depth."""

    image = os.environ.get("EXAMPLE", "108036")

    def construct(self):
        data = load_data()
        K = len(data["layer_psnr"]["unfolded_ScCP"])
        tiles = DATA_DIR / "tiles" / self.image
        head = title("What happens inside the network")
        self.play(Write(head))

        size = 3.3
        noisy = tile(tiles / "noisy.png", size)
        noisy.to_edge(LEFT, buff=0.9).shift(0.05 * DOWN)
        cap = Text("Deep-ScCP, layer", font_size=28).next_to(noisy, UP, buff=0.2)
        counter = Integer(0, font_size=34).next_to(cap, RIGHT, buff=0.15)
        layer_zero = Text("input", font_size=28).next_to(cap, RIGHT, buff=0.15)
        psnr_lbl = MathTex(r"\mathrm{PSNR} =", font_size=32).next_to(noisy, DOWN, buff=0.25).shift(0.5 * LEFT)
        psnr_val = DecimalNumber(self.ex_psnr(data, "noisy"), num_decimal_places=2, font_size=32)
        psnr_val.next_to(psnr_lbl, RIGHT, buff=0.15)
        db = MathTex(r"\mathrm{dB}", font_size=32).next_to(psnr_val, RIGHT, buff=0.1)
        self.play(FadeIn(noisy), FadeIn(cap), FadeIn(layer_zero), FadeIn(psnr_lbl), FadeIn(psnr_val), FadeIn(db))

        axes = Axes(x_range=[0, K, 1], y_range=[0, 30, 5], x_length=6.0, y_length=3.7,
                    axis_config={"color": GREY_B, "font_size": 22},
                    x_axis_config={"numbers_to_include": [1, 4, 7, 10, 13]},
                    y_axis_config={"numbers_to_include": [0, 10, 20, 30]},
                    ).to_edge(RIGHT, buff=0.7).shift(0.15 * DOWN)
        xl = MathTex("k", font_size=30).next_to(axes.x_axis, RIGHT, buff=0.15)
        yl = Text("mean PSNR (dB) after layer k, 200 test images (clipped at 0)", font_size=18
                  ).next_to(axes, UP, buff=0.15)
        self.play(Create(axes), FadeIn(xl), FadeIn(yl))

        def curve(m):
            pts = [axes.c2p(k + 1, float(np.clip(v, 0, 30))) for k, v in enumerate(data["layer_psnr"][m])]
            return VMobject(color=COLORS[m], stroke_width=4).set_points_as_corners(pts)

        curves = {m: curve(m) for m in UNFOLDED}
        legend = VGroup(*[VGroup(Line(ORIGIN, 0.4 * RIGHT, color=COLORS[m], stroke_width=5),
                                 Text(LABELS[m], font_size=20)).arrange(RIGHT, buff=0.15) for m in UNFOLDED])
        legend.arrange(DOWN, aligned_edge=LEFT, buff=0.12).move_to(axes.c2p(3.3, 24.5))

        # ScCP: image and curve advance together
        self.play(FadeIn(legend[3]), FadeOut(layer_zero))
        self.add(counter)
        pts = curves["unfolded_ScCP"].get_anchors()
        pts = [pts[0]] + list(pts[1::2])  # corners of the polyline, one per layer
        prev = noisy
        for k in range(1, K + 1):
            nxt = tile(tiles / "iterates" / f"unfolded_ScCP_{k:02d}.png", size).move_to(noisy)
            counter.set_value(k)
            anims = [FadeOut(prev), FadeIn(nxt),
                     ChangeDecimalToValue(psnr_val, self.layer_psnr_single(tiles, k)),
                     GrowFromCenter(Dot(pts[k - 1], radius=0.05, color=COLORS["unfolded_ScCP"]))]
            if k > 1:
                anims.append(Create(Line(pts[k - 2], pts[k - 1], color=COLORS["unfolded_ScCP"], stroke_width=4)))
            self.play(*anims, run_time=0.55 if k < K else 0.9)
            prev = nxt
        self.wait(0.5)

        # the other unfolded networks
        for m in ["unfolded_CP", "unfolded_FISTA", "unfolded_ISTA"]:
            self.play(Create(curves[m]), FadeIn(legend[UNFOLDED.index(m)]), run_time=1.2)
        msg = VGroup(
            Text("Deep-ScCP improves the image layer after layer, like the algorithm it unrolls.", font_size=20),
            Tex(r"The (F)ISTA estimates $z - D_2^{[k]} u_{k+1}$ become images only at the last layer.",
                font_size=28, color=GREY_B),
        ).arrange(DOWN, buff=0.08).to_edge(DOWN, buff=0.2)
        self.play(FadeIn(msg))
        self.wait(3)

    @staticmethod
    def ex_psnr(data, key):
        return data["examples"][LayerByLayer.image][key]["psnr"]

    @staticmethod
    def layer_psnr_single(tiles, k):
        a = np.asarray(Image.open(tiles / "iterates" / f"unfolded_ScCP_{k:02d}.png"), dtype=float) / 255
        b = np.asarray(Image.open(tiles / "clean.png"), dtype=float) / 255
        return float(10 * np.log10(1 / np.mean((a - b) ** 2)))


# --------------------------------------------------------------------------- #
def gallery_group(data, name, width=1.85):
    """Two rows: the full crops, then a zoomed detail, for every method."""
    tiles = DATA_DIR / "tiles" / name
    keys = ["noisy", "DnCNN", "unfolded_ISTA", "unfolded_FISTA", "unfolded_CP", "unfolded_ScCP", "clean"]
    box = detail_box(tiles / "clean.png")
    scores = data["examples"][name]
    best = max((k for k in keys if k not in ("noisy", "clean")), key=lambda k: scores[k]["psnr"])
    columns = Group()
    for key in keys:
        full = tile(tiles / f"{key}.png", width)
        zoom = tile(tiles / f"{key}.png", width, crop=box, nearest=True)
        label = Text(LABELS[key], font_size=22, color=COLORS.get(key, WHITE))
        if key == "clean":
            sub = Text("PSNR / SSIM", font_size=18, color=GREY_B)
        else:
            s = scores[key]
            sub = Text(f"{s['psnr']:.2f} dB / {s['ssim']:.2f}", font_size=18,
                       color=YELLOW if key == best else GREY_A)
        col = Group(label, full, zoom, sub).arrange(DOWN, buff=0.12)
        if key == "clean":  # mark the zoomed region
            px = width / data["size"]
            rect = Rectangle(width=(box[2] - box[0]) * px, height=(box[3] - box[1]) * px,
                             color=YELLOW, stroke_width=2)
            rect.move_to(full.get_corner(UL) + np.array([(box[0] + box[2]) / 2 * px, -(box[1] + box[3]) / 2 * px, 0]))
            col.add(rect)
        columns.add(col)
    columns.arrange(RIGHT, buff=0.12, aligned_edge=UP)
    return columns


class GalleryStill(Scene):
    """One example as a still (set EXAMPLE=<image name>, render with -s)."""

    def construct(self):
        data = load_data()
        name = os.environ.get("EXAMPLE", "108036")
        head = Text(f"BSDS500 test image {name},  noise σ = {data['sigma']:g}", font_size=30).to_edge(UP, buff=0.35)
        grid = gallery_group(data, name).move_to(0.15 * DOWN)
        foot = Text("320×320 centre crop; second row: detail at 4× (yellow box); best PSNR in yellow",
                    font_size=18, color=GREY_B).to_edge(DOWN, buff=0.25)
        self.add(head, grid, foot)


class Gallery(Scene):
    """All examples, one after the other."""

    def construct(self):
        data = load_data()
        head = title("Pretrained networks on BSDS500 test images (σ = 50)").scale(0.8)
        self.play(Write(head))
        current = None
        for name in data["examples"]:
            grid = gallery_group(data, name).move_to(0.2 * DOWN)
            if current is None:
                self.play(LaggedStart(*[FadeIn(c, shift=0.2 * UP) for c in grid], lag_ratio=0.12))
            else:
                self.play(FadeOut(current, shift=0.5 * LEFT), FadeIn(grid, shift=0.5 * LEFT))
            current = grid
            self.wait(2.5)


# --------------------------------------------------------------------------- #
class Benchmark(Scene):
    """Mean PSNR of the five released networks."""

    def construct(self):
        data = load_data()
        head = title(f"Mean PSNR on {data['n_images']} BSDS500 test images, σ = {data['sigma']:g}")
        head.scale(0.85)
        self.play(Write(head))
        keys = ["unfolded_ISTA", "unfolded_FISTA", "unfolded_CP", "DnCNN", "unfolded_ScCP"]
        lo, hi = 22.0, 27.0
        axes = Axes(x_range=[0, len(keys), 1], y_range=[lo, hi, 1], x_length=10, y_length=4.6,
                    axis_config={"color": GREY_B, "font_size": 24},
                    x_axis_config={"include_ticks": False},
                    y_axis_config={"numbers_to_include": list(range(22, 28))},
                    ).shift(0.4 * DOWN)
        ylab = Text("dB", font_size=22).next_to(axes.y_axis, UP, buff=0.15)
        self.play(Create(axes), FadeIn(ylab))
        bars, nums, names = VGroup(), VGroup(), VGroup()
        for i, k in enumerate(keys):
            v = data["mean_psnr"][k]
            base, top = axes.c2p(i + 0.5, lo), axes.c2p(i + 0.5, v)
            bar = Rectangle(width=1.1, height=top[1] - base[1], color=COLORS[k], fill_opacity=0.75,
                            stroke_width=0).move_to(base, aligned_edge=DOWN)
            bars.add(bar)
            num = DecimalNumber(v, num_decimal_places=2, font_size=30).next_to(bar, UP, buff=0.12)
            nums.add(num)
            names.add(Text(LABELS[k], font_size=24, color=COLORS[k]).next_to(axes.c2p(i + 0.5, lo), DOWN, buff=0.25))
        self.play(FadeIn(names))
        self.play(LaggedStart(*[GrowFromEdge(b, DOWN) for b in bars], lag_ratio=0.25), run_time=2.5)
        self.play(LaggedStart(*[FadeIn(n, shift=0.15 * UP) for n in nums], lag_ratio=0.2))
        params = Text("≈ 14 750 parameters each", font_size=24, color=GREY_A).next_to(head, DOWN, buff=0.2)
        note = Text("released Deep-FISTA weights: 100 training epochs instead of 500", font_size=20,
                    color=GREY_B).to_edge(DOWN, buff=0.2)
        self.play(FadeIn(params), FadeIn(note))
        self.play(Indicate(bars[-1], color=YELLOW, scale_factor=1.05), Indicate(nums[-1], color=YELLOW))
        self.wait(2)


# --------------------------------------------------------------------------- #
class StepSizes(Scene):
    """Learned step sizes and inertial weights."""

    def construct(self):
        data = load_data()
        sch = data["schedules"]
        K = len(sch["unfolded_ScCP_sigma"])
        head = title("Learned step sizes")
        self.play(Write(head))
        axes = Axes(x_range=[0, K + 1, 1], y_range=[0, 1.3, 0.25], x_length=7, y_length=3.9,
                    axis_config={"color": GREY_B, "font_size": 22},
                    x_axis_config={"numbers_to_include": [1, 4, 7, 10, 13]},
                    y_axis_config={"numbers_to_include": [0, 0.5, 1.0]},
                    ).to_edge(LEFT, buff=0.8).shift(0.15 * DOWN)
        xl = MathTex("k", font_size=30).next_to(axes.x_axis, RIGHT, buff=0.2)
        self.play(Create(axes), FadeIn(xl))

        def series(values, color, start=1):
            dots = VGroup(*[Dot(axes.c2p(start + i, v), radius=0.06, color=color) for i, v in enumerate(values)])
            line = VMobject(color=color, stroke_width=3).set_points_as_corners([d.get_center() for d in dots])
            return VGroup(line, dots)

        items = [
            (sch["unfolded_CP_sigma"], BLUE_B, r"\sigma_k \text{ Deep-CP (free)}", 1),
            (sch["unfolded_ScCP_sigma"], YELLOW, r"\sigma_k \text{ Deep-ScCP}", 1),
            (sch["unfolded_ScCP_alpha"], ORANGE, r"\alpha_k \text{ Deep-ScCP}", 1),
            (sch["unfolded_FISTA_alpha"], TEAL_B, r"\alpha_k \text{ Deep-FISTA (free)}", 2),
        ]
        legend = VGroup()
        for vals, color, tex, start in items:
            s = series(vals, color, start)
            lab = MathTex(tex, font_size=28, color=color)
            legend.add(lab)
            legend.arrange(DOWN, aligned_edge=LEFT, buff=0.3).next_to(axes, RIGHT, buff=0.7).shift(0.4 * UP)
            self.play(Create(s[0]), LaggedStart(*[GrowFromCenter(d) for d in s[1]], lag_ratio=0.05),
                      FadeIn(lab), run_time=1.3)
        rule = MathTex(r"\sigma_{k+1} = \frac{\sigma_k}{\sqrt{1 + 2\gamma\sigma_k}},\quad"
                       r"\alpha_k = \frac{1}{\sqrt{1+2\gamma\sigma_k}},\quad \gamma = 1",
                       font_size=30)
        only = Text("Deep-ScCP learns only the first step; the schedule gives the others.", font_size=22, color=GREY_A)
        VGroup(rule, only).arrange(DOWN, buff=0.2).to_edge(DOWN, buff=0.3)
        self.play(Write(rule), FadeIn(only))
        self.wait(3)
