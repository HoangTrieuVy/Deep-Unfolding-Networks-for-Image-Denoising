"""State of the art in image denoising, from local filters to unfolded networks.

A ~3 minute Manim explainer (black background, CMU Serif / LaTeX). Every image
and number comes from ``examples/make_examples.py`` and
``examples/classical_baselines.py`` (run both first).

    manim --resolution 1920,1080 --frame_rate 30 visualizations/sota_scene.py StateOfTheArt
"""
import json
import sys
from pathlib import Path

import numpy as np
from manim import *  # noqa: F403
from scipy.ndimage import gaussian_filter1d

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "examples"))
from classical_baselines import tv_denoise  # noqa: E402
from scenes import COLORS, DATA_DIR, FONT, LABELS, load_data, tile  # noqa: E402

Text.set_default(font=FONT)
config.background_color = BLACK

EXAMPLE = "108036"
MORE = {"gaussian": "Gaussian", "TV": "TV", "DMS": "D-MS / AT"}
EXTRA_COLORS = {"gaussian": PURPLE_B, "TV": MAROON_B, "DMS": GOLD_B}


def ref(text):
    """Small citation line at the bottom of the frame."""
    t = Text(text, font_size=18, color=GREY_B)
    if t.width > 13.6:
        t.scale_to_fit_width(13.6)
    return t.to_edge(DOWN, buff=0.22)


def heading(text):
    return Text(text, font_size=36).to_edge(UP, buff=0.35)


class StateOfTheArt(Scene):
    def construct(self):
        self.data = load_data()
        path = DATA_DIR / "baselines.json"
        if not path.exists():
            raise FileNotFoundError(f"{path} missing: run examples/classical_baselines.py")
        self.base = json.loads(path.read_text())
        self.tiles = DATA_DIR / "tiles" / EXAMPLE

        self.intro()
        self.chapter(1, "The denoising problem", self.problem)
        self.chapter(2, "Local smoothing", self.local_filters)
        self.chapter(3, "Variational models", self.variational)
        self.chapter(4, "Mumford–Shah: restore and find edges", self.mumford_shah)
        self.chapter(5, "Proximal algorithms", self.algorithms)
        self.chapter(6, "Learning from data", self.deep)
        self.chapter(7, "Unfolding: algorithms as networks", self.unfolding)
        self.chapter(8, "Head to head", self.results)
        self.chapter(9, "After 2022", self.beyond)
        self.outro()

    # ------------------------------------------------------------------ #
    def clear(self):
        if self.mobjects:
            self.play(*[FadeOut(m) for m in self.mobjects], run_time=0.6)

    def chapter(self, number, title, body):
        self.clear()
        num = Text(f"Chapter {number}", font_size=30, color=GREY_B)
        name = Text(title, font_size=50)
        card = VGroup(num, name).arrange(DOWN, buff=0.3)
        line = Line(LEFT * 3, RIGHT * 3, color=BLUE).next_to(card, DOWN, buff=0.35)
        self.play(FadeIn(num, shift=0.2 * UP), Write(name), Create(line), run_time=1.2)
        self.wait(0.8)
        self.play(FadeOut(card), FadeOut(line), run_time=0.6)
        body()

    def psnr_label(self, key):
        if key == "clean":
            return Text("reference", font_size=22, color=GREY_B)
        if key in self.base["examples"].get(EXAMPLE, {}):
            v = self.base["examples"][EXAMPLE][key]
        else:
            v = self.data["examples"][EXAMPLE][key]["psnr"]
        return Text(f"{v:.2f} dB", font_size=22, color=GREY_A)

    def panel(self, key, width=3.0, label=None):
        img = tile(self.tiles / f"{key}.png", width)
        name = Text(label or {**LABELS, **MORE}.get(key, key), font_size=26,
                    color={**COLORS, **EXTRA_COLORS}.get(key, WHITE))
        return Group(name, img, self.psnr_label(key)).arrange(DOWN, buff=0.15)

    # ------------------------------------------------------------------ #
    def intro(self):
        title = Text("Image denoising", font_size=60)
        sub = Text("from local filters to unfolded networks", font_size=34, color=BLUE_B)
        paper = Text("companion to Le, Pustelnik & Foare, EUSIPCO 2022", font_size=22, color=GREY_B)
        group = VGroup(title, sub, paper).arrange(DOWN, buff=0.35)
        self.play(Write(title), run_time=1.5)
        self.play(FadeIn(sub, shift=0.2 * UP))
        self.play(FadeIn(paper))
        self.wait(1.5)

    # ------------------------------------------------------------------ #
    def problem(self):
        head = heading("Observe a noisy image, recover the clean one")
        clean = self.panel("clean", 3.4, "x  (unknown)")
        noisy = self.panel("noisy", 3.4, "z = x + n  (observed)")
        Group(clean, noisy).arrange(RIGHT, buff=1.2).shift(0.3 * DOWN)
        arrow = Arrow(clean.get_right(), noisy.get_left(), buff=0.2)
        noise = MathTex(r"n \sim \mathcal N(0,\delta^2 I),\ \delta = 50", font_size=30).next_to(arrow, UP)
        self.play(FadeIn(head))
        self.play(FadeIn(clean))
        self.play(GrowArrow(arrow), FadeIn(noise), FadeIn(noisy))
        self.wait(1.5)

        self.play(*[FadeOut(m) for m in (clean, noisy, arrow, noise)])
        ill = Text("Many images explain z equally well: we need a prior.", font_size=30)
        map_eq = MathTex(
            r"\widehat{x}", r"=\arg\max_x\ p(x\mid z)", r"=\arg\min_x\ ",
            r"\tfrac{1}{2\delta^2}\|x-z\|_2^2", r"\;-\;", r"\log p(x)", font_size=42)
        fid = Brace(map_eq[3], DOWN)
        fid_t = fid.get_text("fit the data").scale(0.8)
        pri = Brace(map_eq[5], DOWN)
        pri_t = pri.get_text("prior").scale(0.8)
        VGroup(ill, map_eq).arrange(DOWN, buff=0.8).shift(0.3 * UP)
        self.play(FadeIn(ill))
        self.play(Write(map_eq))
        self.play(GrowFromCenter(fid), FadeIn(fid_t), GrowFromCenter(pri), FadeIn(pri_t))
        q = Text("Which prior? How to compute the minimiser? Or learn the whole map?",
                 font_size=26, color=YELLOW).to_edge(DOWN, buff=0.6)
        self.play(FadeIn(q))
        self.wait(2.5)

    # ------------------------------------------------------------------ #
    def signal_axes(self):
        axes = Axes(x_range=[0, 200, 50], y_range=[-0.4, 1.4, 0.5], x_length=11, y_length=3.2,
                    axis_config={"color": GREY_C, "include_ticks": False}).shift(0.2 * DOWN)
        rng = np.random.default_rng(3)
        t = np.arange(200)
        clean = np.where(t < 60, 0.1, np.where(t < 120, 0.9, np.where(t < 160, 0.4, 0.7)))
        noisy = clean + 0.18 * rng.standard_normal(200)
        return axes, t, clean, noisy

    def plot(self, axes, t, y, color, width=3):
        return axes.plot_line_graph(t, y, add_vertex_dots=False, line_color=color, stroke_width=width)

    def local_filters(self):
        head = heading("Replace each pixel by an average of its neighbours")
        self.play(FadeIn(head))
        axes, t, clean, noisy = self.signal_axes()
        c = self.plot(axes, t, clean, GREY_B, 2)
        n = self.plot(axes, t, noisy, WHITE, 2)
        self.play(Create(axes), Create(n), run_time=1.5)
        self.play(Create(c))
        smooth = self.plot(axes, t, gaussian_filter1d(noisy, 5), PURPLE_B, 5)
        eq = MathTex(r"\widehat{x} = G_s * z", font_size=40, color=PURPLE_B).next_to(axes, UP, buff=0.1)
        self.play(Write(eq), Create(smooth), run_time=1.5)
        note = Text("noise goes down ... and so do the edges", font_size=26, color=PURPLE_B)
        note.next_to(axes, DOWN, buff=0.35)
        self.play(FadeIn(note))
        self.wait(1.5)
        self.play(*[FadeOut(m) for m in (axes, c, n, smooth, eq, note)])

        row = Group(self.panel("noisy"), self.panel("gaussian", label="Gaussian, s = %.1f"
                                                     % self.base["tuning"]["gaussian"]["best"][0]),
                    self.panel("clean")).arrange(RIGHT, buff=0.6).shift(0.2 * DOWN)
        self.play(FadeIn(row))
        self.add(ref("s tuned for PSNR on BSDS500 training images; PSNR on this 320×320 crop"))
        self.wait(2.5)

    # ------------------------------------------------------------------ #
    def variational(self):
        head = heading("Penalised likelihood: choose the prior as a penalty")
        self.play(FadeIn(head))
        eq = MathTex(r"\widehat{x}=\arg\min_x\ \tfrac12\|x-z\|_2^2+\lambda\,", r"g(Dx)", font_size=40)
        eq[1].set_color(YELLOW)
        eq.next_to(head, DOWN, buff=0.3)
        self.play(Write(eq))
        axes, t, clean, noisy = self.signal_axes()
        axes.shift(0.5 * DOWN)
        n = self.plot(axes, t, noisy, GREY_D, 2)
        self.play(Create(axes), Create(n))

        z1 = noisy[None, :, None]
        tik = gaussian_filter1d(noisy, 4)  # quadratic penalty = linear smoothing
        tv = tv_denoise(z1, 0.35, "FISTA", 800)[0, :, 0]
        items = [
            (r"g = \|\cdot\|_2^2\ \ \text{(Tikhonov)}", tik, GREEN_B, "smooth everywhere: blurred edges"),
            (r"g = \|\cdot\|_1\ \ \text{(total variation)}", tv, MAROON_B,
             "sparse gradient: sharp edges, flat pieces (staircasing)"),
        ]
        prev = []
        for tex, y, color, comment in items:
            lab = MathTex(tex, font_size=34, color=color).next_to(axes, UP, buff=0.05)
            curve = self.plot(axes, t, y, color, 5)
            com = Text(comment, font_size=24, color=color).next_to(axes, DOWN, buff=0.3)
            self.play(*[FadeOut(m) for m in prev], Write(lab), Create(curve), FadeIn(com), run_time=1.5)
            self.wait(1.5)
            prev = [lab, curve, com]
        self.play(*[FadeOut(m) for m in prev + [axes, n]])

        row = Group(self.panel("noisy"), self.panel("TV", label="TV, λ = %.2f"
                                                    % self.base["tuning"]["TV"]["best"][0]),
                    self.panel("clean")).arrange(RIGHT, buff=0.6).next_to(eq, DOWN, buff=0.35)
        self.play(FadeIn(row))
        self.add(ref("Rudin, Osher & Fatemi 1992 (TV).  Non-local priors: NL-means (Buades et al. 2005), "
                     "BM3D (Dabov et al. 2007), NL-TV"))
        self.wait(3)

    # ------------------------------------------------------------------ #
    def mumford_shah(self):
        head = heading("Piecewise smooth image + explicit contours")
        self.play(FadeIn(head))
        eq = MathTex(
            r"\min_{x,\,e}\ \tfrac12\|x-z\|_2^2", r"+\ \beta\,\|(1-e)\odot Dx\|_2^2",
            r"+\ \lambda\,\Big(\varepsilon\|De\|_2^2+\tfrac{1}{4\varepsilon}\|e\|_2^2\Big)", font_size=36)
        eq[1].set_color(BLUE_B)
        eq[2].set_color(GOLD_B)
        eq.next_to(head, DOWN, buff=0.35)
        b1 = Brace(eq[1], DOWN, color=BLUE_B)
        t1 = Text("smooth, except across edges", font_size=20, color=BLUE_B).next_to(b1, DOWN, buff=0.1)
        t1.align_to(b1, RIGHT)
        b2 = Brace(eq[2], DOWN, color=GOLD_B)
        t2 = Text("Ambrosio–Tortorelli: short, thin edges", font_size=20, color=GOLD_B).next_to(b2, DOWN, buff=0.1)
        t2.align_to(b2, LEFT).shift(0.25 * RIGHT)
        self.play(Write(eq), run_time=2)
        self.play(GrowFromCenter(b1), FadeIn(t1), GrowFromCenter(b2), FadeIn(t2))
        algo = Text("non-convex in (x, e): alternating proximal steps (PALM, SL-PAM)",
                    font_size=24, color=GREY_A)
        algo.scale_to_fit_width(min(algo.width, 13.4)).next_to(VGroup(t1, t2), DOWN, buff=0.35)
        algo.set_x(0)
        self.play(FadeIn(algo))
        self.wait(2)
        self.play(*[FadeOut(m) for m in (b1, t1, b2, t2, algo)])

        beta, lam = self.base["tuning"]["DMS"]["best"]
        edges = Group(Text("edges e", font_size=26, color=GOLD_B),
                      tile(self.tiles / "DMS_edges.png", 2.9),
                      Text("detected contours", font_size=22, color=GREY_A)).arrange(DOWN, buff=0.15)
        row = Group(self.panel("noisy", 2.9), self.panel("DMS", 2.9, f"x,  β = {beta:g}, λ = {lam:g}"),
                    edges, self.panel("clean", 2.9)).arrange(RIGHT, buff=0.4).next_to(eq, DOWN, buff=0.4)
        self.play(LaggedStart(*[FadeIn(m) for m in row], lag_ratio=0.3))
        self.add(ref("Mumford & Shah 1989; Ambrosio & Tortorelli 1990; PALM: Bolte, Sabach & Teboulle 2014; "
                     "SL-PAM: Foare, Pustelnik & Condat 2020; P-DMS-AT: Le, Pustelnik & Foare, IEEE SPL 2022"))
        self.wait(3.5)

    # ------------------------------------------------------------------ #
    def algorithms(self):
        head = heading("Minimising a non-smooth objective, one simple step at a time")
        self.play(FadeIn(head))
        prox = MathTex(r"\mathrm{prox}_{\tau g}(v)=\arg\min_u\ \tfrac12\|u-v\|_2^2+\tau g(u)", font_size=36)
        rows = VGroup(
            MathTex(r"\text{ISTA / forward-backward:}\quad u_{k+1}=\mathrm{prox}_{\tau g^*}\big(u_k+\tau D(z-D^{\top}u_k)\big)",
                    font_size=30),
            MathTex(r"\text{FISTA: same step at } y_k=u_k+\alpha_k(u_k-u_{k-1})\quad\Rightarrow\ O(1/k^2)\text{ instead of }O(1/k)",
                    font_size=30),
            MathTex(r"\text{Chambolle--Pock: primal and dual steps};\quad \text{ScCP: steps adapted to strong convexity}",
                    font_size=30),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.3)
        VGroup(prox, rows).arrange(DOWN, buff=0.5).next_to(head, DOWN, buff=0.45)
        self.play(Write(prox))
        self.play(LaggedStart(*[FadeIn(r, shift=0.2 * RIGHT) for r in rows], lag_ratio=0.5), run_time=2.5)
        self.citation = ref("Combettes & Wajs 2005; Beck & Teboulle 2009; Chambolle & Dossal 2015; "
                            "Chambolle & Pock 2011")
        self.add(self.citation)
        self.wait(3)
        self.play(FadeOut(prox), FadeOut(rows))

        conv = self.base["convergence"]
        axes = Axes(x_range=[0, np.log10(500), 1], y_range=[-12, 0, 2], x_length=5.4, y_length=3.6,
                    axis_config={"color": GREY_C, "font_size": 20}, x_axis_config={"include_ticks": False},
                    tips=False)
        axes2 = axes.copy()
        group = VGroup(axes, axes2).arrange(RIGHT, buff=1.4).shift(0.3 * DOWN + 0.25 * RIGHT)
        for ax, key, title in ((axes, "relative_gap", r"(F(x_k)-F^\star)/F^\star"),
                               (axes2, "relative_distance", r"\|x_k-x^\star\|^2/\|x^\star\|^2")):
            lab = MathTex(title, font_size=28).next_to(ax, UP, buff=0.15)
            xt = VGroup(*[MathTex(s, font_size=22).next_to(ax.c2p(np.log10(v), -12), DOWN, buff=0.1)
                          for s, v in (("1", 1), ("10", 10), ("100", 100))])
            yt = VGroup(*[MathTex(rf"10^{{{v}}}", font_size=22).next_to(ax.c2p(0, v), LEFT, buff=0.1)
                          for v in (0, -4, -8, -12)])
            self.play(Create(ax), FadeIn(lab), FadeIn(xt), FadeIn(yt), run_time=0.8)
            ax.key = key
        colors = {"ISTA": GREEN_B, "FISTA": TEAL_B, "CP": BLUE_B, "ScCP": YELLOW}
        legend = VGroup(*[VGroup(Line(ORIGIN, 0.4 * RIGHT, color=c, stroke_width=5),
                                 Text(a, font_size=20)).arrange(RIGHT, buff=0.12) for a, c in colors.items()])
        legend.arrange(RIGHT, buff=0.5).next_to(group, DOWN, buff=0.5)
        self.play(FadeIn(legend))
        curves = []
        for algo, color in colors.items():
            for ax in (axes, axes2):
                vals = np.asarray(conv[ax.key][algo])
                k = np.arange(1, len(vals) + 1)
                pts = [ax.c2p(np.log10(kk), np.clip(np.log10(v), -12, 0)) for kk, v in zip(k, vals)]
                curves.append(VMobject(color=color, stroke_width=3).set_points_as_corners(pts))
            self.play(Create(curves[-2]), Create(curves[-1]), run_time=1.2)
        note = Text("TV denoising of one test image. The rates are worst-case guarantees; on this "
                    "instance FISTA converges fastest, and ScCP beats CP on the gap only.", font_size=20, color=GREY_A)
        if note.width > 13.4:
            note.scale_to_fit_width(13.4)
        note.to_edge(DOWN, buff=0.25)
        self.play(FadeOut(self.citation), FadeIn(note))
        self.wait(3.5)

    # ------------------------------------------------------------------ #
    def deep(self):
        head = heading("Black box: learn the denoiser from examples")
        self.play(FadeIn(head))
        eq = MathTex(r"\widehat\Theta=\arg\min_\Theta\ \sum_{s}\|x_s-f_\Theta(z_s)\|_2^2", font_size=38)
        eq.next_to(head, DOWN, buff=0.35)
        self.play(Write(eq))
        blocks = VGroup()
        for i, (txt, col) in enumerate([("conv", BLUE), ("conv\nBN\nReLU", RED_B), ("conv\nBN\nReLU", RED_B),
                                       ("···", WHITE), ("conv", BLUE)]):
            if txt == "···":
                blocks.add(MathTex(r"\cdots"))
                continue
            r = RoundedRectangle(width=1.1, height=1.4, corner_radius=0.1, color=col, fill_opacity=0.12)
            blocks.add(VGroup(r, Text(txt, font_size=18, line_spacing=0.8).move_to(r)))
        blocks.arrange(RIGHT, buff=0.35).shift(0.2 * DOWN + 0.4 * LEFT)
        zin = MathTex("z").next_to(blocks, LEFT, buff=0.6)
        plus = MathTex(r"+").next_to(blocks, RIGHT, buff=0.5)
        xout = MathTex(r"\widehat x").next_to(plus, RIGHT, buff=0.5)
        arrows = VGroup(Arrow(zin.get_right(), blocks.get_left(), buff=0.1),
                        Arrow(blocks.get_right(), plus.get_left(), buff=0.1),
                        Arrow(plus.get_right(), xout.get_left(), buff=0.1))
        skip = CurvedArrow(zin.get_top() + 0.1 * UP, plus.get_top() + 0.1 * UP, angle=-PI / 6, color=GREY_B)
        skip_t = Text("residual: predict the noise", font_size=20, color=GREY_B).next_to(skip, UP, buff=0.05)
        self.play(FadeIn(zin), LaggedStart(*[FadeIn(b) for b in blocks], lag_ratio=0.15), FadeIn(arrows),
                  FadeIn(plus), FadeIn(xout))
        self.play(Create(skip), FadeIn(skip_t))
        pros = Text("very effective, but: many parameters, no link to a model, hard to certify",
                    font_size=24, color=GREY_A).next_to(blocks, DOWN, buff=0.7)
        self.play(FadeIn(pros))
        self.add(ref("DnCNN: Zhang, Zuo, Chen, Meng & Zhang, IEEE TIP 2017"))
        self.wait(3)

    # ------------------------------------------------------------------ #
    def unfolding(self):
        head = heading("Keep the algorithm, learn its operators")
        self.play(FadeIn(head))
        lines = VGroup(
            Text("Run K iterations of a proximal algorithm = a K-layer network:", font_size=26),
            MathTex(r"\text{weights } W^{[k]} \leftarrow \text{operators } D_1^{[k]},D_2^{[k]},\quad"
                    r"\text{activation} \leftarrow \mathrm{prox}", font_size=34),
            Text("then train all layers end to end on (clean, noisy) pairs.", font_size=26),
        ).arrange(DOWN, buff=0.35).next_to(head, DOWN, buff=0.5)
        self.play(LaggedStart(*[FadeIn(m) for m in lines], lag_ratio=0.5), run_time=2.5)
        q = VGroup(
            Text("The question of the paper:", font_size=30, color=YELLOW),
            Text("if the algorithm is faster (FISTA vs ISTA, ScCP vs CP),", font_size=28),
            Text("is the unfolded network better?", font_size=28),
        ).arrange(DOWN, buff=0.2).next_to(lines, DOWN, buff=0.7)
        self.play(FadeIn(q, shift=0.2 * UP))
        facts = Text("Deep-ISTA, Deep-FISTA, Deep-CP, Deep-ScCP: K = 13 layers, |F| = 21, ≈ 14 750 parameters,"
                     " the size of a 11-layer DnCNN", font_size=20, color=GREY_A)
        facts.scale_to_fit_width(min(facts.width, 13.4)).next_to(q, DOWN, buff=0.5)
        self.play(FadeIn(facts))
        self.add(ref("LISTA: Gregor & LeCun 2010; unrolling survey: Monga, Li & Eldar 2021; "
                     "this work: Le, Pustelnik & Foare, EUSIPCO 2022"))
        self.wait(3.5)

    # ------------------------------------------------------------------ #
    def results(self):
        head = heading("Same 200 test images, same noise (σ = 50)")
        self.play(FadeIn(head))
        keys = ["gaussian", "TV", "DMS", "unfolded_ISTA", "unfolded_FISTA", "unfolded_CP", "DnCNN", "unfolded_ScCP"]
        vals = {**self.base["mean_psnr"], **self.data["mean_psnr"]}
        names = {**LABELS, **MORE}
        cols = {**COLORS, **EXTRA_COLORS}
        lo, hi = 20.0, 27.0
        axes = Axes(x_range=[0, len(keys), 1], y_range=[lo, hi, 1], x_length=11.5, y_length=4.4,
                    axis_config={"color": GREY_C, "font_size": 22}, x_axis_config={"include_ticks": False},
                    y_axis_config={"numbers_to_include": list(range(20, 28))}, tips=False).shift(0.3 * DOWN)
        self.play(Create(axes))
        bars, nums, labs = VGroup(), VGroup(), VGroup()
        for i, k in enumerate(keys):
            v = vals[k]
            base, top = axes.c2p(i + 0.5, lo), axes.c2p(i + 0.5, v)
            bar = Rectangle(width=0.95, height=top[1] - base[1], color=cols[k], fill_opacity=0.75,
                            stroke_width=0).move_to(base, aligned_edge=DOWN)
            bars.add(bar)
            nums.add(Text(f"{v:.2f}", font_size=22).next_to(bar, UP, buff=0.08))
            labs.add(Text(names[k], font_size=19, color=cols[k]).next_to(base, DOWN, buff=0.2))
        sep = DashedLine(axes.c2p(3, lo), axes.c2p(3, hi), color=GREY_D)
        tags = VGroup(Text("no learning", font_size=20, color=GREY_B).move_to(axes.c2p(1.5, hi - 0.3)),
                      Text("learned, ≈ 14 750 parameters each", font_size=20, color=GREY_B)
                      .move_to(axes.c2p(5.5, hi - 0.3)))
        self.play(FadeIn(labs), Create(sep), FadeIn(tags))
        self.play(LaggedStart(*[GrowFromEdge(b, DOWN) for b in bars], lag_ratio=0.15), run_time=3)
        self.play(FadeIn(nums))
        self.play(Indicate(bars[-1], color=YELLOW, scale_factor=1.04))
        self.add(ref("Classical methods: hyperparameters tuned on 6 training images. "
                     "Released Deep-FISTA weights: 100 epochs instead of 500. A tuned TV beats Deep-ISTA/FISTA here."))
        self.wait(3)
        self.clear()

        head = heading(f"Test image {EXAMPLE}")
        row = Group(*[self.panel(k, 1.75) for k in ["noisy", "gaussian", "TV", "DMS", "DnCNN",
                                                     "unfolded_ScCP", "clean"]]).arrange(RIGHT, buff=0.15)
        self.play(FadeIn(head), LaggedStart(*[FadeIn(m, shift=0.2 * UP) for m in row], lag_ratio=0.15))
        self.wait(3)

    # ------------------------------------------------------------------ #
    def beyond(self):
        head = heading("Where the field went next")
        self.play(FadeIn(head))
        items = VGroup(
            Text("Plug-and-play: a learned denoiser used as the prior inside a proximal algorithm",
                 font_size=24),
            Text("(e.g. DRUNet, Zhang et al., IEEE TPAMI 2021)", font_size=20, color=GREY_B),
            Text("Transformers for restoration (e.g. SwinIR 2021, Restormer 2022)", font_size=24),
            Text("Diffusion models as image priors for inverse problems", font_size=24),
            Text("These reach higher PSNR with millions of parameters;", font_size=24, color=YELLOW),
            Text("unfolded networks trade some accuracy for size, interpretability", font_size=24, color=YELLOW),
            Text("and the possibility to analyse them (e.g. Lipschitz bounds).", font_size=24, color=YELLOW),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.22).next_to(head, DOWN, buff=0.5)
        for m in items:
            self.play(FadeIn(m, shift=0.15 * RIGHT), run_time=0.7)
        self.wait(3.5)

    # ------------------------------------------------------------------ #
    def outro(self):
        self.clear()
        take = VGroup(
            Text("Takeaways", font_size=44),
            Text("1.  Priors went from local averages to edges, sparsity and contours.", font_size=26),
            Text("2.  Proximal algorithms minimise those models; acceleration has guarantees.", font_size=26),
            Text("3.  Unfolding turns an algorithm into a small, readable network.", font_size=26),
            Text("4.  Here the accelerated Deep-ScCP beats a DnCNN of the same size.", font_size=26,
                 color=YELLOW),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.35)
        take[0].align_to(take, LEFT)
        for m in take:
            self.play(FadeIn(m, shift=0.15 * UP), run_time=0.8)
        self.wait(2)
        link = Text("github.com/HoangTrieuVy/Deep-Unfolding-Networks-for-Image-Denoising",
                    font_size=22, color=BLUE_B).to_edge(DOWN, buff=0.5)
        self.play(FadeIn(link))
        self.wait(3)
