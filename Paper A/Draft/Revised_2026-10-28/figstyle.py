"""Manuscript figure style (6 Oct 2026), applied before any figure code runs.

Rules requested for the submission figures:
  * no figure-level title (Figure.suptitle is disabled; panel titles a, b, ... are kept);
  * every text element at least 9 pt at printed size (captions are 9.5 pt);
  * at most two columns of panels (1×3 / 1×4 / 2×3 grids are re-flowed into two columns);
  * figures drawn at their printed width (6.6 in portrait, 9.0 in landscape) and saved at 300 dpi,
    so the builder can insert them at native size without rescaling the fonts.
The plotted data and analysis code are unchanged; only layout and typography are overridden.
"""
import math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.text as mtext
import matplotlib.figure as mfig

MIN_PT = 9.0
WIDTH_IN = 6.35        # drawing width; tight bbox adds ~0.2 in, giving <= 6.6 in printed
ROW_IN = 2.35          # height per panel row for re-flowed / rescaled grids


def apply(width_in=WIDTH_IN):
    plt.rcParams.update({
        'font.size': 9.5, 'axes.titlesize': 9.5, 'axes.labelsize': 9.5, 'xtick.labelsize': 9, 'ytick.labelsize': 9,
        'legend.fontsize': 9, 'legend.title_fontsize': 9, 'figure.titlesize': 9.5, 'savefig.dpi': 300,
        'figure.dpi': 100, 'axes.titleweight': 'bold', 'pdf.fonttype': 42})

    orig_set = mtext.Text.set_fontsize

    def set_fontsize(self, fontsize):
        if isinstance(fontsize, (int, float)) and fontsize < MIN_PT:
            fontsize = MIN_PT
        return orig_set(self, fontsize)
    mtext.Text.set_fontsize = set_fontsize
    mtext.Text.set_size = set_fontsize

    orig_init = mtext.Text.__init__

    def text_init(self, *a, **k):
        orig_init(self, *a, **k)
        if self.get_fontsize() < MIN_PT:
            orig_set(self, MIN_PT)
    mtext.Text.__init__ = text_init

    mfig.Figure.suptitle = lambda self, *a, **k: None

    import textwrap
    orig_ftext = mfig.Figure.text

    def ftext(self, x, y, s, *a, **k):   # wrap long footnotes so they never widen the figure
        nl = chr(10)
        s = nl.join(textwrap.fill(line, 95) for line in str(s).split(nl))
        return orig_ftext(self, x, y, s, *a, **k)
    mfig.Figure.text = ftext

    orig_subplots = plt.subplots

    def subplots(nrows=1, ncols=1, *a, figsize=None, **k):
        if ncols > 2:
            n = nrows * ncols
            r2 = math.ceil(n / 2)
            k.pop('sharex', None); k.pop('sharey', None)
            fig, axs = orig_subplots(r2, 2, figsize=(width_in, ROW_IN * r2 + .3), **k)
            flat = list(np.ravel(axs))
            for ax in flat[n:]:
                ax.remove()
            out = np.array(flat[:n], dtype=object)
            out = out.reshape((nrows, ncols)) if nrows > 1 else out
            return fig, out
        if figsize is not None:
            w, h = figsize
            if w > width_in:   # legacy figures drawn wider than the page: keep >= ROW_IN per panel row
                figsize = (width_in, min(9.0, max(h * width_in / w, ROW_IN * nrows * 0.95)))
        return orig_subplots(nrows, ncols, *a, figsize=figsize, **k)
    plt.subplots = subplots
    orig_figure = plt.figure

    def subplots_native(nrows=1, ncols=1, figsize=None, layout=None, **k):   # own printed size (landscape Figure 5)
        fig = orig_figure(figsize=figsize, layout=layout)
        return fig, fig.subplots(nrows, ncols, **k)
    plt.subplots_native = subplots_native

    def figure(*a, figsize=None, **k):
        if figsize is not None and figsize[0] > width_in:
            figsize = (width_in, figsize[1] * width_in / figsize[0])
        return orig_figure(*a, figsize=figsize, **k)
    plt.figure = figure

    orig_savefig = mfig.Figure.savefig

    def savefig(self, fname, *a, **k):
        k['dpi'] = 300
        k.setdefault('bbox_inches', 'tight')
        k.setdefault('facecolor', 'white')
        if self.get_layout_engine() is None:
            try:
                self.tight_layout()
            except Exception:
                pass
        out = orig_savefig(self, fname, *a, **k)
        if k.get('bbox_inches') == 'tight':
            export_panels(self, fname, orig_savefig)
        return out
    mfig.Figure.savefig = savefig


def _panel_axes(fig):
    """Content axes of a figure in reading order, with their panel letters."""
    import re
    axs = []
    for ax in fig.axes:
        if ax.get_label() == '<colorbar>' or not ax.get_visible():
            continue
        if not ax.axison and not (ax.lines or ax.patches or ax.texts or ax.images or ax.collections):
            continue                                            # empty or legend-only cell
        axs.append(ax)
    if len(axs) < 2:
        return []
    axs.sort(key=lambda a: (-round(a.get_position().y1, 2), round(a.get_position().x0, 2)))
    titled = [(ax, re.match(r'^([a-z])\s', ax.get_title(loc='left') or ax.get_title())) for ax in axs]
    if not any(m for _, m in titled):                           # no lettered titles: one panel per axes
        return [(('abcdefghijklmnopqrstuvwxyz'[i] if i < 26 else str(i + 1)), [ax]) for i, ax in enumerate(axs)]
    groups = {ax: [ax] for ax, m in titled if m}
    for ax, m in titled:                                        # untitled axes (e.g. a strip under a panel) join
        if m:                                                   # the lettered panel directly above them
            continue
        pos = ax.get_position()
        above = [g for g in groups if abs(g.get_position().x0 - pos.x0) < 0.03 and g.get_position().y0 >= pos.y1 - 0.02]
        if above:
            groups[min(above, key=lambda g: g.get_position().y0 - pos.y1)].append(ax)
    return [(re.match(r'^([a-z])\s', g.get_title(loc='left') or g.get_title()).group(1), members) for g, members in groups.items()]


def export_panels(fig, fname, saver):
    """Save every panel of a multi-panel figure as its own PNG (figures/panels/<Figure>_<letter>.png), cropped to the
    panel's axes, ticks, labels and title, at the same 300 dpi and font sizes as the full figure."""
    from pathlib import Path
    from matplotlib.transforms import Bbox
    p = Path(str(fname))
    if not p.stem.startswith('Figure_') or p.suffix != '.png':
        return
    panels = _panel_axes(fig)
    if not panels:
        return
    d = p.parent / 'panels'; d.mkdir(exist_ok=True)
    for old in d.glob(f'{p.stem}_*.png'):
        old.unlink()
    r = fig.canvas.get_renderer()
    for letter, members in panels:
        bb = Bbox.union([m.get_tightbbox(r) for m in members])
        for cb in fig.axes:                                     # keep a colorbar attached to this panel
            if cb.get_label() == '<colorbar>':
                cbb = cb.get_tightbbox(r)
                if cbb.y0 < bb.y1 and cbb.y1 > bb.y0 and 0 <= cbb.x0 - bb.x1 < 80:
                    bb = Bbox.union([bb, cbb])
        bb = bb.transformed(fig.dpi_scale_trans.inverted()).padded(0.06)
        saver(fig, d / f'{p.stem}_{letter}.png', dpi=300, bbox_inches=bb, facecolor='white')
    for i, leg in enumerate(fig.legends):                       # figure-level key shared by the panels
        bb = leg.get_window_extent(r).transformed(fig.dpi_scale_trans.inverted()).padded(0.06)
        saver(fig, d / f'{p.stem}_legend{"" if i == 0 else i + 1}.png', dpi=300, bbox_inches=bb, facecolor='white')
