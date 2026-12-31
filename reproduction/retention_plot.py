"""OpenBookQA, all 332 triples and three one-blank masks per triple.

Run next to openbook.py and scores.npz with
    python retention_plot.py [materials_directory] [retention.pdf]
Top rows count strict crossings. Bottom rows use winner_steps before numerical slack.
Shading is an outer bound over permitted decisions, not a confidence interval.
"""
import json
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
import numpy as np


def reader(d, tools, t, other):
    """Rebuild the hidden-column thresholds and every decision breakpoint."""
    links = tools.aligned(d['link' + t]).mean(-1)
    assert links.shape == (332, 3, 3)
    scores = np.repeat(links[:, None], 3, axis=1)
    j = np.arange(3)
    scores[:, j, :, j] = 0.
    C, gamma, _, joint, local = tools.winner_geometry(scores)
    hidden = np.stack([gamma[:, k, :, k] for k in j], axis=1)
    vote = np.stack([joint[:, k, :, k] for k in j], axis=1)
    second = np.sort(hidden, axis=2)[:, :, 1]
    valid = (C > 1.e-10) & ((vote > 0.).sum(2) == 1)
    cut = np.divide(second, C, out=np.ones_like(C), where=valid)
    cut = np.sort(np.clip(cut.ravel(), 0., 1.))
    assert len(cut) == 996 and np.isfinite(cut).all()

    # The dissenter can be any of the three columns. Only the top row restricts the
    # winner test to the missing column. Unanimous reports remain in the bottom row.
    y = ((d['expert' + t].argmax(1) == d['gold']).astype(int) -
         (d['draft'].argmax(1) == d['gold']).astype(int)).reshape(332, 3)
    reports = (tools.aligned(d['opinion' + other]).mean(-1) > 0).reshape(332, 3, 4)
    odd, mixed, choices = tools.st.decision(reports[:, :, 0].astype(int),
                                           tools.st.read(d['choice' + t][:, 0]), y)
    v = (choices['free'] * y[:, None, :]).sum(2)
    pi = np.eye(3)[odd]
    def value(votes):
        return ((votes * v[:, None, :, None]).sum(2) * pi[:, None, :]).sum(2)
    base = value(local)
    effect = value(joint) - base
    np.testing.assert_allclose(effect[~mixed], 0., atol=1.e-10)
    actual = 100 * effect.mean()
    points, lo, hi = tools.winner_steps(C, gamma, pi, v)
    lo, hi = 100 * (lo - base.mean()), 100 * (hi - base.mean())
    assert (np.diff(lo) >= -1.e-10).all() and (np.diff(hi) <= 1.e-10).all()
    assert lo.max() <= actual + 1.e-7 and hi.min() >= actual - 1.e-7
    np.testing.assert_allclose([lo[-1], hi[-1]], actual, atol=1.e-7, rtol=0)
    # Remove only changes of support with exactly zero change in both bounds.
    changed = (np.diff(lo) != 0.) | (np.diff(hi) != 0.)
    keep = np.r_[True, changed]
    return cut, points[changed], lo[keep], hi[keep], actual


def verify(curves, ref):
    """Compare with the published tables when available."""
    for t, (cut, points, lo, hi, actual) in curves.items():
        if 'threshold' in ref:
            a = ref['threshold'][t]['all']
            assert len(cut) == a['n']
            np.testing.assert_allclose(np.median(cut), a['median'], atol=1.e-8)
            for pct, rate in a['no_slack'].items():
                np.testing.assert_allclose(100 * (cut < int(pct) / 100).mean(), rate, atol=1.e-8)
        if 'forced' in ref:
            b = ref['forced'][t]['omit_feeling']
            assert (b['n'], b['masks']) == (332, 3)
            np.testing.assert_allclose(actual, b['actual']['point'], atol=1.e-8)
            widths = np.diff(np.r_[0., points, 1.])
            for key, values in [('lower', lo), ('upper', hi)]:
                np.testing.assert_allclose(values @ widths, b['area'][key], atol=1.e-8)
                for pct, row in b['retention'].items():
                    idx = np.searchsorted(points, int(pct) / 100, side='left')
                    np.testing.assert_allclose(values[idx], row[key]['point'], atol=1.e-6, rtol=0)


def stairs(points):
    # A jump at x takes effect strictly after x. Each interval keeps both
    # endpoints, including the initial vertical segment for a jump at zero.
    return np.repeat(np.r_[0., points, 1.], 2)[1:-1]


def figure(curves, output):
    """Align the attribution and decision tests at every retention fraction."""
    w, h = 469., 143.
    ink, grey, grid = '#132f3d', '#415c69', '#cfdae0'
    colors = [('25', 'Qwen2.5', '#007870', '#c5e8e2'),
              ('3', 'Qwen3', '#b94e1b', '#f9dac6')]
    config = {'font.family': 'DejaVu Sans', 'font.size': 8.5, 'pdf.fonttype': 42,
              'text.color': ink, 'xtick.color': grey, 'ytick.color': grey,
              'axes.spines.left': False, 'axes.spines.right': False, 'axes.spines.top': False,
              'axes.edgecolor': '#718a96', 'axes.linewidth': .52, 'axes.unicode_minus': True,
              'path.simplify': False, 'pdf.compression': 9}
    ideal = 1. - np.log(2.) / np.log(3.)
    with mpl.rc_context(config):
        fig = plt.figure(figsize=(w / 72, h / 72))
        def label(x, y, s, **kw):
            return fig.text(x/w, y/h, s, va='center', **kw)
        label(1, 104., 'Unique\nauthor', fontsize=9.2, weight='bold', linespacing=1.2)
        label(1, 57., 'Net gain', fontsize=9.2, weight='bold')
        label(1, 41., 'per 100\nrequests', color=grey, fontsize=8.5, linespacing=1.17)
        length = 171.
        for k, (tag, name, color, fill) in enumerate(colors):
            cut, points, lo, hi, actual = curves[tag]
            left = (78., 292.)[k]
            label(left + length/2, 136., ['(a)  Qwen2.5-7B', '(b)  Qwen3-8B'][k],
                  fontsize=10.2, ha='center', weight='bold', color=color)
            a = fig.add_axes([left/w, 85/h, length/w, 38/h])
            b = fig.add_axes([left/w, 27/h, length/w, 51.5/h])
            for ax in (a,b):
                ax.set_xlim(0., 1.)
                ax.set_axisbelow(True)
                ax.grid(axis='y', color=grid, lw=.45)
                ax.tick_params(axis='y', pad=3., length=0., labelsize=8.2)
                ax.axvline(ideal, color='#526b79', lw=.82, ls=(0, (2.3, 2.1)), zorder=2)
            a.spines['bottom'].set_visible(False)
            a.set_xticks([])
            a.set_ylim(-4,104)
            a.set_yticks([0, 50, 100], ['0%', '50%', '100%'])
            active = cut[cut < 1.]
            pct = 100 * np.arange(len(active) + 1) / len(cut)
            a.plot(stairs(active), np.repeat(pct, 2), color=color, lw=1.45,
                   zorder=4, solid_capstyle='butt')
            a.text(ideal-.039, 74., r'$\rho_3 \approx 0.37$', ha='right', va='center',
                   fontsize=8.7, color=grey)
            b.set_xticks([0., .25, .5, .75, 1.], ['0', '0.25', '0.5', '0.75', '1'])
            b.tick_params(axis='x', pad=1.75, length=2., width=.5)
            b.set_ylim(-27,14)
            b.set_yticks([-20, -10, 0, 10], ['−20', '−10', '0', '+10'])
            x, low, high = stairs(points), np.repeat(lo, 2), np.repeat(hi, 2)
            b.fill_between(x, low, high, color=fill, lw=0, zorder=1)
            b.axhline(0, color='#617987', lw=.68, zorder=2)
            b.plot(x, low, x, high, color=color, lw=.94, zorder=3,
                   solid_capstyle='butt', solid_joinstyle='round')
            b.axhline(actual, color=ink, lw=1., ls=(0,(3.,1.8)), zorder=4)
            b.plot(1., actual, 'o', ms=4.6, mec='white', mew=.65, color=ink,
                   clip_on=False, zorder=5)
            b.plot([1., 1., .934], [actual-.3, -14.5, -14.5], color=grey,
                   lw=.68, zorder=4, clip_on=False)
            b.text(.91, -14.5, f'EmoBind {actual:+.2f}', ha='right', va='center',
                   color=ink, weight='semibold', fontsize=9.)
        label((78.+463.)/2, 5.6, 'Fraction of guaranteed log score gain retained, ρ',
              ha='center', fontsize=9.)
        try:
            fig.savefig(output, format='pdf',
                        metadata={'Creator': 'Matplotlib',
                                  'Title': 'OpenBookQA attribution and net corrections by score retention',
                                  'CreationDate': None, 'ModDate': None})
        finally:
            plt.close(fig)


def draw(root, output, tools=None, ref=None):
    root = Path(root).resolve()
    if tools is None:
        if (root / 'openbook.py').is_file():
            sys.path.insert(0, str(root))
            import openbook as tools
        if tools is None or not hasattr(tools, 'winner_steps'):
            import winner_value as tools
    if ref is None:
        path = root / 'results.json'
        ref = json.loads(path.read_text()) if path.is_file() else {}
    keys = ['gold', 'draft'] + [key + t for t in ('25', '3')
                               for key in ('link', 'opinion', 'expert', 'choice')]
    with np.load(root / 'scores.npz', allow_pickle=False) as z:
        d = {key: z['openbook__' + key] for key in keys}
    curves = {t: reader(d, tools, t, other) for t, other in [('25', '3'), ('3', '25')]}
    verify(curves, ref)
    figure(curves, output)
    return curves


if __name__ == '__main__':
    draw(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parent,
         sys.argv[2] if len(sys.argv) > 2 else 'retention.pdf')
