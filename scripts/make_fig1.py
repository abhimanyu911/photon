#!/usr/bin/env python3
"""Fig. 1 of the CLEO 2027 summary, redrawn from a saved example.

Reads  <run folder>/fig1_example.npz  (one test pulse through the 0.29M specialist, written by the
export step of the experiment) and writes fig1.pdf and fig1.png next to it. Runs in seconds; no
model is loaded. Panels (a)-(c) use fixed numbers from the saved runs.

The run folder is $PHOTON_BASE_DIR/chiN_story, or Google Drive under Colab, or the current folder.
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch, FancyBboxPatch

RUN_DIR = os.path.join(os.environ['PHOTON_BASE_DIR'], 'chiN_story') if os.environ.get('PHOTON_BASE_DIR') else None
if RUN_DIR is None:
    try:
        from google.colab import drive
        drive.mount('/content/drive')
        RUN_DIR = '/content/drive/MyDrive/sparse-rep/chiN_story'
    except Exception as ex_:
        print('Google Drive not available, using the current folder:', ex_)
        RUN_DIR = '.'

def make_fig1(ex=None, out='fig1'):
    plt.rcParams.update({'font.size': 7, 'font.family': 'serif', 'mathtext.fontset': 'stix', 'axes.linewidth': 0.6,
                         'xtick.major.width': 0.5, 'ytick.major.width': 0.5, 'pdf.fonttype': 42})
    C1, C2, C3 = '#2a6fb0', '#c8502a', '#3d8f4f'
    fig = plt.figure(figsize=(6.5, 2.4))
    Y0, H = 0.535, 0.40                                    # top row (a)-(c): bottom and height in figure fractions

    # ---------------- (a) schematic of the tokens ----------------
    ax = fig.add_axes([0.0, 0.425, 0.335, 0.565]); ax.set_xlim(0, 10); ax.set_ylim(-0.2, 10.6); ax.axis('off')

    def plane(x0, slope, col, lab, tag, hatch):
        w, h = 2.6, 3.6; y0 = 5.6
        ax.add_patch(Rectangle((x0, y0), w, h, fc='white', ec='k', lw=0.5))
        ax.plot([x0, x0 + w], [y0 + h / 2] * 2, ls=':', c='0.6', lw=0.5)
        for k in np.linspace(-1, 1, 7):
            cx = x0 + w / 2 + k * 0.95; cy = y0 + h / 2 + slope * k * 1.25
            ax.add_patch(Rectangle((cx - 0.15, cy - 0.27), 0.30, 0.54, fc=col, ec='k', lw=0.25,
                                   alpha=0.25 + 0.75 * np.exp(-1.6 * k * k), hatch=hatch))
        ax.text(x0 + w / 2, y0 + h + 0.15, lab, ha='center', va='bottom', fontsize=7)
        ax.text(x0 + w / 2, y0 - 0.25, 'tag ' + tag, ha='center', va='top', fontsize=6.5, color=col)
    plane(0.35, 1.0, C1, r'$a_1$', '(1,0)', '')
    plane(3.65, -1.0, C2, r'$a_2$', '(0,1)', '///')
    plane(6.95, 0.0, C3, r'$a_1a_2$', '(1,1)', 'xxx')
    ax.text(0.02, 7.4, r'$\Omega$', fontsize=7, ha='left', va='center')
    ax.text(1.65, 5.62, r'$t$', fontsize=6, ha='center', va='bottom', color='0.4')
    ax.text(3.3, 7.4, '×', fontsize=8, ha='center', va='center'); ax.text(6.6, 7.4, '→', fontsize=8, ha='center', va='center')

    def box(a_, x, y, w, h, txt, fc, fs=5.9):
        a_.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.08', fc=fc, ec='k', lw=0.5))
        a_.text(x + w / 2, y + h / 2, txt, ha='center', va='center', fontsize=fs)
    box(ax, 0.4, 2.25, 4.2, 1.35, 'real stream:\n' + r'$|a_j|,\,p\ \rightarrow\ \mathcal{W}$ (phase-free)', '#eeeeee')
    box(ax, 5.4, 2.25, 4.2, 1.35, 'complex stream:\nonly equal tags add', '#e3efe5')
    box(ax, 2.6, 0.05, 4.8, 1.1, r'$A_{\rm out}=\mathcal{W}\cdot a_1^{n_1}a_2^{n_2}$', 'white')
    for (xa, ya, xb, yb) in [(2.5, 4.75, 2.5, 3.75), (7.5, 4.75, 7.5, 3.75), (2.5, 2.15, 4.0, 1.25), (7.5, 2.15, 6.0, 1.25)]:
        ax.add_patch(FancyArrowPatch((xa, ya), (xb, yb), arrowstyle='-|>', mutation_scale=6, lw=0.6, color='k'))
    ax.add_patch(FancyArrowPatch((4.7, 2.92), (5.3, 2.92), arrowstyle='-|>', mutation_scale=6, lw=0.6, color='k'))
    ax.text(0.0, 10.55, '(a)', fontsize=8, fontweight='bold', va='top')

    # ---------------- (b) representation ladder, same transformer ----------------
    ax = fig.add_axes([0.42, Y0, 0.215, H])
    steps = ['plain\ntiles', 'oblique\nRoPE', 'carrier\nframes', 'product\ntokens', 'phase\ntags']
    sfg = [1, 0.329, 0.112, 0.016, 0.011]; shg = [1, 0.898, 0.329, 0.067, 0.044]
    sfgw = [1, 0.322, 0.111, 0.015, 0.010]; shgw = [1, 0.462, 0.153, 0.032, 0.020]
    x = np.arange(5)
    ax.semilogy(x, sfg, '-o', c=C1, ms=3.2, lw=1, label='SFG')
    ax.semilogy(x, sfgw, '--o', c=C1, ms=3.2, lw=0.8, mfc='white', label=r'SFG, new $\lambda$')
    ax.semilogy(x, shg, '-s', c=C2, ms=3.2, lw=1, label='SHG')
    ax.semilogy(x, shgw, '--s', c=C2, ms=3.2, lw=0.8, mfc='white', label=r'SHG, new $\lambda$')
    ax.set_xticks(x); ax.set_xticklabels(steps, fontsize=5.4); ax.set_ylim(6e-3, 1.6)
    ax.set_xlabel('cumulative additions →', fontsize=5.8, labelpad=1)
    ax.set_ylabel('field NMSE / plain tiles', fontsize=6.3, labelpad=1)
    ax.legend(fontsize=5.4, frameon=False, loc='lower left', handlelength=2.2, labelspacing=0.15, borderpad=0.1)
    ax.tick_params(length=2, pad=1.5); ax.grid(axis='y', lw=0.3, c='0.85')
    ax.text(-0.42, 1.03, '(b)', transform=ax.transAxes, fontsize=8, fontweight='bold', va='bottom')
    ax.text(0.98, 0.97, 'same transformer', transform=ax.transAxes, ha='right', va='top', fontsize=5.8, style='italic')

    # ---------------- (c) error relative to the published surrogates ----------------
    ax = fig.add_axes([0.72, Y0, 0.275, H])
    labs = ['in-\ndist.', 'new\nchirp', 'new\nhigh $I$', 'in-\ndist.', 'new\n$T$', 'new\n$E$', 'new\nfiber']
    base = np.array([0.9757, 0.9325, 0.9132, 3.147, 9.945, 20.672, 77.325])       # LSTM (SFG) | FusionNet (FWM)
    spec = np.array([0.004527, 0.007095, 0.01595, 0.3774, 0.7101, 10.95, 11.37])  # two D64 specialists
    g96 = np.array([0.004276, 0.006952, 0.01593, 0.2869, 0.5342, 19.55, 18.28])   # one general model, D96
    g128 = np.array([0.003791, 0.006518, 0.01514, 0.2377, 0.5150, 12.48, 12.46])  # one general model, D128
    x = np.array([0, 1.1, 2.4, 4.2, 5.3, 6.4, 7.5]); w = 0.28
    ax.bar(x - w, spec / base, w, fc=C1, ec='k', lw=0.35, label='specialists (2 × 0.29M)')
    ax.bar(x, g96 / base, w, fc=C3, ec='k', lw=0.35, hatch='////', label=r'one $\chi^{(N)}$ model (0.57M)')
    ax.bar(x + w, g128 / base, w, fc='#d9b44a', ec='k', lw=0.35, hatch='....', label=r'one $\chi^{(N)}$ model (0.95M)')
    ax.axhline(1, c='k', lw=0.7, ls='--'); ax.text(-0.5, 0.8, 'baseline = 1', ha='left', va='top', fontsize=5.2)
    ax.set_yscale('log'); ax.set_ylim(2.5e-3, 3e4); ax.set_xticks(x); ax.set_xticklabels(labs, fontsize=5.4)
    ax.set_ylabel('error / baseline', fontsize=6.3, labelpad=1); ax.tick_params(length=2, pad=1.5); ax.grid(axis='y', lw=0.3, c='0.85')
    ax.axvline(3.3, c='0.6', lw=0.5)
    ax.text(1.2, 1.8, r'$\chi^{(2)}$ SFG' + '\nvs LSTM', ha='center', fontsize=5.4)
    ax.text(5.85, 1.8, r'$\chi^{(3)}$ FWM' + '\nvs FusionNet', ha='center', fontsize=5.4)
    ax.legend(fontsize=5.2, frameon=False, loc='upper left', bbox_to_anchor=(0.0, 1.04), handlelength=1.4, labelspacing=0.1, borderpad=0.1)
    ax.text(-0.22, 1.03, '(c)', transform=ax.transAxes, fontsize=8, fontweight='bold', va='bottom')

    # ---------------- (d) one test pulse through the model: token block in -> model -> prediction vs truth ----------------
    yb, hb = 0.13, 0.27
    fig.text(0.0, yb + hb - 0.035, '(d)', fontsize=8, fontweight='bold', va='bottom')
    at = fig.add_axes([0.03, yb - 0.085, 0.31, hb + 0.11]); at.set_xlim(-0.8, 31.2); at.set_ylim(0, 10); at.axis('off')
    segs = [(r'$a_1$ tiles', '(1,0)', C1, ''), (r'$a_2$ tiles', '(0,1)', C2, '///'), (r'$a_1a_2$ tiles', '(1,1)', C3, 'xxx')]
    x0 = 0.3
    for nm, tag, col, hatch in segs:
        for k in range(6):
            if k == 4:
                at.text(x0 + k * 1.45 + 0.6, 5.0, '…', ha='center', va='center', fontsize=6)
            else:
                at.add_patch(Rectangle((x0 + k * 1.45, 3.9), 1.2, 2.2, fc=col, ec='k', lw=0.35, alpha=0.8, hatch=hatch))
        at.text(x0 + 4.2, 6.6, nm + ' × 64', ha='center', va='bottom', fontsize=5.6, color=col)
        at.text(x0 + 4.2, 3.4, 'tag ' + tag, ha='center', va='top', fontsize=5.4, color=col)
        x0 += 9.3
    at.add_patch(Rectangle((x0 + 0.1, 3.9), 1.6, 2.2, fc='#dddddd', ec='k', lw=0.35))
    at.text(x0 + 0.9, 5.0, r'$\mathbf{p}$', ha='center', va='center', fontsize=6)
    at.add_patch(FancyBboxPatch((0.05, 1.9), 30.1, 6.3, boxstyle='round,pad=0.1', fc='none', ec='0.3', lw=0.6, ls='--', clip_on=False))
    at.text(15.1, 8.75, 'one concatenated token sequence', ha='center', va='bottom', fontsize=5.6, style='italic')
    at.text(15.1, 1.3, r'192 complex tiles + medium parameters $\mathbf{p}$', ha='center', va='top', fontsize=5.3)
    am = fig.add_axes([0.335, yb - 0.085, 0.385, hb + 0.11]); am.set_xlim(0, 26); am.set_ylim(0, 10); am.axis('off')
    YC, BH, BW = 4.0, 2.3, 2.8
    am.add_patch(FancyArrowPatch((0.0, YC), (1.3, YC), arrowstyle='-|>', mutation_scale=6, lw=0.7, color='k'))
    am.add_patch(FancyArrowPatch((24.7, YC), (26.0, YC), arrowstyle='-|>', mutation_scale=6, lw=0.7, color='k'))
    am.add_patch(FancyBboxPatch((1.6, 0.4), 22.8, 8.4, boxstyle='round,pad=0.1', fc='#f3f0e6', ec='k', lw=0.6))
    am.text(13.0, 8.2, 'transformer (0.29M parameters)', ha='center', va='center', fontsize=5.6, fontweight='bold')

    def layer(x, txt, fc):                                    # one sub-layer with its residual (skip) connection and adder
        am.plot([x - 0.45, x], [YC, YC], c='k', lw=0.45)
        am.add_patch(Rectangle((x, YC - BH / 2), BW, BH, fc=fc, ec='k', lw=0.4))
        am.text(x + BW / 2, YC, txt, ha='center', va='center', fontsize=4.1, linespacing=0.95)
        xa = x + BW + 0.5
        am.plot([x + BW, xa - 0.3], [YC, YC], c='k', lw=0.45)
        am.plot([x - 0.3, x - 0.3, xa, xa], [YC, YC + 1.65, YC + 1.65, YC + 0.3], c='k', lw=0.4)     # skip connection
        am.add_patch(plt.Circle((xa, YC), 0.3, fc='white', ec='k', lw=0.4, zorder=3))
        am.text(xa, YC - 0.02, '+', ha='center', va='center', fontsize=4.6, zorder=4)
        return xa + 0.3

    def group(x_lo, x_hi, title):
        am.add_patch(FancyBboxPatch((x_lo, 1.1), x_hi - x_lo, 6.1, boxstyle='round,pad=0.06', fc='white', ec='0.35', lw=0.45))
        am.text((x_lo + x_hi) / 2, 6.7, title, ha='center', va='center', fontsize=5.0, style='italic')
    group(2.0, 14.6, 'encoder block × 3')
    group(15.0, 23.9, 'decoder block × 2')
    x = layer(2.75, 'self-\nattn.', '#e3efe5')
    x = layer(x + 0.4, 'tag\nproducts', '#e3efe5')
    x = layer(x + 0.4, 'MLP', '#e3efe5')
    am.plot([x, 15.3], [YC, YC], c='k', lw=0.45)
    x = layer(15.75, 'cross-\nattn.', '#eeeeee')
    x = layer(x + 0.4, 'MLP', '#eeeeee')
    am.plot([x, 24.4], [YC, YC], c='k', lw=0.45)
    am.text(4.15, 1.95, 'oblique RoPE', ha='center', va='center', fontsize=4.3, style='italic')
    am.add_patch(FancyArrowPatch((17.15, 1.5), (17.15, YC - BH / 2), arrowstyle='-|>', mutation_scale=4, lw=0.45, color='k'))
    am.text(17.6, 1.95, 'output-tile queries', ha='left', va='center', fontsize=4.3, style='italic')

    # output: SFG intensity and phase, prediction vs split-step truth; residual strip underneath
    x0, wd, hr = 0.775, 0.16, hb * 0.38
    top = fig.add_axes([x0, yb + hr + 0.015, wd, hb - hr - 0.015]); bot = fig.add_axes([x0, yb, wd, hr])
    tph, bph = top.twinx(), bot.twinx()
    if ex is not None:
        xs, gt, pr = ex['t_ps'], ex['It_gt'], ex['It_pr']
        res = 100 * (pr - gt)
        top.plot(xs, gt, '-', c='k', lw=1.1); top.plot(xs, pr, '--', c=C2, lw=0.9)
        bot.plot(xs, res, '-', c=C2, lw=0.6); bot.axhline(0, c='k', lw=0.4)
        top.set_xlim(xs[0], xs[-1]); bot.set_xlim(xs[0], xs[-1]); top.set_ylim(0, 1.45)
        m = float(np.abs(res).max()); r0 = max(0.1, np.ceil(m * 2) / 2)          # round the range up to the next 0.5 %
        bot.set_ylim(-1.7 * r0, 1.7 * r0); bot.set_yticks([-r0, r0]); bot.set_yticklabels([f'{-r0:g}', f'{r0:g}'])
        if 'ph_gt' in ex:                                              # phase (rad), shown where intensity > 5% of peak
            ok = gt > 0.15
            pg, pp = np.where(ok, ex['ph_gt'], np.nan), np.where(ok, ex['ph_pr'], np.nan)
            off = np.nanmean(pg)                                       # the same constant is removed from both curves (display only)
            tph.plot(xs, pg - off, '-', c=C1, lw=1.0); tph.plot(xs, pp - off, '--', c='#7fb2e0', lw=0.8)
            dph = pp - pg
            bph.plot(xs, dph, '-', c=C1, lw=0.6)
            pm = float(np.nanmax(np.abs(dph))); p0 = max(0.01, float(f'{pm:.1g}'))
            bph.set_ylim(-1.7 * p0, 1.7 * p0); bph.set_yticks([-p0, p0]); bph.set_yticklabels([f'{-p0:g}', f'{p0:g}'])
            tph.locator_params(axis='y', nbins=3)
        else:
            print('note: this example file has no phase curves (ph_gt, ph_pr); rerun the full export cell to add them')
            tph.set_yticks([]); bph.set_yticks([])
        from matplotlib.lines import Line2D
        top.legend([Line2D([], [], c='k', ls='-', lw=1.0), Line2D([], [], c='k', ls='--', lw=0.9)], ['split-step', 'prediction'],
                   fontsize=4.6, frameon=False, loc='upper left', bbox_to_anchor=(-0.04, 1.06), handlelength=1.3, handletextpad=0.4,
                   labelspacing=0.1, borderpad=0.1)
        top.locator_params(axis='x', nbins=4); bot.locator_params(axis='x', nbins=4)
    else:
        top.text(0.5, 0.5, 'filled by the\nColab cell', transform=top.transAxes, ha='center', va='center', fontsize=5.0, color='0.5')
        bot.set_yticks([]); tph.set_yticks([]); bph.set_yticks([])
    top.set_yticks([0, 1]); top.set_xticklabels([])
    for a_ in (top, bot):
        a_.tick_params(length=2, pad=1.5, labelsize=5.2); a_.tick_params(axis='y', colors=C2)
    for a_ in (tph, bph):
        a_.tick_params(length=2, pad=1.5, labelsize=5.2, colors=C1)
    top.set_ylabel('SFG int.', fontsize=5.2, labelpad=2, color=C2); tph.set_ylabel('phase (rad)', fontsize=5.0, labelpad=1, color=C1)
    bot.set_ylabel('(%)', fontsize=5.0, labelpad=1, color=C2); bph.set_ylabel('(rad)', fontsize=5.0, labelpad=1, color=C1)
    bot.text(0.03, 0.93, 'residuals', transform=bot.transAxes, fontsize=4.6, va='top', style='italic')
    bot.set_xlabel('time (ps)', fontsize=5.8, labelpad=1)
    fig.align_ylabels([top, bot]); fig.align_ylabels([tph, bph])
    fig.savefig(out + '.pdf'); fig.savefig(out + '.png', dpi=200)
    return fig

EX = dict(np.load(os.path.join(RUN_DIR, 'fig1_example.npz')))
print('example: test sample', int(EX['sample_index']), '| field NMSE %.2e (median of the in-distribution SFG test set)' % float(EX['field_nmse']))
plt.rcdefaults()
make_fig1(EX, out=os.path.join(RUN_DIR, 'fig1'))
plt.show()
print('saved:', os.path.join(RUN_DIR, 'fig1.pdf'), '|', os.path.join(RUN_DIR, 'fig1.png'))