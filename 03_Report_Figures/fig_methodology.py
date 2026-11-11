import os
# Folders produced by run_comparison.py and review_all_profile_fits.py
RESULTS_DIR = os.environ.get("RESULTS_DIR", "../02_Prediction_Model/sonuclar") + "/"
PROFILE_DIR = os.environ.get("PROFILE_DIR", "../01_Profile_Preparation/profile_fit_review_second_half") + "/"
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
plt.rcParams['font.family'] = 'Liberation Sans'
FILL = '#F1F2F4'; EDGE = '#3A3A3A'; HL = '#DDE9F3'

def canvas(wpx, hpx, dpi=100):
    fig = plt.figure(figsize=(wpx/dpi, hpx/dpi), dpi=dpi)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, wpx); ax.set_ylim(hpx, 0); ax.axis('off')
    return fig, ax

def box(ax, x, y, w, h, text, bold=True, size=26, fill=FILL, sub=None, subsize=20):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=22', fc=fill, ec=EDGE, lw=2))
    if sub is None:
        ax.text(x+w/2, y+h/2, text, ha='center', va='center', fontsize=size, fontweight='bold' if bold else 'normal', linespacing=1.35)
    else:
        ax.text(x+w/2, y+h/2-24, text, ha='center', va='center', fontsize=size, fontweight='bold', linespacing=1.35)
        ax.text(x+w/2, y+h/2+56, sub, ha='center', va='center', fontsize=subsize, color='#333333', linespacing=1.3)

def arrow(ax, x1, y1, x2, y2):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle='-|>,head_width=0.45,head_length=0.8', lw=3, color=EDGE, shrinkA=0, shrinkB=0))

def line(ax, xs, ys):
    ax.plot(xs, ys, color=EDGE, lw=3, solid_capstyle='butt')

def fig31(path):
    fig, ax = canvas(1500, 660)
    W, H = 420, 190; xs = [25, 540, 1055]; y1, y2 = 40, 360
    r1 = [('Weld deposition\nat 0°, 45° and 90°', 'Sections 3.1 and 3.3'),
          ('Optical surface\nmeasurement', 'Section 3.2'),
          ('Median profile\nof each weld', 'Sections 3.4.1–3.4.3')]
    r2 = [('Analytical fitting\nand fitted profiles', 'Sections 3.4.4–3.4.5'),
          ('Training of the\ntwo MLP versions', 'Sections 3.5–3.6'),
          ('Evaluation of the\npredicted 45° profiles', 'Section 3.7')]
    for x, (t, s) in zip(xs, r1): box(ax, x, y1, W, H, t, sub=s)
    for x, (t, s) in zip(xs, r2): box(ax, x, y2, W, H, t, sub=s)
    for i in range(2):
        arrow(ax, xs[i]+W+5, y1+H/2, xs[i+1]-5, y1+H/2)
        arrow(ax, xs[i]+W+5, y2+H/2, xs[i+1]-5, y2+H/2)
    line(ax, [xs[2]+W/2, xs[2]+W/2], [y1+H, 290]); line(ax, [xs[2]+W/2, xs[0]+W/2], [290, 290])
    arrow(ax, xs[0]+W/2, 290, xs[0]+W/2, y2-4)
    ax.text(750, 615, 'Data-only MLP and centroid-constrained MLP use the same data, architecture and settings',
            ha='center', va='center', fontsize=21)
    fig.savefig(path, dpi=100); plt.close(fig)

def fig32(path):
    fig, ax = canvas(1500, 470)
    y, h = 150, 105
    segs = [(55, 205, '20 mm', '#DDDDDD', True), (260, 495, 'First usable half', '#F1F1F1', False),
            (755, 495, 'Second usable half', HL, True), (1250, 205, '20 mm', '#DDDDDD', True)]
    for x, w, t, c, b in segs:
        ax.add_patch(Rectangle((x, y), w, h, fc=c, ec=EDGE, lw=2.5))
        ax.text(x+w/2, y+h/2, t, ha='center', va='center', fontsize=25, fontweight='bold' if b else 'normal')
    ax.text(157, 90, 'Start region\nexcluded', ha='center', va='center', fontsize=23, linespacing=1.3)
    ax.text(1352, 90, 'End region\nexcluded', ha='center', va='center', fontsize=23, linespacing=1.3)
    ax.text(507, 318, 'Not used\n(hand-drawn markings)', ha='center', va='center', fontsize=23, linespacing=1.3)
    ax.text(1002, 318, '500 cross-section\nlocations', ha='center', va='center', fontsize=23, fontweight='bold', linespacing=1.3)
    arrow(ax, 100, 412, 1410, 412)
    ax.text(755, 445, 'Welding direction', ha='center', va='center', fontsize=21)
    fig.savefig(path, dpi=100); plt.close(fig)

def fig34(path):
    fig, ax = canvas(1500, 680)
    box(ax, 360, 25, 780, 100, 'Median profile of one case', size=25)
    names = ['Parabola', 'Cosine', 'Circular arc', 'Cubic']; xs = [25, 400, 775, 1150]
    for x, n in zip(xs, names):
        box(ax, x, 225, 325, 110, n + '\nbounded fit', size=24)
        arrow(ax, 750, 128, x+162, 220)
        arrow(ax, x+162, 340, 750, 440)
    box(ax, 350, 445, 800, 105, 'Compare R² on the same 301 grid points', size=24)
    arrow(ax, 750, 553, 750, 600)
    ax.text(750, 640, 'Highest R² gives the fitted profile', ha='center', va='center', fontsize=26, fontweight='bold')
    fig.savefig(path, dpi=100); plt.close(fig)

def fig35(path):
    fig, ax = canvas(1800, 1140)
    box(ax, 220, 30, 1360, 130, '22 input values\n0° and 90° fit parameters, WFR and TS', size=27)
    arrow(ax, 900, 163, 900, 218)
    box(ax, 430, 220, 940, 125, 'Shared encoder\n22 → 32 → 16, tanh', size=27)
    line(ax, [900, 900], [345, 395]); line(ax, [460, 1340], [395, 395])
    arrow(ax, 460, 395, 460, 440); arrow(ax, 1340, 395, 1340, 440)
    box(ax, 70, 443, 780, 197, 'Profile branch\nContext 16 + position ξ + angle\nHidden layers 32 → 32 → 32', size=25)
    box(ax, 950, 443, 780, 197, 'Width branch\nContext 16 + angle\nHidden layer 16', size=25)
    arrow(ax, 460, 643, 460, 698); arrow(ax, 1340, 643, 1340, 698)
    box(ax, 120, 700, 680, 120, 'Height correction\nat each lateral position', bold=False, size=25)
    box(ax, 1000, 700, 680, 120, 'Width correction\nfor the requested angle', bold=False, size=25)
    line(ax, [460, 460], [822, 865]); line(ax, [1340, 1340], [822, 865]); line(ax, [460, 1340], [865, 865])
    arrow(ax, 900, 865, 900, 905)
    box(ax, 180, 908, 1440, 172, 'Reconstruction (Equations 3.6 and 3.7)\nInterpolation of the 0° and 90° profiles plus learned correction\nPredicted profile and width with zero-height feet', size=25)
    fig.savefig(path, dpi=100); plt.close(fig)

if __name__ == '__main__':
    fig31('fig31.png'); fig32('fig32.png'); fig34('fig34.png'); fig35('fig35.png')
