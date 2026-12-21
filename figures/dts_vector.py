"""Vector drawing of the DTS error grid, in the look of data/dts_grid.png.

The zone boundaries are the published ones (eval_utils.DTS_UPPER / DTS_LOWER),
the same that classify the predictions; they match the reference image within
1 mg/dL. Colors, letters and the risk-grade color bar follow the image.
"""
import sys
from pathlib import Path

import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval_utils import DTS_LOWER, DTS_UPPER, dts_zones  # noqa: E402

ZONES = 'ABCDE'
VMAX = 600.0
MGDL_PER_MMOL = 18.0
# colors of the reference image, clipped to [0, 1]
COLORS = np.clip(np.array([[0.5647059, 0.72156864, 0.5019608],
                           [1.0039216, 1.0039216, 0.59607846],
                           [0.972549, 0.8156863, 0.5647059],
                           [0.9411765, 0.53333336, 0.5019608],
                           [0.78431374, 0.53333336, 0.65882355]]), 0, 1)
RISK = ['None', 'Mild', 'Moderate', 'High', 'Extreme']
# zone letters of the reference image (mg/dL)
LETTERS_TOP = [('E', 70, 550), ('D', 185, 550), ('C', 265, 550), ('B', 385, 550), ('A', 500, 550)]
LETTERS_RIGHT = [('B', 550, 350), ('C', 550, 225), ('D', 550, 150), ('E', 550, 50)]
zone_of = dts_zones


def upper_vertices(k, vmax=VMAX):
    """Boundary between zone k and k+1 above the diagonal, as (ref, pred) vertices."""
    flat, slope = DTS_UPPER[k]
    return np.array([[0, flat], [50, flat], [50 + (vmax - flat) / slope, vmax]])


def lower_vertices(k, vmax=VMAX):
    """Boundary between zone k and k+1 below the diagonal, as (ref, pred) vertices."""
    ref0, slope = DTS_LOWER[k]
    return np.array([[ref0, 0], [ref0, 50], [vmax, slope * (vmax - ref0) + 50]])


def letter_positions(vmax=VMAX):
    """Zone letters: (letter, ref, pred). The reference image positions for the
    full 0..600 grid; for a smaller range, A..E along the top edge (between the
    boundaries above the diagonal) and B..E along the right edge."""
    if vmax == VMAX:
        return LETTERS_TOP + LETTERS_RIGHT
    y = 0.92 * vmax
    xs = [50 + (y - flat) / slope for flat, slope in DTS_UPPER]   # A|B, B|C, C|D, D|E
    edges = [min(y, vmax)] + xs + [0.0]                            # right to left
    top = [(ZONES[k], (edges[k] + edges[k + 1]) / 2, y) for k in range(5)]
    x = 0.92 * vmax
    ys = [slope * (x - ref0) + 50 for ref0, slope in DTS_LOWER]
    edges = [x] + ys + [0.0]                                       # top to bottom
    right = [(ZONES[k], x, (edges[k] + edges[k + 1]) / 2) for k in range(1, 5)]
    return top + right


def draw_grid(ax, line_width=1.5, letter_size=None, mmol_axes=True, tick_size=None,
              label_size=None, labels=True, vmax=VMAX, tick_step=50, outer=None,
              ink='black', mmol_step=10):
    """Draw the zones, boundaries, diagonal, letters and axes of the reference grid.

    outer: which axis titles to draw, a subset of {'bottom', 'left', 'top', 'right'}
    (default: all when labels is True). ink: color of the ticks, tick labels,
    spines and axis titles (zone lines and letters stay black).
    mmol_step: tick step of the mmol/L axes.
    """
    ax.set_facecolor(COLORS[0])
    ax.fill([0, vmax, vmax, 0], [0, 0, vmax, vmax], color=COLORS[0], zorder=0, lw=0)
    for k in range(4):
        u = upper_vertices(k, vmax)
        ax.fill(np.r_[u[:, 0], 0], np.r_[u[:, 1], vmax], color=COLORS[k + 1], zorder=0, lw=0)
        lo = lower_vertices(k, vmax)
        ax.fill(np.r_[lo[:, 0], vmax], np.r_[lo[:, 1], 0], color=COLORS[k + 1], zorder=0, lw=0)
    for k in range(4):
        for v in (upper_vertices(k, vmax), lower_vertices(k, vmax)):
            ax.plot(v[:, 0], v[:, 1], color='black', lw=line_width, zorder=1,
                    solid_joinstyle='miter', clip_on=True)
    ax.plot([0, vmax], [0, vmax], color='black', lw=line_width, ls=(0, (3, 2.5)), zorder=1)
    for letter, x, y in letter_positions(vmax):
        ax.text(x, y, letter, ha='center', va='center', fontsize=letter_size, color='black',
                zorder=1)
    ax.set_xlim(0, vmax)
    ax.set_ylim(0, vmax)
    outer = {'bottom', 'left', 'top', 'right'} if outer is None else set(outer)
    if not labels:
        outer = set()
    ticks = np.arange(0, vmax + 1, tick_step)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    tick_len = 3.5 if tick_size is None else max(1.5, tick_size * 0.4)
    ax.tick_params(labelsize=tick_size, direction='out', colors=ink, labelcolor=ink,
                   length=tick_len, width=0.8)
    for s in ax.spines.values():
        s.set_color(ink)
        s.set_linewidth(max(0.6, line_width * 0.5))
    if 'bottom' in outer:
        ax.set_xlabel('Reference Glucose (mg/dL)', fontsize=label_size, color=ink)
    if 'left' in outer:
        ax.set_ylabel('Predicted Glucose (mg/dL)', fontsize=label_size, color=ink)
    # mmol_axes: True (top and right), False, or a subset of {'top', 'right'}
    mmol = {'top', 'right'} if mmol_axes is True else set(mmol_axes or ())
    mm = np.arange(0, vmax / MGDL_PER_MMOL + 1e-9, mmol_step)
    to_mmol = (lambda x: x / MGDL_PER_MMOL, lambda x: x * MGDL_PER_MMOL)
    if 'top' in mmol:
        top = ax.secondary_xaxis('top', functions=to_mmol)
    if 'right' in mmol:
        right = ax.secondary_yaxis('right', functions=to_mmol)
    for side in mmol:
        sec = top if side == 'top' else right
        sec.set_ticks(mm)
        sec.tick_params(labelsize=tick_size, direction='out', colors=ink,
                        labelcolor=ink, length=tick_len, width=0.8)
    if 'top' in mmol and 'top' in outer:
        top.set_xlabel('Reference Glucose (mmol/L)', fontsize=label_size, color=ink)
    if 'right' in mmol:
        if 'right' in outer:
            right.set_ylabel('Predicted Glucose (mmol/L)', fontsize=label_size, color=ink,
                             rotation=270, labelpad=label_size or 10)
        right.spines['right'].set_color(ink)
    ax.set_aspect('auto')


def draw_colorbar(fig, cax, label_size=None, title_size=None):
    """Discrete risk-grade color bar of the reference image (A at the bottom)."""
    cmap = ListedColormap(COLORS)
    norm = BoundaryNorm(np.arange(6), 5)
    cb = fig.colorbar(plt_cm_scalar(cmap, norm), cax=cax, ticks=np.arange(5) + 0.5)
    cb.set_ticklabels([f'{z}: {r}' for z, r in zip(ZONES, RISK)])
    cb.ax.tick_params(length=0, labelsize=label_size, labelcolor='black')
    cb.outline.set_edgecolor('black')
    cb.outline.set_linewidth(1.0)
    for y in range(1, 5):
        cb.ax.axhline(y, color='black', lw=1.5)
    cb.ax.yaxis.set_label_position('left')
    cb.set_label('Risk Grade', fontsize=title_size, color='black')
    return cb


def plt_cm_scalar(cmap, norm):
    import matplotlib.cm as cm
    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    return sm
