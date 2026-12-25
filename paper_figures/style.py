"""Common look of the figures: text width 6.3 in, 7 to 9 pt, embedded TrueType fonts."""
import matplotlib as mpl
mpl.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Liberation Sans', 'Arial', 'DejaVu Sans'], 'mathtext.fontset': 'custom', 'mathtext.rm': 'Liberation Sans', 'mathtext.it': 'Liberation Sans:italic',
    'font.size': 7, 'axes.titlesize': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'axes.titlelocation': 'left', 'axes.titlepad': 5, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
    'xtick.major.size': 2.6, 'ytick.major.size': 2.6, 'axes.labelpad': 2.5, 'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42, 'savefig.bbox': 'standard'})
TW = 6.3                                                                                                      # inches: text width of the manuscript
BLUE, ORANGE, GREY, GREEN, GOLD, PURPLE, DARK, YEL, CANOPY = '#1f5f99', '#c4572a', '0.50', '#2f7d4f', '#d99a00', '#7b5ea7', '#14532d', '#ffd400', '#cfe6c8'
COL = dict(tree='#8aa793', empty=GOLD, unsure=PURPLE)


def title(ax, letter, text, pad=5, dx=0.12):
    """Bold panel letter at the left edge of the axes and the title beside it."""
    f = ax.figure; p = ax.get_position(); y = p.y1 + pad / 72 / f.get_figheight(); f.text(p.x0, y, letter, fontsize=9, fontweight='bold', ha='left', va='bottom'); f.text(p.x0 + dx / f.get_figwidth(), y, text, fontsize=8, ha='left', va='bottom')


def title_at(ax, letter, text, x, pad=5, dx=0.12):
    """The same, with the letter x inches from the left edge of the figure (over the axis labels)."""
    f = ax.figure; p = ax.get_position(); y = p.y1 + pad / 72 / f.get_figheight(); w = f.get_figwidth(); f.text(x / w, y, letter, fontsize=9, fontweight='bold', ha='left', va='bottom'); f.text((x + dx) / w, y, text, fontsize=8, ha='left', va='bottom')
