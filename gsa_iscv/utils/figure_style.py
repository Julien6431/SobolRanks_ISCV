"""Shared figure typography using the bundled Fontin Sans fonts."""

from functools import lru_cache
from pathlib import Path

import matplotlib as mpl
from matplotlib import font_manager


@lru_cache(maxsize=1)
def _register_fontin_sans():
    folder = Path(__file__).with_name("fonts")
    for variant in ("R", "I", "B", "BI"):
        font_manager.fontManager.addfont(folder / f"Fontin_Sans_{variant}_45b.otf")
    return font_manager.FontProperties(
        fname=folder / "Fontin_Sans_R_45b.otf"
    ).get_name()


def configure_figure_style():
    """Apply typography before creating figures, including math and PDF output.

    Keep these settings active during saving: Matplotlib resolves math fonts at
    render time. Fontin Sans has no Unicode minus, so ticks use its hyphen.
    """
    family = _register_fontin_sans()
    mpl.rcParams.update({
        "font.family": [family],
        "font.sans-serif": [family],
        "text.usetex": False,
        "axes.unicode_minus": False,
        "mathtext.fontset": "custom",
        "mathtext.rm": family,
        "mathtext.it": f"{family}:italic",
        "mathtext.bf": f"{family}:bold",
        "mathtext.bfit": f"{family}:bold:italic",
        "mathtext.sf": family,
        "mathtext.tt": family,
        "mathtext.cal": family,
        "mathtext.fallback": "stixsans",
        # These OpenType fonts use CFF outlines. Type 3 embeds those outlines
        # correctly; Matplotlib's Type 42 export declares them as TrueType.
        "pdf.fonttype": 3,
        "ps.fonttype": 3,
        "pdf.use14corefonts": False,
        "svg.fonttype": "path",
    })
