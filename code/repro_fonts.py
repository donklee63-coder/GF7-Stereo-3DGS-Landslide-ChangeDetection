"""Choose an installed Chinese typeface or use an explicit font file for figures."""

import os
from pathlib import Path

from matplotlib.font_manager import FontProperties, fontManager


def plot_font():
    configured = os.getenv("GF7_PLOT_FONT")
    if configured:
        font = Path(configured).expanduser()
        fontManager.addfont(font)
        return FontProperties(fname=font).get_name()

    installed = {font.name for font in fontManager.ttflist}
    for name in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Source Han Sans SC", "PingFang SC"):
        if name in installed:
            return name
    return "sans-serif"
