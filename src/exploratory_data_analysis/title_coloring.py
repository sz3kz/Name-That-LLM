import matplotlib.colors as mcolors
from colorhash import ColorHash


def title_color(title):
    """Normalised RGB (0-1) for a plot, from the rgb of the hash of its title."""
    r, g, b = ColorHash(title).rgb
    return (r / 255, g / 255, b / 255)


def title_cmap(title):
    """Colormap from white to the title-derived color (for heatmaps)."""
    return mcolors.LinearSegmentedColormap.from_list(
        "title_cmap", ["white", title_color(title)]
    )
