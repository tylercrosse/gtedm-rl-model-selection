"""
Figure sizing utilities for EDM article class.

This module provides functions to calculate figure dimensions that avoid
scaling artifacts when included in LaTeX documents. Figures created at
exactly the target size render with crisp text at the intended font size.

EDM Article Class Dimensions (from edm_article.cls):
    - \\textwidth = 42pc = 504pt ≈ 6.97 inches
    - \\columnsep = 2pc = 24pt ≈ 0.33 inches
    - Column width = (504 - 24) / 2 = 240pt ≈ 3.32 inches

Usage:
    from figure_utils import set_size, RCPARAMS

    # Single-column figure
    fig, ax = plt.subplots(figsize=set_size('column'))
    plt.rcParams.update(RCPARAMS['column'])

    # Full-width figure
    fig, ax = plt.subplots(figsize=set_size('text'))
    plt.rcParams.update(RCPARAMS['text'])

    # Two subfigures side-by-side in one column
    fig, ax = plt.subplots(figsize=set_size('column', fraction=0.48))
    plt.rcParams.update(RCPARAMS['half'])
"""

# =============================================================================
# CONSTANTS
# =============================================================================

# LaTeX points to inches conversion
INCHES_PER_PT = 1 / 72.27

# EDM article class dimensions (in points)
# From edm_article.cls: \textwidth 42pc, \columnsep 2pc
# 1 pica = 12 points
TEXTWIDTH_PT = 42 * 12  # 504pt
COLUMNSEP_PT = 2 * 12   # 24pt
COLUMNWIDTH_PT = (TEXTWIDTH_PT - COLUMNSEP_PT) / 2  # 240pt

# Common document widths (in points) for reference
DOC_WIDTHS = {
    'edm': TEXTWIDTH_PT,           # EDM article full width
    'edm_text': TEXTWIDTH_PT,      # Alias
    'edm_column': COLUMNWIDTH_PT,  # EDM single column
    'text': TEXTWIDTH_PT,          # Generic alias
    'column': COLUMNWIDTH_PT,      # Generic alias
    'thesis': 426.79135,           # Common thesis width
    'beamer': 307.28987,           # Beamer presentation
}

# Golden ratio for aesthetic height calculation
GOLDEN_RATIO = (5**0.5 - 1) / 2  # ≈ 0.618

# Common aspect ratios
ASPECT_RATIOS = {
    'wide': 0.5,                   # Wide format (2:1)
    'video': 9/16,                 # = 0.5625, 16:9 widescreen
    'golden': GOLDEN_RATIO,        # ≈ 0.618, aesthetically pleasing default
    'square': 1.0,                 # Square (for heatmaps, confusion matrices)
    'tall': 1.2,                   # Taller than wide
}


# =============================================================================
# FIGURE SIZING FUNCTION
# =============================================================================

def set_size(width='column', fraction=1.0, aspect='golden', subplots=(1, 1)):
    """
    Calculate figure dimensions to avoid scaling in LaTeX.

    Creates figures at exactly the size they'll appear in the document,
    so text renders at the intended size without scaling artifacts.

    Parameters
    ----------
    width : float or str
        Target width. Can be:
        - A string key from DOC_WIDTHS ('column', 'text', 'edm', etc.)
        - A numeric value in points
    fraction : float, optional
        Fraction of width for the figure. Default 1.0.
        Use 0.48 for two side-by-side subfigures, 0.32 for three.
    aspect : float or str, optional
        Aspect ratio (height/width). Can be:
        - A string key from ASPECT_RATIOS ('golden', 'square', 'wide', etc.)
        - A numeric value
        Default 'golden' (≈ 0.618).
    subplots : tuple of (rows, cols), optional
        Number of subplot rows and columns. Adjusts height proportionally.
        Default (1, 1).

    Returns
    -------
    tuple of (width_inches, height_inches)
        Figure dimensions in inches for use with plt.subplots(figsize=...).

    Examples
    --------
    # Single-column figure with golden ratio
    >>> set_size('column')
    (3.32, 2.05)

    # Full-width figure
    >>> set_size('text')
    (6.97, 4.31)

    # Half-column subfigure
    >>> set_size('column', fraction=0.48)
    (1.60, 0.99)

    # Square heatmap spanning full width
    >>> set_size('text', aspect='square')
    (6.97, 6.97)

    # 2x2 subplot grid
    >>> set_size('text', subplots=(2, 2))
    (6.97, 8.62)
    """
    # Resolve width
    if isinstance(width, str):
        if width not in DOC_WIDTHS:
            valid = ', '.join(DOC_WIDTHS.keys())
            raise ValueError(f"Unknown width '{width}'. Valid options: {valid}")
        width_pt = DOC_WIDTHS[width]
    else:
        width_pt = float(width)

    # Resolve aspect ratio
    if isinstance(aspect, str):
        if aspect not in ASPECT_RATIOS:
            valid = ', '.join(ASPECT_RATIOS.keys())
            raise ValueError(f"Unknown aspect '{aspect}'. Valid options: {valid}")
        aspect_ratio = ASPECT_RATIOS[aspect]
    else:
        aspect_ratio = float(aspect)

    # Calculate dimensions
    fig_width_pt = width_pt * fraction
    fig_width_in = fig_width_pt * INCHES_PER_PT

    # Adjust height for subplots: more rows = taller, more cols = shorter
    rows, cols = subplots
    fig_height_in = fig_width_in * aspect_ratio * (rows / cols)

    return (fig_width_in * 2, fig_height_in * 2)


# =============================================================================
# FONT SIZE CONFIGURATIONS
# =============================================================================

# Font sizes calibrated for each figure width
# These sizes will appear correctly WITHOUT scaling in the final PDF
RCPARAMS = {
    # Full-width figures (figure* environment, width=\textwidth)
    # Minimal scaling, so smaller fonts are fine
    "full": {
        "font.size": 13,
        "axes.titlesize": 14,
        "axes.labelsize": 13,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 12,
        "figure.titlesize": 14,
    },
    # Single-column figures (figure environment, width=\columnwidth)
    "column": {
        "font.size": 13,
        "axes.titlesize": 14,
        "axes.labelsize": 13,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 12,
        "figure.titlesize": 14,
    },
    # Half-column (two subfigures side-by-side)
    "half": {
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "figure.titlesize": 12,
    },
    # Third-column (three subfigures side-by-side)
    # This is VERY tight - consider if you really need 3 across
    "third": {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "figure.titlesize": 11,
    },
}

# Aliases
RCPARAMS['full'] = RCPARAMS['text']
RCPARAMS['edm_text'] = RCPARAMS['text']
RCPARAMS['edm_column'] = RCPARAMS['column']


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================

def get_figsize_and_rcparams(width='column', fraction=1.0, aspect='golden',
                              subplots=(1, 1)):
    """
    Get both figsize and rcParams for a figure configuration.

    Returns
    -------
    tuple of (figsize, rcparams)
        figsize: tuple for plt.subplots(figsize=...)
        rcparams: dict for plt.rcParams.update(...)

    Example
    -------
    figsize, rcparams = get_figsize_and_rcparams('column')
    plt.rcParams.update(rcparams)
    fig, ax = plt.subplots(figsize=figsize)
    """
    figsize = set_size(width, fraction, aspect, subplots)

    # Select rcparams based on effective width
    if isinstance(width, str) and width in ('text', 'edm', 'edm_text', 'full'):
        rcparams = RCPARAMS['text']
    elif fraction <= 0.35:
        rcparams = RCPARAMS['third']
    elif fraction <= 0.52:
        rcparams = RCPARAMS['half']
    else:
        rcparams = RCPARAMS['column']

    return figsize, rcparams


def print_dimensions():
    """Print all standard figure dimensions for reference."""
    print("EDM Article Class Figure Dimensions")
    print("=" * 50)
    print(f"Full text width: {TEXTWIDTH_PT:.0f}pt = {TEXTWIDTH_PT * INCHES_PER_PT:.2f}in")
    print(f"Column width:    {COLUMNWIDTH_PT:.0f}pt = {COLUMNWIDTH_PT * INCHES_PER_PT:.2f}in")
    print(f"Column sep:      {COLUMNSEP_PT:.0f}pt = {COLUMNSEP_PT * INCHES_PER_PT:.2f}in")
    print()
    print("Standard Figure Sizes (golden ratio):")
    print("-" * 50)
    for name in ['text', 'column']:
        w, h = set_size(name)
        print(f"  {name:12} {w:.2f}\" × {h:.2f}\"")
    for frac, label in [(0.48, 'half (×2)'), (0.32, 'third (×3)')]:
        w, h = set_size('column', fraction=frac)
        print(f"  {label:12} {w:.2f}\" × {h:.2f}\"")


if __name__ == '__main__':
    print_dimensions()
