from .lines import (
    plot_horizontal_reference as plot_horizontal_reference,
    plot_line_series as plot_line_series,
)
from .style import (
    apply_sequence_colors as apply_sequence_colors,
    configure_axes_labels_and_ticks as configure_axes_labels_and_ticks,
    create_styled_axes as create_styled_axes,
    get_palette_colors as get_palette_colors,
    place_outside_right_legend as place_outside_right_legend,
    save_and_close_figure as save_and_close_figure,
)
from .types import (
    ColorSpec as ColorSpec,
    LineStyle as LineStyle,
    Marker as Marker,
    SeabornContext as SeabornContext,
    SeabornPalette as SeabornPalette,
    SeabornStyle as SeabornStyle,
    is_line_style as is_line_style,
    is_marker as is_marker,
    is_seaborn_context as is_seaborn_context,
    is_seaborn_palette as is_seaborn_palette,
    is_seaborn_style as is_seaborn_style,
)

__all__ = [
    "ColorSpec",
    "LineStyle",
    "Marker",
    "SeabornContext",
    "SeabornPalette",
    "SeabornStyle",
    "apply_sequence_colors",
    "configure_axes_labels_and_ticks",
    "create_styled_axes",
    "get_palette_colors",
    "is_line_style",
    "is_marker",
    "is_seaborn_context",
    "is_seaborn_palette",
    "is_seaborn_style",
    "place_outside_right_legend",
    "plot_horizontal_reference",
    "plot_line_series",
    "save_and_close_figure",
]
