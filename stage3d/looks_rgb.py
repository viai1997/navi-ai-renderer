"""Colour names without Blender (shared by model.py and looks.py)."""
HEX = {"red": "#e0393e", "orange": "#f58a2c", "yellow": "#ffd23f", "green": "#3fbf5f", "teal": "#23d5b5", "cyan": "#4cc9f0", "blue": "#2f7de1", "navy": "#14304f",
       "purple": "#8e5bd9", "pink": "#f28ab2", "white": "#f2f4f8", "grey": "#8a93a0", "gray": "#8a93a0", "black": "#15181d", "brown": "#7a4a2b", "tan": "#caa27a",
       "cream": "#f3e6c8", "gold": "#e8b23a", "silver": "#c8ced8", "dark": "#1c232e", "lime": "#a4d93f", "magenta": "#d9409a", "beige": "#dcc7a1"}
_lin = lambda x: x / 12.92 if x <= .04045 else ((x + .055) / 1.055) ** 2.4


def rgb(c, d=(.35, .35, .4)):
    """'red', '#rrggbb' or [r,g,b] (0..1 or 0..255) -> linear rgb."""
    try:
        if isinstance(c, str): c = HEX.get(c.strip().lower(), c.strip()).lstrip("#"); return tuple(_lin(int(c[i:i + 2], 16) / 255) for i in (0, 2, 4))
        c = [float(x) for x in c[:3]]; c = [x / 255 for x in c] if max(c) > 1.001 else c; return tuple(_lin(max(0, x)) for x in c)
    except Exception: return d
