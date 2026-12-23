"""Display saved evaluation figures without rerunning simulation or decoding."""

from html import escape
from pathlib import Path


def show_results(directory, show=True):
    """Write directory/plots.html from the saved PNGs and optionally show them.

    With ``show`` and an interactive backend, one window per
    (family, modulation) shows the BLER and NMSE images side by side.

    Returns:
        Path of plots.html.
    """
    import matplotlib
    import matplotlib.pyplot as plt

    directory = Path(directory)
    files = sorted(directory.glob("bler_*.png")) + sorted(directory.glob("nmse_*.png"))
    if not files:
        raise FileNotFoundError(
            f"No BLER/NMSE images found in {directory}; run evaluation first"
        )
    gallery = directory / "plots.html"
    cards = "\n".join(
        f"<figure><figcaption>{escape(p.stem)}</figcaption>"
        f'<img src="{escape(p.name, quote=True)}" alt="{escape(p.stem)}"></figure>'
        for p in files
    )
    gallery.write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        "<title>BLER and NMSE results</title><style>body{font-family:sans-serif;margin:2rem}"
        "figure{display:inline-block;margin:1rem;vertical-align:top}img{max-width:100%;width:700px}"
        "</style><h1>BLER and NMSE results</h1>" + cards + "</html>",
        encoding="utf-8",
    )
    print(f"Plot gallery: {gallery.resolve()}", flush=True)
    for path in files:
        print(f"Figure: {path.resolve()}", flush=True)
    if not show:
        return gallery
    backend = str(matplotlib.get_backend()).lower()
    if backend in {"agg", "pdf", "ps", "svg", "template", "cairo", "pgf"}:
        print(
            f"Backend {backend} cannot open plot windows. Open the saved PNGs or plots.html "
            "in your IDE/browser, or use run_show_results.py on a machine with a graphical backend.",
            flush=True,
        )
        return gallery
    figures = []
    try:
        cases = sorted({p.stem.split("_", 1)[1] for p in files})
        for case in cases:
            fig, axes = plt.subplots(1, 2, figsize=(14, 5))
            figures.append(fig)
            fig.suptitle(case)
            for ax, metric in zip(axes, ("bler", "nmse")):
                path = directory / f"{metric}_{case}.png"
                if path.exists():
                    ax.imshow(plt.imread(path))
                ax.set_axis_off()
            fig.tight_layout()
        # Interactive IDEs may otherwise return immediately and lose every figure.
        plt.show(block=True)
    except (ImportError, RuntimeError, OSError) as exc:
        for fig in figures:
            plt.close(fig)
        print(
            f"Could not open plot windows: {exc}. Saved PNGs and gallery remain available.",
            flush=True,
        )
    # Do not close successfully displayed figures: IDE plot panes can be nonblocking.
    return gallery
