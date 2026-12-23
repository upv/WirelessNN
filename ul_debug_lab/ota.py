"""View the existing public measured frequency snapshots without inventing IQ.

``MODE = "ota_snapshot"`` of the debugger. The public OTA sample (see
``nr_ul_sim.ota_sample``) holds already demodulated allocated grids and the
gNB's recorded channel estimates, but no time IQ, reference channel or
reference TBs, so this path only plots and never decodes or counts BLER/NMSE.
"""

import numpy as np

from nr_ul_sim.ota_sample import load_ota_sample
from .gallery import channel_panels, index, save_figure
from .storage import write_json


def render_ota(source, root, open_browser=False):
    """Plot recorded LS/OAI channels and |Y| of pair 0, write metrics and gallery.

    Args:
        source: public OTA sample directory.
        root: new output directory of this run.
        open_browser: open the HTML gallery when done.

    Returns:
        dict(output, gallery, metrics); metrics hold counts only, bler/nmse None.
    """
    import matplotlib.pyplot as plt

    if source is None:
        raise ValueError("SOURCE must be the public OTA sample directory")
    sample = load_ota_sample(source)
    a = sample.arrays
    # channel_ls / channel_oai: [pair, UE, L, RX, T, F] (UE/layer before RX,
    # unlike the Sionna layout); the panels show [T, F] of pair 0, UE 0, L 0, RX 0.
    channel_panels(
        root,
        {
            "Recorded LS": a["channel_ls"][0, 0, 0, 0],
            "Recorded OAI estimate": a["channel_oai"][0, 0, 0, 0],
        },
        "Measured frequency snapshot: pair=0, UE=0, layer=0, RX=0; no true H",
    )
    # received: [pair, RX, T, F]; |Y| of pair 0, RX 0.
    fig, axis = plt.subplots(figsize=(10, 4))
    im = axis.imshow(np.abs(a["received"][0, 0]), origin="lower", aspect="auto")
    axis.set(
        title="Measured allocated grid |Y|, pair=0 RX=0",
        xlabel="Allocated subcarrier",
        ylabel="Recorded OFDM symbol",
    )
    fig.colorbar(im, ax=axis)
    save_figure(fig, root, "measured_grid.png")
    # The pairs were selected with both original CRCs passing, so a CRC count
    # here is not an unbiased BLER estimate.
    rows = dict(
        source_kind="measured_frequency_snapshot",
        pairs=len(a["pair_id"]),
        original_crc_passes=int(a["original_crc_ok"].sum()),
        selected_successful_pairs=True,
        bler=None,
        nmse=None,
        limitation="No time IQ, full grant/DMRS sequence, reference channel or independent TBs. No new decode; selected CRC is not BLER.",
    )
    write_json(root / "metrics.json", rows)
    gallery = index(
        root, "Recorded OTA snapshots (not an IQ replay)", rows, open_browser
    )
    print(f"Gallery: {gallery}")
    return dict(output=root, gallery=gallery, metrics=rows)
