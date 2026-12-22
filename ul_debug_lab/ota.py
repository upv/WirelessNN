"""View the existing public measured frequency snapshots without inventing IQ."""

import numpy as np

from nr_ul_sim.ota_sample import load_ota_sample
from .gallery import channel_panels, index, save_figure
from .storage import write_json


def render_ota(source, root, open_browser=False):
    import matplotlib.pyplot as plt

    if source is None:
        raise ValueError("SOURCE must be the public OTA sample directory")
    sample = load_ota_sample(source)
    a = sample.arrays
    channel_panels(
        root,
        {
            "Recorded LS": a["channel_ls"][0, 0, 0, 0],
            "Recorded OAI estimate": a["channel_oai"][0, 0, 0, 0],
        },
        "Measured frequency snapshot: pair=0, UE=0, layer=0, RX=0; no true H",
    )
    fig, axis = plt.subplots(figsize=(10, 4))
    im = axis.imshow(np.abs(a["received"][0, 0]), origin="lower", aspect="auto")
    axis.set(
        title="Measured allocated grid |Y|, pair=0 RX=0",
        xlabel="Allocated subcarrier",
        ylabel="Recorded OFDM symbol",
    )
    fig.colorbar(im, ax=axis)
    save_figure(fig, root, "measured_grid.png")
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
