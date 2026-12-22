"""Generate immutable channel/sample shards and verify saved inputs."""

import os

import numpy as np
import torch

from mimo64_lab import settings as S
from mimo64_lab.configuration import (
    check_spec,
    initialize,
    rows_with_split,
    specification,
)
from denoiserx_lab.workflow import capture
from wp_study.core import checksum, digest, read_json, write_json
from wp_study.locking import lock
from wp_study.physics import channel, environment


def save_npz(path, tensors):
    """Flush a numeric snapshot before atomically replacing its destination."""
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(
            f, **{k: v.detach().cpu().numpy() for k, v in tensors.items()}
        )
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def generate(dataset=True):
    """Resume checksum-verified shards while holding exclusive writer ownership."""
    root = initialize()
    with lock(root, recover_dead_local=S.RECOVER_DEAD_LOCAL_LOCK):
        spec = check_spec(root)
        records = []
        # Channel-group splitting happens before payload/noise trials.
        for row, split in rows_with_split(spec["config"]):
            sim, meta = channel(spec["config"], row, root)
            if not dataset:
                continue
            folder = root / "samples"
            folder.mkdir(exist_ok=True)
            # Store effective H once per channel; each shard refers to its hash.
            effective = root / "channels" / row["channel_id"] / "effective.npz"
            effective_meta = effective.with_suffix(".meta.json")
            if effective_meta.exists():
                if checksum(effective) != read_json(effective_meta)["sha256"]:
                    raise ValueError("Effective channel checksum mismatch")
            else:
                save_npz(effective, {"h_true": sim.true_channel(sim.h_frozen)})
                write_json(effective_meta, dict(sha256=checksum(effective)))
            # Deterministic identity/seeds make interrupted shard generation repeatable.
            for snr in spec["snrs"]:
                key = digest([row["id"], snr, spec["slots"]])[:24]
                path = folder / f"{key}.npz"
                sidecar = path.with_suffix(".meta.json")
                if sidecar.exists():
                    rec = read_json(sidecar)
                    if checksum(path) != rec["sha256"]:
                        raise ValueError(f"Sample checksum mismatch: {path.name}")
                else:
                    seed = int(key[:8], 16) % (2**31 - 1)
                    torch.manual_seed(seed)
                    np.random.seed(seed)
                    import sionna.phy

                    sionna.phy.config.seed = seed
                    sample = capture(sim, spec["slots"], snr)
                    sample.pop("h_true")  # The shared effective.npz already stores it.
                    save_npz(path, sample)
                    rec = dict(
                        file=str(path.relative_to(root)),
                        sha256=checksum(path),
                        effective=str(effective.relative_to(root)),
                        effective_sha256=read_json(effective_meta)["sha256"],
                        row=row,
                        split=split,
                        snr_db=snr,
                        slots=spec["slots"],
                        channel_sha256=meta["sha256"],
                        seed=seed,
                    )
                    write_json(sidecar, rec)
                records.append(rec)
                print(
                    f"{split}: {row['channel']} {row['modulation']} SNR={snr}; shards={len(records)}",
                    flush=True,
                )
        if dataset:
            write_json(
                root / "manifest.json",
                dict(
                    spec=spec, records=records, complete=True, environment=environment()
                ),
            )
        size = sum(p.stat().st_size for p in root.rglob("*.npz"))
        print(f"Saved arrays: {size / 2**20:.1f} MiB", flush=True)
    return root


def load_sample(root, record):
    """Verify both stored files and move numeric arrays to the selected device."""
    result = {}
    for key, sha in (("file", "sha256"), ("effective", "effective_sha256")):
        path = root / record[key]
        if checksum(path) != record[sha]:
            raise ValueError(f"Checksum mismatch: {path.name}")
        with np.load(path, allow_pickle=False) as data:
            result.update(
                {k: torch.as_tensor(v.copy(), device=S.DEVICE) for k, v in data.items()}
            )
    return result


def manifest(root):
    """Require a completed bank with exactly the current data specification."""
    data = read_json(root / "manifest.json")
    if not data["complete"] or data["spec"] != specification():
        raise ValueError("Complete matching dataset required")
    return data
