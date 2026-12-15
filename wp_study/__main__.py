"""Run with python -m wp_study; all durable artifacts use relative paths."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import asdict
import os
from pathlib import Path
import shutil
import sys
import time

from .core import checksum, config, digest, plan, read_json, search, write_json


@contextmanager
def lock(root):
    """One writer per output directory. Use distinct directories for workers."""
    path = root/".writer.lock"
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        raise RuntimeError(f"Writer lock exists: {path}. Remove only after verifying no writer is running.") from None
    try:
        with os.fdopen(fd, "w") as f:
            f.write(str(os.getpid()))
        yield
    finally:
        path.unlink()


def initialize(root, cfg):
    path = root/"study.json"
    if path.exists():
        existing = read_json(path)
        if existing["config"] != cfg or existing["config_sha256"] != digest(cfg):
            raise ValueError("Output configuration differs; use a new output directory")
    else:
        write_json(path, dict(config=cfg, config_sha256=digest(cfg), simulator_base_revision="633af49", schema=1))
        write_json(root/"plan.json", plan(cfg))


def merge(root, sources, cfg):
    """Copy validated complete artifacts; conflicting scientific results are errors."""
    allowed = {r["id"]: r for r in plan(cfg)}
    for source in sources:
        source = Path(source).resolve()
        if source == root.resolve():
            raise ValueError("Cannot merge a directory into itself")
        manifest = read_json(source/"study.json")
        if manifest["config_sha256"] != digest(cfg) or manifest["config"] != cfg:
            raise ValueError(f"Incompatible study: {source}")
        if (source/".writer.lock").exists():
            raise ValueError(f"Source has an active/stale writer lock: {source}")
        for path in sorted((source/"channels").glob("*/channel.json")):
            meta = read_json(path)
            if meta["channel_id"] not in {r["channel_id"] for r in allowed.values()}:
                raise ValueError("Unknown channel ID")
            data = path.with_name("channel.npz")
            if checksum(data) != meta["sha256"]:
                raise ValueError(f"Corrupt source channel: {data}")
            target = root/"channels"/meta["channel_id"]
            if (target/"channel.json").exists():
                if read_json(target/"channel.json")["sha256"] != meta["sha256"]:
                    raise ValueError("Conflicting channel realization; share generated channels across workers")
            else:
                target.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(data, target/"channel.npz")
                write_json(target/"channel.json", meta)
        for path in sorted((source/"results").glob("*.json")):
            row = read_json(path)
            if row["id"] not in allowed or any(row[k] != v for k, v in allowed[row["id"]].items()):
                raise ValueError("Result does not match the study plan")
            if read_json(root/"channels"/row["channel_id"]/"channel.json")["sha256"] != row["channel_sha256"]:
                raise ValueError("Result/channel mismatch")
            target = root/"results"/path.name
            if target.exists() and read_json(target) != row:
                raise ValueError(f"Conflicting result: {path.name}")
            write_json(target, row)
            (root/"failures"/path.name).unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["init", "generate", "measure", "train", "report", "all", "merge"])
    parser.add_argument("--config", type=Path, help="Required for a new study; otherwise read from output")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--limit", type=int, help="Maximum new searches/channel generations this invocation")
    parser.add_argument("--sources", nargs="*", type=Path, default=[])
    parser.add_argument("--force-train", action="store_true", help="Ignore retraining cadence (never ignore validation)")
    args = parser.parse_args(argv)
    if args.shard_count <= 0 or not 0 <= args.shard_index < args.shard_count:
        parser.error("Require 0 <= shard-index < shard-count")
    if args.limit is not None and args.limit <= 0:
        parser.error("limit must be positive")
    if args.stage == "merge" and not args.sources:
        parser.error("merge requires --sources")
    root = args.out
    if args.config:
        cfg = config(args.config)
    elif (root/"study.json").exists():
        cfg = read_json(root/"study.json")["config"]
    else:
        parser.error("New studies require --config")
    root.mkdir(parents=True, exist_ok=True)
    errors = 0
    with lock(root):
        initialize(root, cfg)
        if args.stage == "merge":
            merge(root, args.sources, cfg)
        if args.stage in ("generate", "measure", "all"):
            from .physics import Probe, channel, environment, generation_spec
            from .models import train
            from .report import report
            completed = 0
            for row in plan(cfg):
                if int(row["channel_id"], 16) % args.shard_count != args.shard_index:
                    continue
                result_path = root/"results"/(row["id"]+".json")
                if args.stage != "generate" and result_path.exists():
                    existing = read_json(result_path)
                    meta_path = root/"channels"/row["channel_id"]/"channel.json"
                    meta = read_json(meta_path)
                    if existing["channel_sha256"] != meta["sha256"] or checksum(meta_path.with_name("channel.npz")) != meta["sha256"]:
                        raise ValueError("Completed result has a corrupt or replaced channel")
                    continue
                if args.stage == "generate" and (root/"channels"/row["channel_id"]/"channel.json").exists():
                    meta_path = root/"channels"/row["channel_id"]/"channel.json"
                    meta = read_json(meta_path)
                    if (meta.get("generation_spec_sha256") != digest(generation_spec(cfg, row)) or
                            checksum(meta_path.with_name("channel.npz")) != meta["sha256"]):
                        raise ValueError("Existing channel is corrupt or incompatible")
                    continue
                print(f"{args.stage}: {row['channel']} {row['scenario']} {row['modulation']} {row['estimator']} {row['id']}", flush=True)
                start = time.monotonic()
                try:
                    sim, meta = channel(cfg, row, root, create=args.stage != "measure")
                    if args.stage != "generate":
                        probe = Probe(sim, cfg, row, root/"probes"/(row["id"]+".json"), meta["sha256"])
                        measurement = search(probe, cfg)
                        result = dict(row, **measurement, features=meta["features"],
                                      channel_sha256=meta["sha256"], simulation_config=asdict(sim.cfg),
                                      environment=environment(), elapsed_seconds=time.monotonic()-start)
                        write_json(result_path, result)
                        (root/"failures"/(row["id"]+".json")).unlink(missing_ok=True)
                        print(f"  {result['status']}: WP={result['wp_snr_db']}, interval={result['wp_interval_db']}", flush=True)
                        train(root, cfg)
                        report(root, cfg)
                    del sim
                except Exception as exc:
                    errors += 1
                    write_json(root/"failures"/(row["id"]+".json"), dict(id=row["id"], error=type(exc).__name__, message=str(exc)))
                    print(f"FAILED {row['id']}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
                completed += 1
                if args.limit and completed >= args.limit:
                    break
        if args.stage in ("all", "measure", "merge", "train"):
            from .models import train
            train(root, cfg, force=args.force_train)
        if args.stage != "init":
            from .report import report
            print(f"Report: {report(root, cfg)}", flush=True)
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
