#!/usr/bin/env python3
"""Two-process AscendDirect READ benchmark; imports hardware packages lazily.

Compare the same N requests with merging disabled by a one-byte merge limit
against merging enabled. Both variants retain the extension's queue and use an
N-item flush threshold, so they measure the same grouping policy. A separate
short preflight checks the actual N -> 1 log before timed runs.
"""

from __future__ import annotations

import argparse
import ctypes
import datetime as dt
import json
import math
import os
import re
import signal
import socket
import statistics
import subprocess
import sys
import time
import uuid
from pathlib import Path

GUARD_BYTES = 65536
GUARD_BYTE = 165
LAYOUTS = ("contiguous", "local-gap", "remote-gap")
_LIVE: list[object] = []  # Keep buffers alive if a transfer raises/times out.


def validate_endpoint_name(name):
    """Accept only HOST:PORT; return HOST for P2PHANDSHAKE publication."""
    if not isinstance(name, str) or name.count(":") != 1:
        raise ValueError("endpoint must be HOST:PORT without IPv6 or an Ascend suffix")
    host, port = name.split(":")
    if (
        not host
        or any(character.isspace() or character in "[]/" for character in host)
        or not re.fullmatch(r"[0-9]+", port)
        or not 0 <= int(port) <= 65535
    ):
        raise ValueError("endpoint needs a nonempty HOST and decimal PORT in 0..65535")
    return host


def build_layout(descriptor_count, payload_bytes, layout, guard_bytes=GUARD_BYTES):
    if descriptor_count <= 0 or payload_bytes <= 0:
        raise ValueError("descriptor_count and payload_bytes must be positive")
    if payload_bytes % descriptor_count or layout not in LAYOUTS or guard_bytes < 0:
        raise ValueError("invalid layout, guard size, or indivisible payload")
    block = payload_bytes // descriptor_count
    if block < 64 or block % 64:
        raise ValueError("use block sizes that are positive multiples of 64 bytes")
    local_stride = block * (2 if layout == "local-gap" else 1)
    remote_stride = block * (2 if layout == "remote-gap" else 1)
    local = [guard_bytes + i * local_stride for i in range(descriptor_count)]
    remote = [guard_bytes + i * remote_stride for i in range(descriptor_count)]
    return {
        "layout": layout,
        "descriptor_count": descriptor_count,
        "payload_bytes": payload_bytes,
        "block_bytes": block,
        "local_offsets": local,
        "remote_offsets": remote,
        "lengths": [block] * descriptor_count,
        "local_required_bytes": local[-1] + block + guard_bytes,
        "remote_required_bytes": remote[-1] + block + guard_bytes,
    }


def pattern_bytes(length, offset=0):
    if length < 0 or offset < 0:
        raise ValueError("negative pattern length/offset")
    cycle = bytes(range(251))
    start = offset % len(cycle)
    return (cycle * ((start + length + 250) // 251))[start : start + length]


def expected_local_bytes(capacity, plan, guard_byte=GUARD_BYTE):
    if capacity < plan["local_required_bytes"]:
        raise ValueError("local capacity too small")
    expected = bytearray([guard_byte]) * capacity
    for local, remote, length in zip(
        plan["local_offsets"], plan["remote_offsets"], plan["lengths"], strict=True
    ):
        expected[local : local + length] = pattern_bytes(length, remote)
    return bytes(expected)


def validate_bytes(actual, plan, guard_byte=GUARD_BYTE):
    expected = expected_local_bytes(len(actual), plan, guard_byte)
    if actual != expected:
        first = next(i for i, (a, b) in enumerate(zip(actual, expected)) if a != b)
        raise RuntimeError(
            f"data/guard mismatch at local offset {first}: "
            f"got {actual[first]}, expected {expected[first]}"
        )
    return {
        "ok": True,
        "checked_bytes": len(actual),
        "pattern": "offset_mod_251",
        "guard_byte": guard_byte,
    }


def variant_environment(variant, descriptor_count, payload_bytes, proof=False):
    if variant not in ("control", "merged", "off"):
        raise ValueError("unknown variant")
    return {
        "MC_ASCEND_CONTIGUOUS_TRANSFER": "0" if variant == "off" else "1",
        # Keep this existing benchmark focused on adjacent-only coalescing,
        # regardless of an inherited production sorting setting.
        "MC_ASCEND_CONTIGUOUS_SORT": "0",
        "MC_ASCEND_CONTIGUOUS_LOG_ALL": "0",
        # Address formatting happens before VLOG filtering in the adapter.
        # Inheriting production address logging would bias the merged variant.
        "MC_ASCEND_CONTIGUOUS_LOG_ADDRESSES": "0",
        "MC_ASCEND_CONTIGUOUS_LOCAL_COPY": "0",
        # enqueue() publishes items individually: hold the worker until all N
        # items arrive, then flush on count, without waiting out this timer.
        "MC_ASCEND_CONTIGUOUS_DELAY_US": "1000000",
        "MC_ASCEND_CONTIGUOUS_MAX_DESCRIPTORS": str(descriptor_count),
        "MC_ASCEND_CONTIGUOUS_MAX_PENDING": str(max(8192, descriptor_count)),
        "MC_ASCEND_CONTIGUOUS_BATCH_BYTES": str(max(16777216, payload_bytes + 1)),
        "MC_ASCEND_CONTIGUOUS_MERGE_BYTES": (
            "1" if variant == "control" else str(payload_bytes)
        ),
        "GLOG_v": "0",
        "GLOG_vmodule": "ascend_contiguous_transfer=1" if proof else "",
        "GLOG_logtostderr": "1",
    }


def build_run_plan(counts, layouts, payload, repeats, include_off=False):
    if repeats <= 0:
        raise ValueError("repeats must be positive")
    if (
        not counts
        or not layouts
        or len(set(counts)) != len(counts)
        or len(set(layouts)) != len(layouts)
    ):
        raise ValueError(
            "counts and layouts must be nonempty and contain no duplicates"
        )
    runs = []
    for layout in layouts:
        for count in counts:
            build_layout(count, payload, layout)
            for repetition in range(repeats):
                pair_id = f"{layout}-n{count}-r{repetition}"
                variants = ["control", "merged", "merged", "control"]
                if include_off:
                    variants.append("off")
                for index, variant in enumerate(variants):
                    runs.append(
                        {
                            "pair_id": pair_id,
                            "repetition": repetition,
                            "order_index": index,
                            "variant": variant,
                            "layout": layout,
                            "descriptor_count": count,
                            "payload_bytes": payload,
                            "environment": variant_environment(variant, count, payload),
                        }
                    )
    return runs


def summarize_samples(samples_ns):
    if not samples_ns or any(value <= 0 for value in samples_ns):
        raise ValueError("need positive duration samples")
    values = sorted(samples_ns)

    def percentile(q):
        index = (len(values) - 1) * q
        lower = math.floor(index)
        upper = math.ceil(index)
        return values[lower] + (values[upper] - values[lower]) * (index - lower)

    return {
        "p50_ns": percentile(0.50),
        "p95_ns": percentile(0.95),
        "p99_ns": percentile(0.99),
        "mean_ns": statistics.fmean(values),
    }


def write_json(path, value):
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(destination)


class AlignedBuffer:
    def __init__(self, capacity, memory, torch, device):
        alignment = 65536 if memory == "host" else 2 * 1024 * 1024
        self.capacity = ((capacity + alignment - 1) // alignment) * alignment
        self.memory = memory
        self.torch = torch
        self.raw = None
        if memory == "host":
            self.libc = ctypes.CDLL(None, use_errno=True)
            self.libc.posix_memalign.argtypes = [
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.c_size_t,
                ctypes.c_size_t,
            ]
            self.libc.posix_memalign.restype = ctypes.c_int
            self.libc.free.argtypes = [ctypes.c_void_p]
            address = ctypes.c_void_p()
            error = self.libc.posix_memalign(
                ctypes.byref(address), alignment, self.capacity
            )
            if error or not address.value:
                raise RuntimeError(f"posix_memalign failed: {error}")
            self.address = address.value
        else:
            self.raw = torch.empty(
                self.capacity + alignment, dtype=torch.uint8, device=f"npu:{device}"
            )
            offset = (-self.raw.data_ptr()) % alignment
            self.view = self.raw[offset : offset + self.capacity]
            self.address = self.view.data_ptr()

    def write(self, data):
        if len(data) != self.capacity:
            raise ValueError("fill must cover whole allocation")
        if self.memory == "host":
            ctypes.memmove(self.address, data, len(data))
        else:
            source = self.torch.frombuffer(bytearray(data), dtype=self.torch.uint8)
            self.view.copy_(source)
            self.torch.npu.synchronize()

    def read(self):
        if self.memory == "host":
            return ctypes.string_at(self.address, self.capacity)
        self.torch.npu.synchronize()
        return self.view.cpu().numpy().tobytes()

    def release(self):
        if self.memory == "host":
            self.libc.free(ctypes.c_void_p(self.address))
        else:
            self.view = None
            self.raw = None


def initialize_engine(args):
    if args.metadata_server != "P2PHANDSHAKE":
        raise ValueError("this benchmark supports only metadata-server=P2PHANDSHAKE")
    host = validate_endpoint_name(args.local_server_name)
    if sys.platform != "linux":
        raise RuntimeError("hardware runs require Linux with CANN and torch_npu")
    import torch
    import torch_npu  # noqa: F401  # Registers the NPU backend.
    from mooncake.engine import TransferEngine

    torch.npu.set_device(args.device)
    engine = TransferEngine()
    _LIVE.append(engine)
    result = engine.initialize(
        args.local_server_name, args.metadata_server, "ascend", ""
    )
    if result != 0:
        raise RuntimeError(f"TransferEngine.initialize failed: {result}")
    return engine, torch, f"{host}:{engine.get_rpc_port()}"


def register_buffer(engine, buffer, device):
    location = "cpu" if buffer.memory == "host" else f"npu:{device}"
    result = engine.register_memory(buffer.address, buffer.capacity, location, True)
    if result != 0:
        raise RuntimeError(f"register_memory failed: {result}")


def target(args):
    for name in ("MC_USE_TENT", "MC_USE_TEV1"):
        os.environ.pop(name, None)
    engine, torch, endpoint = initialize_engine(args)
    buffer = AlignedBuffer(args.capacity_bytes, args.memory, torch, args.device)
    _LIVE.append(buffer)
    buffer.write(pattern_bytes(buffer.capacity))
    register_buffer(engine, buffer, args.device)
    info = {
        "schema_version": 1,
        "endpoint": endpoint,
        "address": buffer.address,
        "capacity_bytes": buffer.capacity,
        "memory": args.memory,
        "pattern": "offset_mod_251",
        "hostname": socket.gethostname(),
        "metadata_server": args.metadata_server,
        "session_id": str(uuid.uuid4()),
    }
    write_json(args.output, info)
    print(json.dumps(info), flush=True)
    print(
        f"Target ready; copy {args.output} to initiator. Stop after all runs.",
        flush=True,
    )
    stopped = False

    def stop(_signum, _frame):
        nonlocal stopped
        stopped = True

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    while not stopped:
        time.sleep(0.2)
    result = engine.unregister_memory(buffer.address)
    if result != 0:
        raise RuntimeError(f"unregister_memory failed: {result}")
    buffer.release()
    _LIVE.clear()
    return 0


def worker(args):
    manifest = json.loads(Path(args.target_info).read_text(encoding="utf-8"))
    validate_endpoint_name(manifest["endpoint"])
    if manifest.get("pattern") != "offset_mod_251":
        raise ValueError("target pattern is not supported")
    plan = build_layout(args.count, args.payload_bytes, args.layout)
    if plan["remote_required_bytes"] > manifest["capacity_bytes"]:
        raise ValueError("target allocation is too small for this layout")
    engine, torch, endpoint = initialize_engine(args)
    buffer = AlignedBuffer(
        plan["local_required_bytes"], args.memory, torch, args.device
    )
    _LIVE.append(buffer)
    poison_bytes = bytes([GUARD_BYTE]) * buffer.capacity
    expected_bytes = expected_local_bytes(buffer.capacity, plan)
    buffer.write(poison_bytes)
    register_buffer(engine, buffer, args.device)
    local = [buffer.address + offset for offset in plan["local_offsets"]]
    remote = [manifest["address"] + offset for offset in plan["remote_offsets"]]
    lengths = plan["lengths"]

    def transfer():
        result = engine.batch_transfer_sync_read(
            manifest["endpoint"], local, remote, lengths
        )
        if result != 0:
            raise RuntimeError(f"batch_transfer_sync_read failed: {result}")

    # Correctness and guard checks are outside the timed section.
    transfer()
    validation = validate_bytes(buffer.read(), plan)
    for _ in range(args.warmup):
        transfer()
    samples = []
    for _ in range(args.iterations):
        # Each sample must write fresh data; a successful earlier read must
        # never hide a later API call that returns early or skips a range.
        buffer.write(poison_bytes)
        start = time.perf_counter_ns()
        transfer()
        samples.append(time.perf_counter_ns() - start)
        actual_bytes = buffer.read()
        if actual_bytes != expected_bytes:
            validate_bytes(actual_bytes, plan)  # Raise with the first mismatch.
    validation.update(
        {
            "validated_iterations": args.iterations,
            "timing_excludes_poison_and_validation": True,
        }
    )
    result = {
        "variant": args.variant,
        "layout": args.layout,
        "descriptor_count": args.count,
        "payload_bytes": args.payload_bytes,
        "block_bytes": plan["block_bytes"],
        "memory": args.memory,
        "target_memory": manifest["memory"],
        "endpoint": endpoint,
        "local_address": buffer.address,
        "remote_address": manifest["address"],
        "samples_ns": samples,
        "validation": True,
        "validation_details": validation,
        "stats": summarize_samples(samples),
        "pid": os.getpid(),
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "environment": {
            key: value
            for key, value in os.environ.items()
            if key.startswith(("MC_ASCEND_CONTIGUOUS_", "GLOG_", "ASCEND_"))
        },
    }
    status = engine.unregister_memory(buffer.address)
    if status != 0:
        raise RuntimeError(f"unregister_memory failed: {status}")
    buffer.release()
    _LIVE.clear()
    print(json.dumps(result), flush=True)
    return 0


def child_command(args, item, proof=False):
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "_worker",
        "--target-info",
        str(Path(args.target_info).resolve()),
        "--local-server-name",
        args.local_server_name,
        "--metadata-server",
        args.metadata_server,
        "--device",
        str(args.device),
        "--memory",
        args.memory,
        "--count",
        str(item["descriptor_count"]),
        "--payload-bytes",
        str(item["payload_bytes"]),
        "--layout",
        item["layout"],
        "--variant",
        item["variant"],
        "--warmup",
        "0" if proof else str(args.warmup),
        "--iterations",
        "1" if proof else str(args.iterations),
    ]
    return command


def run_child(args, item, proof=False):
    environment = os.environ.copy()
    for name in ("MC_USE_TENT", "MC_USE_TEV1"):
        environment.pop(name, None)
    selected = variant_environment(
        item["variant"], item["descriptor_count"], item["payload_bytes"], proof
    )
    environment.update(selected)
    started = time.perf_counter()
    result = subprocess.run(
        child_command(args, item, proof),
        env=environment,
        capture_output=True,
        text=True,
        timeout=args.timeout_seconds,
        check=False,
    )
    if result.returncode:
        raise RuntimeError(
            f"worker exit={result.returncode}; stdout={result.stdout[-3000:]}; "
            f"stderr={result.stderr[-6000:]}"
        )
    try:
        value = json.loads(result.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError) as error:
        raise RuntimeError(
            f"worker produced no result: {result.stdout[-3000:]}"
        ) from error
    value.update(
        {
            key: item[key]
            for key in ("pair_id", "repetition", "order_index")
            if key in item
        }
    )
    value["worker_elapsed_seconds"] = time.perf_counter() - started
    if result.stderr:
        value["stderr"] = result.stderr
    return value, result.stderr


def run(args):
    if (
        args.target_info
        and Path(args.target_info).resolve() == Path(args.output).resolve()
    ):
        raise ValueError("output must not overwrite the target-info manifest")
    counts = [int(value) for value in args.counts.split(",")]
    layouts = args.layouts.split(",")
    plan = build_run_plan(
        counts, layouts, args.payload_bytes, args.repeats, args.include_off
    )
    if args.iterations <= 0 or args.warmup < 0 or args.timeout_seconds <= 0:
        raise ValueError("invalid iterations, warmup, or timeout")
    manifest = (
        json.loads(Path(args.target_info).read_text(encoding="utf-8"))
        if args.target_info and Path(args.target_info).exists()
        else None
    )
    report = {
        "schema_version": 1,
        "benchmark": "ascend_descriptor_contiguous",
        "target": manifest,
        "config": {
            "counts": counts,
            "layouts": layouts,
            "payload_bytes": args.payload_bytes,
            "repeats": args.repeats,
            "iterations": args.iterations,
            "warmup": args.warmup,
            "memory": args.memory,
            "proof_only": args.proof,
            "flush_policy": "N-item threshold, 1-second fallback deadline",
        },
        "runs": [],
        "proofs": [],
        "overall_success": False,
    }
    if args.dry_run:
        report["dry_run"] = True
        report["plan"] = plan
        report["layouts"] = [
            build_layout(n, args.payload_bytes, layout)
            for layout in layouts
            for n in counts
        ]
        write_json(args.output, report)
        print(f"Dry-run plan written to {args.output}; no hardware packages imported.")
        return 0
    if args.metadata_server != "P2PHANDSHAKE":
        raise ValueError("this benchmark supports only metadata-server=P2PHANDSHAKE")
    validate_endpoint_name(args.local_server_name)
    if not manifest or not args.local_server_name:
        raise ValueError("hardware run needs --target-info and --local-server-name")
    validate_endpoint_name(manifest["endpoint"])
    if args.metadata_server != manifest["metadata_server"]:
        raise ValueError("initiator and target must use the same metadata server")
    try:
        # Two calls per preflight worker: one validation call and one sample.
        for count in counts:
            if count == 1:
                continue
            item = {
                "descriptor_count": count,
                "payload_bytes": args.payload_bytes,
                "layout": "contiguous",
                "variant": "merged",
            }
            value, stderr = run_child(args, item, proof=True)
            observed = [
                (int(a), int(b))
                for a, b in re.findall(
                    r"Ascend contiguous descriptors:\s*(\d+)\s*->\s*(\d+)", stderr
                )
            ]
            verified = observed == [(count, 1), (count, 1)]
            report["proofs"].append(
                {
                    "descriptor_count": count,
                    "layout": "contiguous",
                    "variant": "merged",
                    "expected": [[count, 1], [count, 1]],
                    "observed": observed,
                    "verified": verified,
                    "validation": value["validation"],
                    "stderr": stderr,
                }
            )
            write_json(args.output, report)
            print(
                f"Preflight N={count}: {'verified' if verified else 'UNVERIFIED'}",
                flush=True,
            )
            if not verified:
                raise RuntimeError(
                    "actual N -> 1 grouping was not verified; stopping before timing"
                )
        if not args.proof:
            for index, item in enumerate(plan):
                print(
                    f"[{index + 1}/{len(plan)}] {item['pair_id']} {item['variant']}",
                    flush=True,
                )
                value, _stderr = run_child(args, item)
                report["runs"].append(value)
                write_json(args.output, report)
        report["overall_success"] = True
        write_json(args.output, report)
        print(
            f"Results written to {args.output}; analyze measured results, not a promised speedup."
        )
        return 0
    except (RuntimeError, subprocess.TimeoutExpired) as error:
        report["error"] = str(error)
        write_json(args.output, report)
        raise


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    commands = result.add_subparsers(dest="mode", required=True)
    target_parser = commands.add_parser(
        "target", help="hold one registered remote allocation"
    )
    run_parser = commands.add_parser(
        "run", help="run preflight and independent ABBA workers"
    )
    worker_parser = commands.add_parser("_worker", help=argparse.SUPPRESS)
    for command in (target_parser, run_parser, worker_parser):
        command.add_argument("--local-server-name", default="")
        command.add_argument("--metadata-server", default="P2PHANDSHAKE")
        command.add_argument("--device", type=int, default=0)
        command.add_argument("--memory", choices=("host", "npu"), default="host")
    target_parser.add_argument("--capacity-bytes", type=int, default=64 * 1024 * 1024)
    target_parser.add_argument("--output", required=True)
    run_parser.add_argument("--target-info", default="")
    run_parser.add_argument("--counts", default="1,64,256")
    run_parser.add_argument("--layouts", default="contiguous")
    run_parser.add_argument("--payload-bytes", type=int, default=1024 * 1024)
    run_parser.add_argument("--repeats", type=int, default=3)
    run_parser.add_argument("--warmup", type=int, default=20)
    run_parser.add_argument("--iterations", type=int, default=200)
    run_parser.add_argument("--include-off", action="store_true")
    run_parser.add_argument(
        "--proof", action="store_true", help="only verify actual N -> 1 logs"
    )
    run_parser.add_argument("--dry-run", action="store_true")
    run_parser.add_argument("--timeout-seconds", type=float, default=120)
    run_parser.add_argument("--output", default="ascend-descriptor-results.json")
    worker_parser.add_argument("--target-info", required=True)
    worker_parser.add_argument("--count", type=int, required=True)
    worker_parser.add_argument("--payload-bytes", type=int, required=True)
    worker_parser.add_argument("--layout", choices=LAYOUTS, required=True)
    worker_parser.add_argument(
        "--variant", choices=("control", "merged", "off"), required=True
    )
    worker_parser.add_argument("--warmup", type=int, required=True)
    worker_parser.add_argument("--iterations", type=int, required=True)
    return result


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.mode == "target":
            if not args.local_server_name or args.capacity_bytes <= 0:
                raise ValueError(
                    "target needs --local-server-name and positive capacity"
                )
            return target(args)
        if args.mode == "_worker":
            return worker(args)
        return run(args)
    except Exception as error:  # noqa: BLE001 - terminate with in-flight buffers retained
        print(f"ERROR: {error}", file=sys.stderr, flush=True)
        if args.mode in ("_worker", "target"):
            # A failed call can still have transport work in flight. Do not
            # unregister/recycle buffers in Python exception unwinding.
            os._exit(2)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
