#!/usr/bin/env python3
"""Classic Ascend READ/WRITE batching probe; separate process per configuration.

Buffer and target helpers are retained from the user's extension benchmark.
That helper's old merge/control runner is not used here.
"""
import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import threading
import time

import ascend_descriptor_bench as base


def run(args):
    if args.batch < 1 or args.threads < 1 or args.block_bytes < 64 or args.iterations < 1 or args.warmup < 0:
        raise ValueError('batch/threads/iterations must be positive; block >= 64')
    info = json.loads(Path(args.target_info).read_text(encoding='utf-8'))
    if info.get('pattern') != 'offset_mod_251':
        raise ValueError('target must be started by this bundle')
    stride = args.block_bytes * (2 if args.gapped else 1)
    slot = args.batch * stride + 2 * base.GUARD_BYTES
    capacity = args.threads * slot
    if capacity > info['capacity_bytes']:
        raise ValueError(f'target needs at least {capacity} bytes')
    # Deliberately exercise the Classic Python/C++ engine, not a Store RPC or TENT.
    os.environ.pop('MC_USE_TENT', None)
    os.environ.pop('MC_USE_TEV1', None)
    engine, torch, endpoint = base.initialize_engine(args)
    buffer = base.AlignedBuffer(capacity, args.memory, torch, args.device)
    base._LIVE.append(buffer)
    base.register_buffer(engine, buffer, args.device)
    expected = bytearray([base.GUARD_BYTE]) * buffer.capacity
    plans = []
    for thread in range(args.threads):
        offsets = [thread * slot + base.GUARD_BYTES + i * stride for i in range(args.batch)]
        for offset in offsets:
            expected[offset:offset + args.block_bytes] = base.pattern_bytes(args.block_bytes, offset)
        plans.append(([buffer.address + x for x in offsets],
                      [info['address'] + x for x in offsets],
                      [args.block_bytes] * args.batch))
    buffer.write(bytes(expected) if args.op == 'write' else
                 bytes([base.GUARD_BYTE]) * buffer.capacity)
    barrier = threading.Barrier(args.threads)
    transfer = (engine.batch_transfer_sync_read if args.op == 'read'
                else engine.batch_transfer_sync_write)

    def worker(index):
        torch.npu.set_device(args.device)
        local, remote, lengths = plans[index]
        for _ in range(args.warmup):
            if transfer(info['endpoint'], local, remote, lengths) != 0:
                raise RuntimeError('warmup transfer failed')
        barrier.wait(timeout=120)
        begin = time.perf_counter_ns()
        samples = []
        for _ in range(args.iterations):
            start = time.perf_counter_ns()
            if transfer(info['endpoint'], local, remote, lengths) != 0:
                raise RuntimeError('measured transfer failed; retain buffers until process exit')
            samples.append(time.perf_counter_ns() - start)
        return begin, time.perf_counter_ns(), samples

    with concurrent.futures.ThreadPoolExecutor(args.threads) as pool:
        futures = [pool.submit(worker, i) for i in range(args.threads)]
        timed = [future.result() for future in futures]
    if args.op == 'write':
        buffer.write(bytes([base.GUARD_BYTE]) * buffer.capacity)
        for local, remote, lengths in plans:
            if engine.batch_transfer_sync_read(info['endpoint'], local, remote, lengths) != 0:
                raise RuntimeError('write readback failed')
    if buffer.read() != bytes(expected):
        raise RuntimeError('payload or local guard verification failed')
    elapsed = max(x[1] for x in timed) - min(x[0] for x in timed)
    payload = args.threads * args.batch * args.block_bytes * args.iterations
    samples = [sample for _, _, values in timed for sample in values]
    result = {
        'scope': 'Classic TE synthetic payload, not Store or model TP',
        'op': args.op, 'threads': args.threads, 'batch': args.batch,
        'block_bytes': args.block_bytes, 'gapped': args.gapped,
        'memory': args.memory, 'target_memory': info['memory'],
        'endpoint': endpoint, 'iterations_per_thread': args.iterations,
        'verified': True, 'payload_bytes': payload, 'elapsed_ns': elapsed,
        'aggregate_gib_per_s': payload * 1e9 / elapsed / 2**30,
        'latency': base.summarize_samples(samples), 'samples_ns': samples,
        'environment': {k: v for k, v in os.environ.items() if k.startswith('MC_ASCEND_BATCH')},
    }
    import mooncake.engine
    result['engine_module'] = mooncake.engine.__file__
    base.write_json(args.output, result)
    if engine.unregister_memory(buffer.address) != 0:
        raise RuntimeError('unregister_memory failed')
    buffer.release()
    base._LIVE.clear()
    print(json.dumps({k: v for k, v in result.items() if k != 'samples_ns'}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    target = sub.add_parser('target')
    client = sub.add_parser('run')
    for command in (target, client):
        command.add_argument('--local-server-name', required=True)
        command.add_argument('--metadata-server', default='P2PHANDSHAKE')
        command.add_argument('--device', type=int, default=0)
        command.add_argument('--memory', choices=['host', 'npu'], default='host')
        command.add_argument('--output', required=True)
    target.add_argument('--capacity-bytes', type=int, default=256 * 1024 * 1024)
    client.add_argument('--target-info', required=True)
    client.add_argument('--op', choices=['read', 'write'], default='read')
    client.add_argument('--threads', type=int, default=4)
    client.add_argument('--batch', type=int, default=8)
    client.add_argument('--block-bytes', type=int, default=131072)
    client.add_argument('--iterations', type=int, default=200)
    client.add_argument('--warmup', type=int, default=20)
    client.add_argument('--gapped', action='store_true')
    args = parser.parse_args()
    if args.command == 'target':
        return base.target(args)
    run(args)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
