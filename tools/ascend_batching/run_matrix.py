#!/usr/bin/env python3
"""Paired off/on runs of the same candidate Python/native build on A3."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--python', default=sys.executable)
    parser.add_argument('--target-info', required=True)
    parser.add_argument('--local-server-name', required=True)
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--memory', choices=['host', 'npu'], default='npu')
    parser.add_argument('--threads', default='1,4')
    parser.add_argument('--batches', default='1,8,64')
    parser.add_argument('--delays', default='0,10,50')
    parser.add_argument('--ops', default='read,write')
    parser.add_argument('--rounds', type=int, default=5)
    parser.add_argument('--iterations', type=int, default=200)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    script = Path(__file__).with_name('batching_bench.py')
    cases, failures = [], 0
    for op in args.ops.split(','):
        if op not in ('read', 'write'):
            parser.error('ops must be read,write')
        for threads in map(int, args.threads.split(',')):
            for batch in map(int, args.batches.split(',')):
                for delay in map(int, args.delays.split(',')):
                    for round_id in range(args.rounds):
                        order = [0, 1] if round_id % 2 == 0 else [1, 0]
                        for enabled in order:
                            name = f'{op}-t{threads}-b{batch}-d{delay}-r{round_id}-on{enabled}'
                            result_path = out / (name + '.json')
                            env = os.environ.copy()
                            env.update(MC_ASCEND_BATCHING=str(enabled),
                                       MC_ASCEND_BATCH_DELAY_US=str(delay),
                                       MC_ASCEND_BATCH_MAX_SLICES='256',
                                       MC_ASCEND_BATCH_MAX_BYTES='16777216',
                                       MC_ASCEND_BATCH_MAX_PENDING_SLICES='8192',
                                       GLOG_v='0', GLOG_vmodule='', GLOG_logtostderr='1')
                            command = [args.python, str(script), 'run', '--target-info', args.target_info,
                                       '--local-server-name', args.local_server_name, '--device', str(args.device),
                                       '--memory', args.memory, '--threads', str(threads), '--batch', str(batch),
                                       '--op', op, '--iterations', str(args.iterations), '--output', str(result_path)]
                            with (out / (name + '.log')).open('w', encoding='utf-8') as log:
                                try:
                                    completed = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT,
                                                               timeout=600, check=False)
                                    status = completed.returncode
                                except subprocess.TimeoutExpired:
                                    status = 'timeout'
                            case = {'name': name, 'returncode': status, 'command': command}
                            cases.append(case)
                            if status != 0:
                                failures += 1
                            (out / 'index.json').write_text(json.dumps(cases, indent=2) + '\n', encoding='utf-8')
                            print(name, status, flush=True)
    return 1 if failures else 0


if __name__ == '__main__':
    raise SystemExit(main())
