"""CPU fixtures validate benchmark data/guard bookkeeping, not NPU performance."""
import argparse
import ctypes
import json
from pathlib import Path
import tempfile
import types
import sys

import batching_bench as bench


def main():
    remote = ctypes.create_string_buffer(1024 * 1024)
    remote.raw = bench.base.pattern_bytes(len(remote))
    class FakeEngine:
        def register_memory(self, *args): return 0
        def unregister_memory(self, *args): return 0
        def batch_transfer_sync_read(self, endpoint, local, peer, lengths):
            for a, b, n in zip(local, peer, lengths): ctypes.memmove(a, b, n)
            return 0
        def batch_transfer_sync_write(self, endpoint, local, peer, lengths):
            for a, b, n in zip(local, peer, lengths): ctypes.memmove(b, a, n)
            return 0
    torch = types.SimpleNamespace(npu=types.SimpleNamespace(set_device=lambda _: None))
    engine = FakeEngine()
    bench.base.initialize_engine = lambda _: (engine, torch, 'fixture:1')
    package = types.ModuleType('mooncake')
    package.engine = types.ModuleType('mooncake.engine')
    package.engine.__file__ = 'CPU fixture; no native engine loaded'
    sys.modules['mooncake'] = package
    sys.modules['mooncake.engine'] = package.engine
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        manifest = root / 'target.json'
        manifest.write_text(json.dumps({'endpoint': 'fixture:2', 'address': ctypes.addressof(remote),
                                       'capacity_bytes': len(remote), 'memory': 'host', 'pattern': 'offset_mod_251'}))
        for op in ('read', 'write'):
            for gapped in (False, True):
                output = root / f'{op}-{gapped}.json'
                bench.run(argparse.Namespace(batch=2, threads=2, block_bytes=64, iterations=3,
                    warmup=1, op=op, gapped=gapped, target_info=str(manifest), device=0,
                    memory='host', output=str(output)))
                assert json.loads(output.read_text())['verified']
        assert remote.raw == bench.base.pattern_bytes(len(remote)), 'remote guards corrupted'
    print('4 CPU fixture cases passed; no A3 or NPU timing was performed.')


if __name__ == '__main__':
    main()
