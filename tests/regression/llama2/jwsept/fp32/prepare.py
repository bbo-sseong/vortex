"""Reconstruct the initial FP32 integration from a local llama2.c run.c.

Build three kernels, run small operator checks and create the CPU and RoPE
references required by attention/run.py. Never edit the input run.c.
"""
import argparse
import shutil
import struct
import tempfile
from pathlib import Path

from attention.run import BUILD, ROOT, configure, run

OUT = ROOT / 'build'
WEIGHTS = ROOT / 'stories15M.bin'
TOKENIZER = ROOT / 'tokenizer.bin'
CONFIG = (288, 768, 6, 6, 6, 32000, 256)
GEN = '// Generated from local llama2.c run.c by the reconstructed fp32/prepare.py.\n'
MK = """ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk
PROJECT := $(PORT_NAME)
SRCS := $(PORT_ROOT)/vortex_runtime_rope.cpp
VX_SRCS := $(PORT_DIR)/kernel.cpp
VX_HDRS := $(wildcard $(PORT_DIR)/*.h)
KERNEL_LIB := vortex2
include ../common.mk
"""


def build_kernel(name, source, output):
    with tempfile.TemporaryDirectory(prefix='fp32_', dir=BUILD/'tests/regression') as d:
        work = Path(d)
        (work/'Makefile').write_text(MK)
        run('make', '-s', 'PORT_NAME='+name, 'PORT_ROOT='+str(ROOT),
            'PORT_DIR='+str(source), 'kernel.vxbin', cwd=work)
        image = work/'kernel.vxbin'
        if image.stat().st_size == 0:
            raise SystemExit(f'Empty kernel for {name}')
        shutil.copyfile(image, output)


def unique(s, marker):
    if s.count(marker) != 1:
        raise SystemExit('Incompatible llama2.c run.c at ' + marker)
    return s.index(marker)


def instrument(s):
    # Dump the raw scores before sampling. Only touch generate(), not chat().
    begin = unique(s, 'void generate(')
    line = 'float* logits = forward(transformer, token, pos);'
    start = s.index(line, begin) + len(line)
    pos = s.index('pos++;', start)
    dump = r'''
        char filename[64];
        snprintf(filename, sizeof filename, "logits_%d.bin", pos);
        FILE* fp = fopen(filename, "wb");
        size_t n = transformer->config.vocab_size;
        if (!fp || fwrite(logits, sizeof(float), n, fp) != n || fclose(fp)) {
            perror(filename);
            exit(EXIT_FAILURE);
        }
'''
    trace = r'''fprintf(stderr, "TOKEN pos=%d input=%d next=%d\n", pos, token, next);
        '''
    return GEN + s[:start] + dump + s[start:pos] + trace + s[pos:]


def port(s):
    start = unique(s, 'void rmsnorm(')
    end = unique(s, 'void softmax(')
    s = s[:start] + """extern void vortex_init(void);
extern void vortex_cleanup(void);
extern void vortex_rmsnorm(float*, const float*, const float*, int);
extern void vortex_matmul(float*, float*, float*, int, int);
extern void vortex_rope(float*, float*, int, int, int, int);

void rmsnorm(float* o, float* x, float* weight, int size) {
    vortex_rmsnorm(o, x, weight, size);
}

""" + s[end:]
    start = unique(s, 'void matmul(')
    end = unique(s, 'float* forward(')
    s = s[:start] + """void matmul(float* xout, float* x, float* w, int n, int d) {
    vortex_matmul(xout, x, w, n, d);
}

""" + s[end:]
    start = unique(s, '// RoPE relative positional encoding')
    end = unique(s, '// multihead attention. iterate over all heads')
    s = s[:start] + """vortex_rope(s->q, s->k, pos, dim, kv_dim, head_size);

        """ + s[end:]
    for marker, call in [('// run!', 'vortex_init();'),
                         ('free_transformer(&transformer);', 'vortex_cleanup();')]:
        at = unique(s, marker)
        s = s[:at] + call + '\n    ' + s[at:]
    return s


def compile_host(flags, src, dest):
    run('g++', '-std=c++17', '-O2', ROOT/'vortex_runtime_rope.cpp',
        src, *flags, '-lm', '-o', dest)


def reference(exe, n, dest):
    import numpy as np
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as name:
        d = Path(name)
        for rel in ('kernel.vxbin', 'rmsnorm/kernel.vxbin', 'rope/kernel.vxbin'):
            (d/rel).parent.mkdir(exist_ok=True)
            (d/rel).symlink_to(ROOT/rel)
        run(exe, WEIGHTS, '-z', TOKENIZER, '-t', '0', '-n', str(n), cwd=d)
        rows = np.stack([np.fromfile(d/f'logits_{i}.bin', dtype='<f4') for i in range(n)])
        if rows.shape != (n, 32000) or not np.isfinite(rows).all():
            raise SystemExit('Invalid reference scores')
        # Publish as a complete directory. Keep older references for comparison.
        target = Path(tempfile.mkdtemp(prefix='ref_', dir=dest.parent))
        for i in range(n):
            (d/f'logits_{i}.bin').rename(target/f'logits_{i}.bin')
        if dest.exists() and not dest.is_symlink():
            raise SystemExit(f'Refusing to replace existing directory {dest}. New output: {target}')
        link = d/'reference'
        link.symlink_to(target.name, target_is_directory=True)
        link.replace(dest)
        return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-c', type=Path, default=Path.home()/'research/llama2.c/run.c')
    parser.add_argument('--test-only', action='store_true', help='Skip model and reference generation')
    args = parser.parse_args()
    if not args.test_only:
        with WEIGHTS.open('rb') as f:
            if struct.unpack('<7i', f.read(28)) != CONFIG:
                raise SystemExit('Expected the original FP32 stories15M.bin')
        if not TOKENIZER.is_file():
            raise SystemExit(f'Missing {TOKENIZER}')
        cpu = instrument(args.run_c.read_text())
        integrated = port(cpu)
        model = ROOT/'run_vortex_rope.c'
        if model.exists() and not model.read_text().startswith(GEN):
            raise SystemExit(f'Refusing to replace {model}')
    flags = configure()
    OUT.mkdir(exist_ok=True)
    build_kernel('gemv', ROOT.parent/'kernels/fp32_float4', ROOT/'kernel.vxbin')
    for name in ('rmsnorm', 'rope'):
        build_kernel(name, ROOT/name, ROOT/name/'kernel.vxbin')
    compile_host(flags, ROOT/'test_norm_rope.cpp', OUT/'test_norm_rope')
    run(OUT/'test_norm_rope')
    if args.test_only:
        return

    (OUT/'cpu.c').write_text(cpu)
    model.write_text(integrated)
    run('gcc', '-O3', OUT/'cpu.c', '-lm', '-o', OUT/'cpu')
    run('gcc', '-O3', '-c', model, '-o', OUT/'model.o')
    compile_host(flags, OUT/'model.o', OUT/'run_rope')
    ref = reference(OUT/'cpu', 10, ROOT/'verify10/cpu')
    got = reference(OUT/'run_rope', 2, ROOT/'verify_rope/vortex')
    if (ref[:2].argmax(1) != got.argmax(1)).any():
        raise SystemExit('CPU vs RoPE token mismatch')
    print('CPU vs RoPE 2/2, max error', abs(ref[:2]-got).max())


if __name__ == '__main__':
    main()
