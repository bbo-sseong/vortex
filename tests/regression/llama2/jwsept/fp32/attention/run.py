"""Build and run the attention test on the existing WSL Vortex installation."""
import os
import shutil
import subprocess
import shlex
import sys
import tempfile
from pathlib import Path

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
BUILD = Path(os.getenv("VORTEX_BUILD_DIR", str(Path.home() / "research/vortex/build")))
OUT = SRC / "build"

def run(*args, cwd=ROOT):
    subprocess.run(list(map(str, args)), cwd=cwd, check=True)

def configure():
    os.environ["VORTEX_PATH"] = str(BUILD / "install")
    for var, path in [("PKG_CONFIG_PATH", BUILD / "install/lib/pkgconfig"),
                      ("LD_LIBRARY_PATH", BUILD / "sw/runtime")]:
        os.environ[var] = os.pathsep.join(filter(None, [str(path), os.getenv(var)]))
    os.environ["VORTEX_DRIVER"] = "simx"
    OUT.mkdir(exist_ok=True)
    for name in ("config.mk", "tests/regression/common.mk"):
        if not (BUILD / name).is_file():
            raise SystemExit(f"Missing {BUILD/name}. Check VORTEX_BUILD_DIR.")
    flags = subprocess.check_output(["pkg-config", "--cflags", "--libs",
                                     "vortex-runtime"], text=True)
    return shlex.split(flags)

def build_kernel():
    # Use Vortex's existing rules, including the correct RISC-V linker script.
    reg = BUILD / "tests/regression"
    with tempfile.TemporaryDirectory(prefix="llama_attn_", dir=reg) as folder:
        work = Path(folder)
        shutil.copyfile(SRC / "Kernel.mk", work / "Makefile")
        run("make", "-s", "ATTN_DIR="+str(SRC), "kernel.vxbin", cwd=work)
        binary = work / "kernel.vxbin"
        if not binary.stat().st_size:
            raise SystemExit("Empty kernel.vxbin")
        shutil.copyfile(binary, OUT / "kernel.vxbin")

def test(flags):
    exe = OUT / "test_attention"
    run("g++", "-std=c++17", "-O2", SRC/"test_attention.cpp",
        SRC/"vortex_attention.cpp", *flags, "-o", exe)
    (OUT/"attention").mkdir(exist_ok=True)
    shutil.copyfile(OUT/"kernel.vxbin", OUT/"attention/kernel.vxbin")
    run(exe, cwd=OUT)

def integrate():
    # Create two new sources, leaving both working RoPE files unchanged.
    c = (ROOT / "run_vortex_rope.c").read_text()
    cpp = (ROOT / "vortex_runtime_rope.cpp").read_text()
    a = "// multihead attention. iterate over all heads"
    b = "// final matmul to get the output of the attention"
    if c.count(a)!=1 or c.count(b)!=1 or "vortex_rope(" not in c:
        raise SystemExit("Unexpected run_vortex_rope.c. Check forward() markers.")
    start = c.index(a)
    end = c.index(b, start)
    if not all(x in c[start:end] for x in ["softmax(", "key_cache", "value_cache"]):
        raise SystemExit("Attention body differs. No source was replaced.")
    if "logits_%d.bin" not in c:
        raise SystemExit("Use the RoPE version with logits_%d.bin verification enabled.")
    call = """// Vortex attention. K already includes RoPE for the current position.
        vortex_attention(s->xb, s->q, s->key_cache + loff, s->value_cache + loff,
                         (int)l, pos, p->n_layers, p->seq_len, dim, kv_dim,
                         kv_mul, head_size, NULL);

        """
    header = '#include "attention_host.h"\n'
    c = header + c[:start] + call + c[end:]
    init = 'extern "C" void vortex_init()'
    close = 'extern "C" void vortex_cleanup() {'
    if cpp.count(init)!=1 or cpp.count(close)!=1 or "rope_kernel" not in cpp:
        raise SystemExit("Unexpected vortex_runtime_rope.cpp. Check init and cleanup.")
    before_close = cpp.index("\n}",cpp.index(init))
    if "vx_queue_create" not in cpp[cpp.index(init):before_close]:
        raise SystemExit("Queue setup missing in vortex_init.")
    cpp = header + cpp[:before_close] + "\n    attention_open(device, queue);" + cpp[before_close:]
    cpp = cpp.replace(close, close+"\n    attention_close();", 1)
    (OUT/"run_vortex_attn.c").write_text(c)
    (OUT/"vortex_runtime_attn.cpp").write_text(cpp)

def compare(folder):
    import numpy as np
    def scores(d):
        data = np.stack([np.fromfile(d / f"logits_{i}.bin", dtype="<f4") for i in range(2)])
        if data.shape != (2,32000) or not np.isfinite(data).all():
            raise SystemExit(f"Invalid logits in {d}")
        return data.astype(np.float64)
    y = scores(folder)
    mismatch = False
    for label, base in [("CPU",ROOT/"verify10/cpu"),("RoPE",ROOT/"verify_rope/vortex")]:
        x = scores(base)
        ids, got = x.argmax(1), y.argmax(1)
        dif = abs(x-y)
        print(f"{label} vs Attention  IDs {ids} / {got}  Match {sum(ids==got)}/2")
        print(f"MAE={dif.mean():.7g}  Max={dif.max():.7g}  RMSE={np.sqrt((dif**2).mean()):.7g}")
        mismatch |= not np.array_equal(ids, got)
    if mismatch:
        raise SystemExit("Token mismatch. Review the per-position outputs.")

def model(flags):
    integrate()
    for rel in ["kernel.vxbin","rmsnorm/kernel.vxbin","rope/kernel.vxbin",
                "stories15M.bin","tokenizer.bin","verify10/cpu/logits_0.bin",
                "verify10/cpu/logits_1.bin","verify_rope/vortex/logits_0.bin",
                "verify_rope/vortex/logits_1.bin"]:
        if not (ROOT/rel).is_file():
            raise SystemExit(f"Missing {ROOT/rel}")
    obj = OUT / "run_vortex_attn.o"
    exe = OUT / "run_vortex_attn"
    run("gcc","-O3","-I",SRC,"-I",ROOT,"-c",OUT/"run_vortex_attn.c","-o",obj)
    run("g++","-O2","-std=c++17","-I",SRC,"-I",ROOT,OUT/"vortex_runtime_attn.cpp",
        SRC/"vortex_attention.cpp",obj,*flags,"-lm","-o",exe)
    # Keep the existing results and the two CPU reference files intact.
    parent = ROOT/"verify_attention"
    parent.mkdir(exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="vortex_", dir=parent))
    print("Output:",folder,flush=True)
    for rel in ["kernel.vxbin","rmsnorm/kernel.vxbin","rope/kernel.vxbin","attention/kernel.vxbin"]:
        dst = folder/rel
        dst.parent.mkdir(exist_ok=True)
        target = OUT/"kernel.vxbin" if rel.startswith("attention/") else ROOT/rel
        dst.symlink_to(target)
    with (folder/"result.txt").open("w") as log:
        cmd=[str(exe),str(ROOT/"stories15M.bin"),"-z",str(ROOT/"tokenizer.bin"),"-t","0","-n","2"]
        with subprocess.Popen(cmd,cwd=folder,stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT,text=True,errors="replace") as proc:
            for line in proc.stdout:
                print(line,end="",flush=True)
                log.write(line)
            rc=proc.wait()
            if rc: raise SystemExit(f"Model run exited with code {rc}")
    compare(folder)

if __name__=="__main__":
    mode = sys.argv[1:] or ["test"]
    if mode not in (["test"],["model"]):
        raise SystemExit("Usage: python3 attention/run.py [test|model]")
    flags = configure()
    build_kernel()
    test(flags)
    if mode == ["model"]:
        model(flags)
