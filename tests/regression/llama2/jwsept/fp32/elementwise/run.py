"""Build and run the elementwise tests on the existing WSL Vortex installation."""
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
    with tempfile.TemporaryDirectory(prefix="llama_ew_", dir=reg) as folder:
        work = Path(folder)
        shutil.copyfile(SRC / "Kernel.mk", work / "Makefile")
        run("make", "-s", "EW_DIR="+str(SRC), "kernel.vxbin", cwd=work)
        binary = work / "kernel.vxbin"
        if not binary.stat().st_size:
            raise SystemExit("Empty kernel.vxbin")
        shutil.copyfile(binary, OUT / "elementwise.vxbin")

ATT = ROOT / "attention"

def test(flags):
    exe = OUT/"test_ew"
    run("g++","-std=c++17","-O2",SRC/"test.cpp",SRC/"host.cpp",*flags,"-lm","-o",exe)
    run(exe,cwd=OUT)

def integrate():
    import re
    c = (ATT/"build/run_vortex_attn.c").read_text()
    cpp = (ATT/"build/vortex_runtime_attn.cpp").read_text()
    def once(s,old,new):
        if s.count(old)!=1:
            raise SystemExit("Unexpected source near "+old[:60])
        return s.replace(old,new)
    start=c.index("// SwiGLU non-linearity")
    end=c.index("// final matmul to get the output of the ffn",start)
    if "expf(" not in c[start:end] or "s->hb2" not in c[start:end]:
        raise SystemExit("Unexpected SwiGLU")
    c=once(c,c[start:end],"vortex_swiglu(s->hb, s->hb2, hidden_dim);\n\n        ")
    for buf in ("xb2","xb"):
        pattern=r'for\s*\(int i = 0; i < dim; i\+\+\)\s*\{\s*x\[i\] \+= s->'+buf+r'\[i\];\s*\}'
        c,count=re.subn(pattern,f"vortex_residual(x, s->{buf}, dim);",c)
        if count!=1:
            raise SystemExit("Unexpected residual loop "+buf)
    cpp=once(cpp,"attention_open(device, queue);","attention_open(device, queue);\n    ew_open(device, queue);")
    cpp=once(cpp,"attention_close();","ew_close();\n    attention_close();")
    hdr='#include "ew_host.h"\n'
    (OUT/"model.c").write_text(hdr+c)
    (OUT/"runtime.cpp").write_text(hdr+cpp)

def compare(folder):
    import numpy as np
    def scores(d):
        data = np.stack([np.fromfile(d / f"logits_{i}.bin", dtype="<f4") for i in range(2)])
        if data.shape != (2,32000) or not np.isfinite(data).all():
            raise SystemExit(f"Invalid logits in {d}")
        return data.astype(np.float64)
    y = scores(folder)
    mismatch = False
    bases=[("CPU",ROOT/"verify10/cpu")]
    prev=[d for d in (ROOT/"verify_attention").glob("vortex_*") if (d/"logits_1.bin").is_file()]
    if prev:
        bases.append(("Attention",max(prev,key=lambda d:d.stat().st_mtime)))
    for label,base in bases:
        x = scores(base)
        ids, got = x.argmax(1), y.argmax(1)
        dif = abs(x-y)
        print(f"{label} vs SwiGLU+Residual  IDs {ids} / {got}  Match {sum(ids==got)}/2")
        print(f"MAE={dif.mean():.7g}  Max={dif.max():.7g}  RMSE={np.sqrt((dif**2).mean()):.7g}")
        mismatch |= not np.array_equal(ids, got)
    if mismatch:
        raise SystemExit("Token mismatch. Review the per-position outputs.")

def model(flags):
    integrate()
    obj=OUT/"model.o"
    exe=OUT/"run_ew"
    inc=["-I",SRC,"-I",ROOT,"-I",ATT]
    run("gcc","-O3",*inc,"-c",OUT/"model.c","-o",obj)
    run("g++","-std=c++17","-O2",*inc,OUT/"runtime.cpp",ATT/"vortex_attention.cpp",
        SRC/"host.cpp",obj,*flags,"-lm","-o",exe)
    parent=ROOT/"verify_elementwise"
    parent.mkdir(exist_ok=True)
    folder=Path(tempfile.mkdtemp(prefix="vortex_",dir=parent))
    print("Output:",folder,flush=True)
    for rel in ("kernel.vxbin","rmsnorm/kernel.vxbin","rope/kernel.vxbin",
                "attention/kernel.vxbin","elementwise.vxbin"):
        target=ROOT/rel
        if rel=="attention/kernel.vxbin": target=ATT/"build/kernel.vxbin"
        if rel=="elementwise.vxbin": target=OUT/rel
        dst=folder/rel
        dst.parent.mkdir(exist_ok=True)
        dst.symlink_to(target.resolve(strict=True))
    with (folder/"result.txt").open("w") as log:
        cmd=[str(exe),str(ROOT/"stories15M.bin"),"-z",str(ROOT/"tokenizer.bin"),"-t","0","-n","2"]
        with subprocess.Popen(cmd,cwd=folder,stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT,text=True,errors="replace") as proc:
            for line in proc.stdout:
                print(line,end="",flush=True)
                log.write(line)
            rc=proc.wait()
            if rc: raise SystemExit(f"Model run exited with code {rc}")
    if "Calls SwiGLU=12 Residual=24" not in (folder/"result.txt").read_text():
        raise SystemExit("Unexpected call counts for 2 steps of stories15M")
    compare(folder)

if __name__=="__main__":
    mode = sys.argv[1:] or ["test"]
    if mode not in (["test"],["model"]):
        raise SystemExit("Usage: python3 elementwise/run.py [test|model]")
    flags = configure()
    build_kernel()
    test(flags)
    if mode == ["model"]:
        model(flags)
