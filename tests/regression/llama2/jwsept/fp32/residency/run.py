"""FP32 stories15M SimX. Never overwrite the original host sources or results."""
import argparse
from pathlib import Path
import os, re, shlex, struct, subprocess, tempfile, time
import numpy as np

SRC=Path(__file__).resolve().parent
ROOT=SRC.parent
EW=ROOT/'elementwise'
ATT=ROOT/'attention'
MODEL=EW/'build/model.c'
RUNTIME=EW/'build/runtime.cpp'
WEIGHTS=4*(6*(4*288*288+3*288*768)+32000*288)
KERNELS={'kernel.vxbin':ROOT/'kernel.vxbin',
         'rmsnorm/kernel.vxbin':ROOT/'rmsnorm/kernel.vxbin',
         'rope/kernel.vxbin':ROOT/'rope/kernel.vxbin',
         'attention/kernel.vxbin':ATT/'build/kernel.vxbin',
         'elementwise.vxbin':EW/'build/elementwise.vxbin'}

def edit(text, pattern, replacement):
    new, count=re.subn(pattern,lambda _:replacement,text,flags=re.M)
    if count!=1:
        raise SystemExit(f'Unexpected source ({count} matches): {pattern}. Original was not modified.')
    return new

def adapt(src,stage):
    if stage==0:
        original=edit(src,r'CHECK\(vx_enqueue_write\(queue,\s*A,\s*0,\s*w,\s*A_size,\s*0,\s*nullptr,\s*nullptr\)\);',
                      'CHECK(vx_enqueue_write(queue,A,0,w,A_size,0,nullptr,nullptr));\n    ++opt::uploads; opt::matrix_bytes += A_size;')
        return edit(original,r'ew_close\(\);','ew_close();\n    opt::finish();')
    # Transfer ownership of A to the immutable GEMV cache. X,Y remain scratch.
    src=edit(src,r'CHECK\(vx_buffer_create\(device,\s*A_size,\s*VX_MEM_READ,\s*&A\)\);',
             'A = opt::matrix(device, queue, w, A_size);')
    src=edit(src,r'CHECK\(vx_enqueue_write\(queue,\s*A,\s*0,\s*w,\s*A_size,\s*0,\s*nullptr,\s*nullptr\)\);','')
    src=edit(src,r'vx_buffer_release\(A\);','opt::release_matrix(A);')
    if src.count('vx_buffer_create(')!=7 or src.count('vx_buffer_release(')!=7:
        raise SystemExit('Unexpected GEMV, RMSNorm or RoPE scratch buffer layout')
    src=src.replace('vx_buffer_create(', 'opt::acquire(').replace('vx_buffer_release(', 'opt::give_back(')
    return edit(src,r'ew_close\(\);','ew_close();\n    opt::finish();')

def run(args,cwd):
    subprocess.run(list(map(str,args)),cwd=cwd,check=True)

def compile_case(stage,d,flags):
    c=MODEL.read_text()
    if 'logits_%d.bin' not in c: raise SystemExit('Missing logits dump in model.c')
    if stage==3:
        c=edit(c,r'^float\s*\*\s*forward\s*\(Transformer[^\n]*\{[\s\S]*?^\}',(SRC/'step.c.inc').read_text())
        files=[SRC/'device.cpp']
    else:
        (d/'runtime.cpp').write_text(adapt(RUNTIME.read_text(),stage))
        files=[d/'runtime.cpp',ATT/'vortex_attention.cpp',EW/'host.cpp']
    (d/'model.c').write_text(c)
    inc=['-I',EW,'-I',ROOT,'-I',ATT,'-I',EW/'build']
    run(['gcc','-O3','-ffunction-sections',*inc,'-c','model.c','-o','model.o'],d)
    run(['g++','-std=c++17','-O2','-Wl,--gc-sections',*inc,f'-DSTAGE={stage}',
         '-include',SRC/'memory.hpp',*files,'model.o',*flags,'-lm','-o','run'],d)

def scores(d,n):
    rows=[]
    for pos in range(n):
        file=d/f'logits_{pos}.bin'
        if not file.is_file() or file.stat().st_size!=128000: raise SystemExit(f'Missing or invalid {file}')
        rows.append(np.fromfile(file,dtype='<f4'))
    x=np.stack(rows)
    if not np.isfinite(x).all(): raise SystemExit(f'Nonfinite values in {d}')
    return x

def compare(refs,d,n):
    y=scores(d,n)
    for name,x in refs.items():
        diff=x.astype('f8')-y
        match=int(np.sum(x.argmax(1)==y.argmax(1)))
        print(f'{name} Match {match}/{n}  MAE={abs(diff).mean():.8g}  Max={abs(diff).max():.8g}  RMSE={np.sqrt((diff**2).mean()):.8g}')
        if match!=n: raise SystemExit('Token mismatch. Stopping here.')
        if name!='CPU' and x.tobytes()!=y.tobytes():
            raise SystemExit('Vortex logits changed. Review before continuing (strict bitwise check).')
    return y

def execute(stage,d,n,flags,refs):
    print(f'\nStage {stage} | {n} tokens | {d}',flush=True)
    for name,target in KERNELS.items():
        path=d/name
        path.parent.mkdir(exist_ok=True)
        path.symlink_to(target.resolve(strict=True))
    compile_case(stage,d,flags)
    cmd=[str(d/'run'),str(ROOT/'stories15M.bin'),'-z',str(ROOT/'tokenizer.bin'),'-t','0','-n',str(n)]
    start=time.monotonic()
    with (d/'result.txt').open('w') as log:
        with subprocess.Popen(cmd,cwd=d,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace') as proc:
            for line in proc.stdout:
                print(line,end='',flush=True)
                log.write(line); log.flush()
            if proc.wait(): raise SystemExit(f'Runtime failed. See {d}/result.txt')
    elapsed=time.monotonic()-start
    log=(d/'result.txt').read_text()
    if any(int(v,16) for v in re.findall(r'Q_ERROR=0x([0-9a-fA-F]+)',log)):
        raise SystemExit('Nonzero queue error')
    if f'Calls SwiGLU={6*n} Residual={12*n}' not in log: raise SystemExit('Unexpected call counts')
    m=re.search(r'^RESIDENCY (.+)$',log,re.M)
    if not m: raise SystemExit('No transfer counters found')
    stats={k:int(v) for k,v in re.findall(r'(\w+)=(\d+)',m[1])}
    times=1 if stage else n
    expected=dict(stage=stage,uploads=43*times,hits=43*(n-times),weight_bytes=WEIGHTS*times,launches=86*n)
    if stage==3: expected.update(h2d=WEIGHTS+4*288*(13+n),d2h=4*32000*n)
    for k,v in expected.items():
        if stats.get(k)!=v: raise SystemExit(f'{k} expected {v}, got {stats.get(k)}')
    if stage==2 and not stats['reuses']: raise SystemExit('No buffer reuse')
    y=compare(refs,d,n)
    print(f'Stage {stage} PASS | wall={elapsed:.2f}s | explicit copies, bytes: {stats["h2d"]} to device, {stats["d2h"]} to host')
    # Driver PERF is optional. Preserve the raw log even without PERF.
    perf=re.findall(r'PERF: instrs=(\d+), cycles=(\d+), IPC=([\d.]+)',log)
    stats.update(zip(('instrs','cycles','IPC'),perf[-1] if perf else ('','','')))
    stats['wall_seconds']=round(elapsed,4)
    cpu_diff=refs['CPU'].astype('f8')-y
    stats['cpu_mae']=abs(cpu_diff).mean()
    stats['cpu_max']=abs(cpu_diff).max()
    stats['cpu_rmse']=np.sqrt((cpu_diff**2).mean())
    stats['vortex_bitwise_match']=True
    return stats,y

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('stage',choices=['0','1','2','3','all'])
    a.add_argument('-n',type=int,choices=[2,10],default=2)
    a.add_argument('--baseline',type=Path,help='Directory with original Vortex logits')
    args=a.parse_args()
    n=args.n
    with (ROOT/'stories15M.bin').open('rb') as f:
        cfg=struct.unpack('<7i',f.read(28))
    if cfg!=(288,768,6,6,6,32000,256): raise SystemExit(f'Only FP32 stories15M is supported: got {cfg}')
    refs={'CPU':scores(ROOT/'verify10/cpu',n)}
    if args.baseline:
        base=args.baseline.resolve()
    else:
        opts=[d for d in (ROOT/'verify_elementwise10').glob('vortex_*') if (d/'logits_9.bin').is_file()]
        if len(opts)!=1: raise SystemExit('Specify --baseline PATH to the original 10-token SimX run')
        base=opts[0]
    refs['Vortex baseline']=scores(base,n)
    print('Original Vortex reference:',base)
    build=Path(os.getenv('VORTEX_BUILD_DIR',Path.home()/'research/vortex/build')).resolve()
    os.environ['VORTEX_PATH']=str(build/'install')
    for key,path in [('PKG_CONFIG_PATH',build/'install/lib/pkgconfig'),('LD_LIBRARY_PATH',build/'sw/runtime')]:
        os.environ[key]=os.pathsep.join(filter(None,[str(path),os.getenv(key)]))
    os.environ['VORTEX_DRIVER']='simx'
    flags=shlex.split(subprocess.check_output(['pkg-config','--cflags','--libs','vortex-runtime'],text=True))
    order=[0,1,2,3] if args.stage=='all' else [int(args.stage)]
    parent=ROOT/'verify_residency'
    parent.mkdir(exist_ok=True)
    folder=Path(tempfile.mkdtemp(prefix=f'n{n}_',dir=parent))
    results={}
    with (folder/'summary.csv').open('w') as csv:
        for stage in order:
            d=folder/f'stage{stage}'
            d.mkdir()
            stats,y=execute(stage,d,n,flags,refs)
            if not results: print(','.join(stats),file=csv)
            print(','.join(map(str,stats.values())),file=csv,flush=True)
            results[stage]=stats
            if stage==0: refs['Rebuilt stage 0']=y
            if stage==2 and 1 in results:
                prev=results[1]
                if stats['allocs']>=prev['allocs'] or any(stats[k]!=prev[k] for k in ('h2d','d2h')):
                    raise SystemExit('Check allocation and copy counts for stage 2')
    print('Results:',folder/'summary.csv')

if __name__=='__main__': main()
