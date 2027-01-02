#!/usr/bin/env python3
"""FP32 SGEMV hardware comparison for an existing Vortex/SimX build.
Run from the user's WSL terminal: python3 gemv_config.py
Only standard library modules are needed. No source or Git changes.
"""
import argparse
import csv
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import statistics
import subprocess
import sys
import tempfile

# One cluster. Each alternative doubles just one requested parameter.
CONFIGS = [(1,4,4), (1,4,8), (1,8,4), (2,4,4)]
# stories15M: 6 blocks, 6 Q and KV heads, tied classifier.
# Rows M, columns N -> calls per generated token.
CALLS = {(288,288):24, (768,288):12, (288,768):6, (32000,288):1}
PERF = re.compile(r'^\s*PERF:\s*instrs=(\d+),\s*cycles=(\d+),\s*IPC=([0-9.]+)', re.M)
MEM = re.compile(r'^\s*PERF:\s*memory:\s*reqs=(\d+)\s*\(r=(\d+),\s*w=(\d+)\),\s*lat=([0-9.]+)', re.M)
ANSI = re.compile(r'\x1b\[[0-9;]*[a-zA-Z]')
FIELDS = 'config cores warps threads M N run status instrs cycles ipc mem_reqs mem_reads mem_writes latency_cyc flags log'.split()

def tag(cfg):
    return '%dC%dW%dT' % cfg

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def parse(text, code, cfg, shape):
    """Accept the aggregate PERF line only, never a per-core IPC or cycle sum."""
    text = ANSI.sub('', text)
    if code or not re.search(r'^\s*PASSED\b', text, re.M) or re.search(r'^\s*FAILED\b', text, re.M):
        raise ValueError(f'test failed / no PASSED (exit={code})')
    if any(int(v,16) for v in re.findall(r'Q_ERROR=0x([0-9A-Fa-f]+)', text)):
        raise ValueError('nonzero Q_ERROR')
    lines = PERF.findall(text)
    if len(lines) != 1:
        raise ValueError(f'expected one aggregate PERF, found {len(lines)}')
    inst, cyc, ipc = lines[0]
    if int(inst) <= 0 or int(cyc) <= 0 or not math.isfinite(float(ipc)):
        raise ValueError('invalid counters')
    # Reported build flags are evidence of requested settings, not a device query.
    seen = 0
    for name, wanted in zip(('CLUSTERS','CORES','WARPS','THREADS'), (1,)+cfg):
        vals = re.findall(r'-D(?:VX_CFG_)?NUM_'+name+r'=(\d+)\b',text)
        if vals and set(map(int,vals)) != {wanted}:
            raise ValueError(f'conflicting NUM_{name} flags')
        seen += bool(vals)
    for name, wanted in zip(('M','N'), shape):
        vals = re.findall(r'(?:^|[,\s])'+name+r'\s*[=:]\s*(\d+)\b', text, re.M)
        if vals and set(map(int,vals)) != {wanted}:
            raise ValueError(f'check -m/-n: {name} does not match requested value')
    result = dict(instrs=int(inst),cycles=int(cyc),ipc=float(ipc),flags=f'{seen}/4')
    memory = MEM.findall(text)
    if len(memory)==1:
        result.update(zip(('mem_reqs','mem_reads','mem_writes','latency_cyc'),memory[0]))
    return result

def execute(build, env, cfg, shape, log):
    c,w,t=cfg
    m,n=shape
    cmd=['./ci/blackbox.sh','--driver=simx','--app=sgemv','--clusters=1',
         f'--cores={c}',f'--warps={w}',f'--threads={t}','--perf=7',f'--args=-m{m} -n{n}']
    with log.open('w') as out:
        print('$ '+shlex.join(cmd),file=out,flush=True)
        p=subprocess.run(cmd,cwd=build,env=env,stdout=out,stderr=subprocess.STDOUT)
    return parse(log.read_text(errors='replace'),p.returncode,cfg,shape)

def write_table(path, fields, rows):
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

def report(folder, rows, shapes, repeats):
    med={}
    for cfg in CONFIGS:
        for shape in shapes:
            ok=[r for r in rows if r['config']==tag(cfg) and (r['M'],r['N'])==shape and r['status']=='PASS']
            if len(ok)==repeats:
                med[cfg,shape]=statistics.median(r['cycles'] for r in ok)
    base=CONFIGS[0]
    labels=['%dx%d'%s for s in shapes]
    score='weighted_cycles' if len(shapes)>1 else 'test_cycles'
    summary=[]
    lines=['# SimX FP32 SGEMV 구성 비교','',
           '클러스터 1개, 동일 커널 소스, 구성·크기별 %d회 측정. 표의 값은 통과한 반복의 cycles 중앙값입니다.'%repeats,
           '구성 이름은 요청한 Core 수, Core당 Warp 수, Warp당 Thread 수입니다.','']
    if len(shapes)>1:
        lines += ['stories15M의 토큰당 GEMV 43회에 대해 24×(288×288) + 12×(768×288) + 6×(288×768) + 1×(32000×288)로 cycles를 합산했습니다.',
                  '독립 실행 결과로 추정한 GEMV 비용입니다. 실제 전체 추론 시간과 FPGA 성능은 별도 측정이 필요합니다.','']
    else:
        lines += ['단일 512×512 예비 실험입니다. 모델 전체 성능 순위는 판단할 수 없습니다.','']
    lines += ['| 구성 | '+' | '.join(labels)+' | 비교 cycles | 기준 대비 배율 |',
              '|---|'+'---:|'*(len(labels)+2)]
    baseline=None
    for cfg in CONFIGS:
        vals=[med.get((cfg,s)) for s in shapes]
        total=sum(v*shapes[s] for s,v in zip(shapes,vals)) if all(vals) else None
        if cfg==base:
            baseline=total
        speed=round(baseline/total,4) if baseline and total else None
        summary.append({'config':tag(cfg),**dict(zip(labels,vals)),score:total,'speedup_vs_1C4W4T':speed})
        cells=[f'{v:,}' if v is not None else '미완료' for v in vals+[total]]
        lines.append('| '+tag(cfg)+' | '+' | '.join(cells)+' | '+(f'{speed:.3f}×' if speed is not None else '—')+' |')
    lines += ['','배율 = 기준 구성 cycles ÷ 해당 구성 cycles. 1보다 크면 기준보다 적은 사이클로 처리했습니다.',
              '원시 로그와 results.csv에서 전체 명령어 수, IPC, 메모리 요청, 성공 여부를 확인할 수 있습니다.',
              'flags는 로그에서 일치하는 설정 매크로 수입니다. 하드웨어를 직접 조회한 값은 아닙니다.']
    if len(med)!=len(CONFIGS)*len(shapes):
        lines+=['','측정이 누락된 구성이 있습니다. 최종 후보 선정은 보류하세요.']
    for cfg in CONFIGS[1:]:
        if all((cfg,s) in med and med[cfg,s]==med.get((base,s)) for s in shapes):
            lines+=['',f'주의: {tag(cfg)}의 모든 cycles가 기준과 같습니다. 빌드 설정과 로그를 확인하세요.']
    if any(r['status']=='PASS' and 'mem_reads' not in r for r in rows):
        lines+=['','일부 로그에서 전체 메모리 카운터를 찾지 못해 CSV에 빈칸으로 남겼습니다.']
    write_table(folder/'summary.csv',list(summary[0]),summary)
    (folder/'team.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('\n'+'\n'.join(lines),flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--quick',action='store_true',help='4개 구성에서 512x512만 비교')
    ap.add_argument('--repeat',type=int,default=1,help='구성·크기별 반복 횟수')
    ap.add_argument('--vortex',type=Path,default=Path.home()/'research/vortex')
    ap.add_argument('--out',type=Path,default=Path.home()/'research/llama2-vortex/config_perf')
    args=ap.parse_args()
    if args.repeat<1: ap.error('--repeat must be >= 1')
    src=args.vortex.expanduser().resolve()
    build=src/'build'
    app=src/'tests/regression/sgemv'
    driver=build/'ci/blackbox.sh'
    kernel=app/'kernel.cpp'
    for file in [driver, kernel, app/'main.cpp', build/'tests/regression/sgemv/Makefile']:
        if not file.is_file():
            ap.error(f'{file} 없음. WSL Ubuntu 환경과 Vortex 경로를 확인하세요.')
    if not os.access(driver,os.X_OK):
        ap.error(f'{driver} 실행 권한이 없습니다.')
    if 'float4' not in kernel.read_text(errors='replace'):
        ap.error('현재 sgemv/kernel.cpp에서 float4를 찾을 수 없습니다. 커널을 먼저 확인하세요.')
    shapes={(512,512):1} if args.quick else CALLS
    out=args.out.expanduser().resolve()
    out.mkdir(parents=True,exist_ok=True)
    folder=Path(tempfile.mkdtemp(prefix=datetime.now().strftime('%Y%m%d_%H%M%S_'),dir=out))
    print('결과 폴더:',folder,flush=True)
    env=os.environ.copy()
    for var in ('CONFIGS','VORTEX_PROFILING','VORTEX_DRIVER','PERF','DEBUG','VX_CONFIGS'):
        env.pop(var,None)
    version='unknown'
    try:
        version=subprocess.check_output(['git','rev-parse','HEAD'],cwd=src,text=True,stderr=subprocess.DEVNULL).strip()
    except (OSError,subprocess.CalledProcessError):
        pass
    files=[kernel,app/'main.cpp',driver,build/'tests/regression/sgemv/Makefile']
    files.extend(p for p in (app/'common.h',app/'float4.h',src/'VX_config.toml') if p.is_file())
    sig={str(p.relative_to(src)):digest(p) for p in files}
    (folder/'manifest.json').write_text(json.dumps(dict(revision=version,sha256=sig,configs=CONFIGS,
         shapes=list(shapes.items()),repeat=args.repeat,clusters=1,perf=7,driver='simx'),indent=2)+'\n')
    rows=[]
    count=len(CONFIGS)*len(shapes)*args.repeat
    try:
        for cfg in CONFIGS:
            for shape in shapes:
                for i in range(1,args.repeat+1):
                    if any(digest(src/path)!=sha for path,sha in sig.items()):
                        raise SystemExit('실험 도중 코드 또는 설정 파일이 바뀌어 중단했습니다.')
                    m,n=shape
                    log=folder/f'{tag(cfg)}_{m}x{n}_{i}.log'
                    print(f'[{len(rows)+1}/{count}] {tag(cfg)} {m}x{n}  {log.name}',flush=True)
                    row=dict(config=tag(cfg),cores=cfg[0],warps=cfg[1],threads=cfg[2],M=m,N=n,run=i,log=log.name)
                    try:
                        values=execute(build,env,cfg,shape,log)
                        row.update(values,status='PASS')
                        print('  PASS  cycles={cycles:,}  instrs={instrs:,}  IPC={ipc:.3f}'.format(**values),
                              'reads='+str(values.get('mem_reads','N/A')),flush=True)
                    except (ValueError,OSError) as exc:
                        row.update(status='FAIL')
                        print(f'  FAIL  {exc}  {log}',flush=True)
                        if log.exists(): print(log.read_text(errors='replace')[-1200:])
                    rows.append(row)
                    write_table(folder/'results.csv',FIELDS,rows)
                    if row['status']=='FAIL' and cfg==CONFIGS[0] and shape==next(iter(shapes)):
                        raise SystemExit('기준 구성의 첫 실행이 실패하여 중단했습니다. 위 로그를 확인하세요.')
    finally:
        report(folder,rows,shapes,args.repeat)
        print('\n저장 위치:',folder,flush=True)
    if any(r['status']!='PASS' for r in rows):
        sys.exit(1)

if __name__=='__main__':
    main()
