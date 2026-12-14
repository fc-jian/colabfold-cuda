#!/usr/bin/env python3
"""Run the OpenDDE v2 profile with five seeds and five samples on one A100 or H100."""
import argparse
import csv
import hashlib
import json
import math
import os
import re
from pathlib import Path
import shlex
import subprocess
import time

HERE = Path(__file__).resolve().parent
SEEDS = range(101, 106)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for piece in iter(lambda: f.read(1024 * 1024), b''):
            h.update(piece)
    return h.hexdigest()


def make_inputs(job, work):
    body = json.loads(job.read_bytes())
    if not body.get("sequences"):
        raise ValueError("Provide an AF3 input with inline MSAs.")
    if any(f'"{key}"' in json.dumps(body) for key in ("unpairedMsaPath", "pairedMsaPath", "mmcifPath", "userCCDPath")):
        raise ValueError("External sequence/template paths are unsupported. Inline them first.")
    if any(c in str(work) for c in "\r\n"):
        raise ValueError("Batch paths must fit on one line.")
    work.mkdir(parents=True, exist_ok=False)
    for folder in ("input", "output", "cache"):
        (work / folder).mkdir()
    rows = []
    for s in SEEDS:
        spec = dict(body, modelSeeds=[s])
        (work / 'input' / f'{s}.json').write_text(json.dumps(spec))
        (work / 'output' / f'seed_{s}').mkdir()
        output = work / 'output' / f'seed_{s}' / 'fold.cif'
        source = work / 'input' / f'{s}.json'
        rows.append(shlex.join([str(output), '--job=' + str(source)]))
    (work / 'output' / 'batch.txt').write_text('\n'.join(rows) + '\n')


def best(work):
    candidates = {}
    for seed in SEEDS:
        d = work / 'output' / f'seed_{seed}'
        with (d / 'fold_ranking_scores.csv').open() as handle:
            for row in csv.DictReader(handle):
                key = int(row['seed']), int(row['sample'])
                score = float(row['ranking_score'])
                path = d / f'fold_sample{key[1]}.cif'
                if (key[0] != seed or key in candidates or not math.isfinite(score)
                        or not path.is_file() or not path.stat().st_size):
                    raise ValueError(f'Invalid or duplicate candidate {key}')
                candidates[key] = score, str(path)
    if set(candidates) != {(s, k) for s in SEEDS for k in range(5)}:
        raise ValueError('Incomplete candidate pool')
    key = min(candidates, key=lambda k: (-candidates[k][0], *k))
    value, path = candidates[key]
    return dict(seed=key[0], sample=key[1], score=value, path=path)


# Reject incomplete runs, silent policy changes and unexpected sampling budgets.
def check(log,tokens,seeds=5,recycles=None,steps=None,samples=5):
    def require(ok,what):
        if not ok:raise ValueError(what)
    require(not re.search('CUDA error|out of memory|non-finite',log,re.I),'runtime error')
    find=lambda p:re.findall(p,log,re.M)
    routes=find(r'^CF13 arch=(sm80|sm90a) model=opendde_v2 precision=(\w+) sample_batch=auto adaptive=(\d) recycles=(\d+) steps=(\d+) base=(\d+)$')
    require(len(routes)==1,'missing or duplicate release header')
    arch,prec,adaptive,r,nfe,grid=routes[0]
    tuned=recycles is None and steps is None
    expected_r=(19 if tuned else 9) if recycles is None else recycles
    target=144 if steps is None else steps
    base=200 if target in (128,144) else 0
    low=8 if tuned else expected_r+1
    high=expected_r+1
    tol=.35
    require((int(adaptive),int(r),int(nfe),int(grid))==(int(tuned),expected_r,target,base),'incorrect budget')
    require(prec==('int8' if arch=='sm80' else 'fp8'),'incorrect precision')
    require(find(r'^trunk: (\d+) tokens,')==[str(tokens)]*seeds,'tokens')
    options=find(r'^CF2 model=opendde_v2 adaptive=(\d) min=(\d+) max=(\d+) rms=([\d.]+) tri=(\d) base=(\d+)$')
    require(options==[(str(int(tuned)),'8','20','0.35','1',str(base))],'effective options')
    lines=find(r'^fold 1: trunk ([\d.]+) ms \((\d+) passes\), diffusion ([\d.]+) ms \((\d+) steps x (\d+)\), confidence ([\d.]+) ms, total ([\d.]+) ms$')
    require(len(lines)==seeds,'incomplete seeds')
    phases=[]
    for t,n,d,s,k,c,f in lines:
        require(low<=int(n)<=high and int(s)==target and int(k)==samples and all(math.isfinite(float(x)) and float(x)>0 for x in (t,d,c,f)),'budget')
        phases.append(dict(passes=int(n),trunk_ms=float(t),diff_ms=float(d),conf_ms=float(c),fold_ms=float(f)))
    schedules=find(r'CF2 sde base=(\d+) nfe=(\d+) stochastic=(\d+) tail=(\d+) ')
    splits=find(r'^CF5 samples='+str(samples)+r' batch=(\d+) chunks=(\d+) ')
    require(len(splits)==seeds and all(1<=int(b)<=samples and math.ceil(samples/int(b))==int(j) for b,j in splits),'sample batching')
    if not base:require(not schedules,'unexpected tail compression')
    else:require(len(schedules) in (seeds,sum(int(j) for b,j in splits)) and all(e==('200',str(target),'121',str(target-121)) for e in schedules),'tail schedule')
    if prec=='fp8':
        calls=find(r'^CF3 plan=51,0,0,48,0 tri=(\d+) up=(\d+) ')
        ext=find(r'^CF3 extended down=(\d+) qkv=(\d+) refine=0')
        require('CF7 sm80' not in log and len(ext)==seeds and all(min(map(int,v))>0 for v in ext),'FP8 down/QKV')
    elif prec=='int8':
        calls=find(r'^CF7 sm80 W8A8 mode=3 tri=(\d+) up=(\d+) ')
        require('CF3 plan=' not in log,'FP8 on SM80')
    require(len(calls)==seeds and all(min(map(int,v))>0 for v in calls),'dispatch')
    tri=find(r'^CF2 tri dispatches=(\d+) graph=(\d)')
    require(len(tri)==seeds and all(int(x)>0 for x,g in tri),'no fused triangle')
    if prec=='fp8':
        masks=find(r'^CF4 mask=(\w+) scale=\d+ warm=0 probe=0')
        require(masks==['00'*8+'3f'*36+'00'*8]*seeds,'unexpected FP8 layers')
    if prec=='int8':
        fp16=find(r'^CF7 sm80 W8A8 mode=3 .*? fp16tri=(\d+) ')
        require(len(fp16)==seeds and all(int(a)*5==int(b)*47 and int(c)==int(a)+int(b)
                for (a,_),b,(c,_) in zip(calls,fp16,tri)),'unexpected INT8 layers')
    events=find(r'^CFPERF pass=(\d+) rms=([\d.]+) cross=([\d.]+) streak=(\d+) stop=(\d+)')
    offset=0
    for phase in (phases if tuned else []):
        prev=0;n=phase['passes']
        for j in range(low-2,min(high,n+1)):
            require(offset<len(events),'missing RMS record')
            i,r,c,st,stop=events[offset];offset+=1
            require(int(i)==j and (int(st)==0 or int(st)==prev+1),'bad streak')
            value=max(float(r),float(c))
            if j==low-2:require(int(st)==0,'early streak')
            elif abs(value-tol)>1e-7:require(bool(int(st))==(value<tol),'RMS threshold')
            require(int(stop)==int(j==n and n<high)==int(int(st)>=2 and j>=low),'stop criterion')
            prev=int(st)
    require(offset==len(events),'extra RMS records')
    if arch=='sm80':
        mask='00'*2+'3f'*42+'00'+'3f'*5+'00'*2
        require(find(r'^CF19 sm80 mask=(\w+)$')==[mask],'unexpected A100 mask')
    return dict(arch=arch,precision=prec,phases=phases,batches=[int(b) for b,j in splits],
                calls=[list(map(int,p)) for p in calls],nfe=target,trace_events=len(events))


def isolate_seeds(n, arch, free_gb):
    # Avoid retaining graph allocations across long inputs under memory pressure.
    if arch == 'sm80':
        return n>911 or (n>=800 and free_gb<44) or (n>=700 and free_gb<40)
    return n>=800 and free_gb<40


def split_commands(work, cmd):
    lines=(work/'output/batch.txt').read_text().splitlines(keepends=True)
    if len(lines)!=len(SEEDS):
        raise ValueError('Expected one batch row per seed')
    commands=[]
    for seed,line in zip(SEEDS,lines):
        (work/'output'/f'batch{seed}.txt').write_text(line)
        batch = work / 'output' / f'batch{seed}.txt'
        commands.append(['--batch=' + str(batch) if x.startswith('--batch=') else x for x in cmd])
    return commands


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('job', type=Path, help='Prepared inline AF3 JSON')
    ap.add_argument('work', type=Path, help='New directory for all inputs, outputs and metadata')
    ap.add_argument('--weights', required=True, type=Path, help='Prepared directory with af3am-* subdirectories')
    ap.add_argument('--ccd', required=True, type=Path, help='Path to components.cif')
    ap.add_argument('--binary', type=Path, default=HERE / 'build/opendde-v2', help='Path to the built dispatcher')
    ap.add_argument('--tokens', type=int, required=True, help='Actual unexpanded token count')
    ap.add_argument('--prepare-only', action='store_true', help='Create input files and print the native batch command')
    ap.add_argument('--recycles', type=int, help='N+1 fixed trunk passes. By itself this keeps 144 diffusion steps.')
    ap.add_argument('--steps', type=int, help='Diffusion steps. By itself this fixes the trunk at 10 passes.')
    opt=ap.parse_args()
    if opt.recycles is not None and not 0 <= opt.recycles < 2147483647:
        ap.error('--recycles requires a nonnegative integer in the native range')
    if opt.steps is not None and not 1 <= opt.steps < 2147483647:
        ap.error('--steps requires a positive integer in the native range')
    if not 2 <= opt.tokens <= 1024:
        ap.error('Expected 2 to 1024 tokens.')
    job, work, weights, ccd, binary = (p.resolve() for p in
                                      (opt.job, opt.work, opt.weights, opt.ccd, opt.binary))
    isolated = False
    arch = free_gb = None
    if not job.is_file():
        ap.error('Missing inline JSON input')
    if work.exists():
        ap.error('Choose a new work directory')
    if not opt.prepare_only:
        if not os.access(binary, os.X_OK) or not binary.is_file():
            ap.error('Build opendde-v2 first or supply --binary')
        if not ccd.is_file():
            ap.error('Missing components.cif')
        model = weights / 'af3am-opendde_v2'
        bundle = model / 'opendde_v2.int8.bin.zst'
        if not (bundle.is_file() or (model / (bundle.name + '.raw') / 'done').is_file()):
            ap.error('Prepare the OpenDDE v2 weights with fetch-weights first')
        info = json.loads(subprocess.check_output([str(binary), '--show-target'], text=True))
        arch = info['arch']
        if arch not in ('sm80', 'sm90a'):
            ap.error('Expected an A100 or H100 GPU.')
        free_gb = info['free_bytes'] // 10**9
        isolated = isolate_seeds(opt.tokens, arch, free_gb)
    cmd = [str(binary), '--batch=' + str(work / 'output/batch.txt'),
           '--weights-dir=' + str(weights), '--ccd=' + str(ccd)]
    if opt.recycles is not None:
        cmd.append('--recycles='+str(opt.recycles))
    if opt.steps is not None:
        cmd.append('--steps='+str(opt.steps))
    make_inputs(job, work)
    receipt = dict(model='opendde_v2', tokens=opt.tokens, recycles=opt.recycles, steps=opt.steps,
                   adaptive=opt.recycles is None and opt.steps is None,
                   command=cmd, input_sha256=digest(job), seeds=list(SEEDS))
    commands=split_commands(work,cmd) if isolated else [cmd]
    if isolated:receipt.pop('command')
    receipt.update(commands=commands,isolated=isolated,free_gb=free_gb,arch=arch)
    (work/'command.json').write_text(json.dumps(receipt, indent=2))
    for command in commands:print(shlex.join(command), flush=True)
    if opt.prepare_only:
        return
    env = dict(os.environ, CUDA_CACHE_PATH=str(work / 'cache'))
    elapsed=0.
    traces=[]
    for index,command in enumerate(commands):
        target=work/(f'seed{101+index}.log' if isolated else 'inference.log')
        with target.open('xb') as log:
            start=time.monotonic()
            subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,env=env,check=True)
            elapsed+=time.monotonic()-start
        route=check(target.read_text(errors='replace'),opt.tokens,seeds=1 if isolated else 5,
                    recycles=opt.recycles,steps=opt.steps)
        if route['arch']!=arch:raise ValueError('Unexpected GPU dispatch')
        traces.append(route)
    receipt['e2e_seconds']=elapsed
    receipt['route']=dict(traces[0],trace_events=sum(t['trace_events'] for t in traces),
                          **{k:[x for t in traces for x in t[k]] for k in ('calls','phases','batches')})
    receipt['projection_blocks'] = 47 if receipt['route']['arch']=='sm80' else 36
    receipt['selected'] = best(work)
    (work/'result.json').write_text(json.dumps(receipt,indent=2))
    print(json.dumps(receipt['selected']))


if __name__ == '__main__':
    main()
