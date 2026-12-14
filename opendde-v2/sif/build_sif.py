#!/usr/bin/env python3
"""Combine two pinned Linux x86-64 releases without recompiling either engine."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from test_dispatch import test

HERE=Path(__file__).resolve().parent
STOCK='e68af37da2007cf6b9b6de9a765ae2d947d3e96b3cec50555b2d11a436b71bd9'
V8='0e79f5ba648f09d84f139c1f2e3c4547c5adc8c6ecca3dcbea05566dd18977e0'
IMAGE='cf-cuda-od2-fast-x64-cu12.sif'

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):
            h.update(b)
    return h.hexdigest()

def run(*cmd):
    print('+',*cmd,flush=True)
    subprocess.run(cmd,check=True)

def read(*cmd):
    return subprocess.check_output(cmd,text=True)

def extract(runtime,sif,dest,*names):
    offsets=re.findall(r'\|\s*(\d+)-\d+\s*\|FS \(Squashfs',read(runtime,'sif','list',sif))
    if len(offsets)!=1:raise ValueError('Expected one SquashFS partition')
    run('unsquashfs','-processors','1','-no-progress','-no-xattrs','-offset',offsets[0],'-d',dest,sif,*names)

def replace(p,body,mode=0o644):
    if p.exists():p.chmod(0o644)
    p.write_text(body,encoding='utf-8')
    p.chmod(mode)

def build(stock,v8,out,cuda):
    if not __debug__:raise RuntimeError('Do not run the release checks with -O')
    if sha(stock)!=STOCK or sha(v8)!=V8:
        raise ValueError('Provide the exact original cf-cuda and OpenDDE v8 images')
    runtime=shutil.which('singularity') or shutil.which('apptainer')
    if not runtime:raise RuntimeError('Install Singularity or Apptainer')
    checks=test(HERE/'dispatch.cpp')
    out.mkdir(parents=True,exist_ok=False)
    with tempfile.TemporaryDirectory() as tmp:
        work=Path(tmp)
        fs=work/'rootfs'
        opt=fs/'opt'
        prior=work/'prior'
        extract(runtime,stock,fs)
        extract(runtime,v8,prior,'opt/cf-af3','opt/bin','opt/build-manifest.json','opt/lib','opt/container-env.sh')
        old=json.loads((opt/'build-manifest.json').read_text())
        fast=json.loads((prior/'opt/build-manifest.json').read_text())
        assert fast['revision']==old['source_commits']['main'] and fast['original_sha256']==STOCK
        assert sha(opt/'container-env.sh')==sha(prior/'opt/container-env.sh')
        for f in (prior/'opt/lib').rglob('*'):
            if f.is_file():assert sha(f)==sha(fs/f.relative_to(prior)),f.name
        opt.chmod(0o755)
        (opt/'cf-af3').rename(opt/'cf-af3.stock')
        shutil.copyfile(prior/'opt/cf-af3',opt/'cf-af3.v8')
        (opt/'cf-af3.v8').chmod(0o755)
        assert sha(opt/'cf-af3.v8')==fast['entrypoint']
        engines={}
        for arch in ['sm80','sm90a']:
            dest=opt/'bin'/arch
            dest.chmod(0o755)
            orig=dest/'cf-af3'
            tuned=dest/'opendde-v2'
            shutil.copyfile(prior/'opt/bin'/arch/'opendde-v2',tuned)
            tuned.chmod(0o755)
            assert sha(orig)==old['binaries'][arch]['sha256']
            assert sha(tuned)==fast['builds'][arch]['sha256']
            engines[arch]={'original':sha(orig),'optimized':sha(tuned)}
        run('g++','-std=c++17','-O2','-static-libgcc','-static-libstdc++','-I'+str(cuda/'include'),
            HERE/'dispatch.cpp','-L'+str(cuda/'lib64'),'-lcudart_static','-ldl','-lpthread','-lrt','-o',opt/'cf-af3')
        (opt/'cf-af3').chmod(0o755)
        assert 'not found' not in read('ldd',opt/'cf-af3')
        info={'version':'9.0','application':'cf-cuda','revision':fast['revision'],'cuda':fast['cuda'],
              'original_sha256':STOCK,'v8_sha256':V8,'default_model':'opendde_v2',
              'optimized':'OpenDDE v2 on a single visible A100 or H100',
              'fallback':'Original cf-af3 with native arguments and original hardware limits',
              'engines':engines,'route_tests':checks,'dispatcher':sha(opt/'cf-af3'),
              'original_dispatcher':sha(opt/'cf-af3.stock'),'optimized_dispatcher':fast['entrypoint']}
        meta=fs/'.singularity.d'
        meta.chmod(0o755)
        usage=(HERE/'help.txt').read_text()
        replace(meta/'runscript.help',usage)
        replace(meta/'labels.json',json.dumps({'Application':'cf-cuda','Version':'9.0','CUDA':info['cuda'],
                'Architecture':'x86_64','Weights':'external','org.label-schema.usage':'/.singularity.d/runscript.help'},indent=2))
        manifest=opt/'build-manifest.json'
        replace(manifest,json.dumps(info,indent=2)+'\n')
        squash=work/'root.squashfs'
        image=out/IMAGE
        run('mksquashfs',fs,squash,'-processors','1','-mem','512M','-comp','gzip','-no-progress','-noappend','-all-root','-no-xattrs')
        run(runtime,'sif','new',image)
        run(runtime,'sif','add','--datatype','6',image,manifest)
        run(runtime,'sif','add','--datatype','4','--partfs','1','--parttype','2','--partarch','2',image,squash)
        cmd=[runtime,'run','--cleanenv','--containall','--no-mount','hostfs,bind-paths','--pwd','/opt']
        assert read(*cmd,image,'--help')==usage
        assert json.loads(read(*cmd,image,'--info'))==info
        for model in ['mol1','protenix2']:
            args=['--model='+model,'--help']
            assert read(*cmd,image,*args)==read(*cmd,stock,*args)
        assert read(*cmd,image,'--original','--help')==read(*cmd,stock,'--help')
        for bad in [['--model=mol1','--model=opendde_v2'],['--model='],['--show-target','--job=x']]:
            r=subprocess.run([*cmd,image,*bad],capture_output=True)
            assert r.returncode==2 and b'Error:' in r.stderr
        # Unpack the new image's engines and verify the four source hashes again.
        proof=work/'verify'
        extract(runtime,image,proof,'opt/bin')
        for arch,arm in engines.items():
            for key,name in [('original','cf-af3'),('optimized','opendde-v2')]:
                assert sha(proof/'opt/bin'/arch/name)==arm[key]
        image.chmod(0o555)
        info.update(sha256=sha(image),size=image.stat().st_size)
        replace(out/'manifest.json',json.dumps(info,indent=2)+'\n')
        replace(out/'SHA256SUMS',info['sha256']+'  '+IMAGE+'\n')
        replace(out/'help.txt',usage)
        runner=(HERE/'run5x5.py.in').read_text()
        assert runner.count('@IMAGE_SHA256@')==1
        runner=runner.replace('@IMAGE_SHA256@',info['sha256'])
        compile(runner,'run5x5.py','exec')
        replace(out/'run5x5.py',runner,0o755)
        replace(out/'FILES.sha256',''.join(sha(f)+'  '+f.name+'\n' for f in sorted(out.iterdir()) if f.is_file()))
        print('VERIFIED',IMAGE,info['sha256'],info['size'],'bytes, four unmodified engines,',checks,'dispatch checks')
        return info

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original',type=Path,required=True)
    parser.add_argument('--v8',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--cuda',type=Path,default=Path(os.getenv('CUDA_HOME','/usr/local/cuda')))
    opt=parser.parse_args()
    build(opt.original.resolve(),opt.v8.resolve(),opt.output.resolve(),opt.cuda.resolve())
