#!/usr/bin/env python3
"""Package the stock image and four new cycle-aware engines."""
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

def build(stock,binaries,out,cuda):
    if not __debug__:raise RuntimeError('Do not run the release checks with -O')
    if sha(stock)!=STOCK:raise ValueError('Expected the pinned original cf-cuda image')
    required={'sm80','sm90a','portable-sm80','portable-sm90a'}
    if set(binaries)!=required or not all(f.is_file() and os.access(f,os.X_OK) for f in binaries.values()):
        raise ValueError('Build the optimized and portable engines for both targets')
    runtime=shutil.which('singularity') or shutil.which('apptainer')
    if not runtime:raise RuntimeError('Install Singularity or Apptainer')
    checks=test(HERE/'dispatch.cpp')
    out.mkdir(parents=True,exist_ok=False)
    with tempfile.TemporaryDirectory() as tmp:
        work=Path(tmp)
        fs=work/'rootfs'
        opt=fs/'opt'
        extract(runtime,stock,fs)
        old=json.loads((opt/'build-manifest.json').read_text())
        opt.chmod(0o755)
        (opt/'cf-af3').rename(opt/'cf-af3.stock')
        engines={}
        for arch in ('sm80','sm90a'):
            dest=opt/'bin'/arch
            dest.chmod(0o755)
            assert sha(dest/'cf-af3')==old['binaries'][arch]['sha256']
            engines[arch]={'original':sha(dest/'cf-af3')}
            for key,filename,src in [('optimized','opendde-v2',arch),('portable','portable','portable-'+arch)]:
                shutil.copyfile(binaries[src],dest/filename)
                (dest/filename).chmod(0o755)
                engines[arch][key]=sha(binaries[src])
        run('g++','-std=c++17','-O2','-static-libgcc','-static-libstdc++','-I'+str(cuda/'include'),
            HERE/'dispatch.cpp','-L'+str(cuda/'lib64'),'-lcudart_static','-ldl','-lpthread','-lrt','-o',opt/'cf-af3')
        (opt/'cf-af3').chmod(0o755)
        assert 'not found' not in read('ldd',opt/'cf-af3')
        info={'version':'10.0','application':'cf-cuda','revision':old['source_commits']['main'],'cuda':old['cuda_build'],
              'original_sha256':STOCK,'default_model':'opendde_v2',
              'optimized':'OpenDDE v2 on one visible H100 or A100',
              'portable':'Other supported devices, other models or --portable, native projection precision',
              'original':'--original explicitly selects the unmodified engine',
              'cycles':{'opendde_v2':[8,20,144],'mol1':[20,20,144],'other':[10,10,200]},
              'engines':engines,'route_tests':checks,'dispatcher':sha(opt/'cf-af3')}
        meta=fs/'.singularity.d'
        meta.chmod(0o755)
        usage=(HERE/'help.txt').read_text()
        replace(meta/'runscript.help',usage)
        replace(meta/'labels.json',json.dumps({'Application':'cf-cuda','Version':'10.0','CUDA':info['cuda'],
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
        for model in ['mol1','protenix2','opendde_v2']:
            assert read(*cmd,image,'--model='+model,'--help')==usage
        for bad in [['--model=mol1','--model=opendde_v2'],['--model='],['--recycles=4'],['--min-cycle=5','--max-cycle=3'],['--show-target','--job=x']]:
            r=subprocess.run([*cmd,image,*bad],capture_output=True)
            assert r.returncode==2 and b'Error:' in r.stderr
        # Unpack the new image's engines and verify the six source hashes again.
        proof=work/'verify'
        extract(runtime,image,proof,'opt/bin')
        for arch,arm in engines.items():
            for key,name in [('original','cf-af3'),('optimized','opendde-v2'),('portable','portable')]:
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
        print('VERIFIED',IMAGE,info['sha256'],info['size'],'bytes, six verified engines,',checks,'dispatch checks')
        return info

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original',type=Path,required=True)
    parser.add_argument('--engines',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--cuda',type=Path,default=Path(os.getenv('CUDA_HOME','/usr/local/cuda')))
    opt=parser.parse_args()
    binaries={k:opt.engines.resolve()/k for k in ('sm80','sm90a','portable-sm80','portable-sm90a')}
    build(opt.original.resolve(),binaries,opt.output.resolve(),opt.cuda.resolve())
