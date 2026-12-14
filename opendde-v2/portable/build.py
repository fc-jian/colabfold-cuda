#!/usr/bin/env python3
"""Build a native-precision engine from upstream AF3 and the checked-in kernels."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from adapt import patch, specialize, once

HERE=Path(__file__).resolve().parent
OD=HERE.parent
ROOT=OD.parent

def run(*cmd,cwd=None,**kwargs):
    print('+', *cmd, flush=True)
    subprocess.run(cmd,cwd=cwd,check=True,**kwargs)

def prepare(tree,target):
    src=tree/'af3/src'
    shutil.copytree(ROOT/'af3/src',src)
    shutil.copytree(ROOT/'plm',tree/'plm')
    (tree/'cpp').symlink_to(ROOT/'cpp',target_is_directory=True)
    hopper=target=='sm90a'
    kernels=OD/target/'kernels'
    # Reuse only the sampler change. Structural-token planning is engine-specific.
    delta=(OD/'common/af3.patch').read_text().split('--- a/structural.cuh')[0]
    run('patch','--batch','--forward','--fuzz=0','-p1',cwd=src,input=delta,text=True)
    (tree/'width.cuh').write_text(specialize((kernels/'attention.cuh').read_text(),hopper))
    pair=src/'pairtrack.cuh'
    pair.write_text(patch(pair.read_text(),hopper))
    recycle=(OD/'sm90a/src/cf2_recycle.cuh').read_text()
    # Two consecutive RMS measurements require at least three observations.
    recycle=once(recycle,'if(!cf2::adaptive)return;', '''if(!cf2::adaptive || !cf2::dual || limit<3 || t.n<2 || !MASK_ALL_ONES)return;''')
    recycle=once(recycle,'floor=cf2::minPass;', 'floor=std::max(3,cf2::minPass);')
    recycle=once(recycle,'t.n<=1024','t.n<=32767')
    (src/'cycles_recycle.cuh').write_text(recycle)
    p=src/'af3.cu'
    code=once(p.read_text(),'#include "trunk.cuh"','#include "portable.cuh"\n#include "trunk.cuh"')
    code=once(code,'#include "profile.cuh"','#include "profile.cuh"\n#include "cycles_recycle.cuh"')
    code=once(code,'int main(int argc, char** argv) {',
        'int main(int argc, char** argv) {\n  if(!cf2::configure(argc,argv))return 2;')
    code=once(code,'if (!framesDir.empty() || recycleTolerance > 0)',
              'if (!framesDir.empty() || recycleTolerance > 0 || cf2::adaptive)')
    code=once(code,'    auto converged = [&](int pass) {','''    PerfRecycle dualStop(t,lastPass,0);
    auto converged = [&](int pass) {
      if (dualStop.active) {
        if (!dualStop.stop(t,pass)) return false;
        passesRun=pass+1;
        return true;
      }
      // For other dialects use their own native distogram function. Seed its
      // history two passes before the earliest eligible stopping point.
      if (cf2::adaptive) {
        const int first=std::max(0,cf2::minPass-3);
        if(pass<first || pass==lastPass || t.n<2)return false;
        changes.push_back(distogramChange(t,pass-first));
        const size_t k=changes.size();
        if(k<3 || pass+1<cf2::minPass ||
            !(changes[k-1]<cf2::rms && changes[k-2]<cf2::rms))return false;
        passesRun=pass+1;
        printf("CF27 native convergence after %d passes\\n",passesRun);
        return true;
      }''')
    p.write_text(code)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--arch',choices=['sm80','sm90a'],required=True)
    ap.add_argument('--build-dir',type=Path,default=OD/'build')
    ap.add_argument('--cuda',type=Path,default=Path(os.getenv('CUDA_HOME','/usr/local/cuda')))
    ap.add_argument('--jobs',type=int,default=4)
    ap.add_argument('--prepare-only',action='store_true')
    a=ap.parse_args()
    if a.jobs<1:ap.error('Expected a positive number of compile workers')
    with tempfile.TemporaryDirectory() as tmp:
        tree=Path(tmp)
        prepare(tree,a.arch)
        if a.prepare_only:return
        out=a.build_dir.resolve()
        out.mkdir(parents=True,exist_ok=True)
        hopper=a.arch=='sm90a'
        arch='-gencode=arch=compute_90a,code=sm_90a' if hopper else '-arch=sm_80'
        lib=a.cuda/'lib64'
        nvcc=a.cuda/'bin/nvcc'
        flags=[arch,'-std=c++17','--split-compile',str(a.jobs),'--default-stream','per-thread','--use_fast_math',
               '-I',tree,'-I',HERE,'-I',OD,'-I',OD/a.arch/'kernels','-I',a.cuda/'extras/CUPTI/include']
        if hopper:flags+=['-DHOPPER23']
        run('g++','-std=c++17','-O2','-ffp-contract=off','-pthread','-c',ROOT/'cpp/featurise/standalone.cpp','-o',tree/'cli.o')
        for f,name,level in [(HERE/'mol.cu','mol','-O3'),('af3/src/af3.cu','af3','-O1'),('af3/src/fp8pair.cu','pair','-O1')]:
            run(nvcc,level,*flags,'-c',f,'-o',name+'.o',cwd=tree)
        run(nvcc,arch,'af3.o','pair.o','cli.o','mol.o','-lcublas','-lcublasLt','-ldl','-L'+str(lib/'stubs'),'-lcuda',
            '-Xlinker','-rpath','-Xlinker',lib,'-o',out/('portable-'+a.arch),cwd=tree)

if __name__=='__main__':main()
