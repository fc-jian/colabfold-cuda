"""Host-only tests for image selection, GPU capability boundaries and argument preservation."""
import json
import subprocess
from pathlib import Path
import tempfile

# This module is also a build-time helper. Unittest calls it from tests/test_sif.py.
__test__ = False

def test(source):
    with tempfile.TemporaryDirectory() as tmp:
        binary=Path(tmp)/'dispatch-test'
        subprocess.run(['g++','-O2','-std=c++17','-DROUTE_TEST',source,'-o',binary],check=True)
        count=0
        def call(card,args,rc=0):
            nonlocal count
            run=subprocess.run([binary,*args],input=card,text=True,capture_output=True)
            assert run.returncode==rc,(card,args,run.stdout,run.stderr)
            count+=1
            return run.stdout.splitlines()
        stock='/opt/cf-af3.stock'
        opt='/opt/cf-af3.v8'
        key='--model=opendde_v2'
        job=['--job=file with spaces.json','--seeds=123,456','--samples=3','--steps=89','--recycles=4','--out=name.cif']
        for gpu,arch,fast in [('1 8 0 A100','sm80',True),('1 9 0 H100','sm90a',True),
                              ('1 8 6 RTX3090','sm80',False),('1 8 9 RTX4090','sm80',False),
                              ('1 8 0 A30','sm80',False),('1 9 0 H200','sm90a',False),
                              ('2 8 0 A100','sm80',False)]:
            auto=opt if fast else '/opt/bin/'+arch+'/cf-af3'
            assert call(gpu,[key,*job])==[auto,key,*job]
            assert call(gpu,job)==[auto,*job]+([] if fast else [key])
            assert call(gpu,['--original',key,*job])==[stock,key,*job]
            assert call(gpu,['--original',*job])==[stock,*job]
            assert call(gpu,['--gpus=2',key,*job])==[stock,'--gpus=2',key,*job]
            for model in ['mol1','protenix2','af3','boltz2','unknown']:
                arg='--model='+model
                assert call(gpu,[arg,*job])==[stock,arg,*job]
                assert json.loads(call(gpu,[arg,'--show-target'])[0])['route']=='original'
            assert json.loads(call(gpu,[key,'--show-target'])[0])['route']==('optimized' if fast else 'original')
            assert json.loads(call(gpu,['--original','--show-target'])[0])['route']=='original'
            call(gpu,[key,'--model=mol1',*job],2)
            call(gpu,['--model=mol1',key,*job],2)
            call(gpu,['--model=',*job],2)
            call(gpu,['--show-target','--job=x'],2)
            call(gpu,['--server=x','--serve=x'],2)
        assert call('0 0 0 none',['--server=x',*job])==[opt,'--server=x',*job]
        call('0 0 0 none',['--show-target'],2)
        call('1 7 0 V100',['--show-target'],2)
        assert call('1 7 0 V100',[key,*job])==[stock,key,*job]
        return count

if __name__=='__main__':
    print('Verified',test(Path(__file__).with_name('dispatch.cpp')),'dispatch checks')
