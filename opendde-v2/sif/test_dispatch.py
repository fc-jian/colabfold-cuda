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
        key='--model=opendde_v2'
        job=['--job=file with spaces.json','--seeds=123,456','--samples=3','--out=name.cif']
        for gpu,arch,fast in [('1 8 0 A100','sm80',True),('1 9 0 H100','sm90a',True),
                              ('1 8 6 RTX3090','sm80',False),('1 8 9 RTX4090','sm80',False),
                              ('1 8 0 A30','sm80',False),('1 9 0 H200','sm90a',False),
                              ('2 8 0 A100','sm80',False)]:
            root='/opt/bin/'+arch+'/'
            for m,lo,hi,steps in [('opendde_v2',8,20,144),('mol1',20,20,144),('protenix2',10,10,200),
                                  ('af3',10,10,200),('chai1',10,10,200),('boltz2',10,10,200)]:
                model='--model='+m
                tuned=fast and m=='opendde_v2'
                exe=root+('opendde-v2' if tuned else 'portable')
                query=json.loads(call(gpu,[model,'--show-target'])[0])
                assert query['route']==('optimized' if tuned else 'portable')
                assert (query['min_cycle'],query['max_cycle'],query['steps'])==(lo,hi,steps)
                assert call(gpu,[model,*job])==[exe,model,*job,f'--min-cycle={lo}',f'--max-cycle={hi}',f'--steps={steps}']
                assert call(gpu,[model,*job,'--min-cycle','3','--max-cycle=6','--steps=57'])==[
                    exe,model,*job,'--min-cycle=3','--max-cycle=6','--steps=57']
                assert call(gpu,[model,*job,'--original','--min-cycle=7','--max-cycle=7'])==[
                    root+'cf-af3',model,*job,'--recycles='+('7' if m=='chai1' else '6')]
            assert call(gpu,['--original',*job])==[root+'cf-af3',*job]
            assert call(gpu,[*job,'--steps=80'])[-3:]==['--min-cycle=8','--max-cycle=20','--steps=80']
            assert call(gpu,[*job,'--max-cycle=1'])[-3:]==['--min-cycle=1','--max-cycle=1','--steps=144']
            assert call(gpu,[*job,'--min-cycle=21'])[-3:]==['--min-cycle=21','--max-cycle=21','--steps=144']
            assert call(gpu,[*job,'--portable'])[0]==root+'portable'
            for bad in [[key,'--model=mol1'],['--model='],['--recycles=19'],['--recycle=0'],['--min-cycle=0'],
                        ['--min-cycle=5','--max-cycle=4'],['--min-cycle=20.5'],['--max-cycle=-2'],
                        ['--max-cycle=5','--max-cycle=6'],['--steps=0'],['--show-target',*job],
                        ['--server=x','--serve=x'],['--portable','--original']]:
                call(gpu,bad,2)
        assert call('0 0 0 none',['--server=x',*job])[0]=='/opt/bin/sm80/portable'
        call('0 0 0 none',['--show-target'],2)
        call('1 7 0 V100',[key,*job],2)
        return count

if __name__=='__main__':
    print('Verified',test(Path(__file__).with_name('dispatch.cpp')),'dispatch checks')
