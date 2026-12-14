"""Apply a study-only, validated threshold switch to an isolated build tree."""
import hashlib
from pathlib import Path

def swap(p,a,b):
    text=p.read_text()
    assert text.count(a)==1,(p,a)
    p.write_text(text.replace(a,b))

def experiment(od):
    header=od/'portable/portable.cuh'
    assert hashlib.sha256(header.read_bytes()).hexdigest()=='f92763373348edeb6a6f21a67d1e26fe0c53439ec34dcf0820f22dde79fdfe70'
    swap(header,'        sourceSteps=plan.compressed()?200:0;',r'''        sourceSteps=plan.compressed()?200:0;
        if(const char* env=std::getenv("CF27_STOP_RMS")){
            const std::string profile(env);
            if(plan.model!="opendde_v2") throw std::invalid_argument("OpenDDE v2 study only");
            if(profile=="0.20")rms=.20;
            else if(profile=="0.10")rms=.10;
            else if(profile!="0.35")throw std::invalid_argument("Unknown stopping threshold");
        }
        std::fprintf(stderr,"CF27_STUDY threshold=%.2f streak=2\n",rms);''')
    build=od/'sif/build_sif.py'
    swap(build,"'version':'10.0'","'version':'10.0-rms-study','scope':'SM8x OpenDDE v2 only, private study'")
    swap(build,"'Version':'10.0'","'Version':'10.0-rms-study'")
    swap(od/'sif/help.txt','cf-cuda-od2-fast-x64-cu12 10.0','cf-cuda-od2-fast-x64-cu12 10.0-rms-study (experimental SM8x)')
    runner=od/'sif/run5x5.py.in'
    swap(runner,"    flags=['--model='+model]",'''    threshold=os.environ.get('CF27_STOP_RMS','0.35')
    if threshold not in ('0.35','0.20','0.10') or model!='opendde_v2':
        ap.error('Expected a study threshold and OpenDDE v2')
    env[prefix+'ENV_CF27_STOP_RMS']=threshold
    flags=['--model='+model]''')
    swap(runner,"        if 'CF27 route='+route not in log:raise ValueError('Runtime route changed')","""        if 'CF27 route='+route not in log:raise ValueError('Runtime route changed')
        if route!='portable' or 'CF27_STUDY threshold='+threshold+' streak=2' not in log:
            raise ValueError('Unexpected threshold or engine')""")

if __name__=='__main__':
    import shutil
    base=Path(__file__).resolve().parents[2]
    out=base.parent/'rms-study'
    if out.exists():
        raise SystemExit('Use a checkout without an existing rms-study directory')
    shutil.copytree(base,out,ignore=shutil.ignore_patterns('build','benchmarks','__pycache__','*.sif'))
    experiment(out)
    print('Prepared',out)
