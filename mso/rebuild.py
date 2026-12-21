"""Optional regeneration of the generator experiments using the supplied reference caches."""
import os,sys,subprocess,argparse
from pathlib import Path
def run(*args):
    print('Running',*args,flush=True)
    subprocess.run([sys.executable,*map(str,args)],check=True)
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('folder',help='Extracted contest directory')
    a.add_argument('raw',help='Original probs.zip or test_probabilities.npy')
    a.add_argument('oof',help='Original oof_2025_cache.zip')
    args=a.parse_args()
    for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_MAX_THREADS']:
        os.environ[k]='1' if k=='OPENBLAS_NUM_THREADS' else '2'
    root=Path(args.folder).resolve()
    if not (root/'train.csv').exists():raise SystemExit('Expected a folder containing train.csv')
    run('replay.py',root,'--restore','--oof',args.oof)
    run('protocol.py',root)
    run('experiments.py',root,'--draws','5')
    run('experiments.py',root,'--variant','shape','--draws','5')
    for name in ('no_steps','linear'):
        run('experiments.py',root,'--variant',name,'--years','2024','2025')
    run('experiments.py',root,'--variant','smooth','--years','2024')
    run('experiments.py',root,'--years','2024','2025','--draws','2','--rich')
    run('experiments.py',root,'--variant','shape','--years','2024','2025','--draws','4','--rich')
    run('additional.py',root)
    run('additional.py',root,'--rich')
    run('sensitivity.py',root/'train.csv')
    run('density.py',root)
    run('evidence.py')
    run('calibrated.py',root)
    run('diagnosis.py',root)
    run('signals.py',root,args.oof)
    run('components.py',root,args.oof)
    run('aligned.py',root,args.oof)
    run('finalize.py',root,args.raw,args.oof)
    run('checks.py',root)
