"""One-command, offline replay of the numerical checks.
Use python3 verify_release.py --help to display options. The programs never query a model.
"""
import argparse,hashlib,json,os,subprocess,sys
from pathlib import Path
HOME=Path(__file__).resolve().parent
STEPS=('generate','reports','contrasts','replay','findings','quiz','openbook','emobind','readout','corpora','tables','routing_soft','attribution')
def sha256(f):
    h=hashlib.sha256()
    with f.open('rb') as r:
        for p in iter(lambda:r.read(1024*1024),b''):h.update(p)
    return h.hexdigest()
def require(ok,message):
    if not ok:raise SystemExit(message)
def run():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--paper',type=Path,help='Also compare an anonymous PDF with the packaged PDF digest.')
    ap.add_argument('--source',type=Path,help='Also compare a source ZIP with the packaged source digest.')
    ap.add_argument('--hash-only',action='store_true',help='Verify the package without running the numerical checks.')
    ap.add_argument('--exact-logs',action='store_true',help='Also require identical printed logs. Use this option on the recorded software stack.')
    ap.add_argument('--only',choices=STEPS,nargs='+',help='Select a subset. By default all checks are run.')
    ap.add_argument('--jobs',type=int,choices=range(1,5),default=1,help='Run up to four independent checks at once. Default 1.')
    args=ap.parse_args()
    index=json.loads((HOME/'release_manifest.json').read_text(encoding='utf-8'))
    for f,k in [(args.paper,'pdf'),(args.source,'tex')]:
        if f:require(f.is_file() and sha256(f)==index[k],'Different '+k+' or missing file.')
    print('Paper SHA-256',index['pdf'])
    for name,expected in sorted(index['files'].items()):
        f=HOME/name
        require(f.parent==HOME and f.is_file() and not f.is_symlink() and sha256(f)==expected,'Changed or missing '+name)
    print('Verified',len(index['files']),'files. Reference versions',index['versions'],flush=True)
    if args.hash_only:return
    env=os.environ.copy()
    for k in ('PYTHONOPTIMIZE','PYTHONHOME','PYTHONPATH'):env.pop(k,None)
    env.update(PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',
        MKL_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1',TRANSFORMERS_OFFLINE='1',HF_HUB_OFFLINE='1')
    selected=args.only or tuple(name for name in STEPS if name!='routing_soft' or 'routing_soft.py' in index['files'])
    if args.jobs>1:selected=sorted(selected,key=lambda k:k!='openbook')
    def check(pair):
        n,k=pair
        require(k+'.py' in index['files'] and k+'.log' in index['files'],'Missing reference for '+k)
        print('Running',n,'of',len(selected),k,flush=True)
        p=subprocess.run([sys.executable,'-B',k+'.py'],cwd=HOME,env=env,stdout=subprocess.PIPE)
        require(p.returncode==0,'Failed '+k)
        text=p.stdout.decode('utf-8').replace('\r\n','\n')
        same=text==(HOME/(k+'.log')).read_text(encoding='utf-8')
        if not same:
            print('Program assertions passed but output differs from the reference log for',k,flush=True)
            require(not args.exact_logs,'Text mismatch for '+k)
        print(text.strip().splitlines()[-1],flush=True)
        return int(same)
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        exact=sum(pool.map(check,enumerate(selected,1)))
    print('Numerical modules passed',len(selected),'matching logs',exact)
if __name__=='__main__':run()
