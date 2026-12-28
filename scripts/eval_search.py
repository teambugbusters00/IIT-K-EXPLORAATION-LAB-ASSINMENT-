"""Run full local search evaluation; output may contain dataset excerpts, keep output private."""
import argparse,json,os,pathlib,sys,time
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]))
from src.search import SearchEngine
p=argparse.ArgumentParser()
p.add_argument('--data',default=os.getenv('VAIDH_DATA_ROOT') or os.getenv('DATA_ROOT'));p.add_argument('--out',required=True)
p.add_argument('--dense-model');x=p.parse_args()
if not x.data:p.error('Set --data or VAIDH_DATA_ROOT/DATA_ROOT to the supplied pack root')
t=time.time();e=SearchEngine(x.data,x.dense_model);report=e.evaluate();report['elapsed_s']=round(time.time()-t,3)
out=pathlib.Path(x.out);out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(report,indent=2,ensure_ascii=False))
print(json.dumps({'coverage':report['coverage'],'method_averages':report['methods'],'graph':report['graph']['averages'],'optimization':{k:v for k,v in report['optimization'].items() if k!='latencies_ms'},'elapsed_s':report['elapsed_s']},indent=2))
