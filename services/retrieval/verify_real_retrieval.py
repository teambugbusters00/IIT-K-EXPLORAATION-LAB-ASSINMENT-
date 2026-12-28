"""Real-data API/offline ranking comparison and RSS report. Requires original pack/cache."""
import argparse
import json
import os
import resource
import time
from retrieval_service import Retrieval

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--bundle',required=True)
    p.add_argument('--model',required=True)
    p.add_argument('--queries',required=True,help='Local JSON list of typed query text + filters; never upload private data')
    p.add_argument('--repeats',type=int,default=3)
    args=p.parse_args()
    rows=json.load(open(args.queries))
    engine=Retrieval(args.bundle,args.model)
    results=[]
    for _ in range(args.repeats):
        for item in rows:
            for method in ('sparse','dense','hybrid'):
                start=time.perf_counter()
                q=engine.search(item['query'],method,item.get('filters',{}),20)
                results.append({'query_id':item['query_id'],'method':method,
                                'seconds':time.perf_counter()-start,
                                'rankings':[{'passage_id':r['passage_id'],'score':r['score']}for r in q]})
    print(json.dumps({'coverage':engine.manifest['coverage'],'calls':len(results),'peak_rss_mib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,'results':results}))
if __name__=='__main__':main()
