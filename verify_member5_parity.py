"""Compare live Flask route scores against the saved original V6 CSV. Never refit."""
import argparse
import csv
import io
import math
from pathlib import Path
from run_member5 import configure, ROOT

CATEGORIES={'good','bent','color','flip','scratch'}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv',type=Path)
    parser.add_argument('--all',action='store_true',help='Check all 115 rows instead of one per category')
    parser.add_argument('--model',type=Path)
    args=parser.parse_args()
    with args.csv.open(encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
    if len(rows)!=115 or {r['category'] for r in rows}!=CATEGORIES or len({(r['category'],r['filename']) for r in rows})!=115:
        raise ValueError('Expected 115 distinct original V6 CSV rows')
    chosen=rows if args.all else [next(r for r in rows if r['category']==c and r['filename']==('005.png' if c=='bent' else '000.png')) for c in sorted(CATEGORIES)]
    app=configure(args.model); client=app.test_client(); failures=0
    for row in chosen:
        name=row['filename']; category=row['category']
        if Path(name).name!=name or not name.endswith('.png') or category not in CATEGORIES: raise ValueError('Invalid sample name')
        p=ROOT/'data'/'metal_nut'/'test'/category/name
        response=client.post('/api/inspect',data={'image':(io.BytesIO(p.read_bytes()),name)},content_type='multipart/form-data')
        actual=(response.get_json() or {}).get('v6',{})
        expected=float(row['score'])
        score=actual.get('score')
        ok=response.status_code==200 and actual.get('status')=='scored' and isinstance(score,(float,int)) and math.isclose(score,expected,rel_tol=1e-5,abs_tol=1e-5) and actual.get('prediction')==row['prediction']
        if not ok: failures+=1
        print(f"{'PASS' if ok else 'FAIL'} {category}/{name}: expected={expected:.8f} actual={score} prediction={actual.get('prediction')} HTTP={response.status_code}",flush=True)
    print(f'Parity: {len(chosen)-failures}/{len(chosen)}; failures={failures}')
    raise SystemExit(1 if failures else 0)

if __name__=='__main__': main()
