"""Paired checks for context size, citation changes and search correctness."""
import argparse
import json
from collections import Counter
from search import Index, ROOT, exhaustive


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--retrieval', type=type(ROOT), help='Optional full retrieval.json from retrieval.py')
    args = parser.parse_args()
    if args.retrieval:
        source = json.loads(args.retrieval.read_text('utf8'))
        contexts = {q['id']:q['retrieved']['filtered_en'] for q in source['questions']}
    else:
        contexts = json.loads((ROOT/'data/context.json').read_text('utf8'))
    index = Index()
    summary = json.loads((ROOT/'results/summary.json').read_text('utf8'))
    a, b = (summary['calibration'][k] for k in ['alpha', 'beta'])
    stats = Counter()
    changes = {'model':[], 'first':[], 'equal':[]}
    for number,q in enumerate(index.test,1):
        raw = q['contrast_raw']
        keys = contexts[q['id']]
        assert keys == [item[0] for item in q['ranking'][:len(keys)]]
        assert keys[int(raw['generated'][-1])-1] == raw['evidence']
        stats['supplied_'+str(len(keys))] += 1
        stats['cited_'+raw['generated'][-1]] += 1
        stats['gold_in_20'] += q['gold'] in [k for k,_ in q['ranking']]
        stats['gold_in_context'] += q['gold'] in keys
        for option in range(4):
            result = index.search(q['ranking'],q['first']+option,a,b)
            _, rank, segment = exhaustive(index.features(q,option),a,b)
            assert (rank+1,segment)==(result['rank'],result['window'])
            stats['checked_paths'] += 1
        query = q['first']+raw['choice']
        limited = index.search(q['ranking'][:len(keys)],query,a,b)
        full = index.search(q['ranking'],query,a,b)
        equal = index.search(q['ranking'],query,50,50)
        stats['limited_hits'] += limited['doc']==q['gold']
        stats['limited_joint'] += limited['doc']==q['gold'] and raw['choice']==q['answer']
        stats['outside_context'] += full['doc'] not in keys
        stats['outside_context_hit'] += full['doc'] not in keys and full['doc']==q['gold']
        for k,key in [('model',raw['evidence']),('first',keys[0]),('equal',equal['doc'])]:
            delta = int(full['doc']==q['gold'])-int(key==q['gold'])
            if delta:
                changes[k].append(number*delta)
    output = json.dumps(dict(counts=stats, signed_changes=changes),indent=2)
    (ROOT/'results/paired.json').write_text(output,'utf8')
    print(output)


if __name__ == '__main__':
    main()
