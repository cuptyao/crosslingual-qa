"""Evaluate the same 48 questions and verify A* against full enumeration."""
import csv
import json
import math
from statistics import median
from time import perf_counter_ns

from search import Index, ROOT, calibrate, exhaustive


def evaluate(index, params):
    a, b = params['alpha'], params['beta']
    rows = []
    for number, q in enumerate(index.test, 1):
        base = q['contrast_raw']
        option = base['choice']
        ranking = q['ranking']
        features = index.features(q, option)
        def result(x, y, heuristic=True):
            return index.search(ranking, q['first']+option, x, y, heuristic)
        astar = result(a,b)
        uniform = result(a,b,False)
        baseline = result(50,50)
        for search, alpha, beta in [(astar,a,b), (uniform,a,b), (baseline,50,50)]:
            cost, rank, window = exhaustive(features, alpha, beta)
            assert (search['rank'], search['window']) == (rank+1, window)
            assert math.isclose(search['cost'], cost, abs_tol=1e-10)
        row = dict(number=number, choice='ABCD'[option], correct=int(option==q['answer']),
                   model=int(base['evidence']==q['gold']), first=int(ranking[0][0]==q['gold']),
                   equal=int(baseline['doc']==q['gold']), calibrated=int(astar['doc']==q['gold']),
                   gold_rank=next((j for j, (key, _) in enumerate(ranking, 1) if key==q['gold']), 0),
                   selected=astar['rank'], segment=astar['window']+1,
                   expanded=astar['expanded'], uniform_expanded=uniform['expanded'],
                   exact=astar['exact'], uniform_exact=uniform['exact'],
                   full=sum(len(index.docs[key]['spans']) for key, _ in ranking))
        rows.append(row)
    return rows


def benchmark(index, params):
    a, b = params['alpha'], params['beta']
    timings = {key: [] for key in ['astar','uniform','full']}
    for turn in range(8):
        keys = list(timings)
        for name in keys[turn%3:] + keys[:turn%3]:
            start = perf_counter_ns()
            for q in index.test:
                answer = q['contrast_raw']['choice']
                if name == 'full':
                    exhaustive(index.features(q,answer), a,b)
                else:
                    index.search(q['ranking'], q['first']+answer, a,b, name=='astar')
            elapsed = (perf_counter_ns()-start)/1e6
            if turn:
                timings[name].append(round(elapsed, 4))
    return timings


def main():
    index = Index()
    parameters = calibrate(index)
    rows = evaluate(index,parameters)
    output = ROOT/'results'
    output.mkdir(exist_ok=True)
    with (output/'cases.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    totals = {key: sum(r[key] for r in rows) for key in
              ['correct','expanded','uniform_expanded','exact','uniform_exact','full']}
    scores = {}
    for name in ['model','first','equal','calibrated']:
        scores[name] = dict(hits=sum(r[name] for r in rows),
                            joint=sum(r['correct']*r[name] for r in rows))
    sweep = {}
    for prefix in [128, 256, 320, 352]:
        comparison = rows if prefix == 320 else evaluate(Index(prefix=prefix),parameters)
        sweep[prefix] = {k:sum(row[k] for row in comparison) for k in ('expanded','exact')}
        sweep[prefix]['products'] = totals['full']*prefix+sweep[prefix]['exact']*(384-prefix)
    timing = benchmark(index,parameters)
    summary = dict(calibration=parameters, totals=totals, scores=scores,
                   prefixes=sweep, median_ms={k:median(v) for k,v in timing.items()}, batch_ms=timing)
    text = json.dumps(summary,indent=2)
    (output/'summary.json').write_text(text, 'utf8')
    print(text)


if __name__ == '__main__':
    main()
