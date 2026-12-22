"""Build local features from paired Belebele records. Only this step needs ONNX."""
import argparse
import json
import re
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from retrieval import Encoder, fit_ranker, load_data, ordered, partition


def windows(article):
    # Keep adjacent sentences together so names and attributed statements can co-occur.
    sentences = re.split(r'(?<=[.?!])\s+(?=[A-Z0-9"])', article.strip())
    return [' '.join(sentences[i:i+2]) for i in range(max(1, len(sentences)-1))]


def english_items(path):
    with ZipFile(path) as archive:
        entries = archive.read('Belebele/eng_Latn.jsonl').splitlines()
    return {(r['link'], int(r['question_number'])):
            [r['question'], [r[f'mc_answer{i}'] for i in range(1, 5)]]
            for r in map(json.loads, entries)}


def build(args):
    documents, questions = load_data(args.data)
    train_ids, dev_ids, test_ids, train, dev, test = partition(documents, questions, 42, 48)
    aligned = english_items(args.data)
    prior = json.loads(args.answers.read_text('utf8'))['results']
    if [x['id'] for x in test] != [x['id'] for x in prior]:
        raise ValueError('The 48 question IDs must match the Qwen log in order')
    encoder = Encoder(args.encoder)
    corpus = train_ids + dev_ids + test_ids
    print('Encoding questions and articles', flush=True)
    vectors = encoder.embed([documents[k]['en'] for k in corpus], 'passage')
    queries = encoder.embed([q['sw'] for q in train + dev + test], 'query')
    targets = np.array([train_ids.index(q['doc']) for q in train])
    weights, _ = fit_ranker(queries[:len(train)], vectors[:len(train_ids)], targets,
                            np.random.default_rng(45))
    print('Preparing two-sentence passages and question-option vectors', flush=True)
    spans = []
    articles = {}
    for key in dev_ids + test_ids:
        paragraphs = windows(documents[key]['en'])
        articles[key] = {'source': documents[key]['source'], 'first': len(spans),
                         'text': documents[key]['en'], 'spans': paragraphs}
        spans.extend(paragraphs)
    passages = encoder.embed(spans, 'passage')
    qa = encoder.embed([q['sw']+' '+opt for q in dev+test for opt in q['options']], 'query')
    # Write little-endian floats. Search reads these without third-party dependencies.
    args.output.mkdir(parents=True, exist_ok=True)
    np.vstack([passages, qa]).astype('<f4').tofile(args.output/'vectors.bin')
    cases = {'dev': [], 'test': []}
    for split, items, keys, shift in [('dev', dev, dev_ids, 0), ('test', test, test_ids, len(dev))]:
        pool = vectors[[corpus.index(key) for key in keys]]
        qvec = queries[len(train)+shift:len(train)+shift+len(items)]
        shortlist = ordered(qvec @ pool.T)[:, :20]
        reweighted = (qvec*weights) @ pool.T
        for i, q in enumerate(items):
            ranking = sorted(shortlist[i], key=lambda j: -reweighted[i, j])
            row = {'first': len(spans)+4*(shift+i),
                   'ranking': [[keys[j], float(reweighted[i, j])] for j in ranking],
                   'gold': q['doc']}
            if split == 'test':
                source = documents[q['doc']]['source']
                question_en, options_en = aligned[source, int(q['id'].split('-')[-1])]
                row.update(id=q['id'], question=q['sw'], options=q['options'],
                           question_en=question_en, options_en=options_en, answer=q['answer'])
                for name, run in prior[i]['runs'].items():
                    row[name] = {k: run[k] for k in ('generated', 'choice', 'evidence')}
                if row['contrast_raw']['choice'] is None:
                    raise ValueError('Fixed-answer experiment needs an answered base case')
            cases[split].append(row)
    bundle = {'width': int(qa.shape[1]), 'docs': articles, **cases}
    (args.output/'index.json').write_text(json.dumps(bundle, ensure_ascii=False), 'utf8')
    print('Feature index ready:', len(spans), 'passages;', qa.shape, 'answer vectors')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--encoder', type=Path, required=True)
    parser.add_argument('--answers', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path(__file__).parent/'data')
    build(parser.parse_args())
