import argparse
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer


MODEL = 'multilingual-e5-small (Xenova ONNX int8)'
METHODS = ('bm25_sw', 'e5_en', 'contrast_en', 'filtered_en')


def load_data(path):
    with ZipFile(path) as archive:
        langs = [{(r['link'], int(r['question_number'])): r for r in map(json.loads, archive.read(
            f'Belebele/{lang}_Latn.jsonl').splitlines())} for lang in ('swh', 'eng')]
    swahili, english = langs
    if len(swahili) != 900 or swahili.keys() != english.keys():
        raise ValueError('Unexpected Belebele alignment')
    docs = {}
    questions = []
    for key in sorted(swahili):
        sw, en = swahili[key], english[key]
        if sw['correct_answer_num'] != en['correct_answer_num']:
            raise ValueError(f'Gold option disagreement for {key}')
        passage_key = key[0]
        doc_id = hashlib.sha256(passage_key.encode()).hexdigest()[:14]
        record = {'id': doc_id, 'source': sw['link'], 'sw': sw['flores_passage'], 'en': en['flores_passage']}
        if docs.setdefault(doc_id, record) != record:
            raise ValueError(f'Passage alignment disagreement for {key}')
        questions.append({'id': f'{doc_id}-{key[1]}', 'doc': doc_id, 'sw': sw['question'],
                          'options': [sw[f'mc_answer{index}'] for index in range(1, 5)],
                          'answer': int(sw['correct_answer_num']) - 1})
    return docs, questions


def partition(docs, questions, seed, test_size):
    rng = np.random.default_rng(seed)
    ids = rng.permutation(sorted(docs)).tolist()
    if len(ids) != 488 or not 1 <= test_size <= 100:
        raise ValueError('Expected 488 passages and between 1 and 100 test questions')
    train_ids, dev_ids, test_ids = ids[:185], ids[185:225], ids[225:385]
    buckets = [set(train_ids), set(dev_ids), set(test_ids[:test_size])]
    choices = {item['doc']: item for item in sorted(questions, key=lambda row: row['id'], reverse=True)}
    train = [item for item in questions if item['doc'] in buckets[0]]
    dev = [choices[doc] for doc in dev_ids]
    test = [choices[doc] for doc in test_ids[:test_size]]
    assert not set(test_ids) & (buckets[0] | buckets[1])
    return train_ids, dev_ids, test_ids, train, dev, test


class Encoder:
    def __init__(self, folder):
        self.tokenizer = Tokenizer.from_file(str(folder / 'tokenizer.json'))
        self.tokenizer.enable_truncation(max_length=256)
        self.tokenizer.enable_padding(pad_id=1, pad_token='<pad>')
        config = ort.SessionOptions()
        config.intra_op_num_threads = 6
        config.inter_op_num_threads = 1
        with (folder / 'model_quantized.onnx').open('rb') as source:
            self.session = ort.InferenceSession(source.read(), sess_options=config, providers=['CPUExecutionProvider'])
        self.feeds = {node.name for node in self.session.get_inputs()}

    def embed(self, texts, role):
        vectors = []
        for start in range(0, len(texts), 24):
            tokens = self.tokenizer.encode_batch([f'{role}: {item}' for item in texts[start:start+24]])
            ids = np.asarray([entry.ids for entry in tokens], dtype=np.int64)
            mask = np.asarray([entry.attention_mask for entry in tokens], dtype=np.int64)
            feeds = {'input_ids': ids, 'attention_mask': mask, 'token_type_ids': np.zeros_like(ids)}
            values = self.session.run(None, {name: feeds[name] for name in self.feeds})[0]
            if values.ndim == 3:
                values = (values * mask[:, :, None]).sum(1) / mask.sum(1, keepdims=True)
            vectors.append((values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-12)).astype('float32'))
        return np.concatenate(vectors)


def words(text):
    return re.findall(r'[^\W_]+', text.casefold())


def lexical(queries, passages):
    docs = [Counter(words(text)) for text in passages]
    lengths = np.array([sum(item.values()) for item in docs])
    frequency = Counter(term for doc in docs for term in doc)
    normalization = 1.2 * (0.25 + 0.75 * lengths / lengths.mean())
    result = []
    for query in queries:
        scores = np.zeros(len(docs))
        for term in set(words(query)):
            df = frequency[term]
            if df:
                tf = np.array([doc[term] for doc in docs])
                scores += math.log1p((len(docs)-df+0.5)/(df+0.5)) * tf * 2.2 / (tf + normalization)
        result.append(scores)
    return np.array(result)


def normalize(vector):
    return vector / np.maximum(np.linalg.norm(vector, axis=-1, keepdims=True), 1e-12)


def fit_ranker(queries, passages, positive, rng, steps=160):
    diagonal = np.ones(queries.shape[1], dtype=np.float32)
    train_base = queries @ passages.T
    for index, column in enumerate(positive):
        train_base[index, column] = -100
    hard = np.argsort(-train_base, axis=1, kind='stable')[:, :8]
    trace = []
    for step in range(steps):
        selected = rng.choice(len(queries), 40, replace=False)
        ids = np.column_stack([positive[selected], hard[selected], rng.integers(0, len(passages), (len(selected),4))])
        valid = ids != positive[selected,None]
        valid[:,0] = True
        query = queries[selected]
        pair = query[:,None,:] * passages[ids]
        logits = (pair @ diagonal) / 0.055
        logits[~valid] = -1e6
        relative = logits - logits.max(1, keepdims=True)
        probabilities = np.exp(relative)
        probabilities /= probabilities.sum(1, keepdims=True)
        if step in (0, steps-1):
            trace.append(float(-np.log(probabilities[:,0]).mean()))
        probabilities[:,0] -= 1
        gradient = (probabilities[:,:,None] * pair).sum(1).mean(0) / 0.055
        diagonal = np.clip(diagonal - 2.5*(gradient + 0.001*(diagonal-1)), 0.15, 3)
    return diagonal, trace


def factual_features(question_options, documents):
    scores = np.einsum('qod,qkd->qok', question_options, documents)
    rivals = np.stack([np.max(np.delete(scores, index, axis=1), axis=1) for index in range(4)], axis=1)
    return np.stack([scores, scores-rivals], axis=-1)


def verifier_fit(train, develop):
    positive, negatives = train
    flat = np.concatenate([positive, negatives.reshape(-1, 2)])
    center = flat.mean(0)
    scale = flat.std(0).clip(1e-5)
    pos = (positive-center)/scale
    neg = (negatives-center)/scale
    weight = np.zeros(2)
    trace = []
    for step in range(280):
        difference = (pos[:,None,:]-neg) @ weight
        if step in (0,279):
            trace.append(float(np.logaddexp(0,-difference).mean()))
        weight += 0.12 * (((pos[:,None,:]-neg) / (1+np.exp(difference[:,:,None].clip(-35,35)))).mean((0,1)) - 0.025*weight)
    def score(items):
        return (items-center)/scale @ weight
    val_pos, val_neg = map(score, develop)
    thresholds = np.unique(np.round(np.concatenate([val_pos, val_neg.ravel()]), 7))
    sweep = [(float(((val_pos>=t).mean()+(val_neg<t).mean())/2), float(t)) for t in thresholds]
    balanced, threshold = max(sweep)
    return score, threshold, balanced, trace


def ordered(values):
    return np.argsort(-values, axis=1, kind='stable')


def mean_recall(ranking, ids, questions, count):
    return float(np.mean([question['doc'] in [ids[pos] for pos in row[:count]] for question, row in zip(questions, ranking)]))


def prepare(args):
    docs, questions = load_data(args.data)
    train_ids, dev_ids, test_ids, train, dev, test = partition(docs, questions, args.seed, args.test_size)
    items = [*train, *dev, *test]
    corpus = [*train_ids, *dev_ids, *test_ids]
    positions = {doc_id:index for index,doc_id in enumerate(corpus)}
    encoder = Encoder(args.encoder)
    print(f'Encoding {len(corpus)} English passages', flush=True)
    texts = [docs[order]['en'] for order in corpus]
    passage = encoder.embed(texts, 'passage')
    print(f'Encoding {len(items)} Swahili questions', flush=True)
    query = encoder.embed([row['sw'] for row in items], 'query')
    count_train, count_dev = len(train), len(dev)
    dev_end = count_train + count_dev
    positives = np.array([positions[row['doc']] for row in items])
    weights, rank_loss = fit_ranker(query[:count_train], passage[:len(train_ids)], positives[:count_train],
                                   np.random.default_rng(args.seed+3))
    dev_query, test_query = query[count_train:dev_end], query[dev_end:]
    dev_passage, test_passage = passage[len(train_ids):len(train_ids)+len(dev_ids)], passage[-len(test_ids):]
    def ranks(query_matrix, pool):
        base = query_matrix @ pool.T
        shortlist = ordered(base)[:,:min(20,len(pool))]
        contrast = (query_matrix*weights) @ pool.T
        restricted = np.full_like(contrast, -np.inf)
        np.put_along_axis(restricted, shortlist, np.take_along_axis(contrast, shortlist, axis=1), axis=1)
        return base, ordered(base), restricted, ordered(restricted)
    _, _, dev_scores, dev_ranks = ranks(dev_query, dev_passage)
    _, raw_e5, test_scores, ranked = ranks(test_query, test_passage)
    dev_pos = {doc_id:index for index,doc_id in enumerate(dev_ids)}
    eligible = [float(dev_scores[index,dev_pos[row['doc']]]) for index,row in enumerate(dev)
                if dev_pos[row['doc']] in dev_ranks[index,:3]]
    filtering_floor = float(np.quantile(eligible,0.1)) if eligible else -100
    filtered = [[int(column) for position,column in enumerate(row[:3]) if position == 0 or test_scores[index,column] >= filtering_floor]
                for index,row in enumerate(ranked)]
    bm25 = ordered(lexical([row['sw'] for row in test], [docs[doc_id]['sw'] for doc_id in test_ids]))
    rankings = dict(zip(METHODS,[bm25[:,:3].tolist(),raw_e5[:,:3].tolist(),ranked[:,:3].tolist(),filtered]))
    print('Training a separate factual consistency margin on correct / incorrect options', flush=True)
    choice_texts = [f'{row["sw"]} {option}' for row in items for option in row['options']]
    choices = encoder.embed(choice_texts, 'query').reshape(len(items),4,-1)
    gold = np.array([row['answer'] for row in items])
    wrong = np.array([[index for index in range(4) if index!=answer] for answer in gold])
    factual = factual_features(choices, passage[positives][:,None,:])[:,: ,0,:]
    mismatched = np.array([(index+1)%len(train_ids) for index in positives[:count_train]] +
                          [len(train_ids)+(index-len(train_ids)+1)%len(dev_ids) for index in positives[count_train:dev_end]])
    wrong_doc = factual_features(choices[:dev_end], passage[mismatched][:,None,:])[:,: ,0,:]
    def examples(start,end):
        idx=np.arange(start,end)
        return factual[idx,gold[idx]], np.concatenate([factual[idx[:,None],wrong[idx]],wrong_doc[idx,gold[idx]][:,None,:]],axis=1)
    score, threshold, balanced, fact_loss = verifier_fit(examples(0,count_train),examples(count_train,dev_end))
    queries = []
    for index, question in enumerate(test):
        result = dict(question)
        result['retrieved'] = {method:[test_ids[column] for column in ranking[index]] for method, ranking in rankings.items()}
        ids = rankings['filtered_en'][index]
        features = factual_features(choices[dev_end+index:dev_end+index+1],test_passage[ids][None,:,:])[0]
        result['verifier'] = score(features).round(6).tolist()
        queries.append(result)
    recalls = {method: {f'recall@{count}':mean_recall(ranking,test_ids,test,count) for count in [1,3]} for method,ranking in rankings.items()}
    bundle = {'encoder':MODEL,'seed':args.seed,'sizes':{'train_docs':len(train_ids),'train_questions':len(train),
              'dev_docs':len(dev_ids),'dev_questions':len(dev),'test_pool_docs':len(test_ids),'test_questions':len(test)},
              'documents':{doc_id:docs[doc_id] for doc_id in test_ids},'questions':queries,'retrieval':recalls,
              'threshold':threshold,'val_verifier_balanced_accuracy':balanced,'filtering_floor':filtering_floor,
              'contrast_train_losses':rank_loss,'verifier_train_losses':fact_loss}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(bundle,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(recalls), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--encoder', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--test-size', type=int, default=48)
    prepare(parser.parse_args())
