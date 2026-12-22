import argparse
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median
from urllib.request import Request, urlopen


MODEL = 'Qwen2.5-1.5B-Instruct Q4_K_M (Ollama distribution)'
METHODS = ('llm', 'mono', 'contrast_raw', 'contrast_checked')


class LocalModel:
    def __init__(self, endpoint):
        if not re.fullmatch(r'http://127\.0\.0\.1:\d+', endpoint):
            raise ValueError('Use a local llama.cpp endpoint such as http://127.0.0.1:18765')
        self.endpoint = endpoint

    def reply(self, prompt, context_size, allowed=None):
        alphabet = 'ABCD'
        answers = list('ABCD') if allowed is None else [alphabet[index] for index in allowed]
        source_ids = [str(index) for index in range(1, context_size+1)]
        positives = '"' + '" | "'.join(answers) + '"'
        support = '"' + '" | "'.join(source_ids or ['0']) + '"'
        grammar = f'root ::= ({positives}) " " ({support}) | "X 0"'
        body = {'messages': [
            {'role':'system','content':'Jibu swali la Kiswahili. Soma chaguo na marejeo kama yapo. Fuata muundo wa kutoa jibu.'},
            {'role':'user','content':prompt}], 'temperature':0, 'seed':42, 'max_tokens':10,
            'grammar': grammar, 'cache_prompt':True}
        request = Request(self.endpoint+'/v1/chat/completions',
                          data=json.dumps(body,ensure_ascii=False).encode(), headers={'Content-Type':'application/json'})
        begun = time.perf_counter()
        with urlopen(request, timeout=100) as response:
            data = json.load(response)
        item = data['choices'][0]
        result = item['message']['content'].strip()
        parsed = re.fullmatch(r'([A-DX]) ([0-3])',result)
        if not parsed:
            raise RuntimeError(f'Unexpected generator output: {result!r}')
        choice, citation = parsed.groups()
        return {'choice': alphabet.index(choice) if choice!='X' else None, 'citation':int(citation),
                'generated':result,'server_model':data['model'],'seconds':time.perf_counter()-begun}


def prompt(question, documents, correction=False, allowed=None):
    refs = '\n'.join(f'[{index}] {document}' for index,document in enumerate(documents, 1))
    options = '\n'.join(f'{letter}. {value}' for letter,value in zip('ABCD',question['options']))
    if documents:
        instruction = 'Chagua jibu linaloungwa mkono na marejeo na taja nambari yake. Mfano: B 2. Kama hakuna ushahidi, andika X 0.'
    else:
        instruction = 'Chagua jibu bora ikiwa unalijua na andika nambari 0. Mfano: B 0. Kama huna uhakika, andika X 0.'
    if correction:
        instruction += ' Jibu la kwanza halikuwa na ushahidi wa kutosha. Kagua marejeo upya. Chaguo yanayoruhusiwa ni: ' + ', '.join('ABCD'[index] for index in allowed) + '.'
    return '\n\n'.join(filter(None, [instruction, refs and f'Marejeo:\n{refs}', f'Swali: {question["sw"]}\n{options}']))


def test_question(model, question, docs, threshold):
    def draft(ids, lang, allowed=None):
        texts = [docs[doc_id][lang] for doc_id in ids]
        result = model.reply(prompt(question,texts,allowed is not None,allowed),len(ids),allowed)
        result['evidence'] = ids[result['citation']-1] if result['citation'] else None
        return result

    ids = question['retrieved']['filtered_en']
    plain = draft([], 'sw')
    mono = draft(question['retrieved']['bm25_sw'],'sw')
    original = draft(ids,'en')
    verified = dict(original)
    verified['action'] = 'accept'
    scores = question['verifier']
    choice,citation = original['choice'],original['citation']
    if choice is None or not citation or scores[choice][citation-1] < threshold:
        allowed = [index for index,row in enumerate(scores) if max(row)>=threshold]
        if allowed:
            correction = draft(ids,'en',allowed)
            picked,support = correction['choice'],correction['citation']
            if picked is not None and support and scores[picked][support-1]>=threshold:
                verified = dict(correction, action='retry_accept',
                                seconds=original['seconds']+correction['seconds'], repair=correction['generated'])
            else:
                verified.update(choice=None,citation=0,evidence=None,generated='X 0',action='retry_abstain',
                                seconds=original['seconds']+correction['seconds'],repair=correction['generated'])
        else:
            verified.update(choice=None,citation=0,evidence=None,generated='X 0',action='no_supported_option')
    return {'id':question['id'],'reference':question['doc'],'gold':question['answer'],
            'runs':dict(zip(METHODS,[plain,mono,original,verified]))}


def summarize(results):
    totals = {}
    for method in METHODS:
        runs = [(row,row['runs'][method]) for row in results]
        answered = [(row,run) for row,run in runs if run['choice'] is not None]
        correct = sum(run['choice']==row['gold'] for row,run in answered)
        spoiled = sum((run['choice']!=row['gold'] or run['evidence']!=row['reference']) for row,run in answered)
        totals[method] = dict(questions=len(runs),answered=len(answered),correct=correct,
            accuracy=correct/len(runs),coverage=len(answered)/len(runs),
            wrong_per_question=(len(answered)-correct)/len(runs),
            answer_error=(len(answered)-correct)/len(answered) if answered else None,
            unsupported_proxy=None if method=='llm' else spoiled/len(answered) if answered else None,
            unsupported_count=None if method=='llm' else spoiled,
            median_seconds=median(run['seconds'] for _,run in runs))
    return totals


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--retrieval',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--endpoint',default='http://127.0.0.1:18765')
    parser.add_argument('--workers',type=int,default=2)
    args = parser.parse_args()
    store = json.loads(args.retrieval.read_text(encoding='utf-8'))
    model = LocalModel(args.endpoint)
    todo = store['questions']
    args.output.parent.mkdir(parents=True,exist_ok=True)
    log = args.output.with_suffix('.jsonl')
    results = []
    with log.open('w',encoding='utf-8') as stream, ThreadPoolExecutor(max_workers=args.workers) as workers:
        jobs = [workers.submit(test_question,model,item,store['documents'],store['threshold']) for item in todo]
        for index,job in enumerate(jobs,1):
            result = job.result()
            results.append(result)
            stream.write(json.dumps(result,ensure_ascii=False)+'\n')
            stream.flush()
            if index%4==0 or index==len(todo):
                print(f'{index}/{len(todo)} paired questions',flush=True)
    records = {'model':MODEL,'runtime':'llama.cpp b7400','retrieval':store['retrieval'],'methods':summarize(results),'results':results}
    args.output.write_text(json.dumps(records,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(records['methods'],indent=2),flush=True)


if __name__ == '__main__':
    main()
