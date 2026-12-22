"""Run the local evidence inspector. No third-party packages or network needed."""
import argparse
import json
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit, parse_qs

from search import Index, ROOT


def inspect_case(index, summary, number, strategy):
    case = index.test[number-1]
    raw = case['contrast_raw']
    params = summary['calibration']
    weights = (params['alpha'], params['beta']) if strategy == 'fit' else (50,50)
    result = index.search(case['ranking'], case['first']+raw['choice'], *weights)
    # Gold labels are attached only after the queue has returned a path.
    articles = index.docs
    keys = [k for k,_ in case['ranking']]
    def pos(key):
        return keys.index(key)+1 if key in keys else None
    original = raw['evidence']
    gold = case['gold']
    chosen = result['doc']
    return dict(number=number, question=case['question'], translation=case['question_en'],
                choice='ABCD'[raw['choice']], answer=case['options_en'][raw['choice']],
                correct='ABCD'[case['answer']], expected=case['options_en'][case['answer']],
                original=articles[original]['text'], oldRank=pos(original),
                gold=articles[gold]['text'], goldRank=pos(gold),
                sentence=articles[chosen]['spans'][result['window']],
                article=articles[chosen]['text'], hit=chosen==gold,
                before=original==gold, weights=weights, result=result,
                total=sum(len(articles[k]['spans']) for k in keys),
                titles=[articles[k]['text'][:95] for k in keys])


class Handler(BaseHTTPRequestHandler):
    def reply(self, body, mime):
        self.send_response(200)
        self.send_header('Content-Type', mime+'; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        url = urlsplit(self.path)
        if url.path == '/':
            return self.reply((ROOT/'index.html').read_bytes(), 'text/html')
        if url.path == '/summary':
            data = self.server.summary
        elif url.path == '/case':
            args = parse_qs(url.query)
            try:
                number = int(args.get('n',['13'])[0])
                mode = args.get('mode',['fit'])[0]
                if not 1 <= number <= len(self.server.index.test) or mode not in ('fit','equal'):
                    raise ValueError
            except ValueError:
                return self.send_error(400)
            data = inspect_case(self.server.index, self.server.summary, number, mode)
        else:
            return self.send_error(404)
        self.reply(json.dumps(data,ensure_ascii=False).encode(),'application/json')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=0)
    parser.add_argument('--no-browser', action='store_true')
    args = parser.parse_args()
    with ThreadingHTTPServer(('127.0.0.1',args.port), Handler) as server:
        server.index = Index()
        server.summary = json.loads((ROOT/'results/summary.json').read_text('utf8'))
        url = 'http://127.0.0.1:%d/' % server.server_port
        print('本地证据核对系统', url, '按 Ctrl+C 退出', flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    main()
