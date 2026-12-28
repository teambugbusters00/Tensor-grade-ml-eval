"""Local/Render read-only API. Runs trusted fixed fixtures only; no code execution endpoint."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse,parse_qs
from pathlib import Path
import os, json
from tensorgrade import TASKS,benchmark,single_task
from numerical_regression import run_regression
from risk_model import risk_summary

ROOT = Path(__file__).resolve().parent

class Handler(BaseHTTPRequestHandler):
    def send(self,code,body,content_type='application/json; charset=utf-8'):
        data=body if isinstance(body,bytes) else (json.dumps(body,allow_nan=False).encode() if content_type.startswith('application/json') else body.encode())
        self.send_response(code)
        self.send_header('Content-Type',content_type)
        self.send_header('Content-Length',len(data))
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('Content-Security-Policy',"default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; base-uri 'none'; frame-ancestors 'none'; form-action 'none'")
        self.send_header('Cache-Control','no-store')
        self.end_headers();self.wfile.write(data)
    def do_GET(self):
        u=urlparse(self.path); params=parse_qs(u.query)
        try:
            if u.path=='/':
                self.send(200,(ROOT/'index.html').read_bytes(),'text/html; charset=utf-8')
            elif u.path=='/healthz':
                self.send(200,{'status':'ok','service':'TensorGrade','mode':'trusted-fixtures-only','version':'1.2'})
            elif u.path=='/api/benchmark':
                split=params.get('split',['evaluation'])[0]
                if split not in ('development','dev','evaluation'):raise ValueError('invalid split')
                data=benchmark('dev' if split=='development' else split)
                if params.get('full',['0'])[0]!='1':data.pop('records')
                self.send(200,data)
            elif u.path=='/api/risk-model':
                self.send(200,risk_summary())
            elif u.path=='/api/numerical-regression':
                self.send(200,run_regression())
            elif u.path=='/api/trial':
                task=params.get('task',['softmax'])[0]
                seed=int(params.get('seed',['101'])[0])
                if task not in TASKS or not 0<=seed<=2**31-1:raise ValueError('invalid task or seed')
                self.send(200,single_task(task,seed))
            else:self.send(404,{'error':'Not found'})
        except (ValueError,TypeError):self.send(400,{'error':'Invalid query parameters'})
    def do_POST(self):
        self.send(405,{'error':'Read-only API; arbitrary uploaded code is not accepted.'})

if __name__=='__main__':
    host=os.environ.get('HOST','0.0.0.0')
    port=int(os.environ.get('PORT','8000'))
    print(f'TensorGrade on {host}:{port}',flush=True)
    ThreadingHTTPServer((host,port),Handler).serve_forever()
