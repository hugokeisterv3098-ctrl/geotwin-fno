"""Loopback-only service for the learned surrogate and matched control experiments."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from time import perf_counter
import numpy as np
from . import ROOT, __version__
from .experiment import infer, relative
from .fno_sciml import FNO
from .mpc_control import simulate, orc
from .thm_solver import Case, solve, HOT, wells


def dumps(value):
    return json.dumps(value,default=lambda x:x.tolist(),allow_nan=False,ensure_ascii=False)


def predict(net,case):
    start = perf_counter()
    p,t = infer(net,case)
    pi_ms = (perf_counter()-start)*1000
    start = perf_counter()
    r = solve(case)
    fvm_ms = (perf_counter()-start)*1000
    s = wells(case.n,case.q)
    def lift(field):
        return float(field[s>0].item()-field[s<0].item())+.14*case.q
    return dict(pi_ms=pi_ms,fvm_ms=fvm_ms,speedup=fvm_ms/pi_ms,
                temperature_l2=relative(t,r["t"]),pressure_l2=relative(p,r["p"]),
                cooling_l2=relative(HOT-t,HOT-r["t"]),pi_t=t,fvm_t=r["t"],pi_p=p,fvm_p=r["p"],
                temperatures=r["temps"],breakthrough=r["breakthrough"],
                pi_mw=orc(t[s<0].item(),case.q,case.tin,lift(p)),
                fvm_mw=orc(r["temps"][-1],case.q,case.tin,lift(r["p"])))


TWIN = dict(k=(15,100,45),variance=(.04,1.44,.25),tin=(35,85,55),
            q=(20,70,40),alpha=(0,.015,.007))
CONTROL = dict(price=(20,250,110),carbon=(0,150,30),limit=(23,35,30))


def validate(body,ranges):
    if not isinstance(body,dict) or body.keys()-ranges.keys():
        raise ValueError("unknown parameter")
    args = {}
    for key,(lo,hi,default) in ranges.items():
        v = body.get(key,default)
        if type(v) not in (float,int) or not lo <= v <= hi:
            raise ValueError(f"{key} outside [{lo}, {hi}]")
        args[key] = v
    return args


class Handler(BaseHTTPRequestHandler):
    def reply(self,data,status=200,html=False):
        body = data if html else dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type",("text/html" if html else "application/json")+"; charset=utf-8")
        self.send_header("Content-Length",str(len(body)))
        self.send_header("Cache-Control","no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/":
            self.reply((ROOT/"geotwin/index.html").read_bytes(),html=True)
        elif self.path == "/api/health":
            self.reply({"ok":True,"version":__version__})
        elif self.path == "/api/summary":
            self.reply(self.server.summary)
        else:
            self.reply({"error":"not found"},404)

    def do_POST(self):
        try:
            size = int(self.headers.get("Content-Length","0"))
            if not 0 < size <= 4096:
                raise ValueError("expected small JSON object")
            obj = json.loads(self.rfile.read(size))
            if self.path == "/api/predict_twin":
                args = validate(obj,TWIN)
                args["sigma"] = args.pop("variance")**.5
                self.reply(predict(self.server.net,Case(**args)))
            elif self.path == "/api/simulate_mpc":
                self.reply(simulate(net=self.server.net,**validate(obj,CONTROL)))
            else:
                self.reply({"error":"not found"},404)
        except (ValueError,RecursionError) as exc:
            self.reply({"error":str(exc)},400)


def make_server(port=8780,folder=ROOT/"results"):
    net = FNO.load(folder/"pi_fno.npz")
    summary = json.loads((folder/"summary.json").read_text(encoding="utf8"))
    server = ThreadingHTTPServer(("127.0.0.1",port),Handler)
    server.net,server.summary = net,summary
    return server


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port",type=int,default=8780)
    try:
        with make_server(parser.parse_args().port) as server:
            print(f"http://127.0.0.1:{server.server_port}",flush=True)
            server.serve_forever()
    except FileNotFoundError:
        parser.error("Run python run_demo.py first.")
