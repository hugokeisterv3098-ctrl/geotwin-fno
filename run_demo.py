"""Reproduce benchmark, learned weights, six figures and offline documentation."""
from time import perf_counter
from geotwin import ROOT, __version__
import json
import platform
import numpy as np
import matplotlib
from dataclasses import asdict
from geotwin.thm_solver import Case, solve, ogata_banks, HOT, LENGTH, HEIGHT, KTH
from geotwin.fno_sciml import gradient_check, FNO
from geotwin.experiment import experiment, training_data
from geotwin.mpc_control import simulate
from geotwin.optimal_design import design
from geotwin.visualization import render
from geotwin.web_app import dumps


def main():
    start = perf_counter()
    folder = ROOT/"results"
    docs = ROOT/"docs"
    folder.mkdir(exist_ok=True)
    (docs/"figures").mkdir(exist_ok=True,parents=True)
    baseline = json.loads((ROOT/"geotwin/v1_baseline.json").read_text(encoding="utf8"))
    s = dict(version=__version__,baseline=baseline,dpi=300,
             environment=dict(python=platform.python_version(),numpy=np.__version__,
                              matplotlib=matplotlib.__version__))
    s["thm"] = dict(ogata=ogata_banks(),off=solve(Case(alpha=0)),on=solve(Case()),
                    case=asdict(Case()),hot=HOT,length=LENGTH,height=HEIGHT,conductivity=KTH)
    s["gradient"] = gradient_check()
    if max(s["gradient"]["errors"].values()) >= s["gradient"]["tolerance"]:
        raise ArithmeticError("Gradient verification failed")
    print("Training four matched FNO runs...",flush=True)
    training = training_data()
    path = folder/"pi_fno.npz"
    s["fno"] = experiment(path,training)
    for split,group in baseline["cases"].items():
        if group != s["fno"]["cases"][split]:
            raise ValueError(f"Holdout drift in {split}")
    print("Solving closed-loop control and monitoring design...",flush=True)
    s["mpc"] = simulate(net=FNO.load(path))
    s["oed"] = design(training=training)
    path = folder/"summary.json"
    path.write_text(dumps(s),encoding="utf8")
    data = json.loads(path.read_text(encoding="utf8"))
    render(data,docs/"figures")
    from geotwin.reporting import publish
    publish(data,ROOT)
    print(f"Completed in {perf_counter()-start:.2f} s | {docs/'geotwin_report.html'}")


if __name__ == "__main__":
    main()
