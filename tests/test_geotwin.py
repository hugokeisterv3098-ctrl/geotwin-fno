"""Offline regression tests. No pre-existing weights, plots or summary required."""
import http.client
import json
from pathlib import Path
import tempfile
from io import BytesIO
from types import SimpleNamespace
from dataclasses import asdict
from functools import lru_cache
from unittest.mock import patch
import tomllib
import unittest
from geotwin import ROOT, __version__
import numpy as np
from geotwin import thm_solver as th
from geotwin.fno_sciml import FNO, Adam, SpectralConv2d, encode, physics, train, gradient_check
from geotwin.experiment import PI_WEIGHT, cases, dataset, evaluate, training_data, infer
from geotwin.features import darcy_scale, scales
from geotwin.fno_sciml import learning_rate, STEPS
from geotwin import mpc_control as control
from geotwin.mpc_control import simulate, economics, orc
from geotwin.optimal_design import design, greedy
from geotwin.web_app import make_server,dumps,Handler


@lru_cache(maxsize=1)
def fixture():
    data = training_data()
    return data,train(*data[:2],PI_WEIGHT)[0]


class ReservoirTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.on = th.solve(th.Case())
        cls.off = th.solve(th.Case(alpha=0))

    def test_ogata_banks(self):
        self.assertLess(th.ogata_banks()["relative_l2"],.02)

    def test_energy_30_years(self):
        for r in (self.on,self.off):
            self.assertLess(r["energy_error"],1e-4)
            self.assertGreater(r["heat_mwh"],0)
            self.assertEqual(len(r["steps"]),30)

    def test_feedback_short_circuit(self):
        self.assertLess(self.on["breakthrough"],self.off["breakthrough"])
        self.assertLess(self.on["temps"][-1],self.off["temps"][-1])

    def test_harmonic_interface(self):
        tx,_ = th.faces(np.array([[1.,3.],[1.,3.]]))
        np.testing.assert_allclose(tx,th.TRANS*1.5)

    def test_neumann_solvability(self):
        with self.assertRaises(ValueError):
            th.pressure(np.ones((3,3)),np.ones((3,3)))

    def test_mass_and_gauge(self):
        s = th.wells(16,40,.4)
        p,x,y = th.pressure(th.geology(th.Case()),s)
        np.testing.assert_allclose(th.div(x,y),s,atol=1e-10)
        self.assertAlmostEqual(p.mean(),0)

    def test_adaptive_cfl(self):
        t = np.full((12,12),th.HOT)
        counts = []
        for rate in (20,75):
            s = th.wells(12,rate)
            _,x,y = th.pressure(np.ones_like(t),s)
            a,h,n = th.advance(t,x,y,s,40,2)
            self.assertGreaterEqual(a.min(),40-1e-9)
            self.assertLessEqual(a.max(),th.HOT+1e-9)
            counts.append(n)
        self.assertGreater(counts[1],counts[0])

    def test_stress_and_margin(self):
        self.assertAlmostEqual(th.stress(90),30e3*9e-6*100/.76)
        self.assertLess(th.fault_screen(np.array([90]),np.zeros(1))["min_margin_mpa"],0)

    def test_breakthrough_interpolation_and_censoring(self):
        self.assertAlmostEqual(th.breakthrough([190,170,130]),1.25)
        self.assertIsNone(th.breakthrough([190,180]))


class OperatorTests(unittest.TestCase):
    def test_all_parameters_central_differences(self):
        g = gradient_check()
        p = FNO().params
        self.assertEqual(g["count"],sum(a.size for a in p.values()))
        self.assertEqual(g["errors"].keys(),p.keys())
        for k,e in g["errors"].items():
            self.assertLess(e,1e-5,k)

    def test_spectral_input_adjoint_odd_even(self):
        rng = np.random.default_rng(11)
        layer = SpectralConv2d(rng,3,3)
        for n in [7,8]:
            x,dy = rng.normal(size=(2,2,9,n,3))
            out,tape = layer.forward(x)
            dx,_ = layer.backward(dy,tape)
            self.assertAlmostEqual(np.sum(out*dy),np.sum(x*dx),places=10)

    def test_adam_bias_correction(self):
        p = {"a":np.zeros(2)}
        opt = Adam(p)
        for _ in range(3):
            opt.step({"a":np.array([2.,-3.])},.1)
        np.testing.assert_allclose(p["a"],[-.3,.3])

    def test_zero_shot(self):
        model = FNO()
        out = model.forward(encode(cases("SR")[0])[None])
        self.assertEqual(out.shape,(1,24,24,3))
        self.assertTrue(np.isfinite(out).all())

    def test_distinct_seeds_and_ood_support(self):
        groups = [cases(s) for s in ("train","ID","OOD","SR")]
        seeds = [c.seed for group in groups for c in group]
        self.assertEqual(len(seeds),len(set(seeds)))
        for attr in ("sigma","q"):
            self.assertLess(max(getattr(c,attr) for c in groups[0]+groups[1]+groups[3]),
                            min(getattr(c,attr) for c in groups[2]))

    def test_encoding_independent_of_cohort(self):
        c = cases("train")[0]
        x = encode(c)
        encode(cases("OOD")[0])
        np.testing.assert_array_equal(x,encode(c))
        np.testing.assert_allclose(45*np.exp(x[...,0]),th.geology(c))
        self.assertAlmostEqual(x[...,1].max()*40,c.q)

    def test_fvm_residual_reference(self):
        x,y,_ = dataset(cases("ID")[:2])
        r,_ = physics(y,x)
        self.assertLess(r[:,0].max(),1e-18)
        self.assertLess(r[:,1].max(),1e-3)

    def test_pde_directional_derivative(self):
        rng = np.random.default_rng(51)
        x = np.stack([encode(c) for c in cases("train")[:2]])
        y,d = rng.normal(0,.3,(2,2,16,16,3))
        _,g = physics(y,x)
        def loss(z):
            return physics(z,x,False).sum(1).mean()
        fd = (loss(y+1e-6*d)-loss(y-1e-6*d))/2e-6
        np.testing.assert_allclose(fd,(g*d).sum(),rtol=1e-6)

    def test_paired_training_and_heldout_residual(self):
        x,y,_ = dataset(cases("train")[:20])
        cs = cases("ID")[:6]
        test = dataset(cs)
        data,pi = [evaluate(train(x,y,w,100)[0],cs,test,False)[0] for w in (0,PI_WEIGHT)]
        self.assertLess(pi["pde"],.85*data["pde"])
        self.assertLess(pi["energy"],data["energy"])
        self.assertLess(pi["mass"],data["mass"])


class ControlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net = fixture()[1]
        cls.r = simulate(net=cls.net)

    def test_mpc_improvement(self):
        self.assertGreater(self.r["delay"],0)
        for k in ("mwh","npv"):
            self.assertGreater(self.r["MPC"][k],self.r["Fixed"][k])

    def test_pressure_and_heat(self):
        r = simulate(limit=24.,net=self.net)
        for k in r["strategies"]:
            self.assertLessEqual(max(r[k]["pinj"]),24+1e-10)
            self.assertLessEqual(r[k]["heat_mwh"],r["heat_cap"])

    def test_schedule_changes(self):
        for k in ("q1","q2","back"):
            self.assertGreater(np.ptp(self.r["MPC"][k]),0)

    def test_orc_balance(self):
        self.assertAlmostEqual(orc(160,40,60,5),16.72*.36*(1-298.15/433.15)-40*5/720)
        self.assertEqual(orc(55,40,55,1),0)

    def test_closed_form_levelized_costs(self):
        a = economics([1]*30,[20000]*30,100,0,.05,1e6,10000)
        annuity = (1-1.05**-30)/.05
        self.assertAlmostEqual(a["lcoe"],(1e6/annuity+10000)/8760)
        self.assertAlmostEqual(a["lcoh"],(1e6/annuity+10000)/20000)
        self.assertAlmostEqual(a["npv"],(876000-10000)*annuity-1e6)

    def test_no_generation(self):
        self.assertIsNone(economics([0],[0])["lcoe"])


class DesignTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = design(training=fixture()[0])["layouts"]

    def test_information_gain(self):
        for k in ("Random","Uniform"):
            self.assertGreater(self.r["D-opt"]["logdet_gain"][-1],self.r[k]["logdet_gain"][-1])

    def test_posterior_contraction(self):
        for a in self.r.values():
            self.assertEqual(len(set(a["indices"])),9)
            for k in ("trace_t","trace_k"):
                self.assertTrue((np.diff(a[k])<=1e-10).all())

    def test_reconstruction(self):
        self.assertLess(self.r["D-opt"]["rmse_t"][-1],self.r["Random"]["rmse_t"][-1])

    def test_greedy_matches_fim(self):
        h = np.random.default_rng(7).normal(size=(12,5))
        fim = np.eye(5)
        free = list(range(12))
        for i in greedy(h,5):
            self.assertEqual(i,max(free,key=lambda j:np.linalg.slogdet(fim+np.outer(h[j],h[j]))[1]))
            fim += np.outer(h[i],h[i])
            free.remove(i)


class HttpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory(dir=ROOT) as d:
            x,y,_ = dataset(cases("train")[:3])
            cls.net = train(x,y,PI_WEIGHT,5)[0]
            cls.net.save(Path(d)/"pi_fno.npz")
            (Path(d)/"summary.json").write_text(dumps({"thm":{"ok":True}}),encoding="utf8")
            with patch("geotwin.web_app.ThreadingHTTPServer",return_value=SimpleNamespace()) as http:
                cls.server = make_server(0,Path(d))
                http.assert_called_once_with(("127.0.0.1",0),Handler)

    def request(self,path,obj=None,status=200):
        # Exercise HTTP parsing, routing, headers and serialization without a socket.
        body = b"" if obj is None else dumps(obj).encode()
        method = "GET" if obj is None else "POST"
        wire = (f"{method} {path} HTTP/1.0\r\nContent-Length: {len(body)}\r\n\r\n").encode()+body
        out = BytesIO()
        sock = SimpleNamespace(makefile=lambda *a: BytesIO(wire),sendall=out.write)
        with patch.object(Handler,"log_message"):
            Handler(sock,("127.0.0.1",0),self.server)
        response = http.client.HTTPResponse(SimpleNamespace(makefile=lambda *a: BytesIO(out.getvalue())))
        response.begin()
        self.assertEqual(response.status,status)
        self.assertEqual(response.getheader("Cache-Control"),"no-store")
        return response.read().decode() if path=="/" else json.loads(response.read())

    def test_index(self):
        self.assertIn("GeoTwin-FNO",self.request("/"))

    def test_health(self):
        self.assertTrue(self.request("/api/health")["ok"])

    def test_summary(self):
        self.assertTrue(self.request("/api/summary")["thm"]["ok"])

    def test_predict_and_checkpoint(self):
        a = self.request("/api/predict_twin",{"k":35,"variance":.25,"q":50})
        self.assertEqual(len(a["temperatures"]),31)
        self.assertGreater(a["speedup"],0)
        p = self.net.forward(encode(th.Case(k=35,q=50))[None])[0,...,0]
        np.testing.assert_allclose(a["pi_p"],p)

    def test_control(self):
        a = self.request("/api/simulate_mpc",{"price":95,"carbon":15,"limit":24})
        self.assertEqual(a["price"],95)
        self.assertLessEqual(max(a["MPC"]["pinj"]),24+1e-9)
        self.assertLessEqual(max(a["PI-FNO-MPC"]["pinj"]),24+1e-9)
        self.assertGreater(a["speedup"],0)
        self.assertEqual(a["FVM-MPC"],a["MPC"])

    def test_reject_invalid_parameters(self):
        for obj in ({"q":-5},{"k":True},{"path":"bad"}):
            self.assertIn("error",self.request("/api/predict_twin",obj,400))
        self.request("/unknown",status=404)


class SimilarityTests(unittest.TestCase):
    def test_darcy_scaling_and_physical_units(self):
        a = th.Case(q=30,k=45)
        b = th.Case(q=60,k=45)
        d = th.Case(q=30,k=90)
        self.assertAlmostEqual(darcy_scale(b),2*darcy_scale(a))
        self.assertAlmostEqual(darcy_scale(d),darcy_scale(a)/2)
        for c in (a,b,d):
            np.testing.assert_allclose(scales(encode(c)),darcy_scale(c))
            p,_,_ = th.pressure(th.geology(c),th.wells(c.n,c.q))
            if c is a:
                base = p/darcy_scale(c)
            np.testing.assert_allclose(p/darcy_scale(c),base,atol=1e-12)
        with self.assertRaises(ValueError):
            darcy_scale(th.Case(q=0))

    def test_heads_independent_and_pressure_gauge(self):
        net = FNO()
        x = encode(th.Case())[None]
        a = net.forward(x)
        net.params["thermal.b"][0] += 1
        b = net.forward(x)
        np.testing.assert_array_equal(a[...,0],b[...,0])
        self.assertFalse(np.allclose(a[...,1],b[...,1]))
        net.params["pressure.b"] += 1
        d = net.forward(x)
        np.testing.assert_array_equal(b[...,1:],d[...,1:])
        self.assertFalse(np.allclose(b[...,0],d[...,0]))
        self.assertAlmostEqual(d[...,0].mean(),0)

    def test_normalized_loss(self):
        net = FNO()
        x = encode(th.Case(q=44))[None]
        y = net.forward(x)
        y[...,0] += scales(x)
        self.assertAlmostEqual(net.loss(x,y,0)[0],1/3)

    def test_frozen_v1_test_sets(self):
        record = json.loads((ROOT/"geotwin/v1_baseline.json").read_text(encoding="utf8"))
        self.assertEqual(set(record["cases"]),{"ID","OOD","SR"})
        for split,group in record["cases"].items():
            self.assertEqual(group,[asdict(c) for c in cases(split)])

    def test_training_uses_only_training_geologies(self):
        x,y,records = fixture()[0]
        seeds = {c.seed for c in cases("train")}
        self.assertGreaterEqual(len(seeds),80)
        self.assertNotIn(0,seeds)
        self.assertTrue({v["seed"] for v in records} <= seeds)
        self.assertEqual({v["years"] for v in records},{3,6,9})
        self.assertEqual(x.shape[0],len(seeds)+len(records))
        self.assertLess(physics(y,x,False)[:,0].max(),1e-18)

    def test_cosine_endpoints(self):
        rates = np.array([learning_rate(i,STEPS) for i in range(STEPS)])
        self.assertTrue((np.diff(rates)<0).all())
        self.assertAlmostEqual(rates[-1]/rates[0],.05)

    def test_frozen_id_and_ood_accuracy(self):
        net = fixture()[1]
        for split,ptol,ttol in (("ID",.14,.09),("OOD",.25,.15)):
            cs = cases(split)
            metrics = evaluate(net,cs,dataset(cs),False)[0]
            self.assertLess(metrics["pressure"],ptol)
            self.assertLess(metrics["temperature"],ttol)

    def test_paired_full_training_ood_conservation(self):
        (x,y,_), pi = fixture()
        data = train(x,y,0.)[0]
        cs = cases("OOD")
        heldout = dataset(cs)
        d,p = (evaluate(net,cs,heldout,False)[0] for net in (data,pi))
        self.assertLess(p["pde"],.8*d["pde"])
        for k in ("energy","mass"):
            self.assertLess(p[k],d[k])
        self.assertEqual([a["seed"] for a in p["per_case"]],[c.seed for c in cs])

    def test_cross_resolution_inference_without_full_order(self):
        c = cases("SR")[0]
        net = fixture()[1]
        with patch("numpy.linalg.solve",side_effect=AssertionError("full solve")):
            p,t = infer(net,c)
        self.assertEqual(t.shape,(24,24))
        self.assertAlmostEqual(p.mean(),0)


class PlantTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net = fixture()[1]
        cls.r = simulate(net=cls.net)
        cls.pi = cls.r["PI-FNO-MPC"]

    def test_v1_physics_and_economics_unchanged(self):
        baseline = json.loads((ROOT/"geotwin/v1_baseline.json").read_text(encoding="utf8"))
        for old,new in (("Fixed","Fixed"),("MPC","FVM-MPC")):
            for key,v in baseline["mpc"][old].items():
                np.testing.assert_allclose(self.r[new][key],v,rtol=1e-9,err_msg=key)

    def test_pi_outperforms_fixed(self):
        fixed = self.r["Fixed"]
        self.assertGreater(self.pi["delay"],1.)
        self.assertGreater(self.pi["gwh"],1.02*fixed["gwh"])
        self.assertGreater(self.pi["npv"],1.05*fixed["npv"])
        self.assertGreater(self.pi["co2_t"],fixed["co2_t"])
        self.assertLess(self.pi["lcoe"],fixed["lcoe"])

    def test_pi_wall_clock_speedup(self):
        self.assertGreater(self.pi["optimization_ms"],0)
        self.assertGreater(self.r["speedup"],1.5)
        self.assertAlmostEqual(self.r["speedup"],
            self.r["FVM-MPC"]["optimization_ms"]/self.pi["optimization_ms"])

    def test_true_plant_replay_and_fair_menu(self):
        c = th.Case(**self.r["plant"])
        k = th.geology(c)
        for label in self.r["strategies"]:
            t = np.full_like(k,th.HOT)
            budget = self.r["heat_cap"]
            a = self.r[label]
            self.assertEqual(len(a["decisions"]),10)
            for d in a["decisions"]:
                i = d["year"]
                if label != "Fixed":
                    self.assertEqual(d["action"],control.MENU[np.argmax(d["scores"])])
                    self.assertEqual(len(d["scores"]),len(control.MENU))
                    self.assertEqual(d["horizon"],min(9,30-i))
                t,rows,budget = control.rollout(c,k,t,*d["action"],self.r["limit"],3,budget)
                for key in ("mw","q1","q2","heat","pinj","temp"):
                    j = i+int(key=="temp")
                    np.testing.assert_allclose(a[key][j:j+3],[r[key] for r in rows])
            self.assertAlmostEqual(a["cumulative_npv"][-1],a["npv"],places=6)

    def test_candidate_scoring_uses_only_the_network_and_current_state(self):
        c = th.Case(**self.r["plant"])
        k = th.geology(c)
        t = np.full_like(k,th.HOT)
        args = (30.,9,control.HEAT_CAP,110.,30.)
        with patch.object(control,"rollout",side_effect=AssertionError), \
             patch.object(control,"pressure",side_effect=AssertionError), \
             patch.object(control,"advance",side_effect=AssertionError), \
             patch.object(self.net,"forward",wraps=self.net.forward) as predict:
            scores = control.pi_candidates(self.net,c,k,t,*args)
            predict.assert_called_once()
            batch = predict.call_args.args[0]
            self.assertEqual(batch.shape[0],len(control.MENU))
            self.assertFalse(np.allclose(batch[0],batch[-1]))
            updated = control.pi_candidates(self.net,c,k,t-40,*args)
            self.assertFalse(np.allclose(updated,scores))
            # A counterfactual learned output must alter the selected control.
            prediction = self.net.forward(batch)
            winner = (int(np.argmax(scores))+1)%len(scores)
            prediction[...,1:] = .8
            prediction[winner,...,1:] = 0.
            predict.return_value = prediction
            self.assertEqual(np.argmax(control.pi_candidates(self.net,c,k,t,*args)),winner)

    def test_one_learned_batch_per_feedback_interval(self):
        c = th.Case(**self.r["plant"])
        with patch.object(self.net,"forward",wraps=self.net.forward) as predict, \
             patch.object(control,"rollout",wraps=control.rollout) as plant:
            control.closed_loop("PI-FNO-MPC",self.net,c,th.geology(c),110.,30.,30.)
            self.assertEqual(predict.call_count,10)
            self.assertEqual(plant.call_count,10)
            self.assertEqual([call.args[6] for call in plant.call_args_list],[3]*10)


class PackagingTests(unittest.TestCase):
    def test_package_metadata(self):
        config = tomllib.loads((ROOT/"pyproject.toml").read_text(encoding="utf8"))
        self.assertEqual(config["project"]["version"],__version__)
        self.assertEqual(__version__,"2.0.0")
        self.assertEqual(config["project"]["dependencies"],
                         (ROOT/"requirements.txt").read_text().splitlines())
        self.assertIn("index.html",config["tool"]["setuptools"]["package-data"]["geotwin"])

    def test_ci_matrix(self):
        workflow = (ROOT/".github/workflows/ci.yml").read_text(encoding="utf8")
        for requirement in ("3.11","3.12","pip install -e .","python -m unittest discover -s tests -v"):
            self.assertIn(requirement,workflow)
