"""Publish the same measured quantities in Markdown and a portable HTML report."""
from base64 import b64encode
from html import escape
from .visualization import FILES


def publish(s,root):
    docs = root/"docs"
    th,g,f,m,o = (s[k] for k in ("thm","gradient","fno","mpc","oed"))
    on,off = th["on"],th["off"]
    stats = f["metrics"]
    d = o["layouts"]["D-opt"]
    pi = stats["ID"]["PI"]
    env = s["environment"]
    system = f"Python {env['python']} · NumPy {env['numpy']} · Matplotlib {env['matplotlib']}"
    rows = [["工况","模型","T 相对 L2","降温量 L2","P 相对 L2","质量残差","能量残差","FVM ms","代理 ms","加速"]]
    for name,r in stats.items():
        for label in ("Data","PI"):
            a = r[label]
            rows.append([name,label+"-FNO",f"{a['temperature']:.2%}",f"{a['cooling']:.2%}",
                         f"{a['pressure']:.2%}",f"{a['mass']:.4f}",f"{a['energy']:.4f}",
                         f"{a['fvm_ms']:.3f}",f"{a['model_ms']:.3f}",f"{a['speedup']:.1f}×"])
    model = m["PI-FNO-MPC"]
    fixed = m["Fixed"]
    train = f["training"]
    old = s["baseline"]
    cs = f["cases"]
    c = th["case"]
    version = s["version"]
    baseline = old["metrics"]
    reduction = "、".join(f"{k} {v['reduction']['pde']:.2%}" for k,v in stats.items())
    uplift = model["gwh"]/fixed["gwh"]-1
    error = max(g["errors"].values())
    comparison = [["集合","样本","v1 PI 压力","物理特征压力","v2 PI 压力","v1 PI 温度","物理特征温度","v2 PI 温度"]]
    for split,r in stats.items():
        comparison.append([split,str(len(cs[split]))]+[f"{a[key]:.2%}" for key in ("pressure","temperature")
                           for a in (baseline[split]["PI"],r["prior"],r["PI"])])
    def fmt(value,scale=1):
        return "—" if value is None else f"{value/scale:,.2f}"

    control = [["策略","突破年","推迟年","净电 GWh","LCOE 美元/MWh","NPV 百万美元","避免排放 kt","峰压 MPa","选优 ms"]]
    for label in m["strategies"]:
        a = m[label]
        control.append([label,fmt(a["breakthrough"]),fmt(a["delay"]),fmt(a["gwh"]),fmt(a["lcoe"]),
                        fmt(a["npv"],1e6),fmt(a["co2_t"],1e3),fmt(max(a["pinj"])),
                        fmt(a["optimization_ms"]) if a["decisions"][0]["scores"] else "—"])
    oed = [["方案","Δ log det","温度 trace 降幅","ln k trace 降幅","T RMSE °C","ln k RMSE"]]
    for label,a in o["layouts"].items():
        oed.append([label,f"{a['logdet_gain'][-1]:.3f}",f"{1-a['trace_t'][-1]/a['trace_t'][0]:.2%}",
                    f"{1-a['trace_k'][-1]/a['trace_k'][0]:.2%}",f"{a['rmse_t'][-1]:.3f}",f"{a['rmse_k'][-1]:.3f}"])
    splits = "、".join(f"{key} {group[0]['seed']}–{group[-1]['seed']}" for key,group in cs.items())
    def interval(key):
        return "–".join(f"{v:g}" for v in train[key])
    bounds = "、".join(f"{name} {lo:g}–{hi:g}" for name,lo,hi in
                      zip(("几何均值 k (mD)","ln k 标准差","注温 (°C)","总流量 (L/s)","α (K⁻¹)"),
                          train["low"],train["high"]))
    ood = stats["OOD"]["PI"]
    sr = stats["SR"]["PI"]
    prior = stats["OOD"]["prior"]
    lead = (f"在冻结的合成 OOD 样本上，末期压力相对 L2 从 {baseline['OOD']['PI']['pressure']:.2%} 降至 "
            f"{ood['pressure']:.2%}。在独立双注井算例中，PI-FNO-MPC 比均衡注水延迟突破 "
            f"{fmt(model['delay'])} 年，净发电量变化 {uplift:+.2%}，在线选优相对 FVM-MPC 加速 {m['speedup']:.2f}×。")
    sections = [
        ("冷锋、热短路与热应力",
         f"""在边长 {th['length']:g} m、厚 {th['height']:g} m 的封闭单相层中，单注单采井组以 {c['q']:g} L/s 注入 {c['tin']:g} °C 水。初温 {th['hot']:g} °C，几何平均渗透率 {c['k']:g} mD，ln k 标准差 {c['sigma']:g}。产温首次降至 {m['threshold']:g} °C 的时刻用年度采样线性插值。开启冷却增渗反馈后，突破由 {off['breakthrough']:.2f} 年提前到 {on['breakthrough']:.2f} 年。Ogata–Banks 一维阶跃入口相对 L2 为 {th['ogata']['relative_l2']:.3%}，开启反馈时累计能量相对不平衡为 {on['energy_error']:.3e}。

合成低频随机场叠加裂隙带。面渗透率取调和平均，井源汇平衡，以零均值固定压力规范。每年按 k = k₀ exp[α(T₀−T)] 更新稳态通量，α = {c['alpha']:g} K⁻¹。上游对流和中心传导共用面通量，热导率 {th['conductivity']:g} W/(m·K)。显式子步按局部最大流出与导热、抽采自适应限制。累计采热由产注焓差积分并与全域储热变化比较。

热卸载 Δσ = E αₜ ΔT/(1−ν)。末期最大卸载 {on['peak_mpa']:.2f} MPa，简化摩擦余量非正的网格占 {on['fault']['nonpositive_margin_fraction']:.1%}。该筛查未求解位移平衡、裂缝扩展或地震活动率。""",None),
        ("无量纲压力与双头残差算子",
         f"""压力按达西特征压降 P* = μQ/(H k_g) 无量纲化。k_g 为当前已知地质场的几何均值，Q 取总注水量。温度采用降温比例 c = (T₀−T)/(T₀−Tin)。网络在固定物理特征上学习修正量，压力头输出去均值的 P/P* 并恢复 MPa，热学头输出末期及前一年的降温比例。共享主干含 {train['width']} 个通道、{train['depth']} 层实 FFT 卷积和逐点旁路，每层保留 {2*train['modes']} 行、{train['modes']} 个单边频列。

输入只取已知地质、井控、坐标、起始温度和预测时长。先用离散余弦基预条件与固定 {train['green_steps']} 次 Krylov 迭代构造近似达西场，再用冻结流向的局部混合估算冷锋，更新一次压力特征。混合权重有上限，不保证严格守恒。两种 FNO 使用完全相同的近似特征，表中单列未经网络修正的结果。OOD 压力的特征基线为 {prior['pressure']:.2%}，PI-FNO 为 {ood['pressure']:.2%}，温度分别为 {prior['temperature']:.2%} 和 {ood['temperature']:.2%}。压力相对 v1 的改善主要来自物理近似，不能全部归因于学习。

独立训练随机场从 {old['train_count']} 个扩至 {len(cs['train'])} 个，另在其中 {len(set(r['seed'] for r in train['controls']))} 个场生成 {len(train['controls'])} 个双注井短期转移样本，后者不计为独立地质。种子为 {splits}。训练区间为{bounds}。OOD 同时将标准差提高到 {interval('ood_sigma')}、流量提高到 {interval('ood_q')} L/s。输入按固定尺度编码，无测试集统计。各组共享初始化与抽样顺序，Adam 更新 {train['steps']} 步，批量 {train['batch']}，学习率由 {train['lr'][0]:g} 余弦退火到 {train['lr'][-1]:g}。先训练并保存固定配置，再生成评测标签。v1 存档来自升级前的实验汇总，逐项核对三个留出组的工况。""",comparison),
        ("留出误差、物理残差与零样本迁移",
         f"""损失为无量纲三通道 MSE + λ(Rₘ+Rₑ)，PI 预设 λ = {f['weight']}。质量项取 div(F)−s，面通量 F 根据预测压力和温度反馈后的渗透率计算。能量项取 C(c末−c前)+div(F c上游−D∇c末)+s⁻c末−s⁺。各项除以总流量后逐格平方求和，再按样本平均。末年隐式近似与显式子步标签有截断误差，故全阶参考能量残差也可非零。综合残差相对 Data-FNO 降幅为 {reduction}。较低残差伴随较大的压力误差，表中同时报告两者。

相对 L2 逐例计算后平均。摄氏温度相对误差依赖温标原点，另列降温量。场评测保留未经截断的输出，个别网格可能越过初温或注温。控制器仅在打分时将预测产温限制在物理区间内。SR 直接从 {cs['train'][0]['n']}² 迁移至 {cs['SR'][0]['n']}²，无重训或标签插值。点井离散位置有变化，不能推断任意网格精度。各组样本较少，结果为单次种子实验。

单例 CPU 时间包含地质生成、物理特征和推理。每例 FVM 推进 {m['years']} 年一次，代理批评估后逐例重复 {f['repeats']} 次取均值，再跨样本取中位数相除。SR 实测 {sr['speedup']:.1f}×。v1 存档为 {baseline['SR']['PI']['speedup']:.1f}×，运行环境与负载不同，且 v2 计入了额外物理近似。此处仅比较获得末期场的耗时。""",rows),
        ("同一全阶对象上的三种控制策略",
         f"""独立 {m['plant']['n']}² 双注单采储层，地质种子 {m['plant']['seed']}。Fixed 恒定均衡注水。两种 MPC 每 {m['interval']} 年读取各自已执行后的完整温度场和剩余热量预算，在同一组 {len(m['menu'])} 个分流与回压组合中选优，前瞻最多 {m['horizon']} 年。FVM-MPC 对每个动作逐年正演。PI-FNO-MPC 以同一检查点一次批量预测候选末压、末温与上一年温度，再用有界二次曲线近似逐年产温、线性插值估计扬程。两者使用相同的折现电力与碳收入目标，低于阈值的产温每年每度扣 {m['penalty']:,.0f} 美元，NPV 不含此软惩罚。

实际执行与评分全部使用全阶 FVM，受 {m['limit']:g} MPa 注压与 {m['heat_cap']/1e6:g} TWh 采热上限约束。PI 控制相对 Fixed 延迟突破 {fmt(model['delay'])} 年，净电量变化 {uplift:+.2%}，NPV 变化 {(model['npv']-fixed['npv'])/1e6:+.3f} 百万美元。FVM-MPC 只在给定的短期目标和有限动作集中优化，无法保证全周期 NPV 最大。代理插值误差可能改变决策，单一储层的排序不能推广到其他地质。

在线墙钟时间累计 {len(model['decisions'])} 轮，包含候选特征构造、正演、打分和选择，排除离线训练、模型载入、公共对象执行和 HTTP。PI-FNO-MPC 相对 FVM-MPC 实测 {m['speedup']:.2f}×。逐轮动作、候选得分和耗时保存在 decisions。未发生突破时不外推，延迟显示为破折号。

情景资本支出 {m['capex']/1e6:g} 百万美元，年运维 {m['opex']:,.0f} 美元，折现率 {m['discount']:.0%}，电价 {m['price']:g} USD/MWh，碳价 {m['carbon']:g} USD/t，替代煤电 {m['coal']:g} t CO₂/MWh。按年均产温估算有机朗肯循环功率并扣泵耗。每年 {m['hours']:,.0f} 小时，现金流年末折现。LCOE、LCOH 分别采用净电量和采热量现值作为分母，无热销售。减排为毛替代量，未扣生命周期排放。""",control),
        ("测温井的信息增益与重构",
         f"""仅用 {o['train_count']} 个独立训练场的末温与 ln k 联合异常矩阵构建低秩高斯先验。候选网格排除注采井，测温噪声标准差 {o['noise']:g} °C。H 为温度基矩阵按噪声白化后的选中行。逐井最大化 log det(I+HᵀH)，以秩一更新维护后验协方差。Δ log det 为潜变量精度对数行列式的增量，高斯信息增益为其一半。

选 {o['sensors']} 口井，图中编号为贪婪顺序。以一次随机布局与近似均匀网格为对照，在独立种子 {min(o['test_seeds'])}–{max(o['test_seeds'])} 上使用同一噪声场。D-最优温度 RMSE 为 {d['rmse_t'][-1]:.2f} °C。布井与控制分别验证，当前 MPC 假设完整状态可见。""",oed),
        ("全参数梯度校验与物理权重消融",
         f"""在 {g['grid']}² 输入与随机目标上，使用正式架构和包含物理项的完整损失，对全部 {g['count']:,} 个实标量逐一做中心差分，包含复权重的实部、虚部和双头偏置。步长 {g['eps']:.0e}，各张量计算 ‖g−gFD‖₂/(‖g‖₂+‖gFD‖₂)，最大值 {error:.3e}，阈值 {g['tolerance']:.0e}。校验覆盖初始化处的一组输入，无法证明所有状态的导数均正确。

单边频谱省略共轭伙伴，正交归一化下 irfft2 伴随对内部频列加倍，输入梯度经过 rfft2 伴随时抵消。复权重梯度保留该因子，零频列不加倍，未保留 Nyquist 列。图中消融共 {len(f['ablation'])} 组，均为预先指定的同预算描述性比较，未按测试结果选择权重。""",None)]
    def markdown_table(data):
        lines = [data[0],["---"]*len(data[0]),*data[1:]]
        return "\n".join("| "+" | ".join(r)+" |" for r in lines)
    readme = f"""# GeoTwin-FNO v{version}

{lead}

**本次环境**　{system} · MIT

## 快速复现

使用 Python 3.12 和 requirements.txt 指定的 NumPy、Matplotlib 即可离线运行。需要可编辑安装时，在具备依赖的环境中执行 `python -m pip install -e .`。CI 在 Python 3.11 与 3.12 运行测试。项目根目录的复现命令如下。

```sh
python -m unittest discover -s tests -v
python run_demo.py
python -m geotwin.web_app --port 8780
```

打开 [本地工作台](http://127.0.0.1:8780/) 或直接查看[离线报告](docs/geotwin_report.html)。演示会重建 results/summary.json、results/pi_fno.npz、六张 {s['dpi']} dpi PNG、报告与 README。图表与文档均从序列化的汇总再生成。geotwin/v1_baseline.json 保存升级前的对照数据，重跑时会归入汇总。修改生成模板请编辑 geotwin/reporting.py。耗时随机器负载变化。

## 代码入口

- geotwin/thm_solver.py 实现压力、传热、热卸载及解析校验。
- geotwin/features.py 生成无标签的近似流动与混合特征。
- geotwin/fno_sciml.py 实现实数 FFT 的伴随、有限体积损失、Adam 和全参数梯度检查。geotwin/experiment.py 固定划分与计时协议。
- geotwin/mpc_control.py 与 geotwin/optimal_design.py 分别运行闭环调度和高斯实验设计。
- geotwin/web_app.py 从磁盘载入权重与汇总，geotwin/index.html 提供本地 SVG 界面。geotwin/visualization.py 只读实验数据绘图。
- tests/test_geotwin.py 独立生成测试夹具，在内存中验证 HTTP 报文，不访问网络。

## 接口

GET /api/health 检查服务，GET /api/summary 读取完整实验。POST 接受 JSON 对象，空对象使用默认值。下列两行依次为 /api/predict_twin 与 /api/simulate_mpc 的请求体。

```json
{{"k":45,"variance":0.25,"tin":55,"q":40,"alpha":0.007}}
```
```json
{{"price":110,"carbon":30,"limit":30}}
```

k 是几何均值 mD，variance 为 ln k 方差。预测接口返回末期压力和温度、时间、相对误差、末期瞬时 ORC 功率与全阶产温序列。控制接口返回 Fixed、FVM-MPC、PI-FNO-MPC 逐年调度、现金流指标与在线计时，原 MPC 键保留为 FVM-MPC 的别名。服务仅供本机使用。

"""
    html = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>GeoTwin-FNO v{version} | 合成地热储层实验报告</title><style>
body{{margin:auto;max-width:1100px;padding:4vw;background:#f3f6f7;color:#15324a;font:16px/1.9 system-ui,"Microsoft YaHei",sans-serif}}
header,section{{background:white;border-radius:16px;margin:18px 0;padding:3vw}}header{{background:#122f45;color:white}}h1{{font-size:clamp(28px,5vw,56px);margin:0}}
small,b{{color:#1b887e}}header small{{color:#9edfd2}}img{{width:100%;display:block}}div{{overflow:auto}}table{{border-collapse:collapse;width:100%;white-space:nowrap;font-size:14px}}td,th{{padding:8px;text-align:right;border-bottom:1px solid #dae5e9}}th{{background:#edf6f6}}h2{{line-height:1.45}}
@media print{{section{{break-before:page}}img,table{{break-inside:avoid}}}}</style>
<header><small>COMPUTATIONAL GEOTHERMICS　/　{m['years']} YEARS</small><h1>GeoTwin-FNO v{version}</h1><p>{lead}</p><small>{system}</small></header>"""
    for i,(title,body,data) in enumerate(sections):
        src = "docs/figures/"+FILES[i]+".png"
        readme += f"## {i+1}　{title}\n\n{body}\n\n"
        html += f"<section><b>0{i+1} / 06</b><h2>{title}</h2>"
        html += "".join("<p>"+escape(v)+"</p>" for v in body.split("\n\n"))
        if data:
            readme += markdown_table(data)+"\n\n"
            html += "<div><table>"
            for j,row in enumerate(data):
                tag = "th" if not j else "td"
                html += "<tr>"+"".join(f"<{tag}>{v}</{tag}>" for v in row)+"</tr>"
            html += "</table></div>"
        readme += f"![{title}]({src})\n\n"
        png = b64encode((root/src).read_bytes()).decode()
        html += f'<img alt="{title}" src="data:image/png;base64,{png}"></section>'
    note = "所有储层、价格与排放因子均为合成或假设输入。算例只支持算法比较，未用现场井史标定，不能作为施工、投资或诱发地震预报依据。"
    (root/"README.md").write_text(readme+note+"\n",encoding="utf8")
    (docs/"geotwin_report.html").write_text(html+"<footer>"+note+"</footer></html>",encoding="utf8")
