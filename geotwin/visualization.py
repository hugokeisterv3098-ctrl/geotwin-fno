"""Paper figures, rendered exclusively from the serialized experiment record."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

NAVY,TEAL,AMBER,BLUE = "#1d2630","#216638","#b2182b","#2b5c8f"
COLORS = [AMBER,BLUE,TEAL]
THERMAL = "plasma"
FILES = ["01_thm_validation_and_breakthrough","02_pifno_architecture_and_training",
         "03_ood_superres_and_speedup","04_closed_loop_mpc_economics",
         "05_bayesian_oed_sensor_placement","06_gradient_check_and_ablation"]


def canvas(n,title,rows,cols,h=7,width=11,**kwargs):
    fig,axes = plt.subplots(rows,cols,figsize=(width,h),layout="constrained",**kwargs)
    fig.suptitle(f"Fig. {n}. {title}",ha="center",x=.5,fontsize=13,weight="semibold",color="#111111")
    fig.get_layout_engine().set(w_pad=.12,h_pad=.12,wspace=.05,hspace=.05)
    return fig,axes


def style(ax,title,y="",x=""):
    ax.set(title=title,ylabel=y,xlabel=x)
    ax.grid(True,ls="--",color="#cccccc",lw=.55,alpha=.7)
    ax.set_axisbelow(True)


def raster(ax,a,title,lo,hi,cmap=THERMAL):
    im = ax.imshow(a,vmin=lo,vmax=hi,cmap=cmap,interpolation="nearest")
    ax.set(xticks=[],yticks=[],title=title)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_edgecolor("#444444")
        spine.set_linewidth(.7)
    return im


def render(s,folder):
    plt.rcParams.update({"font.family":"DejaVu Serif","font.size":9,"axes.spines.top":True,"axes.spines.right":True,
        "axes.edgecolor":"#333333","axes.linewidth":.8,"axes.labelcolor":"#111111","text.color":"#111111",
        "axes.titlelocation":"left","axes.titleweight":"semibold","axes.titlepad":8,
        "axes.titlesize":9.5,"legend.frameon":True,"legend.facecolor":"white","legend.edgecolor":"#cccccc",
        "legend.framealpha":.92,"legend.fontsize":8,"lines.linewidth":1.7,
        "xtick.direction":"in","ytick.direction":"in","xtick.color":"#222222","ytick.color":"#222222",
        "savefig.dpi":s["dpi"]})
    def save(fig,i):
        fig.savefig(folder/(FILES[i-1]+".png"),facecolor="white")
        plt.close(fig)

    th = s["thm"]
    fig,ax = canvas(1,"Thermal transport and fracture feedback",2,3)
    a = ax[0,0]
    ob = th["ogata"]
    style(a,"A    Step inlet validation","Normalized cooling","Distance")
    a.plot(ob["x"],ob["exact"],color=NAVY,label="Ogata–Banks")
    a.plot(ob["x"][::25],ob["numerical"][::25],"o",ms=4,color=AMBER,
           label=f"FVM  ·  L2 {ob['relative_l2']:.2%}")
    a.legend()
    for j,(key,name) in enumerate([("temps","B    Produced water  /  °C"),("stress","C    Mean stress drop  /  MPa")],1):
        a = ax[0,j]
        style(a,name,x="Year")
        for group,color in zip(("off","on"),(BLUE,AMBER)):
            a.plot(th[group][key],color=color,label="Feedback "+group)
        if j==1:
            a.axhline(s["mpc"]["threshold"],color=NAVY,ls=":",lw=1)
        a.legend()
    for a,year in zip(ax[1],sorted(map(int,th["on"]["fields"]))[:2]+[s["mpc"]["years"]]):
        im = raster(a,th["on"]["fields"][str(year)],f"Year {year}    /    feedback on",th["case"]["tin"],th["hot"])
    fig.colorbar(im,ax=ax[1].tolist(),shrink=.82,label="Rock–water temperature  /  °C")
    save(fig,1)

    f = s["fno"]
    train = f["training"]
    fig,ax = canvas(2,f"Physics features  →  {train['depth']} Fourier blocks  →  Darcy pressure & cooling heads",3,5,
                    h=7.8,width=12,gridspec_kw={"height_ratios":[.83,1,1]})
    gs = ax[0,0].get_gridspec()
    for a in ax[0]:
        a.remove()
    top = gs[0,:].subgridspec(1,3)
    a = fig.add_subplot(top[2])
    style(a,"Cosine schedule","Learning rate","Adam step")
    a.plot(np.arange(1,train["steps"]+1),train["lr"],color=BLUE)
    for i,title in enumerate(["Dimensionless MSE","Darcy + thermal residual"]):
        a = fig.add_subplot(top[i])
        style(a,title,x="Adam step  /  8-step rolling average")
        for k,col in zip(("Data","PI"),(AMBER,TEAL)):
            v = np.array(f["history"][k])[:,i]
            a.semilogy(np.arange(8,len(v)+1),np.convolve(v,np.ones(8)/8,"valid"),label=k+"-FNO",color=col)
        a.set_ylim(top=a.get_ylim()[1]*1.6)
        a.legend(loc="upper right",ncol=2)
    for row,key in zip(ax[1:],("ID","OOD")):
        ref,d,p = (np.array(f["maps"][key][k]) for k in ("FVM","Data","PI"))
        maps = [ref,d,p,abs(d-ref),abs(p-ref)]
        for j,(a,v,label) in enumerate(zip(row,maps,[key+"  /  FVM","Data-FNO","PI-FNO","|Data − FVM|","|PI − FVM|"])):
            group = maps[:3] if j<3 else maps[3:]
            im = raster(a,v,label,min(m.min() for m in group) if j<3 else 0,
                        max(m.max() for m in group),THERMAL if j<3 else "magma")
            if j in (2,4):
                fig.colorbar(im,ax=row[:3].tolist() if j==2 else row[3:].tolist(),shrink=.72,label="°C")
    save(fig,2)

    metrics = f["metrics"]
    fig,ax = canvas(3,"Frozen holdouts   /   field error, conservation and latency",2,2,h=7.3,width=12)
    labels = list(metrics)
    x = np.arange(len(labels))
    for a,key,title in zip(ax[0],("pressure","temperature"),
                            ("A    Pressure relative L2  /  %","B    Temperature relative L2  /  %")):
        style(a,title)
        groups = [("v1 PI-FNO","#869aab",s["baseline"]["metrics"],"PI"),
                  ("v2 Data-FNO",AMBER,metrics,"Data"),("v2 PI-FNO",TEAL,metrics,"PI")]
        for i,(label,col,source,model) in enumerate(groups):
            v = [source[name][model][key]*100 for name in labels]
            bars = a.bar(x+(i-1)*.26,v,.24,color=col,label=label)
            a.bar_label(bars,fmt="%.2f",padding=3,fontsize=8)
        a.set_ylim(top=a.get_ylim()[1]*1.22)
        a.set_xticks(x,labels)
        a.legend(loc="upper left",ncol=3)
    for a,key,title in zip(ax[1],("pde","ms"),
                           ("C    Squared FV residual  /  PI reduction","D    Median single-case time  /  ms")):
        style(a,title)
        for i,(label,col) in enumerate(zip(("Data","PI"),(AMBER,TEAL))):
            v = [m["PI"][("fvm_ms","model_ms")[i]] if key=="ms" else
                 m[label][key] for m in metrics.values()]
            bars = a.bar(x+(i-.5)*.34,v,.32,color=col,
                         label="FVM" if key=="ms" and i==0 else label+"-FNO")
            a.bar_label(bars,fmt="%.3g",padding=3,fontsize=8)
        ticks = [f"{k}   {m['PI']['speedup']:.1f}×" if key=="ms" else
                 f"{k}   {m['reduction']['pde']:.1%}" for k,m in metrics.items()]
        a.set_yscale("log")
        a.set_ylim(top=a.get_ylim()[1]*6,bottom=.3*min(v))
        a.set_xticks(x,ticks)
        a.legend(loc="upper left",ncol=2)
    save(fig,3)

    m = s["mpc"]
    names = m["strategies"]
    fig,ax = canvas(4,"Closed-loop dispatch   /   common full-order reservoir",3,2,h=10.2,width=12)
    for a,key,title in zip(ax.flat,("temp","mw","cumulative_npv","q1"),
                           ("A    Producer temperature  /  °C","B    Net ORC output  /  MW",
                            "C    Cumulative NPV  /  million USD","D    Injector 1  /  L s⁻¹")):
        style(a,title,x="Year")
        for label,col,ls in zip(names,COLORS,("-","-","--")):
            y = np.array(m[label][key])
            if key=="q1":
                a.stairs(y,np.arange(len(y)+1),baseline=None,label=label,color=col,ls=ls)
            else:
                if key=="cumulative_npv":
                    y = np.r_[-m["capex"],y]/1e6
                a.plot(np.arange(m["years"]+1-len(y),m["years"]+1),y,label=label,color=col,ls=ls)
        if key=="temp":
            a.axhline(m["threshold"],color=NAVY,lw=1,ls=":")
        a.margins(y=.17)
        if key=="q1":
            a.set_ylim(0,a.get_ylim()[1]*1.18)
        a.legend(ncol=3,loc="lower left" if key in ("temp","mw") else "upper left")
    a = ax[2,0]
    style(a,f"E    Online optimization  /  {m['speedup']:.2f}× overall","Wall time  /  ms","Decision year")
    for name,color in zip(names[1:],COLORS[1:]):
        d = m[name]["decisions"]
        a.plot([v["year"] for v in d],[v["ms"] for v in d],"o-",ms=4,
               label=f"{name}  ·  {m[name]['optimization_ms']:.1f} ms total",color=color)
    a.set_xticks([v["year"] for v in d])
    a.set_ylim(0,a.get_ylim()[1]*1.35)
    a.legend(loc="upper left",ncol=2)
    a = ax[2,1]
    a.axis("off")
    a.set_title(f"F    {m['years']}-year plant outcomes")
    rows = []
    for key,label,scale in [("breakthrough","Breakthrough / y",1),("delay","Delay / y",1),
             ("gwh","Net energy / GWh",1),("lcoe","LCOE / USD per MWh",1),
             ("npv","NPV / million USD",1e6),("co2_t","Avoided CO₂ / kt",1e3)]:
        rows.append([label]+[f"{m[k][key]/scale:,.2f}" if m[k][key] is not None else "—" for k in names])
    tab = a.table(cellText=rows,colLabels=["Metric",*names],colWidths=[.39,.16,.21,.24],bbox=[0,.03,1,.96])
    for (i,j),cell in tab.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_facecolor(NAVY if i==0 else ("#e6f4f1" if j==3 else "#f0f4f6"))
        cell.set_text_props(color="white" if i==0 else NAVY,ha="left" if j==0 else "center")
    save(fig,4)

    o = s["oed"]
    fig,ax = canvas(5,"Bayesian thermometry design and field reconstruction",2,3)
    a = ax[0,0]
    im = raster(a,o["gain"],"A    First-well Δ log det",0,np.max(o["gain"]),"viridis")
    fig.colorbar(im,ax=a,shrink=.8)
    n = len(o["gain"])
    for i,v in enumerate(o["layouts"]["D-opt"]["indices"],1):
        a.scatter(v%n,v//n,s=110,color="white",edgecolor=NAVY)
        a.text(v%n,v//n,str(i),va="center",ha="center",fontsize=7)
    for a,key,title in zip(ax.flat[1:],("logdet_gain","trace_t","trace_k","rmse_t","rmse_k"),
          ("B    Precision Δ log det","C    Temperature trace / prior","D    ln k trace / prior",
           "E    Temperature RMSE  /  °C","F    ln k RMSE")):
        style(a,title,x="Monitoring wells")
        for (label,layout),col in zip(o["layouts"].items(),COLORS):
            v = np.array(layout[key])
            a.plot(v/v[0] if key.startswith("trace") else v,"o-",ms=4,label=label,color=col)
        if key=="logdet_gain":
            a.legend()
    save(fig,5)

    audit = s["gradient"]
    fig,ax = canvas(6,f"Analytic gradients   /   {audit['count']:,} real parameters and matched ablations",
                    2,2,h=6.3,width=11.8,gridspec_kw={"width_ratios":[1,.95]})
    gs = ax[0,0].get_gridspec()
    for a in ax[:,0]:
        a.remove()
    a = fig.add_subplot(gs[:,0])
    g = audit["errors"]
    style(a,"A    Central differences  /  tensor relative L2")
    bars = a.barh(list(g),list(g.values()),color=[BLUE if ".fft" in k else TEAL for k in g])
    a.bar_label(bars,fmt="%.2e",fontsize=8,padding=4)
    tol = audit["tolerance"]
    a.axvline(tol,color=AMBER,ls="--",label=f"Tolerance {tol:.0e}")
    a.set_xscale("log")
    a.set_xlim(min(g.values())*.4,3*tol)
    a.legend(loc="lower right",bbox_to_anchor=(.88,.03))
    sweep = f["ablation"]
    pos = np.arange(len(sweep))
    for a,title in zip(ax[:,1],["B    ID field error  /  %","C    ID squared FV residual"]):
        style(a,title,x="Physics weight λ")
        a.set_xticks(pos,[str(row["weight"]) for row in sweep])
    for i,(key,col) in enumerate([("pressure",BLUE),("temperature",TEAL)]):
        a = ax[0,1]
        a.plot(pos,[100*r[key] for r in sweep],"o-",color=col,label=key.title())
    a.legend(ncol=2,loc="upper left")
    a.set_ylim(top=a.get_ylim()[1]*1.12)
    a = ax[1,1]
    bars = a.bar(pos,[r["pde"] for r in sweep],width=.62,
                 color=[TEAL if r["weight"]==f["weight"] else BLUE for r in sweep])
    a.bar_label(bars,fmt="%.4f",padding=3,fontsize=8)
    a.set_ylim(top=a.get_ylim()[1]*1.15)
    save(fig,6)
