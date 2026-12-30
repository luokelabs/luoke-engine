"""调用的固定开销：和 delta_t1 / attn_t1 一样的输入输出，图里几乎不算东西。

    python call_floor.py <qwen4_mixer_probe 转的包目录>

在当前目录下写 floor_<函数>.mlpackage，打出神经引擎（CPU_AND_NE）和 CPU 上各 60 次调用的中位数（毫秒）。
"""
import json, sys, time, statistics, numpy as np, torch, torch.nn as nn, coremltools as ct
man=json.load(open(sys.argv[1]+"/ane.json"))
class Tiny(nn.Module):
    def __init__(s, n_out, hidden=2048, wide=8192):
        super().__init__(); s.n=n_out
    def forward(s, *a):
        h,e,ew=a[:3]
        outs=[h*1.0001, e*1.0001, ew*1.0001]
        for x in a[3:]:
            if len(outs)<s.n and x.dim()==4 and x.shape[-1]!=1: outs.append(x*1.0001)
        return tuple(outs[:s.n])
res={}
for name in ("delta_t1","attn_t1"):
    spec=man["functions"][name]; ins=[(i["name"],tuple(i["shape"])) for i in spec["inputs"]]
    n_out=min(len(spec["outputs"]),5)
    tr=torch.jit.trace(Tiny(n_out).eval(), tuple(torch.zeros(s) for _,s in ins), check_trace=False)
    ml=ct.convert(tr, inputs=[ct.TensorType(name=n,shape=s,dtype=np.float16) for n,s in ins], outputs=[ct.TensorType(name=f"o{i}",dtype=np.float16) for i in range(n_out)],
                  convert_to="mlprogram", compute_precision=ct.precision.FLOAT16, minimum_deployment_target=ct.target.macOS15, skip_model_load=True)
    p=f"floor_{name}.mlpackage"; ml.save(p); comp=ct.models.utils.compile_model(p)
    feed={n:np.random.randn(*s).astype(np.float16) for n,s in ins}
    for units in ("CPU_AND_NE","CPU_ONLY"):
        m=ct.models.CompiledMLModel(str(comp), compute_units=getattr(ct.ComputeUnit,units))
        for _ in range(5): m.predict(feed)
        ts=[]
        for _ in range(60):
            t=time.perf_counter(); m.predict(feed); ts.append((time.perf_counter()-t)*1000)
        res[f"{name}/{units}"]=round(statistics.median(ts),3)
print(json.dumps(res))
