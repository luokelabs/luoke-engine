"""Core ML 从 Python 调包里各函数的用时，和进程的 phys_footprint 在加载、跑过以后各是多少。

    python python_call_footprint.py <包目录> CPU_AND_NE|CPU_AND_GPU|CPU_ONLY

CPU_AND_NE 时另把 /usr/bin/footprint 对这个进程的分类表打出来（前 40 行）。
"""
import ctypes, os, sys, json, time, subprocess, statistics
import numpy as np
def fp():
    buf=(ctypes.c_uint64*64)(); ctypes.CDLL("/usr/lib/libproc.dylib").proc_pid_rusage(os.getpid(),2,ctypes.byref(buf)); return round(buf[9]/1e6,1)
pkg, units = sys.argv[1], sys.argv[2]
m={"start":fp()}
import coremltools as ct
m["import"]=fp()
man=json.load(open(pkg+"/ane.json")); d=np.load(pkg+"/feeds.npz"); feeds={}
for k in d.files:
    f,n=k.split("/",1); feeds.setdefault(f,{})[n]=np.ascontiguousarray(d[k],dtype=np.float16)
res={}
for name in man["functions"]:
    t=time.time(); mod=ct.models.CompiledMLModel(pkg+"/model.mlmodelc",compute_units=getattr(ct.ComputeUnit,units),function_name=name); ld=time.time()-t
    m["loaded_"+name]=fp()
    for _ in range(5): mod.predict(feeds[name])
    ts=[]
    for _ in range(40):
        t=time.perf_counter(); mod.predict(feeds[name]); ts.append((time.perf_counter()-t)*1000)
    res[name]={"ms":round(statistics.median(ts),3),"load":round(ld,2)}
    m["ran_"+name]=fp()
    if len(sys.argv)>3: del mod
print(units, json.dumps(res)); print("footprint MB", json.dumps(m))
if units=="CPU_AND_NE":
    out=subprocess.run(["/usr/bin/footprint",str(os.getpid())],capture_output=True,text=True).stdout
    print("\n".join(out.splitlines()[:40]))
