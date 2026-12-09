#!/usr/bin/env python3
"""sampler.py <pid> <port> <key> <out.jsonl> <stopfile>: every 0.2 s, /v1/status memory and the engine's phys_footprint.
"t" is the wall clock (seconds since the epoch), so it lines up with req.py's "start"."""
import ctypes, json, os, sys, time, urllib.request

pid, port, key, out, stop = int(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5]
libc = ctypes.CDLL("/usr/lib/libSystem.dylib")

class RUsageV4(ctypes.Structure):
    _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [(n, ctypes.c_uint64) for n in (
        "user_time", "system_time", "pkg_idle_wkups", "interrupt_wkups", "pageins", "wired_size", "resident_size",
        "phys_footprint", "proc_start_abstime", "proc_exit_abstime", "child_user_time", "child_system_time",
        "child_pkg_idle_wkups", "child_interrupt_wkups", "child_pageins", "child_elapsed_abstime", "diskio_bytesread",
        "diskio_byteswritten", "cpu_time_qos_default", "cpu_time_qos_maintenance", "cpu_time_qos_background",
        "cpu_time_qos_utility", "cpu_time_qos_legacy", "cpu_time_qos_user_initiated", "cpu_time_qos_user_interactive",
        "billed_system_time", "serviced_system_time", "logical_writes", "lifetime_max_phys_footprint", "instructions",
        "cycles", "billed_energy", "serviced_energy", "interval_max_phys_footprint", "runnable_time")]

def usage():
    ru = RUsageV4()
    if libc.proc_pid_rusage(pid, 4, ctypes.byref(ru)) != 0:
        return None, None
    return ru.phys_footprint, ru.lifetime_max_phys_footprint

req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/status", headers={"Authorization": f"Bearer {key}"})
with open(out, "w") as f:
    while not os.path.exists(stop):
        fp, fp_max = usage()
        rec = {"t": round(time.time(), 2), "footprint": fp, "footprint_max": fp_max}
        try:
            with urllib.request.urlopen(req, timeout=2) as r:
                rec.update(json.load(r).get("memory", {}))
        except Exception as e:
            rec["err"] = str(e)[:80]
        f.write(json.dumps(rec) + "\n"); f.flush()
        time.sleep(0.2)
