"""这台机器是什么（只用标准库）：芯片、内存、系统、型号、CPU 核数、GPU 核数；还有测试包的代码版本。

    python3 machine_info.py [<包目录>]      打印 JSON
"""
import json
import os
import platform
import subprocess
import sys


def sh(*a):
    try:
        return subprocess.run(a, capture_output=True, text=True, timeout=20).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def sysctl(name):
    return sh("sysctl", "-n", name)


def gpu_cores():
    out = sh("ioreg", "-rc", "AGXAccelerator", "-d", "1")
    for line in out.splitlines():
        if '"gpu-core-count"' in line:
            return int(line.rsplit("=", 1)[1].strip())
    return None


info = {
    "chip": sysctl("machdep.cpu.brand_string"),
    "model": sysctl("hw.model"),
    "memory_gb": round(int(sysctl("hw.memsize") or 0) / 2**30),
    "macos": platform.mac_ver()[0],
    "build": sh("sw_vers", "-buildVersion"),
    "cpu_p": int(sysctl("hw.perflevel0.physicalcpu") or 0),
    "cpu_e": int(sysctl("hw.perflevel1.physicalcpu") or 0),
    "gpu_cores": gpu_cores(),
    "on_battery": "Battery Power" in sh("pmset", "-g", "batt"),
}
if len(sys.argv) > 1:
    for f in ("manifest.json",):
        p = os.path.join(sys.argv[1], f)
        if os.path.exists(p):
            m = json.load(open(p))
            info["bundle"] = {"commit": m.get("commit"), "created": m.get("created"), "prepared_on": m.get("prepared_on")}
print(json.dumps(info, ensure_ascii=False))
