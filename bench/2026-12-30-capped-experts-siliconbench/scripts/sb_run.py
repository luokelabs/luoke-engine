#!/usr/bin/env python3
"""Run SiliconBench's scripts/benchmark.py unchanged against an engine whose API needs a key.

  SB_API_KEY=... python sb_run.py /path/to/SiliconBench/scripts/benchmark.py [benchmark.py args]

benchmark.py sends no Authorization header. This adds one to every aiohttp session when SB_API_KEY is set and
changes nothing else: prompts, request body, timing and the summary are benchmark.py's own.
"""
import os
import runpy
import sys

import aiohttp

key = os.environ.get("SB_API_KEY")
if key:
    _init = aiohttp.ClientSession.__init__

    def init(self, *a, **kw):
        kw["headers"] = {**(kw.get("headers") or {}), "Authorization": "Bearer " + key}
        _init(self, *a, **kw)

    aiohttp.ClientSession.__init__ = init

script = sys.argv[1]
sys.argv = sys.argv[1:]
sys.path.insert(0, os.path.dirname(script))
runpy.run_path(script, run_name="__main__")
