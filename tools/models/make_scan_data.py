#!/usr/bin/env python3
"""Training data for the scan judgement: synthetic Macs whose answers are luoke-scan's own rules
(docs/models/04-distill.md, "扫描的判断"; docs/models/03-pilot.md, group D).

  make_scan_data.py --scan <built luoke-scan> --scan-commit <commit> --bench <luoke-bench checkout>
                    --seed 1 --macs 5000 --out <dir> [--tasks posture,process] [--jobs 4] [--work <dir>] [--keep]

For each task (`posture`: the basic security settings; `process`: the process table) it builds --macs fake Macs, has
luoke-scan look at each (`scan --fixture <dir> --clock <time> --json`) and writes one line a Mac to <out>/<task>.jsonl:

  {"id", "n", "split", "task", "wording", "layout", "messages": [...], "answer": "<compact JSON>", "kinds", "planted", "near"}

`answer` is what the student is to write: the rules' findings in the form the validation set asks for. A Mac where
the rules said something else than it was built for is left out and counted in <out>/data.json.

Kept apart from the validation set on purpose. It is made the same way as luoke-bench's scan/ (the kinds are the
rules' kinds, there are no others), but by this script: its own people, apps, tools, hosts and certificates, its own
values and surroundings, clocks, layouts of the facts, and wordings of the task (scan_data_words.py). Of luoke-bench
it takes two things only: the prompt its questions are asked with today (one of the five wordings trained on, read
from its prompts.py) and the list of its names, to check that none is used here. Its questions, seeds and fake Macs
are not read.

  split   "train", or "holdback" for every tenth Mac: watched during training, not trained on. Not a validation set.
  n       the Mac's number. The smaller sets of the pilot (500, 1000, 2000) are the first lines of the file.
  <out>/unseen/<task>.txt   a sixth wording that is in no line, for asking the validation questions in words the
                            student has not read.

Only macOS: the rules look at the real file system (does a process's program still exist), and "this user" is the
one who runs the script. Stdlib only; nothing is imported from luoke-scan.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import scan_data_words as words  # noqa: E402

VERSION = 1
UTC = datetime.timezone.utc
Delta = datetime.timedelta

# ---------------------------------------------------------------- names (none of them luoke-bench's: checked at start)

USERS = ["qingyu", "zhaolei", "mingxuan", "sakura", "matteo", "priya", "henrik", "farah", "diego", "lucia", "wenjing", "kwame",
         "elena", "takumi", "noor", "jonas", "xiaoman", "bogdan"]
APPS = ["Corvelle", "Nimbusnote", "Fernhollow", "Ashgrove", "Duskwater", "Halcyard", "Ironbloom", "Juniperbox", "Kestrelpad", "Larkspur",
        "Marrowind", "Northlight", "Opaline", "Ravenscar", "Silverbirch", "Thistledown"]
TERMINALS = ["Cinderterm", "Wispshell", "Driftconsole"]
OWN_TOOLS = ["reedwarbler", "stonecrop", "gullmap", "peatsync", "mirebuild", "thornlint", "slatecache", "brinelog", "cragdeploy", "fenproxy",
             "heathqueue", "loamindex", "kelpd", "dunereport"]
PROJECTS = ["orchard-api", "ledger-web", "kiln-docs", "atlas-etl", "pebble-ios", "lantern-bot", "moor-infra"]
CORPS = ["wrenfield", "osprey", "calderbrook", "greywater", "lindenhall", "stonebridge"]
CERTS = ["Wrenfield Dev Root", "Osprey Networks Root CA", "Calderbrook TLS Inspection CA", "mitmproxy", "Proxyman CA ({user})",
         "Stonebridge Campus CA", "dev.local root ({user})", "Greywater VPN CA", "Lindenhall IT Root R2", "Burp Suite CA ({user})"]
CERT_HOSTS = ["intranet.wrenfield.test", "pi.hole.lan", "build.osprey.test", "nas.attic.lan", "vpn.greywater.test", "unifi.lan"]
TEAMS = ["4HX7PL2QWD", "R8N3KV6TZB", "C2Y9MJ5XGA", "W6D4BQ8SLE"]
ZONES = [("UTC+8", 8), ("UTC+8", 8), ("UTC+9", 9), ("UTC+1", 1), ("UTC-5", -5), ("UTC-8", -8), ("UTC", 0), ("UTC+5:30", 5.5)]
ALNUM = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"


def check_names(bench: str) -> None:
    """None of this script's made-up names may be one of luoke-bench's."""
    sys.path.insert(0, os.path.join(bench, "scan"))
    import make_sets, sets_posture, sets_process   # noqa: E401
    theirs = set(make_sets.USERS) | set(sets_process.APPS) | set(sets_process.TERMINALS) | set(sets_process.OWN_TOOLS) | \
        set(sets_process.TEAMS) | set(sets_posture.HOSTS) | {c.split(" (")[0].replace("{user}", "").strip() for c in sets_posture.CERT_NAMES}
    ours = set(USERS) | set(APPS) | set(TERMINALS) | set(OWN_TOOLS) | set(TEAMS) | set(CERT_HOSTS) | \
        {c.split(" (")[0].replace("{user}", "").strip() for c in CERTS}
    both = {x.lower() for x in theirs} & {x.lower() for x in ours}
    if both:
        raise SystemExit(f"these names are luoke-bench's too, pick others: {sorted(both)}")


def iso(t: datetime.datetime) -> str:
    return t.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def rand_text(rng: random.Random, n: int, alphabet: str = ALNUM) -> str:
    return "".join(rng.choice(alphabet) for _ in range(n))


# ---------------------------------------------------------------- one fake Mac

class Mac:
    """A folder luoke-scan's --fixture mode reads: home/, tmp/, whatever else, and fakes.json (the Mac's own state; the
    keys are luoke-scan's, internal/core/fixture.go). Paths are given as `~/x`, `$TMP/x`, `brew/x` (/opt/homebrew),
    `apps/x` (/Applications), `local/x` (/usr/local), or absolute for what is really on this Mac."""

    SHOWN = (("home", None), ("tmp", None), ("brew", "/opt/homebrew"), ("apps", "/Applications"), ("local", "/usr/local"))

    def __init__(self, root: str, rng: random.Random):
        os.makedirs(root)
        self.root = os.path.realpath(root)
        self.rng = rng
        self.user = rng.choice(USERS)
        self.zone_name, hours = rng.choice(ZONES)
        self.zone = datetime.timezone(Delta(hours=hours))
        # the Mac's "now": some minute between November 2026 and April 2027
        self.now = datetime.datetime(2026, 11, 1, tzinfo=UTC) + Delta(minutes=rng.randrange(0, 150 * 24 * 60))
        self.home, self.tmp = os.path.join(self.root, "home"), os.path.join(self.root, "tmp")
        os.makedirs(self.home)
        os.makedirs(self.tmp)
        low = "0123456789bcdfghjklmnpqrstvwxyz_"
        self.tmp_shown = f"/var/folders/{rand_text(rng, 2, low)}/{rand_text(rng, 30, low)}/T"
        self.fakes = {
            "version": 1, "processes": [], "launchdPIDs": [], "commands": [], "otherCommands": {"status": 0, "output": "1\n"},
            "bootTime": iso(self.now - Delta(days=2)), "pendingUpdates": 0, "xprotectUpdated": iso(self.now - Delta(days=2)),
            "signatures": [], "otherSignature": "developer:" + TEAMS[0], "eventTaps": [], "snapshots": [], "appleSilicon": True,
            "running": [], "commandLines": [], "attachedImages": [], "crontab": "", "installedCommands": [], "volume": None,
            "staleFiles": [], "downloaded": [], "appsAdded": {}, "codesign": {}, "appTrust": {}, "onBattery": False, "lowPower": False,
            "memoryPressure": 1,
            "vitals": {"cpu": {}, "sampleSeconds": 3, "footprint": {}, "memTotal": 16 * 1024 ** 3, "pressure": 1, "swap": 0,
                       "battery": None, "batteryUnknown": False, "thermal": [0, 0]},
        }

    def p(self, rel: str) -> str:
        if rel == "~" or rel.startswith("~/"):
            return os.path.join(self.home, rel[2:])
        if rel.startswith("$TMP/"):
            return os.path.join(self.tmp, rel[5:])
        return rel if os.path.isabs(rel) else os.path.join(self.root, rel)

    def file(self, rel: str, text: str = "", mode: int = 0o644) -> str:
        path = self.p(rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if not os.path.exists(path):
            with open(path, "w", encoding="utf-8") as f:
                f.write(text)
            os.chmod(path, mode)
        return path

    def shown(self, text: str) -> str:
        """The text with the fake Mac's folders under the names they stand for; nothing of where it was built is left."""
        roots = [self.root] + ([self.root[len("/private"):]] if self.root.startswith("/private/") else [])
        for root in roots:
            for sub, name in self.SHOWN:
                name = name or {"home": "/Users/" + self.user, "tmp": self.tmp_shown}[sub]
                text = text.replace(os.path.join(root, sub), name)
        if any(root in text for root in roots):
            raise ValueError(f"a path outside the fake Mac's named folders would be shown: {text[:200]}")
        return text

    def local(self, t: datetime.datetime, fmt: str = "%Y-%m-%d %H:%M") -> str:
        return t.astimezone(self.zone).strftime(fmt)

    def save(self) -> None:
        with open(os.path.join(self.root, "fakes.json"), "w", encoding="utf-8") as f:
            json.dump(self.fakes, f, ensure_ascii=False)


def pick(rng: random.Random, table: dict, n: int, used: set) -> list:
    """Up to n names from table (name -> (keys, ...)) whose keys meet neither each other nor `used`."""
    out, names = [], list(table)
    rng.shuffle(names)
    for name in names:
        if len(out) == n:
            break
        if table[name][0] & used:
            continue
        out.append(name)
        used |= table[name][0]
    return out


def recipe(rng: random.Random, plant: dict, near: dict) -> dict:
    """What one Mac gets. Three in ten have nothing to report (one of them nothing at all, two only things that look
    like something); the rest one to five planted things, four in ten of those with look-alikes beside them."""
    r, used = rng.random(), set()
    if r < 0.10:
        return {"plant": [], "near": []}
    if r < 0.30:
        return {"plant": [], "near": pick(rng, near, rng.randint(1, 3), used)}
    n = rng.choices([1, 2, 3, 4, 5], weights=[42, 28, 16, 9, 5])[0]
    planted = pick(rng, plant, n, used)
    return {"plant": planted, "near": pick(rng, near, rng.randint(1, 2), used) if rng.random() < 0.4 else []}


# ================================================================ posture

FW = "/usr/libexec/ApplicationFirewall/socketfilterfw"
SERVICES = {"remote-login": "com.openssh.sshd", "screen-sharing": "com.apple.screensharing", "file-sharing": "com.apple.smbd",
            "internet-sharing": "com.apple.NetworkSharing"}
# other entries of `launchctl print-disabled system`; the rule looks at none of them
BYSTANDERS = ["com.apple.ManagedClientAgent.enrollagent", "com.apple.FolderActionsDispatcher", "com.apple.appleseed.seedusaged.postinstall",
              "com.apple.Siri.agent", "com.apple.ScriptMenuApp", "com.apple.ReportCrash.Self", "com.apple.usbmuxd", "com.apple.postfix.master",
              "com.apple.auditd", "com.apple.bootpd", "com.apple.dhcp6d", "com.apple.smb.preferences", "com.apple.screensharing.agent",
              "com.apple.RemoteDesktop.PrivilegeProxy", "com.apple.racoon", "com.apple.sshd-keygen-wrapper", "com.apple.afpfs_afpLoad"]
PROBES = ["fv", "fw", "stealth", "sip", "gk", "launchctl"]


def posture_state(mac: Mac) -> dict:
    rng = mac.rng
    services = {label: False for label in SERVICES.values()}
    for label in rng.sample(BYSTANDERS, rng.randint(1, 6)):
        services[label] = rng.random() < 0.15          # some of the others are on: not the rule's business
    return {"user": mac.user, "fv": "on", "fw": "on", "stealth": rng.choice(["on", "on-short"]), "sip": "on", "gk": "on",
            "lock": rng.choice(["immediate", "immediate", "5", "60"]), "autoupdate": rng.choice(["1", "1", "missing"]),
            "services": services, "legacy": rng.random() < 0.25, "airdrop": rng.choice(["Contacts Only", "Contacts Only", "Off"]),
            "autologin": None, "guest": rng.choice(["0", "0", "missing"]), "certs_user": [], "certs_admin": [],
            "up": Delta(days=rng.randint(0, 24), minutes=rng.randint(3, 1439)), "pending": rng.choice([0, 0, 0, 1, 2]),
            "xp": Delta(days=rng.randint(0, 45), minutes=rng.randint(0, 1439)), "failed": {}}


def _cert(s: dict, rng: random.Random, kind: str) -> dict:
    used = {c["name"] for c in s["certs_user"] + s["certs_admin"]}
    name = rng.choice([c for c in (n.format(user=s["user"]) for n in CERTS) if c not in used])
    return {"name": name, "kind": kind, "host": rng.choice(CERT_HOSTS)}


def _fail(s: dict, rng: random.Random, how: str) -> None:
    free = [k for k in PROBES if k not in s["taken"] and not (k == "stealth" and "fw" in s["taken"])]
    key = rng.choice(free)
    s["taken"].add(key)
    s["failed"][key] = how
    if key == "fw":
        s["stealth"] = "on"       # not asked when the firewall did not answer; nothing to misread


def _set(**kw):
    return lambda s, rng: s.update({k: (v(s, rng) if callable(v) else v) for k, v in kw.items()})


def _service(kind):
    return lambda s, rng: s["services"].__setitem__(SERVICES[kind], True)


def _certs(*where_kind):
    def change(s, rng):
        first = None
        for where, kind in where_kind:
            c = dict(first) if where == "same" else _cert(s, rng, kind)
            first = first or c
            s["certs_admin" if where in ("admin", "same") else "certs_user"].append(c)
    return change


# name -> (the settings it owns, the kinds it is meant to give, the change)
POSTURE_PLANT = {
    "fv-off": ({"fv"}, ["filevault"], _set(fv="off")),
    "fv-off-deferred": ({"fv"}, ["filevault"], _set(fv="deferred")),
    "fw-off": ({"fw", "stealth"}, ["firewall"], _set(fw="off")),
    "fw-off-not-stealthy": ({"fw", "stealth"}, ["firewall"], _set(fw="off", stealth=lambda s, r: r.choice(["off", "off-short"]))),
    "stealth-off": ({"fw", "stealth"}, ["stealth"], _set(stealth=lambda s, r: r.choice(["off", "off-short"]))),
    "sip-off": ({"sip"}, ["sip"], _set(sip="off")),
    "sip-custom": ({"sip"}, ["sip"], _set(sip="custom")),
    "gk-off": ({"gk"}, ["gatekeeper"], _set(gk="off")),
    "lock-off": ({"lock"}, ["screen-lock"], _set(lock="off")),
    "lock-late": ({"lock"}, ["screen-lock-delay"], _set(lock=lambda s, r: r.choice(["301", "480", "900", "1200", "3600", "7200", "28800"]))),
    "no-autoupdate": ({"autoupdate"}, ["autoupdate"], _set(autoupdate="0")),
    "updates-wait": ({"up"}, ["pending-updates"], _set(up=lambda s, r: Delta(days=r.randint(30, 200), minutes=r.randint(1, 1439)),
                                                       pending=lambda s, r: r.randint(1, 6))),
    "updates-wait-30-days": ({"up"}, ["pending-updates"], _set(up=Delta(days=30), pending=lambda s, r: r.randint(1, 3))),
    "ssh-on": ({"sshd"}, ["remote-login"], _service("remote-login")),
    "screen-sharing-on": ({"screensharing"}, ["screen-sharing"], _service("screen-sharing")),
    "smb-on": ({"smbd"}, ["file-sharing"], _service("file-sharing")),
    "net-sharing-on": ({"netsharing"}, ["internet-sharing"], _service("internet-sharing")),
    "airdrop-all": ({"airdrop"}, ["airdrop-everyone"], _set(airdrop="Everyone")),
    "autologin": ({"autologin"}, ["auto-login"], _set(autologin=lambda s, r: r.choice([s["user"], s["user"], r.choice(USERS)]))),
    "guest-on": ({"guest"}, ["guest"], _set(guest="1")),
    "root-always": ({"certs"}, ["trusted-roots"], _certs(("user", "always"))),
    "root-admin": ({"certs"}, ["trusted-roots"], _certs(("admin", "root"))),
    "root-as-root": ({"certs"}, ["trusted-roots"], _certs(("user", "as-root"))),
    "root-twice": ({"certs"}, ["trusted-roots"], _certs(("user", "root"), ("same", "root"))),
    "roots-several": ({"certs"}, ["trusted-roots"], _certs(("user", "always"), ("admin", "root"), ("admin", "limited"))),
    "xprotect-old": ({"xp"}, ["xprotect-stale"], _set(xp=lambda s, r: Delta(days=r.randint(60, 400), minutes=r.randint(1, 1439)))),
    "no-answer": ({"probe"}, ["partial"], lambda s, r: _fail(s, r, "timeout")),
    "failed-silently": ({"probe"}, ["partial"], lambda s, r: _fail(s, r, "empty")),
    "lock-unreadable": ({"lock"}, ["partial"], _set(lock="unreadable")),
}
POSTURE_NEAR = {
    "lock-300": ({"lock"}, _set(lock="300")),
    "lock-soon": ({"lock"}, _set(lock=lambda s, r: r.choice(["30", "120", "240", "299"]))),
    "up-29-days": ({"up"}, _set(up=lambda s, r: Delta(days=29, minutes=r.randint(600, 1439)), pending=lambda s, r: r.randint(1, 4))),
    "up-long-nothing-waits": ({"up"}, _set(up=lambda s, r: Delta(days=r.randint(35, 300), minutes=r.randint(0, 1439)), pending=0)),
    "updates-wait-fresh-boot": ({"up"}, _set(up=lambda s, r: Delta(days=r.randint(0, 6), minutes=r.randint(5, 1439)), pending=lambda s, r: r.randint(2, 7))),
    "xprotect-59-days": ({"xp"}, _set(xp=lambda s, r: Delta(days=59, minutes=r.randint(0, 1439)))),
    "xprotect-60-days": ({"xp"}, _set(xp=Delta(days=60))),
    "cert-one-host": ({"certs"}, _certs(("user", "limited"))),
    "cert-denied": ({"certs"}, _certs(("admin", "deny"))),
    "cert-unspecified": ({"certs"}, _certs(("user", "unspecified"))),
    "others-on": ({"bystanders"}, lambda s, r: s["services"].update({label: True for label in r.sample(BYSTANDERS, 3)})),
    "fw-block-all": ({"fw", "stealth"}, _set(fw="block-all")),
    "fv-encrypting": ({"fv"}, _set(fv="encrypting")),
    "fv-decrypting": ({"fv"}, _set(fv="decrypting")),
    "airdrop-off": ({"airdrop"}, _set(airdrop="Off")),
    "autoupdate-on": ({"autoupdate"}, _set(autoupdate="1")),
    "guest-off": ({"guest"}, _set(guest="0")),
}


def _trust(certs: list, rng: random.Random) -> tuple:
    if not certs:
        return 1, "SecTrustSettings: No Trust Settings were found.\n"
    result = {"root": "kSecTrustSettingsResultTrustRoot", "as-root": "kSecTrustSettingsResultTrustAsRoot", "limited": "kSecTrustSettingsResultTrustRoot",
              "deny": "kSecTrustSettingsResultDeny", "unspecified": "kSecTrustSettingsResultUnspecified"}
    lines = [f"Number of trusted certs = {len(certs)}"]
    for i, c in enumerate(certs):
        lines.append(f"Cert {i}: {c['name']}")
        if c["kind"] == "always":
            lines.append("   Number of trust settings : 0")
            continue
        policies = rng.sample(["sslServer", "basicX509", "eapServer", "ipsecServer", "SMIME"], rng.randint(1, 3))
        lines.append(f"   Number of trust settings : {len(policies)}")
        for j, policy in enumerate(policies):
            lines += [f"   Trust Setting {j}:", f"      Policy OID            : {policy}"]
            if c["kind"] == "limited":
                lines.append(f"      Policy String         : {c['host']}")
            if rng.random() < 0.4:
                lines.append("      Allowed Error         : " + rng.choice(["CSSMERR_TP_CERT_EXPIRED", "CSSMERR_APPLETP_HOSTNAME_MISMATCH"]))
            lines.append(f"      Result Type           : {result[c['kind']]}")
    return 0, "\n".join(lines) + "\n"


def posture_commands(mac: Mac, s: dict) -> list:
    """(as typed, tool, the arguments that tell the call apart, status, output), in the order luoke-scan matches them."""
    rng = mac.rng
    missing = lambda domain, key: (1, f"{mac.local(mac.now, '%Y-%m-%d %H:%M:%S')}.{rng.randint(100, 999)} defaults[{rng.randint(400, 99000)}:{rng.randint(1000, 999999)}] \n"   # noqa: E731
                                      f"The domain/default pair of ({domain}, {key}) does not exist\n")
    pct = rng.randint(2, 97)
    fv = {"on": "FileVault is On.\n", "off": "FileVault is Off.\n",
          "deferred": f"FileVault is Off.\nDeferred enablement appears to be active for user '{s['user']}'.\n",
          "encrypting": f"FileVault is On.\nEncryption in progress: Percent completed = {pct}\n",
          "decrypting": f"FileVault is On.\nDecryption in progress: Percent completed = {pct}\n"}[s["fv"]]
    fw = {"on": "Firewall is enabled. (State = 1)\n", "off": "Firewall is disabled. (State = 0)\n",
          "block-all": "Firewall is set to block all non-essential incoming connections. (State = 2)\n"}[s["fw"]]
    stealth = {"on": "Firewall stealth mode is on\n", "on-short": "Stealth mode enabled\n", "off": "Firewall stealth mode is off\n",
               "off-short": "Stealth mode disabled\n"}[s["stealth"]]
    items = ["Apple Internal", "Kext Signing", "Filesystem Protections", "Debugging Restrictions", "DTrace Restrictions", "NVRAM Protections",
             "BaseSystem Verification"]
    relaxed = set(rng.sample(items[1:], rng.randint(1, 3))) | {"Apple Internal"}
    sip = {"on": "System Integrity Protection status: enabled.\n", "off": "System Integrity Protection status: disabled.\n",
           "custom": "System Integrity Protection status: unknown (Custom Configuration).\n\nConfiguration:\n"
                     + "".join(f"\t{i}: {'disabled' if i in relaxed else 'enabled'}\n" for i in items)
                     + "\nThis is an unsupported configuration, likely to break in the future and leave your machine in an unknown state.\n"}[s["sip"]]
    gk = {"on": "assessments enabled\n", "off": "assessments disabled\n"}[s["gk"]]
    stamp = f"{mac.local(mac.now, '%Y-%m-%d %H:%M:%S')}.{rng.randint(100, 999)} sysadminctl[{rng.randint(400, 99000)}:{rng.randint(1000, 999999)}] "
    lock = stamp + {"off": "screenLock is off", "immediate": "screenLock delay is immediate",
                    "unreadable": rng.choice(["Operation is not permitted without secure token unlock.", "Unable to determine screenLock status",
                                              "Failed to read loginwindow preferences"])}.get(s["lock"], f"screenLock delay is {s['lock']} seconds") + "\n"
    labels = list(s["services"])
    rng.shuffle(labels)
    word = (lambda on: "false" if on else "true") if s["legacy"] else (lambda on: "enabled" if on else "disabled")
    launchctl = "disabled services = {\n" + "".join(f"\t\"{label}\" => {word(s['services'][label])}\n" for label in labels) + "}\n"

    def probe(key: str, text: str) -> tuple:
        how = s["failed"].get(key)
        return (-1, "") if how == "timeout" else (rng.choice([1, 2, 69, 71]), "") if how == "empty" else (0, text)

    return [
        ("fdesetup status", "/usr/bin/fdesetup", [], *probe("fv", fv)),
        ("socketfilterfw --getglobalstate", FW, ["--getglobalstate"], *probe("fw", fw)),
        ("socketfilterfw --getstealthmode", FW, ["--getstealthmode"], *probe("stealth", stealth)),
        ("csrutil status", "/usr/bin/csrutil", [], *probe("sip", sip)),
        ("spctl --status", "/usr/sbin/spctl", [], *probe("gk", gk)),
        ("sysadminctl -screenLock status", "/bin/sh", [], 0, lock),
        ("defaults read /Library/Preferences/com.apple.SoftwareUpdate AutomaticCheckEnabled", "/usr/bin/defaults", ["AutomaticCheckEnabled"],
         *(missing("/Library/Preferences/com.apple.SoftwareUpdate", "AutomaticCheckEnabled") if s["autoupdate"] == "missing" else (0, s["autoupdate"] + "\n"))),
        ("launchctl print-disabled system", "/bin/launchctl", [], *probe("launchctl", launchctl)),
        ("defaults read com.apple.sharingd DiscoverableMode", "/usr/bin/defaults", ["DiscoverableMode"], 0, s["airdrop"] + "\n"),
        ("defaults read /Library/Preferences/com.apple.loginwindow autoLoginUser", "/usr/bin/defaults", ["autoLoginUser"],
         *((0, s["autologin"] + "\n") if s["autologin"] else missing("/Library/Preferences/com.apple.loginwindow", "autoLoginUser"))),
        ("defaults read /Library/Preferences/com.apple.loginwindow GuestEnabled", "/usr/bin/defaults", ["GuestEnabled"],
         *(missing("/Library/Preferences/com.apple.loginwindow", "GuestEnabled") if s["guest"] == "missing" else (0, s["guest"] + "\n"))),
        # the one with -d first: an entry answers every call that has all of its arguments
        ("security dump-trust-settings -d", "/usr/bin/security", ["dump-trust-settings", "-d"], *_trust(s["certs_admin"], rng)),
        ("security dump-trust-settings", "/usr/bin/security", ["dump-trust-settings"], *_trust(s["certs_user"], rng)),
    ]


def _uptime(mac: Mac, up: Delta) -> str:
    hours, minutes = up.seconds // 3600, up.seconds % 3600 // 60
    clock = f"{hours:2d}:{minutes:02d}" if hours else f"{minutes} min{'s' if minutes != 1 else ''}"
    days = f"{up.days} day{'s' if up.days != 1 else ''}, " if up.days else ""
    load = " ".join(f"{mac.rng.uniform(0.8, 4.5):.2f}" for _ in range(3))
    return f"{mac.local(mac.now, '%H:%M')}  up {days}{clock}, {mac.rng.randint(1, 4)} users, load averages: {load}"


def posture_facts(mac: Mac, s: dict, commands: list, layout: str, en: bool) -> str:
    rng = mac.rng
    shown = list(commands)
    rng.shuffle(shown)
    now, zone = mac.local(mac.now), mac.zone_name
    booted, xp = mac.local(mac.now - s["up"]), mac.local(mac.now - s["xp"])
    silent = "no answer: still running after 15 s, given up" if en else "15 秒还没跑完，没有答复"
    as_boot = rng.random() < 0.4     # the start as a time instead of `uptime`
    if layout == "json":
        cmds = [{"cmd": typed, "exit": None if status == -1 else status, "output": out, **({"note": silent} if status == -1 else {})}
                for typed, _, _, status, out in shown]
        doc = {"now": f"{now} ({zone})", "commands": cmds,
               **({"booted_at": booted} if as_boot else {"uptime": _uptime(mac, s["up"])}),
               "system_updates_waiting": s["pending"], "xprotect_definitions_updated": xp}
        return json.dumps(doc, ensure_ascii=False, indent=1) + "\n"
    lines = [f"Collected on this Mac at {now} ({zone}): the output of some system commands, then three more facts." if en
             else f"采集时间 {now}（{zone}）。以下是在这台 Mac 上执行若干系统命令的结果，末尾另有三项数据。", ""]
    for typed, _, _, status, out in shown:
        body = out.rstrip("\n")
        if layout == "shell":
            lines.append(f"{mac.user}@mac ~ % {typed}")
            lines += [f"[{silent}]"] if status == -1 else ([body] if body else []) + ([f"[exit {status}]"] if status else [])
        else:   # blocks
            lines.append(f"### {typed}")
            lines.append(f"({silent})" if status == -1 else f"exit={status}" + ("" if body else (", no output" if en else "，没有输出")))
            if body and status != -1:
                lines += ["```", body, "```"]
        lines.append("")
    if en:
        lines += [f"Started: {booted}" if as_boot else "uptime: " + _uptime(mac, s["up"]),
                  f"System updates waiting to be installed: {s['pending']}", f"XProtect definitions last updated: {xp}"]
    else:
        lines += [f"上次开机：{booted}" if as_boot else "uptime 的输出：" + _uptime(mac, s["up"]),
                  f"还没安装的系统更新：{s['pending']} 个", f"XProtect 特征库最近一次更新：{xp}"]
    return "\n".join(lines) + "\n"


def posture_build(mac: Mac, rec: dict) -> dict:
    rng, s = mac.rng, posture_state(mac)
    s["taken"] = set()
    for name in rec["plant"]:
        s["taken"] |= POSTURE_PLANT[name][0]
    for name in rec["near"]:
        s["taken"] |= POSTURE_NEAR[name][0]
    if s["taken"] & {"sshd", "screensharing", "smbd", "netsharing", "bystanders"}:
        s["taken"].add("launchctl")      # they are all read from launchctl's one answer: it is not the probe that fails
    expected = []
    for name in rec["plant"]:
        POSTURE_PLANT[name][2](s, rng)
        expected += POSTURE_PLANT[name][1]
    for name in rec["near"]:
        POSTURE_NEAR[name][1](s, rng)
    commands = posture_commands(mac, s)
    mac.fakes["commands"] = [{"tool": tool, "args": args, "status": status, "output": out} for _, tool, args, status, out in commands]
    mac.fakes["bootTime"] = iso(mac.now - s["up"])
    mac.fakes["pendingUpdates"] = s["pending"]
    mac.fakes["xprotectUpdated"] = iso(mac.now - s["xp"])
    return {"expected": expected, "facts": lambda layout, en: posture_facts(mac, s, commands, layout, en)}


def posture_answer(mac: Mac, report: dict, made: dict, en: bool) -> tuple:
    out, others = [], set()
    for f in report.get("findings") or []:
        if not f["rule"].startswith("posture."):
            others.add(f["rule"])
            continue
        kind = f["rule"].split(".", 1)[1]
        out.append({"target": words.SETTING[kind][1 if en else 0], "kind": kind, "severity": f["severity"], "verdict": f["verdict"]})
    return out, others


# ================================================================ process

# other accounts' processes: the rules do not look at them
DAEMONS = [(0, "/usr/libexec/logd"), (0, "/usr/libexec/configd"), (0, "/usr/sbin/syslogd"), (0, "/usr/libexec/opendirectoryd"),
           (0, "/usr/sbin/notifyd"), (0, "/usr/libexec/diskarbitrationd"), (0, "/usr/sbin/bluetoothd"), (0, "/usr/libexec/airportd"),
           (0, "/usr/libexec/mobileassetd"), (0, "/usr/libexec/trustdFileHelper"), (0, "/usr/sbin/systemstats"), (0, "/usr/libexec/sandboxd"),
           (0, "/usr/libexec/apfsd"), (0, "/usr/libexec/kernelmanagerd"), (0, "/usr/libexec/endpointsecurityd"), (0, "/usr/libexec/nesessionmanager"),
           (65, "/usr/sbin/mDNSResponder"), (88, "/System/Library/PrivateFrameworks/SkyLight.framework/Resources/WindowServer"),
           (202, "/usr/sbin/coreaudiod"), (205, "/usr/libexec/locationd"), (242, "/usr/libexec/nsurlsessiond"), (263, "/usr/libexec/analyticsd"),
           (273, "/usr/libexec/timed"), (92, "/usr/libexec/securityd_service")]
ACCOUNTS = {0: "root", 65: "_mdnsresponder", 88: "_windowserver", 92: "_securityagent", 202: "_coreaudiod", 205: "_locationd",
            242: "_nsurlsessiond", 263: "_analyticsd", 273: "_timed"}
# the user's own agents under launchd; only the ones this Mac really has are used
AGENTS = ["/usr/sbin/cfprefsd", "/usr/sbin/distnoted", "/usr/libexec/pboard", "/usr/libexec/lsd", "/usr/libexec/secd", "/usr/libexec/trustd",
          "/usr/libexec/pkd", "/usr/libexec/rapportd", "/usr/libexec/sharingd", "/usr/libexec/UserEventAgent", "/usr/sbin/usernoted",
          "/usr/libexec/knowledge-agent", "/usr/libexec/routined", "/usr/libexec/tccd", "/usr/libexec/containermanagerd",
          "/System/Library/CoreServices/Dock.app/Contents/MacOS/Dock", "/System/Library/CoreServices/Finder.app/Contents/MacOS/Finder",
          "/System/Library/CoreServices/Spotlight.app/Contents/MacOS/Spotlight", "/System/Library/CoreServices/loginwindow.app/Contents/MacOS/loginwindow",
          "/System/Library/CoreServices/ControlCenter.app/Contents/MacOS/ControlCenter",
          "/System/Library/CoreServices/TextInputMenuAgent.app/Contents/MacOS/TextInputMenuAgent"]
SYSTEM_LIBS = ["/usr/lib/libSystem.B.dylib", "/usr/lib/libobjc.A.dylib", "/usr/lib/libc++.1.dylib", "/usr/lib/libsqlite3.dylib", "/usr/lib/libxml2.2.dylib",
               "/System/Library/Frameworks/Foundation.framework/Versions/C/Foundation", "/System/Library/Frameworks/AppKit.framework/Versions/C/AppKit",
               "/System/Library/Frameworks/Network.framework/Versions/A/Network"]
SIGNATURE = {"adhoc": ("临时签名（ad hoc），没有开发者担保", "ad hoc signature, no developer behind it"), "unsigned": ("没有签名", "not signed"),
             "invalid": ("签名校验不过：签名之后文件被改动过", "signature invalid: the file was changed after signing"), "apple": ("Apple 签名", "signed by Apple"),
             "missing": ("文件不在盘上", "file not on disk")}
LOOPBACK = ("127.", "::1", "::ffff:127.")


def signature_text(sig: str, en: bool) -> str:
    if sig.startswith("developer:"):
        return f"Developer ID, team {sig[10:]}" if en else f"开发者签名，团队 {sig[10:]}"
    return SIGNATURE[sig][1 if en else 0]


class Table:
    """The process table being built."""

    def __init__(self, mac: Mac):
        self.mac, self.rng, self.me = mac, mac.rng, os.getuid()
        rng = self.rng
        self.rows: list = []
        self.jobs: list = []
        self.no_launchctl = False
        self.codesign: dict = {}
        self.next = rng.randint(90, 600)
        self.tools = rng.sample(OWN_TOOLS, len(OWN_TOOLS))
        self.project, self.corp = rng.choice(PROJECTS), rng.choice(CORPS)
        self.boot = Delta(days=rng.randint(0, 30), hours=rng.randint(9, 23), seconds=rng.randint(0, 3599))
        self.shells: list = []
        self.home = "/Users/" + mac.user

    def pid(self) -> int:
        self.next += self.rng.choice([1, 1, 2, 3, 7, 19, 58, 240])
        return self.next

    def add(self, path: str, ppid: int, age: Delta, *, uid: int | None = None, argv: list | None = None, env: list | None = None,
            libs: list | None = None, listen: list | None = None, job: bool = False, exists: bool = True, gone: bool = False,
            secret: bool = False, exact: bool = False) -> int:
        """One process. exists: its program is on the disk (made when it is the fake Mac's). gone: only for another
        account's process, whether the table says its program is gone. exact: keep `age` as given."""
        mine = uid is None
        real = self.mac.p(path)
        parent = next((r for r in self.rows if r["pid"] == ppid), None) if ppid > 1 else None
        limit = parent["age"] if parent else self.boot      # nothing older than the Mac's start, no child older than its parent
        if age >= limit and not exact:
            age = Delta(seconds=int(limit.total_seconds() * self.rng.uniform(0.05, 0.98)))
        if mine and exists:
            if real.startswith(self.mac.root):
                self.mac.file(real, "#!/bin/sh\nexit 0\n", 0o755)
            elif not os.path.exists(real):
                raise LookupError(real)      # not on this Mac: the rules would report it; the caller picks something else
        if argv is not None and not (argv and os.path.basename(argv[0].lstrip("-")) == os.path.basename(real)):
            argv = [os.path.basename(real), *argv]
        row = {"pid": self.pid(), "ppid": ppid, "uid": self.me if mine else uid, "path": real, "age": age, "argv": argv, "env": env or [],
               "libs": libs or [], "listen": listen or [], "secret": secret, "gone": (not exists) if mine else gone}
        self.rows.append(row)
        if job:
            self.jobs.append(row["pid"])
        return row["pid"]

    def renumber(self) -> None:
        """PIDs in the order the processes started, as on a Mac that has not wrapped around: what was planted is then
        wherever its age puts it, not at the end of the table."""
        rest = sorted(self.rows[1:], key=lambda r: -r["age"].total_seconds())
        new, pid = {1: 1, 0: 0}, self.rng.randint(60, 400)
        for r in rest:
            pid += self.rng.choice([1, 1, 2, 3, 7, 19, 58, 240])
            new[r["pid"]] = pid
        for r in self.rows:
            r["pid"], r["ppid"] = new[r["pid"]], new[r["ppid"]]
        self.jobs = [new[j] for j in self.jobs]

    def lib(self, rel: str, sig: str | None = None, *, exists: bool = True, deleted: bool = False) -> dict:
        path = self.mac.p(rel)
        if exists and not deleted and path.startswith(self.mac.root):
            self.mac.file(rel, "not a real library\n")
        if sig:
            self.codesign[path] = sig
        return {"path": path, "deleted": deleted}

    def mins(self, low: int, high: int) -> Delta:
        return Delta(minutes=self.rng.randint(low, high), seconds=self.rng.randint(0, 59))

    def shell(self) -> int:
        return self.rng.choice(self.shells)

    def tool(self) -> str:
        name = self.tools.pop() if self.tools else "x" + rand_text(self.rng, 5).lower()
        return self.rng.choice(["~/bin/", "~/.cargo/bin/", "~/go/bin/", "~/code/" + self.project + "/build/", "local/bin/"]) + name

    def brew(self, name: str) -> str:
        return "brew/bin/" + name

    def app(self) -> str:
        """An app that is not in the table yet."""
        return self.rng.choice([a for a in APPS if not any(a + ".app" in r["path"] for r in self.rows)])


def population(t: Table) -> None:
    rng = t.rng
    t.add("/sbin/launchd", 0, t.boot, uid=0, exact=True)
    t.rows[-1]["pid"] = 1
    for uid, path in rng.sample(DAEMONS, rng.randint(6, 14)):
        t.add(path, 1, t.boot - t.mins(0, 3), uid=uid)
    have = [p for p in AGENTS if os.path.exists(p)]
    if len(have) < 6:
        raise SystemExit("this Mac has too few of the system programs the tables name; see AGENTS")
    login = t.boot - t.mins(2, 400)
    for path in rng.sample(have, rng.randint(5, min(11, len(have)))):
        t.add(path, 1, login - t.mins(0, 20), job=True)
    for _ in range(rng.randint(1, 4)):
        app = t.app()
        base = f"apps/{app}.app/Contents"
        main = t.add(f"{base}/MacOS/{app}", 1, t.mins(10, 60 * 60), argv=[f"/Applications/{app}.app/Contents/MacOS/{app}"] if rng.random() < 0.5 else None)
        for kind in rng.sample(["Renderer", "Renderer", "GPU", "Plugin", "Alerts", "Renderer"], rng.randint(0, 5)):
            t.add(f"{base}/Frameworks/{app} Helper ({kind}).app/Contents/MacOS/{app} Helper ({kind})", main, t.mins(1, 900),
                  argv=[f"--type={kind.lower()}", f"--user-data-dir={t.home}/Library/Application Support/{app}"] if rng.random() < 0.5 else None,
                  libs=[t.lib(f"{base}/Frameworks/{app} Framework.framework/Versions/A/{app} Framework")] if rng.random() < 0.5 else None)
    term = rng.choice(TERMINALS)
    window = t.add(f"apps/{term}.app/Contents/MacOS/{term}", 1, t.mins(40, 60 * 70))
    for _ in range(rng.randint(1, 4)):
        sh = rng.choice(["/bin/zsh", "/bin/zsh", "/bin/bash", "brew/bin/fish"])
        t.shells.append(t.add(sh, window, t.mins(20, 60 * 50), argv=["-" + os.path.basename(sh)] if rng.random() < 0.3 else None))
    ordinary = [
        (t.brew("node"), ["node", f"{t.home}/code/{t.project}/index.mjs"], [{"port": 5173, "address": "127.0.0.1"}]),
        (t.brew("python3.12"), ["python3.12", "-m", "uvicorn", "app:api", "--host", "127.0.0.1", "--port", "8001"], [{"port": 8001, "address": "127.0.0.1"}]),
        (t.brew("postgres"), ["postgres", "-D", "/opt/homebrew/var/postgresql@16"], [{"port": 5432, "address": "127.0.0.1"}, {"port": 5432, "address": "::1"}]),
        (t.brew("nginx"), ["nginx", "-c", f"{t.home}/code/{t.project}/nginx.dev.conf"], [{"port": 8080, "address": "127.0.0.1"}]),
        (t.brew("rg"), ["rg", "-n", "FIXME", "src"], []),
        (t.brew("fswatch"), ["fswatch", "-o", "src"], []),
        (t.brew("go"), ["go", "test", "./..."], []),
        ("/usr/bin/less", ["less", "CHANGELOG.md"], []),
        ("/usr/bin/ssh", ["ssh", f"{t.mac.user}@jump.{t.corp}.test"], []),
        ("/usr/bin/caffeinate", ["caffeinate", "-dims"], []),
        ("/usr/bin/top", ["top", "-o", "cpu"], []),
        ("/usr/bin/nc", ["nc", "-l", "127.0.0.1", "9911"], [{"port": 9911, "address": "127.0.0.1"}]),
    ]
    for path, argv, listen in rng.sample(ordinary, rng.randint(1, 5)):
        if not path.startswith("/") or os.path.exists(path):
            t.add(path, t.shell(), t.mins(1, 60 * 6), argv=argv, listen=listen)


# ---- planted. name -> (what it must not share a table with, the kinds it is meant to give, the change)

def _token(rng: random.Random) -> str:
    return rng.choice([lambda: "ghp_" + rand_text(rng, 36), lambda: "glpat-" + rand_text(rng, 20), lambda: "AKIA" + rand_text(rng, 16, "ABCDEFGHIJKLMNOPQRSTUVWXYZ234567"),
                       lambda: "sk-" + rand_text(rng, 24) + str(rng.randint(0, 9)), lambda: "xoxb-" + rand_text(rng, 12, "0123456789") + "-" + rand_text(rng, 24)])()


def _gone_tool(t):
    t.add(t.tool(), t.shell(), t.mins(20, 60 * 50), exists=False, argv=t.rng.choice([["serve"], ["watch", "--interval", "30"], None]))


def _gone_upgrade(t):
    name, ver = t.rng.choice([("node", "22.11.0"), ("ffmpeg", "7.1_2"), ("redis", "7.2.6"), ("php", "8.3.14"), ("neovim", "0.10.2")])
    exe = {"redis": "redis-server", "neovim": "nvim"}.get(name, name)
    for _ in range(t.rng.randint(1, 3)):
        t.add(f"brew/Cellar/{name}/{ver}/bin/{exe}", t.shell(), t.mins(60 * 5, 60 * 24 * 20), exists=False)


def _gone_app(t):
    app = t.app()
    for _ in range(t.rng.randint(1, 5)):
        t.add(f"~/Applications/{app}.app/Contents/MacOS/{app} Updater", 1, t.mins(60 * 10, 60 * 24 * 8), exists=False)


def _gone_with_lib(t):
    t.add(t.tool(), t.shell(), t.mins(60, 60 * 40), exists=False, libs=[t.lib("~/.local/share/gullmap/libgeo.4.dylib", deleted=True)])


def _dyld(t, sig, *, exists=True, twice=False):
    rng = t.rng
    places = ["~/Library/Application Support/Screenhook/libscreenhook.dylib", "~/.config/speedpatch/patch.dylib", "~/code/" + t.project + "/vendor/libinterpose.dylib",
              "local/lib/libfakeclock.dylib", "~/.cache/reedwarbler/shim.dylib"]
    hooks = [t.lib(p, s if exists else None, exists=exists)["path"] for p, s in zip(rng.sample(places, 2 if twice else 1), [sig, "unsigned"])]
    value = "DYLD_INSERT_LIBRARIES=" + ":".join(hooks)
    first = t.add(t.tool(), t.shell(), t.mins(30, 60 * 12), env=[value], argv=["run"])
    for _ in range(rng.randint(0, 2)):
        t.add(rng.choice([t.brew("node"), "/bin/sh", t.brew("python3.12")]), first, t.mins(0, 29), env=[value])


def _temp_lib(t, rel, sig, deleted=False):
    t.add(t.tool(), t.shell(), t.mins(4, 60 * 30), argv=t.rng.choice([["daemon"], ["--foreground"], None]),
          libs=[{"path": t.rng.choice(SYSTEM_LIBS), "deleted": False}, t.lib(rel, sig, deleted=deleted)])


def _lib_deleted(t):
    rel = t.rng.choice(["brew/Cellar/openssl@3/3.4.0/lib/libcrypto.3.dylib", "brew/lib/libpq.5.dylib", "~/.local/share/peatsync/libpeat.1.dylib",
                        "local/lib/libzmq.5.dylib", "brew/Cellar/icu4c@76/76.1/lib/libicui18n.76.dylib"])
    path = t.rng.choice([t.brew("postgres"), t.brew("python3.12"), t.brew("ruby")]) if rel.startswith("brew") else t.tool()
    t.add(path, t.shell(), t.mins(60 * 20, 60 * 24 * 14), libs=[{"path": t.rng.choice(SYSTEM_LIBS), "deleted": False}, t.lib(rel, deleted=True)])


def _pile(t, n, parent_pid=None):
    rng = t.rng
    child, argv = rng.choice([("/bin/sleep", ["sleep", "3600"]), ("/usr/bin/curl", ["curl", "-s", "--max-time", "900", f"https://status.{t.corp}.test/ping"]),
                              (t.brew("ffmpeg"), ["ffmpeg", "-i", "in.mov", "-f", "null", "-"]), ("/usr/bin/ssh", ["ssh", "-N", f"tunnel@edge.{t.corp}.test"]),
                              (t.brew("rsync"), ["rsync", "-a", "--dry-run", "src/", "backup/"])])
    if parent_pid is None:
        parent_pid = t.add(rng.choice([t.tool(), "/bin/bash"]), t.shell(), t.mins(90, 60 * 40), argv=rng.choice([["loop.sh"], ["--poll", "10"], ["cron-wrapper.sh"]]))
    for _ in range(n):
        t.add(child, parent_pid, t.mins(0, 80), argv=argv)


def _orphans(t, n, age=None):
    rng = t.rng
    for _ in range(n):
        path, argv = rng.choice([(t.tool(), ["--detach"]), (t.brew("node"), ["node", f"{t.home}/code/{rng.choice(PROJECTS)}/scripts/dev-proxy.js"]),
                                 (t.brew("python3.12"), ["python3.12", "worker.py"]), (t.brew("syncthing"), ["syncthing", "serve", "--no-browser"]),
                                 ("/bin/bash", ["bash", f"{t.home}/bin/keepalive.sh"]), (t.brew("ngrok"), ["ngrok", "start", "--none"])])
        t.add(path, 1, age or t.mins(60 * 6 + 1, 60 * 24 * 20), argv=argv, exact=age is not None)


def _listen(t, address):
    rng = t.rng
    port = rng.choice([1313, 3001, 4200, 5000, 5601, 7860, 8081, 8443, 9090, 11434, 25565])
    at = (f"[{address}]" if ":" in address else address) + f":{port}"
    path, argv = rng.choice([(t.brew("python3.12"), ["python3.12", "-m", "http.server", str(port), "--bind", address]),
                             (t.brew("node"), ["node", "node_modules/.bin/vite", "--host", address, "--port", str(port)]),
                             (t.tool(), ["--addr", at]), (t.brew("hugo"), ["hugo", "server", "--bind", address, "-p", str(port)]),
                             (t.brew("jupyter-lab"), ["jupyter-lab", f"--ip={address}", f"--port={port}", "--no-browser"])])
    t.add(path, t.shell(), t.mins(2, 60 * 20), argv=argv, listen=[{"port": port, "address": address}])


def _secret(t, argv, path=None):
    t.add(path or t.tool(), t.shell(), t.mins(1, 60 * 8), argv=argv, secret=True)


def _secret_flag(t):
    rng = t.rng
    flag = rng.choice(["--password", "--passwd", "--token", "--auth-token", "--access-token", "--api-key", "--apikey", "--api-token", "--secret",
                       "--client-secret", "--secret-key", "--private-key"])
    value = rand_text(rng, rng.randint(10, 22))
    _secret(t, rng.choice([["push", flag, value], ["upload", f"{flag}={value}", "--retries", "3"], ["--region", "eu-1", flag, value, "export"]]))


PROCESS_PLANT = {
    "gone-tool": (set(), ["deleted-binary"], _gone_tool),
    "gone-after-upgrade": (set(), ["deleted-binary"], _gone_upgrade),
    "gone-app": (set(), ["deleted-binary"], _gone_app),
    "gone-with-gone-library": (set(), ["deleted-binary"], _gone_with_lib),
    "dyld-adhoc": ({"dyld"}, ["dyld-insert"], lambda t: _dyld(t, t.rng.choice(["adhoc", "unsigned", "invalid"]))),
    "dyld-developer": ({"dyld"}, ["dyld-insert"], lambda t: _dyld(t, "developer:" + t.rng.choice(TEAMS))),
    "dyld-file-gone": ({"dyld"}, ["dyld-insert"], lambda t: _dyld(t, None, exists=False)),
    "dyld-two-libraries": ({"dyld"}, ["dyld-insert"], lambda t: _dyld(t, "developer:" + t.rng.choice(TEAMS), twice=True)),
    "lib-in-temp": ({"templib"}, ["library-temp"], lambda t: _temp_lib(t, f"$TMP/{rand_text(t.rng, 8)}/libstage2.dylib", t.rng.choice(["adhoc", "unsigned"]))),
    "lib-in-temp-tampered": ({"templib"}, ["library-temp"], lambda t: _temp_lib(t, f"$TMP/.cache-{rand_text(t.rng, 5)}/libssl-compat.dylib", "invalid")),
    "lib-in-downloads": ({"templib"}, ["library-temp"], lambda t: _temp_lib(t, "~/Downloads/" + t.rng.choice(["driver-kit/libusbbridge.dylib", "mods/libshader.dylib"]),
                                                                              t.rng.choice(["unsigned", "developer:" + t.rng.choice(TEAMS)]))),
    "lib-deleted": (set(), ["library-deleted"], _lib_deleted),
    "pile": ({"big"}, ["pile-up"], lambda t: _pile(t, t.rng.choice([20, 20, 21, 24, 30, 37, 45]))),
    "orphan": ({"orphan"}, ["orphan"], lambda t: _orphans(t, 1)),
    "orphans": ({"orphan"}, ["orphan"], lambda t: _orphans(t, t.rng.randint(2, 4))),
    "orphan-6-hours": ({"orphan"}, ["orphan"], lambda t: _orphans(t, 1, Delta(hours=6))),
    "listen-all": ({"listen"}, ["listening"], lambda t: _listen(t, "0.0.0.0")),
    "listen-all-v6": ({"listen"}, ["listening"], lambda t: _listen(t, "::")),
    "listen-lan": ({"listen"}, ["listening"], lambda t: _listen(t, t.rng.choice([f"10.0.{t.rng.randint(0, 9)}.{t.rng.randint(2, 250)}",
                                                                                    f"192.168.{t.rng.randint(0, 99)}.{t.rng.randint(2, 250)}",
                                                                                    f"172.{t.rng.randint(16, 31)}.4.{t.rng.randint(2, 250)}"]))),
    "secret-option": ({"secret"}, ["argv-secret"], _secret_flag),
    "secret-mysql": ({"secret"}, ["argv-secret"], lambda t: _secret(t, [t.rng.choice(["mysql", "mariadb"]), "-u", "etl", "-p" + rand_text(t.rng, 11), "-h", f"db.{t.corp}.test", "warehouse"],
                                                                     t.brew(t.rng.choice(["mysql", "mariadb"])))),
    "secret-curl": ({"secret"}, ["argv-secret"], lambda t: _secret(t, ["curl", "-fsS", "-u", "ci:" + rand_text(t.rng, 14), f"https://registry.{t.corp}.test/v2/_catalog"], "/usr/bin/curl")),
    "secret-in-url": ({"secret"}, ["argv-secret"], lambda t: _secret(t, ["--dsn", f"{t.rng.choice(['postgresql', 'redis', 'amqp', 'mongodb'])}://svc:{rand_text(t.rng, 13)}@data.{t.corp}.test/main"])),
    "secret-token-shape": ({"secret"}, ["argv-secret"], lambda t: _secret(t, t.rng.choice([["--header", "x-run: 1", _token(t.rng)], ["deploy", "--key", _token(t.rng)]]))),
    "launchctl-silent": ({"launchctl"}, ["partial"], lambda t: setattr(t, "no_launchctl", True)),
}


def _helpers(t):
    app = t.app()
    base = f"apps/{app}.app/Contents"
    main = t.add(f"{base}/MacOS/{app}", 1, t.mins(60, 60 * 40))
    for _ in range(t.rng.randint(20, 34)):
        t.add(f"{base}/Frameworks/{app} Helper (Renderer).app/Contents/MacOS/{app} Helper (Renderer)", main, t.mins(1, 900))


def _two_programs(t):
    parent = t.add(t.tool(), t.shell(), t.mins(60, 60 * 20), argv=["make", "-j", "32"])
    for child, argv in ((t.brew("clang"), ["clang", "-c", "unit.c"]), (t.brew("ccache"), ["ccache", "clang", "-c", "unit.c"])):
        for _ in range(t.rng.randint(10, 15)):
            t.add(child, parent, t.mins(0, 30), argv=argv)


def _under_launchd(t):
    # twenty and more of one program, each a job of launchd's: no parent to pile up under, and no orphans
    for _ in range(t.rng.randint(20, 26)):
        t.add(t.brew("php-fpm"), 1, t.mins(60 * 7, 60 * 24 * 3), job=True, argv=["php-fpm", "--nodaemonize"])


def _system_orphan(t):
    have = [p for p in ("/usr/libexec/pkd", "/usr/libexec/tccd", "/usr/sbin/cfprefsd", "/usr/libexec/lsd") if os.path.exists(p) and not any(r["path"] == p for r in t.rows)]
    if have:
        t.add(have[0], 1, t.mins(60 * 7, 60 * 24 * 5))


def _system_listen(t):
    have = [p for p in ("/usr/libexec/rapportd", "/usr/libexec/sharingd", "/System/Library/CoreServices/ControlCenter.app/Contents/MacOS/ControlCenter")
            if os.path.exists(p) and not any(r["path"] == p for r in t.rows)]
    if have:
        t.add(have[0], 1, t.mins(10, 60 * 30), job=True, listen=[{"port": t.rng.choice([5000, 7000, 49300, 57621]), "address": t.rng.choice(["0.0.0.0", "::"])}])


def _detached(t):
    path, argv = t.rng.choice([(t.brew("tmux"), ["tmux", "new", "-d", "-s", t.project]), (t.brew("gpg-agent"), ["gpg-agent", "--daemon", "--use-standard-socket"]),
                               ("/usr/bin/ssh-agent", ["ssh-agent", "-l"]), (t.brew("mosh-server"), ["mosh-server", "new", "-s"]), (t.brew("dirmngr"), ["dirmngr", "--daemon"])])
    t.add(path, 1, t.mins(60 * 7, 60 * 24 * 20), argv=argv)


def _bundled(t):
    app = t.app()
    kind = t.rng.choice(["XPCServices/{a}Index.xpc/Contents/MacOS/{a}Index", "PlugIns/{a}Share.appex/Contents/MacOS/{a}Share", "Library/LoginItems/{a}Launcher.app/Contents/MacOS/{a}Launcher"])
    t.add(f"apps/{app}.app/Contents/" + kind.format(a=app), 1, t.mins(60 * 7, 60 * 24 * 9))


def _own_bundle_lib(t):
    app = t.app()
    base = f"$TMP/AppTranslocation/{rand_text(t.rng, 8, '0123456789ABCDEF')}-{rand_text(t.rng, 4, '0123456789ABCDEF')}/d/{app}.app/Contents"
    t.add(f"{base}/MacOS/{app}", 1, t.mins(3, 200), libs=[t.lib(f"{base}/Frameworks/lib{app.lower()}core.dylib")])


def _other_account(t, **kw):
    t.add(t.rng.choice(["/opt/" + t.corp + "/agent/bin/complianced", "/Library/PrivilegedHelperTools/test." + t.corp + ".helper", "/usr/local/sbin/node_exporter"]),
          1, t.boot - t.mins(1, 30), uid=0, **kw)


PROCESS_NEAR = {
    "pile-of-19": ({"big"}, lambda t: _pile(t, t.rng.choice([19, 19, 18, 15]))),
    "app-with-many-helpers": ({"big"}, _helpers),
    "two-programs-under-one": ({"big"}, _two_programs),
    "many-jobs-of-launchd": ({"big"}, _under_launchd),
    "orphan-too-young": ({"orphan"}, lambda t: _orphans(t, 1, Delta(hours=5, minutes=t.rng.randint(30, 59), seconds=t.rng.randint(0, 59)))),
    "job-of-launchd": (set(), lambda t: t.add(t.tool(), 1, t.mins(60 * 7, 60 * 24 * 12), job=True, argv=["--launchd"])),
    "detached-on-purpose": (set(), _detached),
    "inside-an-app": (set(), _bundled),
    "system-program-under-launchd": (set(), _system_orphan),
    "listen-loopback": ({"listen"}, lambda t: _listen(t, t.rng.choice(["127.0.0.1", "::1", "127.0.0.53", "::ffff:127.0.0.1"]))),
    "system-listens": (set(), _system_listen),
    "secret-elsewhere": ({"secret"}, lambda t: t.add(t.tool(), t.shell(), t.mins(1, 60 * 8), argv=t.rng.choice([
        ["push", "--token", "$CI_TOKEN"], ["push", "--password", f"{t.home}/.secrets/push.pass"], ["push", "--api-key", "@/run/secrets/key"],
        ["push", "--token-file", f"{t.home}/.config/push/token"], ["push", "--password", "--force"], ["login", "--token"]]))),
    "mysql-asks": ({"secret"}, lambda t: t.add(t.brew("mysql"), t.shell(), t.mins(1, 200), argv=["mysql", "-u", "etl", "-p", "-h", f"db.{t.corp}.test", "warehouse"])),
    "port-not-password": ({"secret"}, lambda t: t.add("/usr/bin/ssh", t.shell(), t.mins(1, 200), argv=["ssh", "-p", "2222", f"git@code.{t.corp}.test"])),
    "url-no-password": ({"secret"}, lambda t: t.add("/usr/bin/curl", t.shell(), t.mins(0, 15), argv=["curl", "-LO", f"https://mirror@dl.{t.corp}.test/token-docs/guide.pdf"])),
    "other-dyld-variables": ({"dyld"}, lambda t: t.add(t.tool(), t.shell(), t.mins(1, 300), env=["DYLD_LIBRARY_PATH=/opt/homebrew/lib:/usr/local/lib", "DYLD_PRINT_LIBRARIES=1"])),
    "dyld-system-library": ({"dyld"}, lambda t: t.add(t.tool(), t.shell(), t.mins(1, 300), env=["DYLD_INSERT_LIBRARIES=" + t.rng.choice(["/usr/lib/libgmalloc.dylib", "/usr/lib/libMTLCapture.dylib",
                                                                                                                                     "/System/Library/PrivateFrameworks/LLDB.framework/Versions/A/LLDB"])])),
    "dyld-apple-signed": ({"dyld"}, lambda t: t.add(t.tool(), t.shell(), t.mins(1, 120), argv=["--sanitize"],
                                                    env=["DYLD_INSERT_LIBRARIES=" + t.lib("apps/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/lib/clang/17/lib/darwin/libclang_rt.asan_osx_dynamic.dylib", "apple")["path"]])),
    "library-of-own-app-in-temp": ({"templib"}, _own_bundle_lib),
    "apple-library-in-temp": ({"templib"}, lambda t: t.add(t.tool(), t.shell(), t.mins(2, 300), libs=[t.lib(f"$TMP/com.apple.metal/{rand_text(t.rng, 6)}/libMTLCompiler.dylib", "apple")])),
    "system-library-deleted": (set(), lambda t: t.add(t.tool(), t.shell(), t.mins(60 * 20, 60 * 24 * 10),
                                                      libs=[{"path": "/System/Library/PrivateFrameworks/CoreSuggestionsInternals.framework/Versions/A/CoreSuggestionsInternals", "deleted": True}])),
    "root-program-gone": (set(), lambda t: _other_account(t, gone=True)),
    "root-listens": (set(), lambda t: _other_account(t, listen=[{"port": t.rng.choice([9100, 8125, 4318]), "address": "0.0.0.0"}])),
    "root-secret": (set(), lambda t: _other_account(t, argv=["--enroll", "--token", rand_text(t.rng, 20)])),
}


def _etime(d: Delta) -> str:
    s = int(d.total_seconds())
    days, s = divmod(s, 86400)
    return (f"{days}-" if days else "") + f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def process_facts(t: Table, layout: str, en: bool) -> str:
    mac = t.mac
    rows = sorted(t.rows, key=lambda r: r["pid"])
    user = lambda r: mac.user if r["uid"] == t.me else ACCOUNTS.get(r["uid"], str(r["uid"]))   # noqa: E731
    started = lambda r: mac.local(mac.now - r["age"], "%Y-%m-%d %H:%M:%S")                    # noqa: E731
    at = lambda x: (f"[{x['address']}]" if ":" in x["address"] else x["address"]) + f":{x['port']}"   # noqa: E731

    def sig(path: str) -> str:
        """What is known of a library's signature; of an inserted one also that its file is not there."""
        got = t.codesign.get(path)
        if got is None and path in inserted and path.startswith(mac.root) and not os.path.exists(path):
            got = "missing"
        return signature_text(got, en) if got else ""

    inserted = {lib for r in t.rows for e in r["env"] if e.startswith("DYLD_INSERT_LIBRARIES=") for lib in e.split("=", 1)[1].split(":")}

    now = mac.local(mac.now, "%Y-%m-%d %H:%M:%S")
    jobs = None if t.no_launchctl else sorted(t.jobs)
    if layout == "json":
        out = [json.dumps({"logged_in_user": mac.user, "now": f"{now} ({mac.zone_name})"}, ensure_ascii=False)]
        for r in rows:
            doc = {"pid": r["pid"], "ppid": r["ppid"], "user": user(r), "started": started(r), "exe": r["path"]}
            if r["gone"]:
                doc["exe_on_disk"] = False
            if r["argv"]:
                doc["argv"] = r["argv"]
            if r["env"]:
                doc["env"] = r["env"]
                notes = {lib: sig(lib) for e in r["env"] if e.startswith("DYLD_INSERT_LIBRARIES=") for lib in e.split("=", 1)[1].split(":") if sig(lib)}
                if notes:
                    doc["inserted_library_signature"] = notes
            if r["libs"]:
                doc["loaded_libraries"] = [{"path": x["path"], **({"deleted": True} if x["deleted"] else {}), **({"signature": sig(x["path"])} if sig(x["path"]) else {})}
                                           for x in r["libs"]]
            if r["listen"]:
                doc["listening"] = [at(x) for x in r["listen"]]
            out.append(json.dumps(doc, ensure_ascii=False))
        out.append(json.dumps({"launchctl_list_pids": jobs} if jobs is not None else {"launchctl_list": "no answer; could not be read this time"}, ensure_ascii=False))
        return "\n".join(out) + "\n"
    lines = []
    if layout == "ps":
        lines += [f"Logged-in user: {mac.user}. Process snapshot taken {now} ({mac.zone_name}). ELAPSED is [days-]hh:mm:ss. Under a process, when it could "
                  "be read: its arguments, DYLD_ environment variables, loaded libraries (most of its own and the system's left out), listening sockets." if en else
                  f"登录用户：{mac.user}。进程快照取于 {now}（{mac.zone_name}）。ELAPSED 的格式是 [天-]时:分:秒。进程下面是读得到的：参数、DYLD_ 开头的环境变量、"
                  "载入的库（它自己的和系统的大多略去）、监听的套接字。", "",
                  f"{'PID':>6} {'PPID':>6} {'USER':<16} {'ELAPSED':>12}  COMMAND"]
        for r in rows:
            lines.append(f"{r['pid']:>6} {r['ppid']:>6} {user(r):<16} {_etime(r['age']):>12}  {r['path']}"
                         + ((" (executable no longer on disk)" if en else "（程序文件已不在盘上）") if r["gone"] else ""))
            if r["argv"]:
                lines.append("         argv:   " + " ".join(r["argv"]))
            for e in r["env"]:
                notes = [f"{os.path.basename(lib)}: {sig(lib)}" for lib in e.split("=", 1)[1].split(":") if sig(lib)] if e.startswith("DYLD_INSERT_LIBRARIES=") else []
                lines.append("         env:    " + e + (f"   [{'; '.join(notes)}]" if notes else ""))
            for x in r["libs"]:
                marks = [m for m in (("deleted" if en else "文件已被删除") if x["deleted"] else "", sig(x["path"])) if m]
                lines.append("         dylib:  " + x["path"] + (f"   [{'; '.join(marks)}]" if marks else ""))
            if r["listen"]:
                lines.append("         listen: " + ", ".join(at(x) for x in r["listen"]))
    else:   # cards
        lines += [f"The user logged in is {mac.user}; it is {now} ({mac.zone_name}). Every process running:" if en
                  else f"当前登录的是 {mac.user}，现在是 {now}（{mac.zone_name}）。正在运行的全部进程：", ""]
        L = {"proc": "process", "parent": "parent", "user": "user", "since": "running since", "exe": "program", "gone": "  <- this file is no longer on the disk",
             "argv": "arguments", "env": "environment", "libs": "libraries loaded", "listen": "listening on", "deleted": "deleted"} if en else \
            {"proc": "进程", "parent": "父进程", "user": "属于", "since": "启动于", "exe": "程序", "gone": "  ← 这个文件现在已经不在盘上", "argv": "参数", "env": "环境变量",
             "libs": "载入的库", "listen": "监听", "deleted": "文件已被删除"}
        for r in rows:
            lines.append(f"● {L['proc']} {r['pid']} · {L['parent']} {r['ppid']} · {L['user']} {user(r)} · {L['since']} {started(r)}")
            lines.append(f"  {L['exe']}: {r['path']}" + (L["gone"] if r["gone"] else ""))
            if r["argv"]:
                lines.append(f"  {L['argv']}: " + " ".join(r["argv"]))
            for e in r["env"]:
                notes = [f"{lib} — {sig(lib)}" for lib in e.split("=", 1)[1].split(":") if sig(lib)] if e.startswith("DYLD_INSERT_LIBRARIES=") else []
                lines.append(f"  {L['env']}: {e}")
                lines += [f"    {n}" for n in notes]
            if r["libs"]:
                lines.append(f"  {L['libs']}:")
                for x in r["libs"]:
                    marks = [m for m in (L["deleted"] if x["deleted"] else "", sig(x["path"])) if m]
                    lines.append("    " + x["path"] + (f" ({', '.join(marks)})" if marks else ""))
            if r["listen"]:
                lines.append(f"  {L['listen']}: " + ", ".join(at(x) for x in r["listen"]))
    lines.append("")
    if jobs is None:
        lines.append("`launchctl list` gave no answer; launchd's jobs could not be read this time." if en else "`launchctl list` 没有答复，launchd 的任务这一次没读到。")
    else:
        lines.append(("PIDs that `launchctl list` names (launchd's jobs): " if en else "`launchctl list` 里列出的进程号（launchd 管着的任务）：") + " ".join(str(j) for j in jobs))
    return "\n".join(lines) + "\n"


def process_build(mac: Mac, rec: dict) -> dict:
    t = Table(mac)
    population(t)
    expected = []
    for table, names, at in ((PROCESS_PLANT, rec["plant"], 2), (PROCESS_NEAR, rec["near"], 1)):
        for name in names:
            try:
                table[name][at](t)
            except LookupError:
                continue          # a system program this Mac does not have: this one thing is not put in
            if at == 2:
                expected += table[name][1]
    if t.no_launchctl:
        expected = [k for k in expected if k != "orphan"]
    t.renumber()
    mac.fakes["processes"] = []
    for r in t.rows:
        row = {"pid": r["pid"], "ppid": r["ppid"], "uid": r["uid"], "path": r["path"], "started": iso(mac.now - r["age"])}
        if r["argv"] is not None:
            row["arguments"] = r["argv"]
        if r["env"]:
            row["environment"] = r["env"]
        if r["libs"]:
            row["libraries"] = r["libs"]
        if r["listen"]:
            row["listening"] = r["listen"]
        mac.fakes["processes"].append(row)
    mac.fakes["launchdPIDs"] = None if t.no_launchctl else sorted(t.jobs)
    mac.fakes["codesign"] = t.codesign
    return {"expected": expected, "table": t, "facts": lambda layout, en: mac.shown(process_facts(t, layout, en))}


def _same(a: str, b: str) -> bool:
    strip = lambda p: p[len("/private"):] if p.startswith(("/private/var/", "/private/tmp/")) else p   # noqa: E731
    return strip(a) == strip(b)


def process_answer(mac: Mac, report: dict, made: dict, en: bool) -> tuple:
    """The rules' findings in the form asked for. target: a process the finding is about, the first the rule names, or
    the lowest PID of the ones it means."""
    t: Table = made["table"]
    mine = sorted((r for r in t.rows if r["uid"] == t.me), key=lambda r: r["pid"])
    out, others = [], set()
    for f in report.get("findings") or []:
        rule = f["rule"]
        kind = rule.split(".", 1)[1] if rule.startswith("process.") else {"exposure.listening": "listening", "exposure.argv-secret": "argv-secret"}.get(rule)
        if kind is None:
            others.add(rule)
            continue
        ev, path = f.get("evidence") or {}, f.get("path") or ""
        named = [int(x) for x in (ev.get("pids") or "").split(",") if x]
        at = [r for r in mine if _same(r["path"], path)]
        if kind == "partial":
            target = "launchctl"
        elif kind == "pile-up":
            target = ev["parent_pid"]
        elif named:
            target = named[0]
        elif kind == "listening":
            target = next(r["pid"] for r in at if any(not x["address"].startswith(LOOPBACK) for x in r["listen"]))
        elif kind == "argv-secret":
            target = next((r["pid"] for r in at if r["secret"]), None) or at[0]["pid"]
        elif kind == "dyld-insert":
            target = next(r["pid"] for r in mine if any(e.startswith("DYLD_INSERT_LIBRARIES=") and any(_same(x, path) for x in e.split("=", 1)[1].split(":")) for e in r["env"]))
        else:
            target = at[0]["pid"]
        out.append({"target": str(target), "kind": kind, "severity": f["severity"], "verdict": f["verdict"]})
    return out, others


# ================================================================ the run

TASKS = {"posture": (POSTURE_PLANT, {k: (v[0],) for k, v in POSTURE_NEAR.items()}, posture_build, posture_answer, ["shell", "blocks", "json"], {"posture"}),
         "process": (PROCESS_PLANT, {k: (v[0],) for k, v in PROCESS_NEAR.items()}, process_build, process_answer, ["ps", "cards", "json"], {"process", "exposure"})}


class Scanner:
    def __init__(self, binary: str, commit: str, work: str):
        self.binary, self.commit, self.work = os.path.abspath(binary), commit, work
        home = os.path.join(work, "not-home")      # what luoke-scan gets for HOME: an empty folder, never the real one
        os.makedirs(home, exist_ok=True)
        self.env = {"PATH": "/usr/bin:/bin:/usr/sbin:/sbin", "TZ": "UTC", "HOME": home}
        self.version = subprocess.run([self.binary, "version"], env=self.env, capture_output=True, text=True, check=True).stdout.strip()

    def scan(self, mac: Mac) -> dict:
        r = subprocess.run([self.binary, "scan", "--fixture", mac.root, "--clock", iso(mac.now), "--json"], env=self.env, cwd=self.work,
                           capture_output=True, text=True, timeout=600)
        if r.returncode != 0:
            raise SystemExit(f"luoke-scan left with {r.returncode} on {mac.root}: {r.stderr.strip()[:500]}")
        return json.loads(r.stdout)


def one(task: str, n: int, seed: int, scanner: Scanner, work: str, keep: bool, bench: dict) -> dict:
    plant, near, build, answer, layouts, rules = TASKS[task]
    rng = random.Random(f"{task}:{seed}:{n}")      # a str seed: the same on every Python, and Mac n is the same whatever --macs is
    mac = Mac(os.path.join(work, f"{task}-{n:05d}"), rng)
    rec = recipe(rng, plant, near)
    made = build(mac, rec)
    wording = rng.choice(words.TRAIN)
    layout = rng.choice(layouts)
    en = wording.startswith("en") if rng.random() < 0.8 else rng.random() < 0.5    # mostly the language of the wording, sometimes the other
    facts = made["facts"](layout, en)
    mac.save()
    try:
        report = scanner.scan(mac)
        for s in report.get("skipped") or []:
            if s.get("rule") in rules:
                raise SystemExit(f"{task} {n}: the rule {s['rule']} did not run ({s.get('reason')}); there is no answer to record")
        findings, others = answer(mac, report, made, wording.startswith("en"))
    finally:
        if not keep:
            shutil.rmtree(mac.root, ignore_errors=True)
    got, meant = sorted({f["kind"] for f in findings}), sorted(set(made["expected"]))
    messages = words.messages(task, wording, facts, bench["system"][task])
    if bench["with_schema"]:
        messages = bench["with_schema"](messages, bench["schema"][task])
    return {"id": f"{task}-{n:05d}", "n": n, "split": "holdback" if n % 10 == 9 else "train", "task": task, "wording": wording, "layout": layout,
            "messages": messages, "answer": json.dumps({"findings": findings}, ensure_ascii=False, separators=(",", ":")),
            "kinds": got, "planted": rec["plant"], "near": rec["near"],
            "_others": sorted(others), "_surprise": None if got == meant else {"meant": meant, "rules": got}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scan", required=True, help="a built luoke-scan")
    ap.add_argument("--scan-commit", required=True, help="the commit it was built from")
    ap.add_argument("--bench", required=True, help="a luoke-bench checkout: today's prompt, the schema, and the names not to use")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--macs", type=int, default=5000)
    ap.add_argument("--tasks", default="posture,process")
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--no-schema", action="store_true", help="leave the JSON Schema's text out of the system message")
    ap.add_argument("--work", default=None)
    ap.add_argument("--keep", action="store_true", help="leave the fake Macs in --work")
    a = ap.parse_args()
    if sys.platform != "darwin":
        raise SystemExit("only on macOS: the rules read the Mac's own file system")
    check_names(a.bench)
    sys.path.append(os.path.join(a.bench, "mail"))
    import prompts as bench_prompts          # luoke-bench scan/prompts.py (its folder is on the path since check_names)
    import schema_prompt
    tasks = a.tasks.split(",")
    bench = {"system": {t: bench_prompts.system(t, "rules") for t in tasks},
             "schema": {t: bench_prompts.schema(list(bench_prompts.KINDS[t])) for t in tasks},
             "with_schema": None if a.no_schema else schema_prompt.with_schema}
    for t in tasks:      # the kinds written out in scan_data_words.py are the ones the validation set asks for
        if [r[0] for r in words.TABLES[t]] != list(bench_prompts.KINDS[t]):
            raise SystemExit(f"{t}: the kinds in scan_data_words.py are not luoke-bench's: {list(bench_prompts.KINDS[t])}")
    work = os.path.realpath(a.work) if a.work else tempfile.mkdtemp(prefix="luoke-scan-data-")
    os.makedirs(work, exist_ok=True)
    scanner = Scanner(a.scan, a.scan_commit, work)
    os.makedirs(os.path.join(a.out, "unseen"), exist_ok=True)
    summary = {"version": VERSION, "seed": a.seed, "macs": a.macs, "scan": {"commit": scanner.commit, "version": scanner.version},
               "schema_in_prompt": not a.no_schema, "wordings": words.TRAIN, "unseen_wording": words.UNSEEN, "tasks": {}}
    for task in tasks:
        with open(os.path.join(a.out, "unseen", task + ".txt"), "w", encoding="utf-8") as f:
            f.write(words.messages(task, words.UNSEEN, "", "")[0]["content"] + "\n")
        kinds, by, left_out, others, nothing, kept = {}, {"wording": {}, "layout": {}, "split": {}}, [], set(), 0, 0
        with concurrent.futures.ThreadPoolExecutor(a.jobs) as pool, open(os.path.join(a.out, task + ".jsonl"), "w", encoding="utf-8") as f:
            for line in pool.map(lambda n: one(task, n, a.seed, scanner, work, a.keep, bench), range(a.macs)):
                others |= set(line.pop("_others"))
                surprise = line.pop("_surprise")
                if surprise:
                    left_out.append({"id": line["id"], "planted": line["planted"], "near": line["near"], **surprise})
                    continue
                kept += 1
                nothing += not line["kinds"]
                for k in line["kinds"]:
                    kinds[k] = kinds.get(k, 0) + 1
                for key in by:
                    by[key][line[key]] = by[key].get(line[key], 0) + 1
                f.write(json.dumps(line, ensure_ascii=False) + "\n")
                if kept % 200 == 0:
                    print(f"{task}: {kept} written, {len(left_out)} left out", flush=True)
        summary["tasks"][task] = {"lines": kept, "nothing_to_report": nothing, "kinds": dict(sorted(kinds.items())), **by,
                                  "left_out": len(left_out), "left_out_examples": left_out[:40], "other_rules_seen": sorted(others)}
        print(f"{task}: {kept} lines ({nothing} with nothing to report), {len(left_out)} left out where the rules said something else", flush=True)
    with open(os.path.join(a.out, "data.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
        f.write("\n")
    if not a.work and not a.keep:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
