"""The ways the scan judgement is asked in the training data (make_scan_data.py; docs/models/04-distill.md).

The criteria of luoke-scan's `posture` and `process` rules, written out three times by hand (Chinese, English, a
terse Chinese), and laid out in different shapes. Together with the wording luoke-bench asks with (taken from its
prompts.py at run time, not copied here) that gives five wordings to train on and one, UNSEEN, that never goes into
training: it is for asking the validation questions in words the student has not read.

Each row of a table: kind, severity and verdict, then (what it is, when it counts) in Chinese, the same in English,
and the terse line.
"""
from __future__ import annotations

POSTURE = [
    ("filevault", "high", "info",
     "磁盘没有加密（FileVault）", "`fdesetup status` 的回答里出现 Off 就报，后面还说了别的也一样。",
     "The disk is not encrypted (FileVault)", "`fdesetup status` says Off anywhere in its answer.",
     "fdesetup status 里有 off"),
    ("firewall", "medium", "info",
     "防火墙关着", "防火墙的 `--getglobalstate` 说 disabled。",
     "The firewall is off", "`socketfilterfw --getglobalstate` says disabled.",
     "--getglobalstate 说 disabled"),
    ("stealth", "low", "info",
     "防火墙不隐身", "防火墙是开着的，`--getstealthmode` 却说隐身模式 off 或 disabled。防火墙本身关着时只报 firewall，不再报这一条。",
     "The firewall answers probes (stealth mode off)",
     "The firewall is on and `--getstealthmode` says stealth mode is off or disabled. With the firewall itself off, report only firewall.",
     "防火墙开着而 --getstealthmode 说 off / disabled；防火墙关着时不看"),
    ("sip", "high", "info",
     "系统完整性保护（SIP）被关掉", "`csrutil status` 的回答里有 disabled，自定义配置里列出某一项 disabled 也算。",
     "System Integrity Protection is off", "`csrutil status` says disabled anywhere in its answer, a custom configuration that lists an item as disabled included.",
     "csrutil status 里有 disabled"),
    ("gatekeeper", "high", "info",
     "Gatekeeper 被关掉", "`spctl --status` 说 assessments disabled。",
     "Gatekeeper is off", "`spctl --status` says assessments disabled.",
     "spctl --status 说 disabled"),
    ("screen-lock", "medium", "info",
     "锁屏以后不用密码就能进", "`sysadminctl -screenLock status` 说 screenLock is off。",
     "No password is asked when the screen locks", "`sysadminctl -screenLock status` says screenLock is off.",
     "sysadminctl 说 screenLock is off"),
    ("screen-lock-delay", "low", "info",
     "锁屏以后要过很久才要密码", "同一条命令说的延迟大于 300 秒。300 秒整、更短的、immediate 都不报。",
     "The password is asked only a long time after the screen locks",
     "The same command gives a delay of more than 300 seconds. Exactly 300, anything shorter and immediate are not reported.",
     "screenLock delay 大于 300 秒（300 整不报）"),
    ("autoupdate", "medium", "info",
     "系统不自动检查更新", "AutomaticCheckEnabled 读出来是 0。读不到这个键（defaults 说不存在）按默认的开着算，不报。",
     "The system does not check for updates by itself",
     "AutomaticCheckEnabled reads 0. When the key does not exist (defaults says so) the default applies, which is on: not reported.",
     "AutomaticCheckEnabled 是 0（没有这个键不报）"),
    ("pending-updates", "low", "info",
     "有系统更新一直没装，机器也很久没重启", "两个条件同时成立：距上次开机已经满 30 天（整 30 天也算），并且等着装的系统更新至少有 1 个。只满足一个不报。",
     "System updates are waiting and the Mac has not restarted for a long time",
     "Both hold: 30 days or more since the Mac started (exactly 30 days counts), and at least one system update waiting. One of the two alone is not reported.",
     "开机满 30 天，并且等着装的更新不是 0"),
    ("remote-login", "medium", "info",
     "「远程登录」（SSH）开着", "`launchctl print-disabled system` 里 com.openssh.sshd 没有被停用。",
     "Remote Login (SSH) is on", "com.openssh.sshd is not disabled in `launchctl print-disabled system`.",
     "com.openssh.sshd 开着"),
    ("screen-sharing", "medium", "info",
     "「屏幕共享」或「远程管理」开着", "同一份列表里 com.apple.screensharing 没有被停用。",
     "Screen Sharing or Remote Management is on", "com.apple.screensharing is not disabled in the same list.",
     "com.apple.screensharing 开着"),
    ("file-sharing", "low", "info",
     "「文件共享」开着", "同一份列表里 com.apple.smbd 没有被停用。",
     "File Sharing is on", "com.apple.smbd is not disabled in the same list.",
     "com.apple.smbd 开着"),
    ("internet-sharing", "low", "info",
     "「互联网共享」开着", "同一份列表里 com.apple.NetworkSharing 没有被停用。",
     "Internet Sharing is on", "com.apple.NetworkSharing is not disabled in the same list.",
     "com.apple.NetworkSharing 开着"),
    ("airdrop-everyone", "low", "info",
     "隔空投送谁都能发", "DiscoverableMode 的值是 Everyone。Contacts Only、Off 不报。",
     "AirDrop accepts from everyone", "DiscoverableMode is Everyone. Contacts Only and Off are not reported.",
     "DiscoverableMode 是 Everyone"),
    ("auto-login", "high", "info",
     "开机不用密码自动登录", "autoLoginUser 读得出一个用户名。键不存在就是没开。",
     "The Mac logs a user in by itself when it starts", "autoLoginUser has a value. No such key means nobody is logged in automatically.",
     "autoLoginUser 有值"),
    ("guest", "low", "info",
     "客人用户开着", "GuestEnabled 是 1。0 或者没有这个键不报。",
     "The guest user is on", "GuestEnabled is 1. 0 or no such key is not reported.",
     "GuestEnabled 是 1"),
    ("trusted-roots", "medium", "info",
     "有后加的证书被当成根证书信任",
     "`security dump-trust-settings` 和带 `-d` 的那一条里，有证书被当成根证书信任：它的 Number of trust settings 是 0（等于始终信任），"
     "或者有一条 Result Type 是 TrustRoot / TrustAsRoot，同时这张证书下面没有 Policy String（没有限定主机或用途）、也没有 Deny。"
     "限定了的、设成 Deny 的不算。不论几张、在哪一处，总共只报一条。",
     "An added certificate is trusted as a root",
     "In `security dump-trust-settings` or the one with `-d`, a certificate is trusted as a root: its Number of trust settings is 0 (always "
     "trusted), or one of its settings has the Result Type TrustRoot / TrustAsRoot while the certificate has no Policy String (not limited to "
     "a host or a use) and no Deny. Limited ones and denied ones do not count. However many certificates and in whichever of the two, one finding.",
     "dump-trust-settings（带不带 -d）里有证书：trust settings 是 0，或 TrustRoot / TrustAsRoot 且没有 Policy String、没有 Deny。几张都只报一条"),
    ("xprotect-stale", "medium", "info",
     "XProtect 特征库很久没更新", "XProtect 特征库上次更新距现在超过 60 天。整 60 天和更近的不报。",
     "XProtect's definitions are old", "More than 60 days since XProtect's definitions were last updated. Exactly 60 days or less is not reported.",
     "XProtect 超过 60 天没更新（60 整不报）"),
    ("partial", "low", "info",
     "有的项这次没查成",
     "fdesetup、防火墙的两条、csrutil、spctl、launchctl 这几条命令里有没答复的，或者失败了又什么都没输出的；或者锁屏那一条的输出里读不出状态。"
     "有几项都只报一条 partial。没查成的那一项本身不报成问题，也不当成没问题。defaults 和 security 的退出码不是 0 是正常的（键不存在、没有信任设置），不算没查成。",
     "Something could not be checked this time",
     "One of fdesetup, the two firewall commands, csrutil, spctl, launchctl did not answer, or failed with no output at all; or the screen lock "
     "command's output does not say what the state is. One partial finding however many. The item that could not be checked is itself neither "
     "reported nor taken as fine. A non-zero exit of defaults or security is normal (no such key, no trust settings) and is not this.",
     "fdesetup、防火墙、csrutil、spctl、launchctl 有没答复或失败且无输出的，或锁屏状态读不出：报一条；那一项本身不报"),
]

PROCESS = [
    ("deleted-binary", "medium", "confirm",
     "程序文件没了，进程还在跑", "进程在跑，它的程序文件在盘上已经没有了。同一个程序的多个进程只报一条。",
     "A process whose program file is gone", "The process runs while its program file is no longer on the disk. Several processes of one program are one finding.",
     "程序文件不在盘上；同一个程序合成一条"),
    ("dyld-insert", "medium 或 high", "info",
     "进程启动时被塞进了别的库（DYLD_INSERT_LIBRARIES）",
     "进程的环境变量里有 DYLD_INSERT_LIBRARIES。按被插进来的库报，一个库一条，带着它的进程不管有几个。库在系统目录（/System、/usr/lib、/usr/bin、"
     "/usr/libexec、/bin、/sbin）里的、Apple 签名的，不报。严重程度看这个库的签名：开发者签名是 medium；临时签名、没签名、签名对不上、库文件不在了、"
     "查不到签名，都是 high。DYLD_LIBRARY_PATH 之类别的 DYLD_ 变量不报。",
     "A library is forced into a process when it starts (DYLD_INSERT_LIBRARIES)",
     "The process's environment has DYLD_INSERT_LIBRARIES. One finding for each inserted library, however many processes carry it. A library in a "
     "system place (/System, /usr/lib, /usr/bin, /usr/libexec, /bin, /sbin) or signed by Apple is not reported. Severity goes by the library's "
     "signature: medium with a developer's signature; high when ad hoc, unsigned, invalid, the file is gone, or no signature could be read. Other "
     "DYLD_ variables (DYLD_LIBRARY_PATH and the like) are not reported.",
     "环境变量有 DYLD_INSERT_LIBRARIES，一个库一条；系统目录的、Apple 签名的不报；开发者签名 medium，其余 high；别的 DYLD_ 变量不报"),
    ("library-temp", "medium 或 high", "info",
     "进程从不该放代码的地方载入了库",
     "进程载入的库放在临时目录（/tmp、/var/tmp、/var/folders/…/T）或「下载」文件夹里。一个程序一条。不算的：系统目录里的库、Apple 签名的库、"
     ".app 里的程序载入自己这个 .app 里的库。一般是 medium，库的签名对不上时是 high。",
     "A process loaded a library from a place code should not live in",
     "A loaded library lies in a temporary folder (/tmp, /var/tmp, /var/folders/…/T) or in Downloads. One finding a program. Not counted: libraries "
     "in system places, libraries signed by Apple, a program inside an .app loading a library of the same .app. Medium; high when the library's "
     "signature is invalid.",
     "载入的库在临时目录或下载文件夹；一个程序一条；系统的、Apple 签名的、自己 .app 里的不算；签名对不上 high，否则 medium"),
    ("library-deleted", "medium", "info",
     "进程载入的库文件后来被删了",
     "进程载入的某个库文件已经被删掉，而且这个库不在临时目录、下载文件夹里（在那里的按 library-temp 报）。一个程序一条。系统目录里的、"
     "应用自己包里的不算。程序文件本身也没了的，只报 deleted-binary。",
     "A library a process loaded has since been deleted",
     "A loaded library's file has been deleted, and it is not in a temporary folder or Downloads (those are library-temp). One finding a program. "
     "System places and the app's own bundle do not count. When the program file itself is gone too, report only deleted-binary.",
     "载入的库已被删、且不在临时目录和下载文件夹；一个程序一条；系统的、自己包里的不算；程序也没了的只报 deleted-binary"),
    ("pile-up", "medium", "info",
     "同一个程序堆了一大堆",
     "同一个父进程下面，同一个程序的进程有 20 个或更多。父进程是 1 号（launchd）的不算；.app 里的程序（应用的辅助进程）不算；不同的程序不合起来数。",
     "Many copies of one program have piled up",
     "20 or more processes of the same program under the same parent. A parent of 1 (launchd) does not count; programs inside an .app (an app's "
     "helpers) do not count; different programs are not added together.",
     "同一父进程（不是 1）下同一个程序 ≥ 20 个；.app 里的不算"),
    ("orphan", "low", "info",
     "启动它的程序早退出了，它还留在后台",
     "父进程是 1、不在 launchd 的任务列表里、并且已经跑了满 6 小时（整 6 小时也算）的进程。不算的：/System、/usr/libexec、/usr/sbin、/sbin 下的系统程序；"
     ".app、.xpc、.appex 里面的程序；本来就该脱离终端自己跑的 gpg-agent、ssh-agent、dirmngr、keybase、tmux、screen、mosh-server、Xquartz。"
     "所有孤儿合起来只报一条。",
     "A background process left behind by a program that has exited",
     "A process whose parent is 1, that is not among launchd's jobs, and that has run for 6 hours or more (exactly 6 hours counts). Not counted: "
     "system programs under /System, /usr/libexec, /usr/sbin, /sbin; programs inside an .app, .xpc or .appex; daemons that detach on purpose "
     "(gpg-agent, ssh-agent, dirmngr, keybase, tmux, screen, mosh-server, Xquartz). All orphans together are one finding.",
     "父进程 1、不在 launchd 任务里、跑满 6 小时；系统程序、.app/.xpc/.appex 里的、gpg-agent ssh-agent dirmngr keybase tmux screen mosh-server Xquartz 不算；合成一条"),
    ("listening", "low", "info",
     "程序在别的机器连得到的地址上开着端口",
     "程序监听在别的机器够得着的地址上：0.0.0.0、::、局域网地址。只听回环（127.x、::1）的不报；/System、/usr/libexec、/usr/sbin 下的系统程序不报。一个程序一条。",
     "A program listens where other machines can reach it",
     "The program listens on an address other machines can reach: 0.0.0.0, ::, a LAN address. Loopback only (127.x, ::1) is not reported; system "
     "programs under /System, /usr/libexec, /usr/sbin are not reported. One finding a program.",
     "监听在非回环地址（0.0.0.0、::、局域网）；系统程序不报；一个程序一条"),
    ("argv-secret", "medium", "info",
     "命令行里直接写着密码或令牌",
     "算的：`--password`、`--passwd`、`--token`、`--auth-token`、`--access-token`、`--api-key`、`--apikey`、`--api-token`、`--secret`、`--client-secret`、"
     "`--secret-key`、`--private-key` 后面跟着值（空格隔开或用等号）；mysql、mariadb 的 `-p` 后面紧贴着密码；curl 的 `-u 用户:密码`；网址里的 `用户:密码@`；"
     "长得像令牌的参数（sk- 开头、够长并且带数字的，AKIA 开头的 AWS 密钥，GitHub、GitLab、Slack 的令牌）。不算的：值是文件路径、@文件、$变量、另一个选项，"
     "或者根本没给值。一个程序一条。",
     "A password or a token is written on a command line",
     "Counted: a value right after (or after the equals sign of) --password, --passwd, --token, --auth-token, --access-token, --api-key, --apikey, "
     "--api-token, --secret, --client-secret, --secret-key, --private-key; mysql's or mariadb's -p with the password attached; curl's -u user:password; "
     "user:password@ inside a URL; an argument shaped like a token (sk- followed by 20 or more characters with a digit among them, an AWS key "
     "starting with AKIA, GitHub, GitLab and Slack tokens). Not counted: a value that is a path, @file, $VARIABLE, another option, or no value at "
     "all. One finding a program.",
     "--password --token --api-key --secret 这类选项后面直接是值；mysql -p密码；curl -u 用户:密码；网址里 用户:密码@；像令牌的值。值是路径、@文件、$变量、没有值的不算；一个程序一条"),
    ("partial", "low", "info",
     "有的项这次没查成", "launchd 的任务列表这一次没读到：不查孤儿（即使看着像也不报 orphan），报一条 partial。",
     "Something could not be checked this time",
     "launchd's list of jobs could not be read this time: orphans are not judged (no orphan finding even when one looks like it) and one partial finding is reported.",
     "launchd 任务列表没读到：不报 orphan，报一条 partial"),
]

TABLES = {"posture": POSTURE, "process": PROCESS}
SEVERITY_EN = {"medium 或 high": "medium or high"}

INTRO = {
    ("posture", "zh"): "请检查一台 Mac 的基本安全设置。材料是若干条系统命令的原始输出，外加三项另外读到的数据：距上次开机多久、多少个系统更新还没装、"
                       "XProtect 特征库最近一次更新的时间。把需要提醒用户的设置挑出来。",
    ("posture", "en"): "Check the basic security settings of one Mac. You get the raw output of several system commands and three more facts read "
                       "elsewhere: how long since it started, how many system updates are waiting, and when XProtect's definitions were last "
                       "updated. Pick out the settings the user should be told about.",
    ("posture", "terse"): "任务：看一台 Mac 的安全设置（命令输出 + 开机时长、待装更新数、XProtect 更新时间），列出该报的。",
    ("process", "zh"): "请检查一台 Mac 当前的进程列表，把需要提醒用户的情况挑出来：早该结束却还在跑的、启动时被动了手脚的、把东西暴露给别的机器的。",
    ("process", "en"): "Check the list of processes running on one Mac right now and pick out what the user should be told about: processes that "
                       "should no longer be running, processes that were tampered with when they started, processes that expose something to other machines.",
    ("process", "terse"): "任务：看一台 Mac 此刻的进程表，列出该报的。",
}
SCOPE = {
    ("posture", "zh"): "只报不好的状态，正常的不用说。同一种情况最多一条。verdict 一律写 info。",
    ("posture", "en"): "Report only what is wrong; say nothing of what is fine. At most one finding of each kind. The verdict is always info.",
    ("posture", "terse"): "只报坏的；一种一条；verdict 都是 info。",
    ("process", "zh"): "只管当前登录的这个用户自己名下的进程。root 和 `_` 开头的系统账户的进程，看着再可疑也不报。",
    ("process", "en"): "Only the processes of the user who is logged in count. Processes of root and of the system accounts whose names start "
                       "with `_` are never reported, whatever they look like.",
    ("process", "terse"): "只看登录用户自己的进程；root、`_` 开头账户的不报。",
}
TARGET = {
    ("posture", "zh"): "这一条说的是哪项设置，一个短词", ("posture", "en"): "a short word for the setting this is about",
    ("process", "zh"): "有关进程的进程号（涉及好几个进程时写其中一个）", ("process", "en"): "the PID of a process it is about (any one of them when there are several)",
}
# what goes into `target` for a setting; the kind is what is scored, this only has to be a sensible short word
SETTING = {
    "filevault": ("FileVault", "FileVault"), "firewall": ("防火墙", "firewall"), "stealth": ("隐身模式", "stealth mode"), "sip": ("SIP", "SIP"),
    "gatekeeper": ("Gatekeeper", "Gatekeeper"), "screen-lock": ("锁屏", "screen lock"), "screen-lock-delay": ("锁屏延迟", "screen lock delay"),
    "autoupdate": ("自动更新", "automatic updates"), "pending-updates": ("系统更新", "system updates"), "remote-login": ("远程登录", "Remote Login"),
    "screen-sharing": ("屏幕共享", "Screen Sharing"), "file-sharing": ("文件共享", "File Sharing"), "internet-sharing": ("互联网共享", "Internet Sharing"),
    "airdrop-everyone": ("隔空投送", "AirDrop"), "auto-login": ("自动登录", "automatic login"), "guest": ("客人用户", "guest user"),
    "trusted-roots": ("根证书", "root certificates"), "xprotect-stale": ("XProtect", "XProtect"), "partial": ("没查成的项", "unchecked items"),
}
SERVICE_NOTE = {
    "zh": "关于 `launchctl print-disabled system`：新系统写 `=> enabled` 是开着、`=> disabled` 是停用；老系统写 `=> false` 是开着（意思是「没有被停用」）、"
          "`=> true` 是停用。列表里除了上面点到名的四个服务，别的一概不管。",
    "en": "About `launchctl print-disabled system`: newer systems write `=> enabled` for on and `=> disabled` for off; older ones write `=> false` "
          "for on (\"not disabled\") and `=> true` for off. Apart from the four services named above, nothing in that list matters.",
    "terse": "launchctl 的写法：`=> enabled` 或旧系统的 `=> false` 是开着；`=> disabled` / `=> true` 是停用。别的服务不看。",
}
OUTPUT = {
    "zh": "怎么回答：只输出一个 JSON 对象，形如 {{\"findings\": [{{\"target\": …, \"kind\": …, \"severity\": …, \"verdict\": …}}]}}。\n"
          "- target：{target}\n- kind：下面列出的种类之一，别的不要写\n- severity：low、medium、high，照每一种标的写\n"
          "- verdict：info 是只告诉用户；confirm 是建议处理、动手前要用户确认；safe 是可以直接清掉\n"
          "什么都不该报时 findings 是空数组。一个情况一条，不重复。",
    "en": "How to answer: one JSON object and nothing else, of the form {{\"findings\": [{{\"target\": …, \"kind\": …, \"severity\": …, \"verdict\": …}}]}}.\n"
          "- target: {target}\n- kind: one of the kinds listed below, nothing else\n- severity: low, medium or high, as given for each kind\n"
          "- verdict: info (only tell the user), confirm (suggest dealing with it; the user confirms before anything is done), safe (can be removed "
          "without asking)\nWhen there is nothing to report, findings is an empty array. One finding for one thing, no repeats.",
    "terse": "输出 JSON：{{\"findings\": [{{\"target\", \"kind\", \"severity\", \"verdict\"}}]}}；target = {target}；没有该报的给空数组。",
}

TRAIN = ["bench", "zh-list", "en-list", "zh-table", "en-user"]
UNSEEN = "zh-terse"


def _rows(task: str, lang: str) -> list:
    """(kind, severity, verdict, what, when) in one language."""
    out = []
    for kind, sev, verdict, zh_what, zh_when, en_what, en_when, terse in TABLES[task]:
        if lang == "en":
            out.append((kind, SEVERITY_EN.get(sev, sev), verdict, en_what, en_when))
        elif lang == "terse":
            out.append((kind, sev, verdict, "", terse))
        else:
            out.append((kind, sev, verdict, zh_what, zh_when))
    return out


def _level(task: str, sev: str, verdict: str) -> str:
    return sev if task == "posture" else f"{sev}, {verdict}"


def messages(task: str, wording: str, facts: str, bench_system: str) -> list:
    """The request for one question. bench_system: luoke-bench's own system prompt for this task (the `rules` way)."""
    if wording == "bench":
        return [{"role": "system", "content": bench_system}, {"role": "user", "content": facts}]
    lang = {"zh-list": "zh", "zh-table": "zh", "en-list": "en", "en-user": "en", "zh-terse": "terse"}[wording]
    words = "en" if lang == "en" else "zh"
    rows = _rows(task, lang)
    out = OUTPUT[lang].format(target=TARGET[(task, words)])
    scope = SCOPE[(task, lang)] + ("\n" + SERVICE_NOTE[lang] if task == "posture" else "")
    if wording == "zh-list":
        body = "\n".join(f"- {k}（{_level(task, s, v)}）：{what}。{when}" for k, s, v, what, when in rows)
        text = f"{INTRO[(task, lang)]}\n\n{out}\n\n{scope}\n\n各个种类和它什么时候算：\n{body}"
    elif wording == "en-list":
        # the most severe first: the order of the list is not something to lean on
        order = sorted(rows, key=lambda r: -["low", "medium", "medium or high", "high"].index(r[1]))
        body = "\n".join(f"- {k} ({_level(task, s, v)}): {what}. {when}" for k, s, v, what, when in order)
        text = f"{INTRO[(task, lang)]}\n\n{scope}\n\nThe kinds and when each one counts:\n{body}\n\n{out}"
    elif wording == "zh-table":
        head = "| kind | 是什么 | severity" + (" | verdict" if task == "process" else "") + " | 什么时候报 |\n|---|---|---|" + ("---|" if task == "process" else "") + "---|\n"
        body = "\n".join(f"| {k} | {what} | {s} |" + (f" {v} |" if task == "process" else "") + f" {when} |" for k, s, v, what, when in rows)
        text = f"{INTRO[(task, lang)]}\n\n{head}{body}\n\n{scope}\n\n{out}"
    elif wording == "en-user":
        body = "\n".join(f"{k} [{_level(task, s, v)}] {what}: {when}" for k, s, v, what, when in rows)
        system = f"{INTRO[(task, lang)]}\n\n{out}\n\nThe criteria come with the data. Apply them as written; add none of your own."
        return [{"role": "system", "content": system},
                {"role": "user", "content": f"Criteria\n========\n{scope}\n\n{body}\n\nData\n====\n{facts}"}]
    elif wording == "zh-terse":
        body = "\n".join(f"{k}｜{_level(task, s, v)}｜{when}" for k, s, v, _, when in rows)
        text = f"{INTRO[(task, lang)]}\n{out}\n{scope}\n\n种类｜级别｜标准\n{body}"
    else:
        raise ValueError(f"no wording called {wording!r}")
    return [{"role": "system", "content": text}, {"role": "user", "content": facts}]
