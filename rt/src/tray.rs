//! `serve --tray` 的菜单栏图标和下拉菜单（只读）。
//!
//! 画在看护进程里（`src/supervise.rs`），不碰 MLX。要显示的数从子进程的 `GET /v1/metrics` 来：菜单开着时每秒问一次，
//! 关着时每 5 秒一次；密钥每次从 `B/settings.json` 读。分三层：
//!
//! - [`view`]：一份 `/v1/metrics` 的答复变成要显示的几行字。不碰界面，单元测试量的是这一层；
//! - [`poll`]：问引擎、把结果放进共享的 [`State`]；
//! - [`ui`]：AppKit 的那一层，每秒照 [`view`] 的结果改菜单。没有图形会话（比如经 ssh 起的）时不起这一层，只做看护。
//!
//! 环境变量 [`STATE_FILE`] 给了一个路径时，每问完一次就把要显示的内容写成 JSON 放到那里（调试、测试用，没有图形会话时也写），
//! 看护进程自己结束时拿掉（[`StateFile`]）。
use std::collections::HashMap;
use std::fs;
use std::io::{ErrorKind, Read, Write};
use std::net::{TcpListener, TcpStream, ToSocketAddrs};
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU16, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};

use crate::fetch;

/// 给了路径就把要显示的内容写到那里
pub const STATE_FILE: &str = "LUOKE_ENGINE_TRAY_STATE";

/// 用这个环境变量定菜单用哪种文字：`zh` 或 `en`。没给就看系统的首选语言
pub const LANG_ENV: &str = "LUOKE_ENGINE_LANG";

/// 菜单上的字用哪种文字
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Lang {
    Zh,
    En,
}

static ENGLISH: AtomicBool = AtomicBool::new(false);

#[cfg(test)]
thread_local! {
    /// 测试里只改自己这个线程的，不碰别的测试
    static LANG_HERE: std::cell::Cell<Option<Lang>> = const { std::cell::Cell::new(None) };
}

/// 定下来用哪种文字。看护进程起来时定一次。
pub fn set_lang(lang: Lang) {
    ENGLISH.store(lang == Lang::En, Ordering::SeqCst);
}

/// 测试里：这个线程用哪种文字
#[cfg(test)]
pub fn speak_here(lang: Lang) {
    LANG_HERE.with(|here| here.set(Some(lang)));
}

fn lang() -> Lang {
    #[cfg(test)]
    if let Some(lang) = LANG_HERE.with(std::cell::Cell::get) {
        return lang;
    }
    if ENGLISH.load(Ordering::SeqCst) {
        Lang::En
    } else {
        Lang::Zh
    }
}

fn english() -> bool {
    lang() == Lang::En
}

/// 两种文字里挑现在用的那一种
pub fn l<'a>(zh: &'a str, en: &'a str) -> &'a str {
    if english() {
        en
    } else {
        zh
    }
}

/// 一个语言的写法是哪一种：`zh…` 是中文，`en…` 是英文，别的不认识
fn known(tag: &str) -> Option<Lang> {
    let tag = tag.trim().to_ascii_lowercase();
    if tag.starts_with("zh") {
        Some(Lang::Zh)
    } else if tag.starts_with("en") {
        Some(Lang::En)
    } else {
        None
    }
}

/// 菜单里选的语言记在 `B` 下面的这个文件里（`{"language": "zh" | "en" | "system"}`）。不放进 `settings.json`：那个文件归主控写
pub const PREFS: &str = "tray.json";

/// 菜单里选的：跟着系统，或者定死一种
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Choice {
    System,
    Fixed(Lang),
}

/// 读 [`PREFS`]。没有这个文件、读不懂、写的不认识，都算跟着系统。
pub fn read_choice(base: &std::path::Path) -> Choice {
    let content = fs::read_to_string(base.join(PREFS)).ok().and_then(|text| serde_json::from_str::<Value>(&text).ok());
    let language = content.as_ref().and_then(|content| content.get("language")).and_then(Value::as_str);
    language.and_then(known).map_or(Choice::System, Choice::Fixed)
}

/// 改 [`PREFS`]：读出来（没有、读不懂就当空的），让 `change` 改，先写临时文件再换上去。别的键留着。
fn update_prefs(base: &Path, change: impl FnOnce(&mut Value)) -> std::io::Result<()> {
    let path = base.join(PREFS);
    let old = fs::read_to_string(&path).ok().and_then(|text| serde_json::from_str::<Value>(&text).ok());
    let mut content = old.filter(Value::is_object).unwrap_or_else(|| json!({}));
    change(&mut content);
    let partial = base.join(format!("{PREFS}.{}.partial", std::process::id()));
    fs::write(&partial, content.to_string())?;
    fs::rename(&partial, &path)
}

/// 把选的语言记进 [`PREFS`]。
pub fn write_choice(base: &Path, choice: Choice) -> std::io::Result<()> {
    update_prefs(base, |content| {
        content["language"] = json!(match choice {
            Choice::System => "system",
            Choice::Fixed(Lang::Zh) => "zh",
            Choice::Fixed(Lang::En) => "en",
        });
    })
}

/// [`PREFS`] 里记着的模型：在菜单里加载过、还没在菜单里卸载的，下次起来时自己加载。
pub fn remembered(base: &Path) -> Vec<String> {
    let content = fs::read_to_string(base.join(PREFS)).ok().and_then(|text| serde_json::from_str::<Value>(&text).ok());
    let models = content.as_ref().and_then(|content| content.get("models")).and_then(Value::as_array);
    models.into_iter().flatten().filter_map(Value::as_str).map(str::to_string).collect()
}

/// 在菜单里加载了（`loaded`）或者卸载了一个模型：记进 [`PREFS`] 的 `models`，或者从里面拿掉。
pub fn remember(base: &Path, id: &str, loaded: bool) -> std::io::Result<()> {
    let mut models: Vec<String> = remembered(base).into_iter().filter(|model| model != id).collect();
    if loaded {
        models.push(id.to_string());
    }
    update_prefs(base, |content| content["models"] = json!(models))
}

/// 对一个模型正在做的事，或者上一次没做成
#[derive(Clone, Debug, PartialEq)]
pub enum Doing {
    Loading,
    Unloading,
    /// 没做成，引擎说的原因
    Failed(String),
}

/// 各个模型正在做的事：菜单和发请求的线程都看
pub type Pending = Mutex<HashMap<String, Doing>>;

/// 点「模型」那一层的一行会怎样
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Act {
    Nothing,
    Load,
    Unload,
}

/// 「模型」那一层的一行
#[derive(Clone, Debug, PartialEq)]
pub struct ModelRow {
    /// 空的是不对应哪个模型的行
    pub id: String,
    pub line: String,
    pub loaded: bool,
    pub act: Act,
}

/// 模型目录下带 `config.json` 的目录，按名字排（引擎认模型用的是同一条规矩）。
pub fn available(dir: &Path) -> Vec<String> {
    let entries = fs::read_dir(dir).into_iter().flatten().flatten();
    let mut ids: Vec<String> = entries
        .filter(|entry| entry.path().join("config.json").is_file())
        .filter_map(|entry| entry.file_name().into_string().ok())
        .collect();
    ids.sort();
    ids
}

/// 「模型」那一层画哪几行：加载着的在前（照 [`View::models`]），然后是模型目录里还没加载的。`up` 是引擎现在答不答。
pub fn model_rows(view: &View, up: bool, available: &[String], pending: &HashMap<String, Doing>) -> Vec<ModelRow> {
    let g = gap();
    let mut rows: Vec<ModelRow> = Vec::new();
    for (id, line) in view.model_ids.iter().zip(&view.models).filter(|(id, _)| !id.is_empty()) {
        let (line, act) = match pending.get(id) {
            Some(Doing::Unloading) => (format!("{line}{g}{}", l("卸载中…", "unloading…")), Act::Nothing),
            Some(Doing::Failed(why)) => (format!("{line}{g}{}{why}", l("卸载失败：", "unload failed: ")), Act::Unload),
            _ => (line.clone(), Act::Unload),
        };
        rows.push(ModelRow { id: id.clone(), line, loaded: true, act });
    }
    for id in available.iter().filter(|id| !view.model_ids.contains(id)) {
        let ready = if up { Act::Load } else { Act::Nothing };
        let (line, act) = match pending.get(id) {
            Some(Doing::Loading) => (format!("{id}{g}{}", l("加载中…", "loading…")), Act::Nothing),
            Some(Doing::Failed(why)) => (format!("{id}{g}{}{why}", l("加载失败：", "load failed: ")), ready),
            _ => (format!("{id}{g}{}", l("未加载", "not loaded")), ready),
        };
        rows.push(ModelRow { id: id.clone(), line, loaded: false, act });
    }
    if rows.is_empty() {
        let line = l("模型目录里没有模型", "No models in the model folder").to_string();
        rows.push(ModelRow { id: String::new(), line, loaded: false, act: Act::Nothing });
    }
    rows
}

/// 起来时用哪种文字：[`LANG_ENV`] 给了认识的就照它，不然照菜单里选过的，没选过（或者选的是跟着系统）看系统的首选语言。
pub fn resolve(env: Option<&str>, choice: Choice, preferred: &[String]) -> Lang {
    match (env.and_then(known), choice) {
        (Some(lang), _) | (None, Choice::Fixed(lang)) => lang,
        (None, Choice::System) => pick(None, preferred),
    }
}

/// 该用哪种文字：[`LANG_ENV`] 给了 `zh`、`en`（或者以它们开头的，像 `zh-Hans`、`en_US`）就照它；
/// 没给、给的不认识，看系统首选语言的第一个：中文用中文，别的都用英文；首选语言也拿不到时用中文。
pub fn pick(env: Option<&str>, preferred: &[String]) -> Lang {
    env.and_then(known).unwrap_or_else(|| match preferred.first() {
        Some(first) => known(first).filter(|&lang| lang == Lang::Zh).unwrap_or(Lang::En),
        None => Lang::Zh,
    })
}

/// 系统首选的语言，按用户排的先后（`zh-Hans-CN`、`en-US` 这样的写法）
pub fn system_languages() -> Vec<String> {
    let languages = objc2_foundation::NSLocale::preferredLanguages();
    (0..languages.count()).map(|index| languages.objectAtIndex(index).to_string()).collect()
}

/// 图标旁（画不了图标时）和菜单里的名字
fn name() -> &'static str {
    l("螺壳", "Luoke")
}

/// 菜单开着没有：开着时问得勤
pub static MENU_OPEN: AtomicBool = AtomicBool::new(false);
/// 设置窗口里按了「重启引擎」：看护的那个线程让子进程停下，照 [`PREFS`] 里现在记的参数再起一个
pub static RESTART: AtomicBool = AtomicBool::new(false);
/// 子进程换了一个：[`poll`] 从「还在起」重新算
static FRESH: AtomicBool = AtomicBool::new(false);
/// 现在这个子进程起来时用的那份参数；[`PREFS`] 里记的和它不一样，就是改了还没重启
static APPLIED: Mutex<Option<Engine>> = Mutex::new(None);

const OPEN_EVERY: Duration = Duration::from_secs(1);
const CLOSED_EVERY: Duration = Duration::from_secs(5);
const SLICE: Duration = Duration::from_millis(200);
const CONNECT: Duration = Duration::from_millis(500);
const ANSWER: Duration = Duration::from_secs(2);
/// 连着多久没应答，就不再留着上一次的样子
const SILENT: Duration = Duration::from_secs(10);
/// 「近 5 分钟」的那几行看多久以内的请求
const RECENT_S: u64 = 300;
/// 少于这么多条不给 p95
const ENOUGH: usize = 20;
const SHOWN_REQUESTS: usize = 10;
const GIB: f64 = (1u64 << 30) as f64;

/// 引擎在哪儿：密钥所在的目录、地址和端口。
pub struct Target {
    pub base: PathBuf,
    pub host: String,
    /// 重启引擎时会换
    pub port: AtomicU16,
}

impl Target {
    pub fn new(base: PathBuf, host: String, port: u16) -> Self {
        Self { base, host, port: AtomicU16::new(port) }
    }

    pub fn port(&self) -> u16 {
        self.port.load(Ordering::SeqCst)
    }

    pub fn address(&self) -> String {
        format!("{}:{}", self.host, self.port())
    }
}

/// 设置窗口里改的引擎参数：记在 [`PREFS`] 的 `engine` 下面，没记的那一项照引擎自己的默认。重启引擎后才用上。
/// 在窗口里改的先只留在窗口里，按了「重启引擎」才记下（[`save_engine`]）；没按就换页、关窗口的不算数。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Engine {
    pub port: Option<u16>,
    /// 同时处理几条请求（`--max-concurrent-requests`）
    pub lanes: Option<u64>,
    /// Qwen4 的专家留几 GB 在内存里、其余映射着用；0 是全部常驻，没记过照这台机器的内存定（`src/experts.rs`）
    pub experts_gb: Option<u64>,
    /// 前缀缓存（`--prefix-cache-mb`）
    pub prefix_mb: Option<u64>,
    /// 前缀缓存落盘（`--prefix-disk-mb`），0 是不落盘
    pub disk_mb: Option<u64>,
    /// 最大上下文（`--max-context-tokens`）
    pub context: Option<u64>,
    /// 接受不接受图片；不接受时带 `--no-images`
    pub images: Option<bool>,
}

pub const PORT: &str = "port";
pub const LANES: &str = "max_concurrent_requests";
pub const EXPERTS_GB: &str = crate::experts::KEY;
pub const PREFIX_MB: &str = "prefix_cache_mb";
pub const DISK_MB: &str = "prefix_disk_mb";
pub const CONTEXT: &str = "max_context_tokens";
pub const IMAGES: &str = "images";

impl Engine {
    /// 接在 `serve` 的参数后面的那几个（后给的算数）。`base` 是 `B`：专家的文件在它下面。
    pub fn flags(&self, base: &Path) -> Vec<String> {
        let mut flags = Vec::new();
        let mut give = |flag: &str, value: Option<u64>| {
            if let Some(value) = value {
                flags.extend([flag.to_string(), value.to_string()]);
            }
        };
        give("--port", self.port.map(u64::from));
        give("--max-concurrent-requests", self.lanes);
        give("--prefix-cache-mb", self.prefix_mb);
        give("--prefix-disk-mb", self.disk_mb);
        give("--max-context-tokens", self.context);
        if self.images == Some(false) {
            flags.push("--no-images".to_string());
        }
        flags.extend(crate::experts::recorded(self.experts_gb, base));
        flags
    }
}

pub fn read_engine(base: &Path) -> Engine {
    let content = fs::read_to_string(base.join(PREFS)).ok().and_then(|text| serde_json::from_str::<Value>(&text).ok());
    let kept = content.as_ref().and_then(|content| content.get("engine"));
    let number = |key: &str| kept.and_then(|kept| kept.get(key)).and_then(Value::as_u64);
    Engine {
        port: number(PORT).and_then(|port| u16::try_from(port).ok()).filter(|&port| port != 0),
        lanes: number(LANES).filter(|&lanes| lanes > 0),
        experts_gb: number(EXPERTS_GB),
        prefix_mb: number(PREFIX_MB),
        disk_mb: number(DISK_MB),
        context: number(CONTEXT).filter(|&tokens| tokens > 0),
        images: kept.and_then(|kept| kept.get(IMAGES)).and_then(Value::as_bool),
    }
}

/// 把一项引擎参数记进 [`PREFS`] 的 `engine`；`value` 没有就是拿掉（照引擎的默认）。
pub fn write_engine(base: &Path, key: &str, value: Option<Value>) -> std::io::Result<()> {
    update_prefs(base, |content| {
        if !content["engine"].is_object() {
            content["engine"] = json!({});
        }
        match (value, content["engine"].as_object_mut()) {
            (Some(value), Some(kept)) => {
                kept.insert(key.to_string(), value);
            }
            (None, Some(kept)) => {
                kept.remove(key);
            }
            (_, None) => {}
        }
    })
}

/// 把窗口里改好的那一份引擎参数整份记进 [`PREFS`] 的 `engine`：有数的记上，没有的拿掉（照引擎的默认）。
/// 接受图片只在不接受时记（没记就是接受）。
pub fn save_engine(base: &Path, engine: &Engine) -> std::io::Result<()> {
    let number = |value: Option<u64>| value.map(|value| json!(value));
    let kept = [
        (PORT, number(engine.port.map(u64::from))),
        (LANES, number(engine.lanes)),
        (EXPERTS_GB, number(engine.experts_gb)),
        (PREFIX_MB, number(engine.prefix_mb)),
        (DISK_MB, number(engine.disk_mb)),
        (CONTEXT, number(engine.context)),
        (IMAGES, engine.images.filter(|&on| !on).map(Value::Bool)),
    ];
    kept.into_iter().try_for_each(|(key, value)| write_engine(base, key, value))
}

/// `host` 上的这个端口现在空不空着。
pub fn free(host: &str, port: u16) -> bool {
    TcpListener::bind((host, port)).is_ok()
}

/// 起子进程要用的那份：[`PREFS`] 里记的；记的端口被占着就不用它（照命令行给的），免得引擎起不来、托盘跟着退出。
pub fn usable(base: &Path, host: &str) -> Engine {
    let mut engine = read_engine(base);
    if let Some(port) = engine.port.filter(|&port| !free(host, port)) {
        eprintln!("luoke-engine: tray.json 里记的端口 {port} 被占着，这次不用它");
        engine.port = None;
    }
    engine
}

/// 记下子进程是照哪份参数起的。`restarted`：换了一个子进程，[`poll`] 从头算。
pub fn started(engine: Engine, restarted: bool) {
    *APPLIED.lock().unwrap() = Some(engine);
    if restarted {
        FRESH.store(true, Ordering::SeqCst);
    }
}

/// `engine`（[`PREFS`] 里记的，或者窗口里改了还没记的那一份）和现在这个子进程用的不一样：要重启引擎才用得上。
pub fn unapplied(engine: &Engine) -> bool {
    APPLIED.lock().unwrap().as_ref().is_some_and(|applied| applied != engine)
}

/// 「诊断」页的曲线画最近多少秒
pub const CHART_S: u64 = 120;

/// 「诊断」页的数
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Pulse {
    /// 上一整秒出了多少 token
    pub rate: u64,
    /// 最近 [`CHART_S`] 秒每秒出了多少 token，旧的在前
    pub series: Vec<f64>,
    /// 起来以后做完的请求、其中没成的
    pub requests: u64,
    pub failed: u64,
    /// 近 5 分钟到第一个 token 的用时的中位数（毫秒）；没有请求是 None
    pub first_ms: Option<f64>,
}

pub fn pulse(state: &State) -> Pulse {
    let Some(metrics) = answered(state) else {
        return Pulse { series: vec![0.0; CHART_S as usize], ..Pulse::default() };
    };
    let now = number(metrics, "now") as u64;
    let list = |key: &str| metrics.get(key).and_then(Value::as_array).cloned().unwrap_or_default();
    let mut series = vec![0.0; CHART_S as usize];
    for sample in list("samples") {
        let (second, tokens) = (sample.get(0).and_then(Value::as_u64), sample.get(1).and_then(Value::as_f64));
        // 现在这一秒还没过完，不画；画到上一整秒
        let back = second.and_then(|second| now.checked_sub(second)).filter(|back| (1..=CHART_S).contains(back));
        if let (Some(back), Some(tokens)) = (back, tokens) {
            series[(CHART_S - back) as usize] = tokens;
        }
    }
    let since = now.saturating_sub(RECENT_S);
    let first: Vec<f64> = list("requests")
        .iter()
        .filter(|request| number(request, "at") as u64 >= since)
        .filter_map(|request| request.get("first_ms").and_then(Value::as_f64))
        .collect();
    let none = json!({});
    let totals = metrics.get("totals").unwrap_or(&none);
    Pulse {
        // 没应答时留着的是旧数：不当成现在的速度
        rate: if matches!(state, State::Up(_)) { rate(metrics) } else { 0 },
        series,
        requests: number(totals, "requests") as u64,
        failed: number(totals, "failed") as u64,
        first_ms: median(&first),
    }
}

/// 日志在哪儿（从 `.app` 起来时标准输出、标准错误写到这里；别的起法没有这个文件）
pub fn log_path(base: &Path) -> PathBuf {
    base.join("logs/engine.log")
}

/// 一个文件最后的 `lines` 行（只读最后 64 KiB）
pub fn tail(path: &Path, lines: usize) -> String {
    use std::io::{Seek, SeekFrom};
    const MOST: u64 = 64 << 10;
    let Ok(mut file) = fs::File::open(path) else { return String::new() };
    let size = file.metadata().map(|meta| meta.len()).unwrap_or(0);
    let mut bytes = Vec::new();
    if file.seek(SeekFrom::Start(size.saturating_sub(MOST))).is_err() || file.read_to_end(&mut bytes).is_err() {
        return String::new();
    }
    let text = String::from_utf8_lossy(&bytes);
    let all: Vec<&str> = text.lines().collect();
    all[all.len().saturating_sub(lines)..].join("\n")
}

/// 日志里的路径带着家目录，里面有用户名：换成 `~`。诊断信息是给人贴到 issue 里的。
pub fn without_home(text: &str, home: &Path) -> String {
    match home.to_str().map(|home| home.trim_end_matches('/')) {
        Some(home) if !home.is_empty() => text.replace(home, "~"),
        _ => text.to_string(),
    }
}

/// 「复制诊断信息」放到剪贴板上的那段字：状态、内存、模型、详情、改过的引擎参数、日志的最后几行。没有密钥，也没有请求和答复的文字。
pub fn report(shown: &View, engine: &Engine, log: &str) -> String {
    let mut lines = vec![format!("{} {}", l("螺壳引擎", "Luoke Engine"), env!("CARGO_PKG_VERSION"))];
    lines.push(shown.status.clone());
    if !shown.memory.is_empty() {
        lines.push(shown.memory.clone());
    }
    lines.extend(shown.models.iter().cloned());
    lines.extend(shown.details.iter().cloned());
    // `B` 的路径里有用户名，不写进去
    let flags = engine.flags(Path::new("B"));
    if !flags.is_empty() {
        lines.push(format!("tray.json: {}", flags.join(" ")));
    }
    if !log.is_empty() {
        lines.extend([String::new(), "engine.log:".to_string(), log.to_string()]);
    }
    lines.join("\n")
}

/// 引擎现在用了多少内存、上限多少（字节）；没答过是 0，没设上限是 None。
pub fn memory_now(state: &State) -> (u64, Option<u64>) {
    let memory = answered(state).and_then(|metrics| metrics.get("memory"));
    let number = |key: &str| memory.and_then(|memory| memory.get(key)).and_then(Value::as_u64);
    (number("active_bytes").unwrap_or(0), number("ceiling_bytes").filter(|&bytes| bytes > 0))
}

/// 为什么拿不到数
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Why {
    /// 连不上
    Unreachable,
    /// `settings.json` 读不了，或者里面没有密钥
    NoKey,
    /// 连上了，引擎答 401：`settings.json` 里现在的密钥不是它启动时读到的那个
    Refused,
    /// 连上了，答的不是 200（带状态码），或者不是 HTTP、不是 JSON
    Odd(Option<u16>),
    /// 连得上，但已经这么多秒没在 [`ANSWER`] 以内答完过
    Silent(u64),
}

impl Why {
    fn status(self) -> String {
        match self {
            Why::Unreachable => l("✕ 连不上引擎", "✕ Cannot reach the engine").into(),
            Why::NoKey => l("✕ 读不到 settings.json 里的密钥", "✕ Cannot read the key in settings.json").into(),
            Why::Refused => {
                l("✕ 引擎无法识别 settings.json 里的密钥", "✕ The engine does not accept the key in settings.json")
                    .into()
            }
            Why::Odd(Some(code)) if english() => format!("✕ Unexpected answer from the engine (HTTP {code})"),
            Why::Odd(Some(code)) => format!("✕ 引擎答复异常（HTTP {code}）"),
            Why::Odd(None) => l("✕ 引擎答复异常", "✕ Unexpected answer from the engine").into(),
            Why::Silent(seconds) if english() => format!("◐ No answer from the engine for {}", lasted(seconds)),
            Why::Silent(seconds) => format!("◐ 引擎 {}没有应答", lasted(seconds)),
        }
    }
}

/// 引擎现在的样子
#[derive(Clone, Debug, PartialEq)]
pub enum State {
    /// 还没答过
    Starting,
    /// 现在拿不到数，为什么
    Down(Why),
    /// 最近一次 `/v1/metrics` 的答复
    Up(Value),
    /// 答过，现在连得上但已经 `seconds` 秒没应答：`last` 是最后一次的答复，照旧画着，标明是哪一刻的
    Stale { seconds: u64, last: Value },
}

/// 要显示的字
#[derive(Clone, Debug, Default, PartialEq)]
pub struct View {
    /// 菜单栏上图标旁边的字
    pub title: String,
    pub status: String,
    pub memory: String,
    pub models: Vec<String>,
    /// `models` 里每一行是哪个模型；空的是不对应哪个模型的行
    pub model_ids: Vec<String>,
    pub requests: Vec<String>,
    /// `requests` 里每一行是哪条请求（引擎给的号，从开始到做完不变）；0 是不对应哪条请求的行
    pub request_ids: Vec<u64>,
    pub details: Vec<String>,
    /// 空：这些是刚拿到的数。不空：引擎没应答，上面是这一刻（本地「时:分:秒」）的数，不是现在的
    pub snapshot: String,
}

impl View {
    fn json(&self) -> Value {
        json!({
            "title": self.title, "status": self.status, "memory": self.memory,
            "models": self.models, "requests": self.requests, "request_ids": self.request_ids,
            "details": self.details, "snapshot": self.snapshot,
        })
    }
}

fn number(value: &Value, key: &str) -> f64 {
    value.get(key).and_then(Value::as_f64).unwrap_or(0.0)
}

/// 毫秒数写成「650 ms」「1.25 s」
pub fn span(ms: f64) -> String {
    if ms < 1000.0 {
        format!("{ms:.0} ms")
    } else {
        format!("{:.2} s", ms / 1000.0)
    }
}

/// 秒数写成「42 秒」「3 分 5 秒」「2 小时 4 分」（英文是「42 s」「3 min 5 s」「2 h 4 min」）
pub fn lasted(seconds: u64) -> String {
    if english() {
        return match seconds {
            0..=59 => format!("{seconds} s"),
            60..=3599 => format!("{} min {} s", seconds / 60, seconds % 60),
            _ => format!("{} h {} min", seconds / 3600, seconds % 3600 / 60),
        };
    }
    match seconds {
        0..=59 => format!("{seconds} 秒"),
        60..=3599 => format!("{} 分 {} 秒", seconds / 60, seconds % 60),
        _ => format!("{} 小时 {} 分", seconds / 3600, seconds % 3600 / 60),
    }
}

/// 一组数的第 `q` 分位（0 到 1）；没有数是 `None`。
pub fn quantile(values: &[f64], q: f64) -> Option<f64> {
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let last = sorted.len().checked_sub(1)?;
    Some(sorted[(last as f64 * q).round() as usize])
}

/// 一组数的中位数：个数是偶数时取中间两个的平均；没有数是 `None`。
pub fn median(values: &[f64]) -> Option<f64> {
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let last = sorted.len().checked_sub(1)?;
    Some((sorted[last / 2] + sorted[last.div_ceil(2)]) / 2.0)
}

/// 「中位 / p95」：没有数是「—」，不到 [`ENOUGH`] 条的只写中位。
fn middle_and_tail(values: &[f64]) -> String {
    match median(values) {
        None => "—".into(),
        Some(middle) if values.len() < ENOUGH => span(middle),
        Some(middle) => format!("{} / {}", span(middle), span(quantile(values, 0.95).unwrap_or(middle))),
    }
}

fn kind(name: &str) -> &str {
    match name {
        "chat" => l("对话", "chat"),
        "decide" => l("读概率", "scoring"),
        other => other,
    }
}

fn result(name: &str) -> &str {
    match name {
        "stop" | "ok" => l("完成", "done"),
        "tool_calls" => l("完成（调工具）", "done (tool calls)"),
        "length" => l("输出截断", "truncated"),
        "cancelled" => l("已取消", "cancelled"),
        "refused" => l("已拒绝", "refused"),
        "error" => l("失败", "failed"),
        other => other,
    }
}

/// 上一整秒出了多少 token（`samples` 里那一秒的数；没有那一秒就是 0）。
fn rate(metrics: &Value) -> u64 {
    let last = number(metrics, "now") as u64;
    metrics
        .get("samples")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .find(|sample| sample.get(0).and_then(Value::as_u64) == last.checked_sub(1))
        .and_then(|sample| sample.get(1).and_then(Value::as_u64))
        .unwrap_or(0)
}

/// 一份状态变成要显示的字。`address` 是引擎听的地址，`clock` 把时刻（秒）写成本地的「时:分:秒」。
/// 引擎没有应答、下面留着上一次的数时的状态行。
fn stale_status(lasted: &str, at: &str) -> String {
    if english() {
        format!("◐ No answer for {lasted} · figures below are from {at}")
    } else {
        format!("◐ 引擎 {lasted}没有应答 · 下面是 {at} 的数")
    }
}

/// 一行后面标上数是哪一刻的
pub fn as_of(line: &str, at: &str) -> String {
    if english() {
        format!("{line} (at {at})")
    } else {
        format!("{line}（{at} 时）")
    }
}

/// 主菜单里会出现的最宽的一行（没有应答、带着时刻的状态行，数字都按最宽的算）。主菜单的宽度照它定下来：
/// 不然开着的菜单一到没有应答就变宽、一恢复就变窄，开着的子菜单跟着左右挪。
pub fn widest() -> String {
    stale_status(l("88 小时 88 分", "88 h 88 min"), "88:88:88")
}

/// 一行里两栏之间空的：中文是一个全角空格，英文是两个空格
pub fn gap() -> &'static str {
    l("　", "  ")
}

pub fn view(state: &State, address: &str, clock: &dyn Fn(u64) -> String) -> View {
    if let State::Stale { seconds, last } = state {
        // 行都照最后一次的答复留在原位，只把会让人当成现在的那几处改掉：图标旁和状态行不写速度，内存和三层的名字标上时刻
        let mut kept = view(&State::Up(last.clone()), address, clock);
        kept.snapshot = clock(number(last, "now") as u64);
        kept.title = format!("{} …", name());
        kept.status = stale_status(&lasted(*seconds), &kept.snapshot);
        kept.memory = as_of(&kept.memory, &kept.snapshot);
        return kept;
    }
    let metrics = match state {
        State::Starting => {
            return View {
                title: format!("{} …", name()),
                status: l("◐ 引擎启动中", "◐ Engine starting").into(),
                ..View::default()
            };
        }
        State::Down(why) => {
            return View {
                // 没有应答不一定是坏了（加载大模型时也这样），不打叉
                title: format!("{} {}", name(), if matches!(why, Why::Silent(_)) { "…" } else { "✕" }),
                status: why.status(),
                details: vec![format!("{}{address}", l("监听　", "Listening  "))],
                ..View::default()
            };
        }
        State::Up(metrics) => metrics,
        State::Stale { .. } => unreachable!("上面已经画过了"),
    };
    let running = number(metrics, "running") as u64;
    let rate = rate(metrics);
    let (title, status) = match (running, rate) {
        (0, _) => (name().to_string(), l("● 引擎运行中 · 无生成", "● Engine running · idle").to_string()),
        (1, 0) if english() => (name().to_string(), "● Generating  1 request".to_string()),
        (_, 0) if english() => (name().to_string(), format!("● Generating  {running} requests")),
        (_, 0) => (name().to_string(), format!("● 生成中　{running} 个请求")),
        _ => (format!("{} {rate}", name()), format!("{}{rate} token/s", l("● 生成中　", "● Generating  "))),
    };
    let none = json!({});
    let memory = metrics.get("memory").unwrap_or(&none);
    let ceiling = number(memory, "ceiling_bytes");
    let memory = format!(
        "{}{:.1} GB / {}",
        l("引擎内存　", "Engine memory  "),
        number(memory, "active_bytes") / GIB,
        if ceiling > 0.0 {
            format!("{}{:.0} GB", l("上限 ", "limit "), ceiling / GIB)
        } else {
            l("无上限", "no limit").into()
        }
    );
    let list = |key: &str| metrics.get(key).and_then(Value::as_array).cloned().unwrap_or_default();
    let mut model_ids: Vec<String> =
        list("models").iter().map(|model| model.get("id").and_then(Value::as_str).unwrap_or("?").to_string()).collect();
    let mut models: Vec<String> = list("models")
        .iter()
        .map(|model| {
            let busy = match (number(model, "running") as u64, number(model, "waiting") as u64) {
                (0, 0) => String::new(),
                (running, 0) if english() => format!("  {running} running"),
                (running, waiting) if english() => format!("  {running} running, {waiting} queued"),
                (running, 0) => format!("　{running} 运行中"),
                (running, waiting) => format!("　{running} 运行中、{waiting} 排队"),
            };
            format!(
                "{}{}{:.1} GB{busy}",
                model.get("id").and_then(Value::as_str).unwrap_or("?"),
                gap(),
                number(model, "weight_bytes") / GIB
            )
        })
        .collect();
    if models.is_empty() {
        models.push(l("没有加载模型", "No model loaded").into());
        model_ids.push(String::new());
    }
    let all = list("requests");
    let text = |request: &Value, key: &str| request.get(key).and_then(Value::as_str).unwrap_or("").to_string();
    let now = number(metrics, "now") as u64;
    let id = |request: &Value| request.get("id").and_then(Value::as_u64).unwrap_or(0);
    let mut request_ids: Vec<u64> = list("active").iter().rev().map(id).collect();
    request_ids.extend(all.iter().rev().take(SHOWN_REQUESTS).map(id));
    // 在做的排在前面（晚开始的在前），做完才有编号
    let mut requests: Vec<String> = list("active")
        .iter()
        .rev()
        .map(|request| {
            let name = text(request, "kind");
            let tokens = match (name.as_str(), number(request, "completion_tokens") as u64) {
                ("decide", _) => String::new(),
                (_, 0) => l("　还没出字", "  no output yet").to_string(),
                (_, 1) if english() => "  1 token".to_string(),
                (_, tokens) if english() => format!("  {tokens} tokens"),
                (_, tokens) => format!("　{tokens} token"),
            };
            let (at, g) = (number(request, "at") as u64, gap());
            format!(
                "{}{g}{}{g}{}{tokens}{g}{}{}",
                clock(at),
                l("进行中", "running"),
                kind(&name),
                l("已 ", "for "),
                lasted(now.saturating_sub(at))
            )
        })
        .collect();
    requests.extend(all.iter().rev().take(SHOWN_REQUESTS).map(|request| {
        let g = gap();
        format!(
            "{}{g}#{}{g}{}{g}{}{g}{}",
            clock(number(request, "at") as u64),
            number(request, "seq") as u64,
            kind(&text(request, "kind")),
            result(&text(request, "result")),
            span(number(request, "total_ms"))
        )
    }));
    if requests.is_empty() {
        requests.push(l("还没有请求", "No requests yet").into());
        request_ids.push(0);
    }
    let since = now.saturating_sub(RECENT_S);
    let recent: Vec<&Value> = all.iter().filter(|request| number(request, "at") as u64 >= since).collect();
    let count =
        |names: &[&str]| recent.iter().filter(|request| names.contains(&text(request, "result").as_str())).count();
    let first: Vec<f64> = recent.iter().filter_map(|request| request.get("first_ms").and_then(Value::as_f64)).collect();
    let total: Vec<f64> = recent.iter().map(|request| number(request, "total_ms")).collect();
    let totals = metrics.get("totals").unwrap_or(&none);
    let (done, cut) = (count(&["stop", "ok", "tool_calls"]), count(&["length"]));
    let (failed, cancelled) = (count(&["error", "refused"]), count(&["cancelled"]));
    let version = metrics.get("version").and_then(Value::as_str).unwrap_or("?");
    let uptime = lasted(number(metrics, "uptime_s") as u64);
    // `total_ms` 从请求解析、分词做完算起，收请求体和分词不在里面，所以不叫端到端
    // `prompt_tokens` 是收到的提示词有多长：没读就被拒的、读到一半取消的也照全长算，所以不叫输入
    let (prompts, outputs) = (number(totals, "prompt_tokens") as u64, number(totals, "completion_tokens") as u64);
    let details = if english() {
        vec![
            format!("Version  {version}"),
            format!("Uptime  {uptime}"),
            format!("Listening  {address}"),
            format!("Last 5 minutes  {} request{}", recent.len(), if recent.len() == 1 { "" } else { "s" }),
            format!("Done {done} · truncated {cut} · failed {failed} · cancelled {cancelled}"),
            format!("Time to first token  {}", middle_and_tail(&first)),
            format!("Generation time  {}", middle_and_tail(&total)),
            format!("Since start  prompts received {prompts} tokens · output {outputs} tokens"),
        ]
    } else {
        vec![
            format!("版本　{version}"),
            format!("已运行　{uptime}"),
            format!("监听　{address}"),
            format!("近 5 分钟　{} 条请求", recent.len()),
            format!("完成 {done} · 输出截断 {cut} · 失败 {failed} · 已取消 {cancelled}"),
            format!("首 token 延迟　{}", middle_and_tail(&first)),
            format!("生成耗时　{}", middle_and_tail(&total)),
            format!("启动以来　收到提示词 {prompts} token · 输出 {outputs} token"),
        ]
    };
    View { title, status, memory, models, model_ids, requests, request_ids, details, snapshot: String::new() }
}

#[repr(C)]
struct Tm {
    sec: i32,
    min: i32,
    hour: i32,
    mday: i32,
    mon: i32,
    year: i32,
    wday: i32,
    yday: i32,
    isdst: i32,
    gmtoff: i64,
    zone: *const std::ffi::c_char,
}

extern "C" {
    fn localtime_r(time: *const i64, out: *mut Tm) -> *mut Tm;
}

/// 时刻（1970 年起的秒）写成本地的「时:分:秒」。
pub fn clock(at: u64) -> String {
    let mut tm = Tm {
        sec: 0,
        min: 0,
        hour: 0,
        mday: 0,
        mon: 0,
        year: 0,
        wday: 0,
        yday: 0,
        isdst: 0,
        gmtoff: 0,
        zone: std::ptr::null(),
    };
    // SAFETY: `tm` 的布局是 macOS 的 `struct tm`，`localtime_r` 只往里写
    unsafe { localtime_r(&(at as i64), &mut tm) };
    format!("{:02}:{:02}:{:02}", tm.hour, tm.min, tm.sec)
}

/// 一份 HTTP 答复里的正文；不是 200 的是 `None`。
pub fn body(answer: &[u8]) -> Option<&[u8]> {
    let head = answer.windows(4).position(|window| window == b"\r\n\r\n")?;
    let ok = answer.starts_with(b"HTTP/1.1 200 ") || answer.starts_with(b"HTTP/1.0 200 ");
    ok.then(|| &answer[head + 4..])
}

/// 一份 HTTP 答复的状态码；不是 HTTP 答复的是 `None`。
pub fn code(answer: &[u8]) -> Option<u16> {
    let line = answer.strip_prefix(b"HTTP/1.1 ").or_else(|| answer.strip_prefix(b"HTTP/1.0 "))?;
    std::str::from_utf8(line.get(..3)?).ok()?.parse().ok()
}

/// 菜单开着时「请求」那一层该是什么样：`shown` 是现在画着的（号、字），`next` 是新算出来的。
/// 画着的行不挪、不删——同一条请求（号一样）在原位改字，在做的变成做完的也在原位；新来的请求接在最下面
/// （早开始的在前）。这样菜单开着时指着的那一行一直是同一条请求。关上再打开才照 `next` 的次序重排。
/// 画着的行里有认不出是哪条请求的（号是 0）时没有可保的，直接照 `next`。
pub fn frozen(shown: &[(u64, String)], next: &[(u64, String)]) -> Vec<(u64, String)> {
    // 没有画着的请求、或者现在没有能画的（密钥对不上、连不上这些时一行都没有）：照现在的来，旧行不留
    if shown.is_empty() || next.is_empty() {
        return next.to_vec();
    }
    if shown.iter().any(|(id, _)| *id == 0) || next.iter().any(|(id, _)| *id == 0) {
        return next.to_vec();
    }
    let mut rows: Vec<(u64, String)> = shown
        .iter()
        .map(|(id, old)| {
            let line = next.iter().find(|(other, _)| other == id).map_or(old, |(_, line)| line);
            (*id, line.clone())
        })
        .collect();
    let mut fresh: Vec<&(u64, String)> =
        next.iter().filter(|(id, _)| !shown.iter().any(|(other, _)| other == id)).collect();
    fresh.sort_by_key(|(id, _)| *id);
    rows.extend(fresh.into_iter().cloned());
    rows
}

/// 问一次的结果
pub enum Asked {
    /// `/v1/metrics` 的答复
    Got(Value),
    /// 连上了，但没在 [`ANSWER`] 以内答完（在加载模型这类时候）：引擎还在，只是忙
    Busy,
    /// 没拿到数
    Failed(Why),
}

/// `B/settings.json` 里的密钥。每次现读，不留着。
fn key(target: &Target) -> Option<String> {
    fs::read_to_string(target.base.join("settings.json"))
        .ok()
        .and_then(|settings| serde_json::from_str::<Value>(&settings).ok())
        .and_then(|settings| settings.pointer("/auth/api_key").and_then(Value::as_str).map(str::to_string))
        .filter(|key| !key.is_empty())
}

/// 加载大模型要等的最长时间
const COMMAND: Duration = Duration::from_secs(600);

/// 模型的名字放进路径里：字母、数字和 `-._~` 以外的字节都写成 `%XX`。
pub fn escaped(id: &str) -> String {
    let plain = |byte: u8| byte.is_ascii_alphanumeric() || b"-._~".contains(&byte);
    id.bytes().map(|byte| if plain(byte) { (byte as char).to_string() } else { format!("%{byte:02X}") }).collect()
}

/// 让引擎加载（`load`）或者卸载一个模型，等它做完。不成时是引擎说的原因，或者是哪一步没走通。
pub fn command(target: &Target, id: &str, load: bool) -> Result<(), String> {
    let unreachable = || l("连不上引擎", "cannot reach the engine").to_string();
    let key = key(target).ok_or_else(|| l("读不到密钥", "cannot read the key").to_string())?;
    let address = (target.host.as_str(), target.port()).to_socket_addrs().ok().and_then(|mut found| found.next());
    let mut stream =
        TcpStream::connect_timeout(&address.ok_or_else(unreachable)?, CONNECT).map_err(|_| unreachable())?;
    let _ = stream.set_read_timeout(Some(COMMAND));
    let _ = stream.set_write_timeout(Some(ANSWER));
    let request = format!(
        "POST /v1/models/{}/{} HTTP/1.1\r\nHost: {}\r\nAuthorization: Bearer {key}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
        escaped(id),
        if load { "load" } else { "unload" },
        target.address()
    );
    stream.write_all(request.as_bytes()).map_err(|_| unreachable())?;
    let mut answer = Vec::new();
    stream
        .read_to_end(&mut answer)
        .map_err(|_| l("引擎没有答完", "the engine did not finish answering").to_string())?;
    match code(&answer) {
        Some(200) => Ok(()),
        status => {
            let said = answer.windows(4).position(|window| window == b"\r\n\r\n").map(|head| &answer[head + 4..]);
            let said = said.and_then(|body| serde_json::from_slice::<Value>(body).ok());
            let message = said.as_ref().and_then(|said| said.pointer("/error/message")).and_then(Value::as_str);
            Err(message.map(str::to_string).unwrap_or_else(|| format!("HTTP {}", status.unwrap_or(0))))
        }
    }
}

/// 引擎报上来的已经和标着的对上了（标着在加载的加载上了、标着在卸载的不在了），把标记拿掉。
pub fn agree(pending: &mut HashMap<String, Doing>, loaded: &[(String, u64)]) {
    let held = |id: &str| loaded.iter().any(|(loaded, _)| loaded == id);
    pending.retain(|id, doing| match doing {
        Doing::Loading => !held(id),
        Doing::Unloading => held(id),
        Doing::Failed(_) => true,
    });
}

/// 加载或者卸载一个模型，从头到尾：标上在做，问引擎，做成了（`keep` 时）记进 [`PREFS`]，没做成留下原因。
/// 做成了标记不在这里拿：引擎每秒报一次状态，等它报上来对上了再拿（[`agree`]），中间那一下不会画回「没加载」的样子。
pub fn carry_out(target: &Target, pending: &Pending, id: &str, load: bool, keep: bool) {
    let doing = if load { Doing::Loading } else { Doing::Unloading };
    pending.lock().unwrap().insert(id.to_string(), doing);
    match command(target, id, load) {
        Ok(()) => {
            if keep {
                if let Err(why) = remember(&target.base, id, load) {
                    eprintln!("luoke-engine: 记不下加载过的模型：{why}");
                }
            }
        }
        Err(why) => {
            eprintln!("luoke-engine: {} {id}: {why}", if load { "load" } else { "unload" });
            pending.lock().unwrap().insert(id.to_string(), Doing::Failed(why));
        }
    }
}

/// 另起一个线程做 [`carry_out`]：菜单不等它。起线程之前就标上在做：按完马上重画的那一遍就写着「加载中…」，不用等下一秒。
pub fn start(target: Arc<Target>, pending: Arc<Pending>, id: String, load: bool) {
    let doing = if load { Doing::Loading } else { Doing::Unloading };
    pending.lock().unwrap().insert(id.clone(), doing);
    thread::spawn(move || carry_out(&target, &pending, &id, load, true));
}

/// 起来以后：等引擎头一次答了，把 [`PREFS`] 里记着、模型目录里还有、现在没加载的模型一个个加载上。
pub fn autoload(target: &Target, model_dir: &Path, pending: &Pending, shared: &Mutex<State>, stop: &AtomicBool) {
    let loaded = loop {
        if stop.load(Ordering::SeqCst) {
            return;
        }
        if let State::Up(metrics) = &*shared.lock().unwrap() {
            let models = metrics.get("models").and_then(Value::as_array).cloned().unwrap_or_default();
            break models
                .iter()
                .filter_map(|model| model.get("id").and_then(Value::as_str).map(str::to_string))
                .collect::<Vec<_>>();
        }
        thread::sleep(SLICE);
    };
    if !read_prefs(&target.base).autoload {
        return;
    }
    let there = available(model_dir);
    for id in remembered(&target.base).iter().filter(|id| there.contains(id) && !loaded.contains(id)) {
        if stop.load(Ordering::SeqCst) {
            return;
        }
        carry_out(target, pending, id, true, false);
    }
}

/// 问一次 `/v1/metrics`。
pub fn fetch(target: &Target) -> Asked {
    let key = key(target);
    let address = (target.host.as_str(), target.port()).to_socket_addrs().ok().and_then(|mut found| found.next());
    let Some(key) = key else { return Asked::Failed(Why::NoKey) };
    let Some(address) = address else { return Asked::Failed(Why::Unreachable) };
    let Ok(mut stream) = TcpStream::connect_timeout(&address, CONNECT) else {
        return Asked::Failed(Why::Unreachable);
    };
    let _ = stream.set_read_timeout(Some(ANSWER));
    let _ = stream.set_write_timeout(Some(ANSWER));
    let request = format!(
        "GET /v1/metrics HTTP/1.1\r\nHost: {}\r\nAuthorization: Bearer {key}\r\nConnection: close\r\n\r\n",
        target.address()
    );
    if stream.write_all(request.as_bytes()).is_err() {
        return Asked::Failed(Why::Unreachable);
    }
    let mut answer = Vec::new();
    match stream.read_to_end(&mut answer) {
        Ok(_) => match (code(&answer), body(&answer).and_then(|body| serde_json::from_slice(body).ok())) {
            (_, Some(metrics)) => Asked::Got(metrics),
            (Some(401), _) => Asked::Failed(Why::Refused),
            // 200 但不是 JSON 的不带状态码
            (code, _) => Asked::Failed(Why::Odd(code.filter(|code| *code != 200))),
        },
        Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => Asked::Busy,
        Err(_) => Asked::Failed(Why::Unreachable),
    }
}

/// 问完一次以后的状态。`previous` 是上一次的，`answered` 是答没答过，`silent` 是到现在连着多久没应答（这一次答了就是 0）。
pub fn next(asked: Asked, previous: &State, answered: bool, silent: Duration) -> State {
    match asked {
        Asked::Got(metrics) => State::Up(metrics),
        // 还没答过：还在起
        Asked::Busy if !answered => State::Starting,
        // 忙着的头一阵留着上一次的样子，不说连不上；久了就照实说，不让停下前的「生成中」一直挂着
        Asked::Busy if silent < SILENT => previous.clone(),
        // 手上有它答过的数：留着画，标明是旧的。只有没应答才这样；连不上、密钥对不上、答复异常都不留旧数
        Asked::Busy => match previous {
            State::Up(last) | State::Stale { last, .. } => {
                State::Stale { seconds: silent.as_secs(), last: last.clone() }
            }
            _ => State::Down(Why::Silent(silent.as_secs())),
        },
        // 还没答过、也连不上：还在起
        Asked::Failed(Why::Unreachable) if !answered => State::Starting,
        Asked::Failed(why) => State::Down(why),
    }
}

/// 两次问之间隔多久。菜单开着时 1 秒；还在起的时候也是 1 秒，引擎一好菜单栏上的「…」就换掉，
/// 不多挂几秒；其余时候 5 秒。
fn pause(starting: bool, open: bool) -> Duration {
    if open || starting {
        OPEN_EVERY
    } else {
        CLOSED_EVERY
    }
}

/// [`STATE_FILE`] 给的那个文件。每次写都带上写它的进程号（`pid`）和写的那一刻（`at`，Unix 秒）：读的一方凭这两项
/// 看得出写它的进程还在不在、内容新不新。看护进程自己结束时把它拿掉（[`StateFile::retire`]）；
/// 被强行结束的来不及拿，文件留着，`pid` 是那个已经不在的进程、`at` 不再往前走。
///
/// 两个实例给了同一个路径也不互相弄坏：各写各的临时文件（名字里带进程号），换上去和「看是不是自己的、是就拿掉」
/// 都在 `<路径>.lock` 的文件锁里做，所以不会在一个实例看完、还没拿的当中被另一个换上去。锁文件一直留着
/// （删它会让两边拿到不同的锁）。拿锁最多等半秒：拿不到，这一轮不写、退出时不拿，不一直等。
pub struct StateFile {
    path: String,
    /// 写它的是谁：这个进程的进程号。测试里换成别的数，一个进程里装两个实例
    owner: u64,
    /// 拿掉以后不再写：问的那个线程在进程结束前还可能再转一轮
    retired: Mutex<bool>,
}

extern "C" {
    /// 系统的文件锁：跟着打开的那个文件走，关上就解，进程没了也解
    fn flock(descriptor: i32, operation: i32) -> i32;
}
/// 独占；拿不到就回来、不等
const LOCK_EX: i32 = 2;
const LOCK_NB: i32 = 4;

/// 拿锁最多等多久、两次之间隔多久。等了多久看钟，不数次数：机器忙的时候睡 10 毫秒会睡成几十毫秒，数次数就等过头了
const LOCK_WAIT: Duration = Duration::from_millis(500);
const LOCK_PAUSE: Duration = Duration::from_millis(10);

impl StateFile {
    /// 环境变量里给了路径才有
    pub fn from_env() -> Option<Self> {
        let path = std::env::var(STATE_FILE).ok().filter(|path| !path.is_empty())?;
        Some(Self::at(&path, u64::from(std::process::id())))
    }

    fn at(path: &str, owner: u64) -> Self {
        Self { path: path.to_string(), owner, retired: Mutex::new(false) }
    }

    /// 这个实例自己的临时文件
    fn partial(&self) -> String {
        format!("{}.{}.partial", self.path, self.owner)
    }

    /// 拿到锁的锁文件，放掉（关上）就解锁，拿着它的进程没了系统也会解；半秒里拿不到、锁文件开不了是 None
    fn locked(&self) -> Option<fs::File> {
        let file = fs::OpenOptions::new().create(true).truncate(false).write(true).open(format!("{}.lock", self.path));
        let file = file.ok()?;
        let until = Instant::now() + LOCK_WAIT;
        loop {
            // SAFETY: 只给自己刚开的这个文件上锁，不等
            if unsafe { flock(file.as_raw_fd(), LOCK_EX | LOCK_NB) } == 0 {
                return Some(file);
            }
            match std::io::Error::last_os_error().kind() {
                // 别人拿着；被信号打断的也再试，到时限为止
                ErrorKind::WouldBlock | ErrorKind::Interrupted if Instant::now() < until => thread::sleep(LOCK_PAUSE),
                _ => return None,
            }
        }
    }

    /// 把要显示的内容写进去：先写自己的临时文件，再在锁里改名换上去，读的一方看不到写了一半的。
    fn dump(&self, view: &View) {
        let retired = self.retired.lock().unwrap();
        if *retired {
            return;
        }
        let mut content = view.json();
        content["pid"] = json!(self.owner);
        content["at"] = json!(SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |since| since.as_secs()));
        let partial = self.partial();
        let written = fs::write(&partial, content.to_string()).is_ok();
        let placed = written && self.locked().is_some_and(|_lock| fs::rename(&partial, &self.path).is_ok());
        if !placed {
            let _ = fs::remove_file(&partial);
        }
    }

    /// 这个进程要结束了：文件还是自己写的那一份就拿掉，之后不再写。别的实例写的、读不出是谁写的，都不动。
    pub fn retire(&self) {
        self.retire_with(|| {});
    }

    /// [`StateFile::retire`] 的做法；`between` 在看完是自己的、还没拿掉的当中做（测试里在这儿让另一个实例来换）。
    fn retire_with(&self, between: impl FnOnce()) {
        let mut retired = self.retired.lock().unwrap();
        *retired = true;
        let _ = fs::remove_file(self.partial());
        let Some(_lock) = self.locked() else { return };
        if writer(&self.path) == Some(self.owner) {
            between();
            let _ = fs::remove_file(&self.path);
        }
    }
}

/// `path` 这个状态文件是哪个进程写的；没有这个文件、读不出来是 None
fn writer(path: &str) -> Option<u64> {
    let content: Value = serde_json::from_str(&fs::read_to_string(path).ok()?).ok()?;
    content.get("pid")?.as_u64()
}

/// 一直问到 `stop` 置上：结果放进 `shared`，给了 `file` 就再写一份到文件。
pub fn poll(target: &Target, shared: &Mutex<State>, stop: &AtomicBool, file: Option<&StateFile>) {
    let mut answered = false;
    // 上一次有答复（或者连不上，那也是个准信）是哪一刻：没应答的秒数从这里算起，不从头一次等到超时算起
    let mut heard = Instant::now();
    while !stop.load(Ordering::SeqCst) {
        if FRESH.swap(false, Ordering::SeqCst) {
            answered = false;
            heard = Instant::now();
            *shared.lock().unwrap() = State::Starting;
        }
        let asked = fetch(target);
        if !matches!(asked, Asked::Busy) {
            heard = Instant::now();
        }
        answered |= matches!(asked, Asked::Got(_));
        let silent = if matches!(asked, Asked::Busy) { heard.elapsed() } else { Duration::ZERO };
        let previous = shared.lock().unwrap().clone();
        let state = next(asked, &previous, answered, silent);
        if let Some(file) = file {
            file.dump(&view(&state, &target.address(), &clock));
        }
        let starting = matches!(state, State::Starting);
        *shared.lock().unwrap() = state;
        // 菜单一打开就马上再问，不等这一轮睡完
        let was_open = MENU_OPEN.load(Ordering::SeqCst);
        let mut slept = Duration::ZERO;
        while slept < pause(starting, MENU_OPEN.load(Ordering::SeqCst)) {
            if stop.load(Ordering::SeqCst) || (!was_open && MENU_OPEN.load(Ordering::SeqCst)) {
                break;
            }
            thread::sleep(SLICE);
            slept += SLICE;
        }
    }
}

/// 菜单栏上的图标（`rt/assets/menubar.svg`）：一只背着齿轮的螺，和应用图标是同一个标志，线加粗过。画成 16 pt 见方，
/// 是填实的轮廓（一条路径，镂空靠 evenodd），当模板图用（颜色跟着菜单栏的深浅走）。
pub const SHELL: &str = include_str!("../assets/menubar.svg");

/// 从哪儿取模型：环境变量 [`fetch::HUB_ENV`]，再是 [`PREFS`] 里的 `hf_endpoint`，都没有就是 Hugging Face。
pub fn hub(base: &Path) -> String {
    let content = fs::read_to_string(base.join(PREFS)).ok().and_then(|text| serde_json::from_str::<Value>(&text).ok());
    let configured = content.as_ref().and_then(|content| content.get("hf_endpoint")).and_then(Value::as_str);
    fetch::hub(std::env::var(fetch::HUB_ENV).ok().as_deref(), configured)
}

/// 有模型在下载时图标旁多写一个 `↓37%`。
pub fn with_download(title: String, percent: Option<u64>) -> String {
    match percent {
        Some(percent) => format!("{title} ↓{percent}%"),
        None => title,
    }
}

/// 设置窗口「常规」里的几个开关，记在 [`PREFS`] 里；没记过的都是开
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Prefs {
    /// 图标旁写不写生成的速度
    pub show_speed: bool,
    /// 起来时加载不加载记着的模型
    pub autoload: bool,
    /// 有请求在做时退出先不先问
    pub confirm_quit: bool,
}

pub const SHOW_SPEED: &str = "show_speed";
pub const AUTOLOAD: &str = "autoload_models";
pub const CONFIRM_QUIT: &str = "confirm_quit";

pub fn read_prefs(base: &Path) -> Prefs {
    let content = fs::read_to_string(base.join(PREFS)).ok().and_then(|text| serde_json::from_str::<Value>(&text).ok());
    let on = |key: &str| content.as_ref().and_then(|content| content.get(key)).and_then(Value::as_bool).unwrap_or(true);
    Prefs { show_speed: on(SHOW_SPEED), autoload: on(AUTOLOAD), confirm_quit: on(CONFIRM_QUIT) }
}

/// 把一个开关记进 [`PREFS`]。
pub fn write_pref(base: &Path, key: &str, on: bool) -> std::io::Result<()> {
    update_prefs(base, |content| content[key] = json!(on))
}

/// 不显示速度时图标旁的字：只是一个数（速度）就拿掉，`…`、`✕` 留着。
pub fn without_speed(title: String) -> String {
    let beside = beside_icon(&title);
    if !beside.is_empty() && beside.bytes().all(|byte| byte.is_ascii_digit()) {
        return name().to_string();
    }
    title
}

/// 引擎最近一次答复里的数；没答过是 None
fn answered(state: &State) -> Option<&Value> {
    match state {
        State::Up(metrics) | State::Stale { last: metrics, .. } => Some(metrics),
        State::Starting | State::Down(_) => None,
    }
}

/// 加载着的模型和各自权重的字节数。
pub fn loaded_models(state: &State) -> Vec<(String, u64)> {
    let models = answered(state).and_then(|metrics| metrics.get("models")).and_then(Value::as_array);
    let known = models.into_iter().flatten().filter_map(|model| {
        Some((model.get("id")?.as_str()?.to_string(), model.get("weight_bytes").and_then(Value::as_u64).unwrap_or(0)))
    });
    known.collect()
}

/// 现在有几条请求在做。
pub fn running(state: &State) -> u64 {
    answered(state).and_then(|metrics| metrics.get("running")).and_then(Value::as_u64).unwrap_or(0)
}

/// 图标画上了以后它旁边写的字：[`View::title`] 去掉开头的名字（图标就是名字），剩下速度、`…`、`✕`，没有就是空的。
pub fn beside_icon(title: &str) -> &str {
    title.strip_prefix(name()).map_or(title, str::trim_start)
}

/// 有没有图形会话（能不能画菜单栏图标）。经 ssh 起的、没人登录桌面的机器上没有。
pub fn gui_session() -> bool {
    #[link(name = "CoreGraphics", kind = "framework")]
    extern "C" {
        fn CGSessionCopyCurrentDictionary() -> *const std::ffi::c_void;
    }
    #[link(name = "CoreFoundation", kind = "framework")]
    extern "C" {
        fn CFRelease(object: *const std::ffi::c_void);
    }
    // SAFETY: 拿到的字典只判空，用完还掉
    unsafe {
        let session = CGSessionCopyCurrentDictionary();
        if session.is_null() {
            return false;
        }
        CFRelease(session);
        true
    }
}

/// AppKit 的那一层：一个菜单栏图标，下面的菜单每秒照 [`view`] 的结果改。
#[allow(non_snake_case)]
pub mod ui {
    use std::cell::{Cell, RefCell};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};

    use objc2::rc::Retained;
    use objc2::runtime::{AnyObject, ProtocolObject, Sel};
    use objc2::{define_class, msg_send, sel, AnyThread, DefinedClass, MainThreadMarker, MainThreadOnly};
    use objc2_app_kit::{
        NSAlert, NSAlertFirstButtonReturn, NSApplication, NSApplicationActivationPolicy, NSBackingStoreType, NSControl,
        NSImage, NSMenu, NSMenuDelegate, NSMenuItem, NSPasteboard, NSPasteboardTypeString, NSStackView, NSStatusBar,
        NSStatusItem, NSTabViewController, NSTabViewControllerTabStyle, NSTabViewItem, NSViewController, NSWindow,
        NSWindowStyleMask,
    };
    use objc2_foundation::{
        ns_string, NSData, NSFileManager, NSObject, NSObjectProtocol, NSPoint, NSRect, NSRunLoop, NSRunLoopCommonModes,
        NSSize, NSString, NSTimer, NSURL,
    };

    use super::{
        as_of, available, beside_icon, clock, free, frozen, hub, key, l, lang, loaded_models, log_path, memory_now,
        model_rows, pulse, read_choice, read_engine, read_prefs, remember, remembered, report, resolve, running,
        save_engine, set_lang, start, system_languages, tail, unapplied, view, widest, with_download, without_home,
        without_speed, write_choice, write_pref, Act, Choice, Engine, Lang, ModelRow, Pending, State, Target, View,
        AUTOLOAD, CONFIRM_QUIT, MENU_OPEN, RESTART, SHELL, SHOW_SPEED,
    };
    use crate::fetch::{self, Downloads};
    use crate::panel::{self, draw, Item, Press, TABS};

    /// 设置窗口里画着的一页
    struct Sheet {
        /// 画的时候用的文字：换了就重画
        lang: Lang,
        items: Vec<Item>,
        live: draw::Live,
    }

    /// 另起一个进程跑 `/usr/bin/open`（在访达里显示一个目录或者文件），不等它。
    fn open(args: Vec<std::ffi::OsString>) {
        std::thread::spawn(move || {
            let _ = std::process::Command::new("/usr/bin/open").args(args).status();
        });
    }

    /// 把一段字放到剪贴板上。
    fn copy(text: &str) {
        let board = NSPasteboard::generalPasteboard();
        board.clearContents();
        // SAFETY: 系统给的常量，进程活着它就在
        board.setString_forType(&NSString::from_str(text), unsafe { NSPasteboardTypeString });
    }

    /// `NSVariableStatusItemLength`：图标的宽度跟着字走
    const VARIABLE_LENGTH: f64 = -1.0;

    struct Ivars {
        item: Retained<NSStatusItem>,
        /// 图标画上了没有：画上了，旁边的字不再带名字
        pictured: bool,
        status: Retained<NSMenuItem>,
        memory: Retained<NSMenuItem>,
        models: Retained<NSMenu>,
        requests: Retained<NSMenu>,
        details: Retained<NSMenu>,
        /// 「模型」「请求」「详情」三项本身：引擎没应答时名字后面标上数是哪一刻的
        branches: [Retained<NSMenuItem>; 3],
        /// 「设置…」那一项
        settings: Retained<NSMenuItem>,
        /// 设置窗口：起来时就建好，点「设置…」才显示；关掉只是藏起来
        window: Retained<NSWindow>,
        /// 窗口里的几页，工具栏上一页一个图标
        tabs: Retained<NSTabViewController>,
        tab_items: [Retained<NSTabViewItem>; TABS],
        controllers: [Retained<NSViewController>; TABS],
        pages: [Retained<NSStackView>; TABS],
        /// 各页现在画着的；还没画过是 None
        drawn: RefCell<[Option<Sheet>; TABS]>,
        /// 正在让一个框把填的交出来（[`Handler::settle_field`]）：这当中不再让它交第二回
        settling: Cell<bool>,
        /// 「服务」「内存」两页里改了、还没按「重启引擎」的引擎参数，和是在哪一页改的。按了重启才记进 `tray.json`；
        /// 没按就换页、关窗口的丢掉，那一页回到记着的样子。没有改动是 None
        draft: RefCell<Option<(usize, Engine)>>,
        downloads: Arc<Downloads>,
        quit: Retained<NSMenuItem>,
        menu: Retained<NSMenu>,
        /// 引擎在哪儿（加载、卸载模型时问它）；选的语言、加载过的模型记在它的 `B` 下面
        target: Arc<Target>,
        model_dir: std::path::PathBuf,
        pending: Arc<Pending>,
        /// 「模型」那一层现在画着的行
        model_rows: RefCell<Vec<ModelRow>>,
        shared: Arc<Mutex<State>>,
        /// 现在菜单上显示的：只改变了的那几处
        shown: RefCell<View>,
        /// 「请求」那一层现在画着的行：号和字
        rows: RefCell<Vec<(u64, String)>>,
        /// 这台机器的内存有多少 GB
        total_gb: u64,
        stop: &'static AtomicBool,
    }

    define_class!(
        // SAFETY: NSObject 对子类没有额外要求；这个类不实现 Drop
        #[unsafe(super(NSObject))]
        #[thread_kind = MainThreadOnly]
        #[ivars = Ivars]
        struct Handler;

        impl Handler {
            #[unsafe(method(tick:))]
            fn tick(&self, _timer: &NSTimer) {
                self.render();
            }

            /// 「设置…」：把设置窗口拿到前面来
            #[unsafe(method(settings:))]
            fn settings(&self, _sender: Option<&AnyObject>) {
                let Some(mtm) = MainThreadMarker::new() else { return };
                let window = &self.ivars().window;
                // 关着的窗口重新打开：上回改了没按「重启引擎」的不算数，填了一半的框也写回原来的
                if !window.isVisible() {
                    self.settle_field();
                    self.forget_draft();
                }
                let first = self.ivars().drawn.borrow().iter().all(Option::is_none);
                // 打开设置时再认一遍本机别处的模型（`src/found.rs`）；在别的线程上，认到的下一秒重画时就在「模型」页上
                // 只在用默认的模型目录时：自己指了目录起的不往里放东西
                let models = self.ivars().model_dir.clone();
                let default = crate::app::home().map(|home| home.join(crate::app::DIR).join("models"));
                if default.is_ok_and(|default| default == models) {
                    std::thread::spawn(move || {
                        crate::found::sync(&models);
                    });
                }
                self.draw_panel(mtm);
                if first {
                    window.center();
                }
                // 没有 Dock 图标的应用要自己站到前面，不然窗口开在别的应用后面
                #[allow(deprecated)]
                NSApplication::sharedApplication(mtm).activateIgnoringOtherApps(true);
                window.makeKeyAndOrderFront(None);
            }

            /// 设置窗口里按了一个控件：`tag` 是它在这一页能按的控件里排第几
            #[unsafe(method(press:))]
            fn press(&self, sender: &NSControl) {
                let ivars = self.ivars();
                let selected = ivars.tabs.selectedTabViewItemIndex().max(0) as usize;
                // 这个控件在哪一页上：平时就是在看的那一页。换页时上一页正填着的框这时才交（[`Handler::observe`]），
                // 它不在现在看的这一页上：没按回车就走了，不算数，那一页重画，框里写回原来的
                let page = ivars.pages.iter().position(|view| sender.isDescendantOf(view)).unwrap_or(selected);
                if page != selected {
                    if let Ok(mut drawn) = ivars.drawn.try_borrow_mut() {
                        drawn[page] = None;
                    }
                    return;
                }
                let index = sender.tag().max(0) as usize;
                let pressed = ivars.drawn.borrow().get(page).and_then(Option::as_ref).and_then(|sheet| {
                    panel::presses(&sheet.items).into_iter().nth(index)
                });
                // 端口的框里填了一半、没按回车就去按别的（比如「重启引擎」）：先让那个框把填的交出来。它交的时候会再进这个
                // 方法一次（那一次按的是端口），这里手上什么都没借着；交完了再做这一次按的事，「重启引擎」用上的就是刚填的端口
                if !matches!(pressed, Some(Press::Port)) {
                    self.settle_field();
                }
                let base = &ivars.target.base;
                let mut noted = Ok(());
                match pressed {
                    Some(Press::Load(id)) => start(ivars.target.clone(), ivars.pending.clone(), id, true),
                    Some(Press::Unload(id)) => start(ivars.target.clone(), ivars.pending.clone(), id, false),
                    Some(Press::Download(id)) => {
                        if let Some(model) = fetch::listed(&id) {
                            fetch::start(ivars.downloads.clone(), model, ivars.model_dir.clone(), hub(base));
                        }
                    }
                    Some(Press::Cancel(id)) => ivars.downloads.cancel(&id),
                    Some(Press::Pin(id, on)) => noted = remember(base, &id, on),
                    Some(Press::Trash(id)) => self.trash(&id),
                    Some(Press::Reveal) => open(vec![ivars.model_dir.clone().into()]),
                    // 别的工具目录里的模型：显示它实际在的那个目录，不是模型目录里的链接
                    Some(Press::RevealModel(id)) => {
                        if let Ok(real) = std::fs::canonicalize(ivars.model_dir.join(&id)) {
                            open(vec!["-R".into(), real.into()]);
                        }
                    }
                    Some(Press::Licenses) => self.licenses(),
                    Some(Press::CopyAddress) => copy(&format!("http://{}", ivars.target.address())),
                    Some(Press::CopyKey) => {
                        if let Some(key) = key(&ivars.target) {
                            copy(&key);
                        }
                    }
                    Some(Press::Language) => {
                        // SAFETY: 发这个动作的是「语言」那个分段控件，`selectedSegment` 答一个整数
                        let segment: isize = unsafe { msg_send![sender, selectedSegment] };
                        self.speak(match segment {
                            1 => Choice::Fixed(Lang::Zh),
                            2 => Choice::Fixed(Lang::En),
                            _ => Choice::System,
                        });
                    }
                    Some(Press::ShowSpeed(on)) => noted = write_pref(base, SHOW_SPEED, on),
                    Some(Press::Autoload(on)) => noted = write_pref(base, AUTOLOAD, on),
                    Some(Press::ConfirmQuit(on)) => noted = write_pref(base, CONFIRM_QUIT, on),
                    Some(Press::Restart) => self.restart(),
                    Some(Press::RevealLog) => open(vec!["-R".into(), log_path(base).into()]),
                    Some(Press::CopyReport) => {
                        let state = ivars.shared.lock().unwrap().clone();
                        let shown = view(&state, &ivars.target.address(), &clock);
                        let log = tail(&log_path(base), 40);
                        let log = match crate::app::home() {
                            Ok(home) => without_home(&log, &home),
                            Err(_) => log,
                        };
                        copy(&report(&shown, &read_engine(base), &log));
                    }
                    Some(Press::Port) => {
                        // 填的不是端口号、或者那个端口被别人占着：不记，框里写回原来的
                        let typed = sender.stringValue().to_string();
                        let port = typed.trim().parse::<u16>().ok().filter(|&port| port != 0);
                        let usable = |port: &u16| *port == ivars.target.port() || free(&ivars.target.host, *port);
                        if let Some(port) = port.filter(usable) {
                            self.edit(page, |engine| engine.port = Some(port));
                        }
                        if let Some(sheet) = ivars.drawn.borrow_mut().get_mut(page) {
                            *sheet = None;
                        }
                    }
                    Some(Press::Lanes) => {
                        let lanes = panel::LANES.get(segment(sender)).copied();
                        self.edit(page, |engine| engine.lanes = lanes);
                    }
                    Some(Press::Experts) => {
                        // 一档 1 GB，从 1 GB 起；最右一档是全部常驻，记成 0
                        let at = stop(sender) as u64;
                        let gb = if at < crate::experts::MOST_GB { at + 1 } else { 0 };
                        self.edit(page, |engine| engine.experts_gb = Some(gb));
                    }
                    Some(Press::PrefixCache) => {
                        let size = panel::PREFIX_MB.get(stop(sender)).copied();
                        self.edit(page, |engine| engine.prefix_mb = size);
                    }
                    Some(Press::DiskCache) => {
                        // 最右一档是让引擎自己定
                        let size = panel::DISK_MB.get(stop(sender)).copied();
                        self.edit(page, |engine| engine.disk_mb = size);
                    }
                    Some(Press::Context) => {
                        // 第一段是照模型的
                        let tokens = segment(sender).checked_sub(1).and_then(|at| panel::CONTEXT.get(at)).copied();
                        self.edit(page, |engine| engine.context = tokens);
                    }
                    Some(Press::Images(on)) => self.edit(page, |engine| engine.images = (!on).then_some(false)),
                    None => {}
                }
                if let Err(why) = noted {
                    eprintln!("luoke-engine: 记不进 tray.json：{why}");
                }
                self.render();
            }

            /// 设置窗口换了一页（看着 `tabs` 的 `selectedTabViewItemIndex`）：上一页改了还没按「重启引擎」的不算数，
            /// 丢掉，马上重画，切回来时那一页是记着的样子。上一页有框正填着的，先让它交出来（`press:` 里不收）
            #[unsafe(method(observeValueForKeyPath:ofObject:change:context:))]
            fn observe(
                &self,
                _path: Option<&NSString>,
                _object: Option<&AnyObject>,
                _change: Option<&AnyObject>,
                _context: *mut std::ffi::c_void,
            ) {
                self.settle_field();
                self.forget_draft();
                self.render();
            }

            /// 点了一个还没加载的模型：加载它
            #[unsafe(method(load:))]
            fn load(&self, sender: &NSMenuItem) {
                self.command(sender.tag(), true);
            }

            /// 点了一个加载着的模型下面的「卸载」
            #[unsafe(method(unload:))]
            fn unload(&self, sender: &NSMenuItem) {
                self.command(sender.tag(), false);
            }

            /// 「在访达中显示模型目录」
            #[unsafe(method(reveal:))]
            fn reveal(&self, _sender: Option<&AnyObject>) {
                let dir = self.ivars().model_dir.clone();
                std::thread::spawn(move || {
                    let _ = std::process::Command::new("/usr/bin/open").arg(dir).status();
                });
            }

            /// 「退出螺壳引擎」：置上停的标记，看护的那个线程把 SIGTERM 转给子进程，等它退出后结束整个进程
            #[unsafe(method(quit:))]
            fn quit(&self, _sender: Option<&AnyObject>) {
                let busy = running(&self.ivars().shared.lock().unwrap()) > 0;
                if busy && read_prefs(&self.ivars().target.base).confirm_quit && !self.sure(true) {
                    return;
                }
                self.ivars().stop.store(true, Ordering::SeqCst);
                self.ivars().downloads.cancel_all();
                self.ivars().status.setTitle(&NSString::from_str(l("◐ 正在退出", "◐ Quitting")));
            }
        }

        unsafe impl NSObjectProtocol for Handler {}

        unsafe impl NSMenuDelegate for Handler {
            #[unsafe(method(menuWillOpen:))]
            fn menuWillOpen(&self, _menu: &NSMenu) {
                // 打开的那一下照最新的次序排好，之后开着时行不再挪
                self.render();
                MENU_OPEN.store(true, Ordering::SeqCst);
            }

            #[unsafe(method(menuDidClose:))]
            fn menuDidClose(&self, _menu: &NSMenu) {
                MENU_OPEN.store(false, Ordering::SeqCst);
            }
        }
    );

    /// 分段控件选的是第几段
    fn segment(sender: &NSControl) -> usize {
        // SAFETY: 发这个动作的是分段控件，`selectedSegment` 答一个整数
        let segment: isize = unsafe { msg_send![sender, selectedSegment] };
        segment.max(0) as usize
    }

    /// 滑杆滑到第几档
    fn stop(sender: &NSControl) -> usize {
        sender.doubleValue().round().max(0.0) as usize
    }

    fn item(mtm: MainThreadMarker, title: &str, action: Option<Sel>) -> Retained<NSMenuItem> {
        // SAFETY: `action` 要么没有，要么是 Handler 上有的方法，目标在调用的一方设
        unsafe {
            NSMenuItem::initWithTitle_action_keyEquivalent(
                mtm.alloc(),
                &NSString::from_str(title),
                action,
                ns_string!(""),
            )
        }
    }

    /// [`SHELL`] 读成一张模板图。系统读不了这份 SVG 时没有：菜单栏上照旧只写字。
    fn icon() -> Option<Retained<NSImage>> {
        let image = NSImage::initWithData(NSImage::alloc(), &NSData::with_bytes(SHELL.as_bytes()))?;
        image.setSize(NSSize::new(16.0, 16.0));
        image.setTemplate(true);
        Some(image)
    }

    /// 一个带下一层的项：返回它和它下面的菜单。
    fn branch(mtm: MainThreadMarker, title: &str) -> (Retained<NSMenuItem>, Retained<NSMenu>) {
        let parent = item(mtm, title, None);
        let menu = NSMenu::new(mtm);
        menu.setAutoenablesItems(false);
        parent.setSubmenu(Some(&menu));
        (parent, menu)
    }

    /// 把一层菜单改成 `lines`：行数没变时只改字，不拆了重建（菜单开着时指着的那一行不动、不闪）。
    fn fill(mtm: MainThreadMarker, menu: &NSMenu, lines: &[String]) {
        if menu.numberOfItems() as usize == lines.len() {
            for (index, line) in lines.iter().enumerate() {
                if let Some(row) = menu.itemAtIndex(index as isize) {
                    row.setTitle(&NSString::from_str(line));
                }
            }
            return;
        }
        menu.removeAllItems();
        for line in lines {
            menu.addItem(&item(mtm, line, None));
        }
    }

    /// 「模型」「请求」「详情」现在叫什么
    fn branch_names() -> [&'static str; 3] {
        [l("模型", "Models"), l("请求", "Requests"), l("详情", "Details")]
    }

    impl Handler {
        /// 「服务」「内存」两页现在该显示的引擎参数：改了还没按「重启引擎」的那一份，没有就是 `tray.json` 里记的。
        fn engine_shown(&self) -> Engine {
            let draft = self.ivars().draft.borrow().as_ref().map(|(_, engine)| engine.clone());
            draft.unwrap_or_else(|| read_engine(&self.ivars().target.base))
        }

        /// 在第 `page` 页改了一项引擎参数：只留在窗口里，不记进 `tray.json`。改回记着的样子就等于没改。
        fn edit(&self, page: usize, change: impl FnOnce(&mut Engine)) {
            let mut engine = self.engine_shown();
            change(&mut engine);
            let kept = read_engine(&self.ivars().target.base);
            *self.ivars().draft.borrow_mut() = (engine != kept).then_some((page, engine));
        }

        /// 改了没按「重启引擎」的丢掉。
        fn forget_draft(&self) {
            self.ivars().draft.borrow_mut().take();
        }

        /// 画设置窗口的各页。一页里只有字和进度变了就原位改；别的变了、换了文字就重画那一页，窗口的大小跟着在看的那一页走。
        /// 让设置窗口里正在填的框把填的交出来（没有哪个框在填就什么都不发生）。它交的时候会进 `press:`、接着画窗口，
        /// 那里面不再让它交第二回。
        fn settle_field(&self) {
            let settling = &self.ivars().settling;
            if !settling.replace(true) {
                self.ivars().window.makeFirstResponder(None);
                settling.set(false);
            }
        }

        fn draw_panel(&self, mtm: MainThreadMarker) {
            self.draw_panel_pass(mtm, true);
        }

        /// 画设置窗口的各页。`settle`：有哪一页要整页重画时，先让正在填的框把填的交出来，再从头画一遍。
        ///
        /// 整页重画会把那一页的控件从窗口里拿掉；框正填着的时候被拿掉，AppKit 当场让它交（发它的动作，进 `press:`）。
        /// 那时这里还借着 `drawn`，`press:` 再借就是程序中止。所以在借之前让它交：它那一次 `press:` 自己会把窗口画好，
        /// 这里手上算好的各页已经是旧的，丢掉重来（第二遍不再让谁交，不会转圈）。
        fn draw_panel_pass(&self, mtm: MainThreadMarker, settle: bool) {
            let ivars = self.ivars();
            let base = &ivars.target.base;
            let state = ivars.shared.lock().unwrap().clone();
            let there = available(&ivars.model_dir);
            let loaded = loaded_models(&state);
            let pending = {
                let mut pending = ivars.pending.lock().unwrap();
                if matches!(state, State::Up(_)) {
                    super::agree(&mut pending, &loaded);
                }
                pending.clone()
            };
            let pinned = remembered(base);
            // 链到别处的模型（`src/found.rs`）文件是链接：算它们指着的
            let size = |id: &str| crate::found::bytes(&ivars.model_dir.join(id));
            let roots = crate::found::last();
            let source = |id: &str| crate::found::source(&ivars.model_dir, id, &roots);
            let up = matches!(state, State::Up(_));
            let local = panel::Local {
                there: &there,
                loaded: &loaded,
                up,
                pending: &pending,
                pinned: &pinned,
                size: &size,
                source: &source,
            };
            let stages = ivars.downloads.stages();
            // 改了没按「重启引擎」的只在改的那一页算数：已经不在那一页了（换页的通知没到也一样）就丢掉
            let selected = ivars.tabs.selectedTabViewItemIndex().max(0) as usize;
            if ivars.draft.borrow().as_ref().is_some_and(|(page, _)| *page != selected) {
                self.forget_draft();
            }
            let engine = self.engine_shown();
            let changed = unapplied(&engine);
            let (active, ceiling) = memory_now(&state);
            let described = [
                panel::general(read_choice(base), read_prefs(base)),
                panel::models(&local, fetch::CATALOG, &stages, &|model| fetch::staged(model, &ivars.model_dir)),
                panel::server(&ivars.target.host, ivars.target.port(), up, &engine, changed),
                panel::memory(active, ceiling, ivars.total_gb, &engine, changed),
                panel::diagnostics(&pulse(&state), std::fs::metadata(log_path(base)).ok().map(|meta| meta.len())),
                panel::about(env!("CARGO_PKG_VERSION")),
            ];
            let target: &AnyObject = self;
            if settle {
                let rebuilt = ivars.drawn.borrow().iter().zip(&described).any(|(sheet, items)| {
                    !sheet
                        .as_ref()
                        .is_some_and(|sheet| sheet.lang == lang() && panel::shape(&sheet.items) == panel::shape(items))
                });
                if rebuilt {
                    self.settle_field();
                    return self.draw_panel_pass(mtm, false);
                }
            }
            let mut drawn = ivars.drawn.borrow_mut();
            for (index, items) in described.into_iter().enumerate() {
                let same =
                    |sheet: &&mut Sheet| sheet.lang == lang() && panel::shape(&sheet.items) == panel::shape(&items);
                if let Some(sheet) = drawn[index].as_mut().filter(same) {
                    let (old, new) = (panel::texts(&sheet.items), panel::texts(&items));
                    for ((old, new), label) in old.iter().zip(&new).zip(&sheet.live.texts) {
                        if old != new {
                            label.setStringValue(&NSString::from_str(new));
                        }
                    }
                    for (level, bar) in panel::levels(&items).iter().zip(&sheet.live.bars) {
                        bar.setDoubleValue(*level);
                    }
                    let (old, new) = (panel::charts(&sheet.items), panel::charts(&items));
                    for ((old, new), picture) in old.iter().zip(&new).zip(&sheet.live.charts) {
                        if old != new {
                            picture.setImage(draw::chart(new).as_deref());
                        }
                    }
                    sheet.items = items;
                    continue;
                }
                let (views, live) = draw::build(mtm, &items, Some(target));
                draw::fill(&ivars.pages[index], &views);
                ivars.controllers[index].setPreferredContentSize(ivars.pages[index].fittingSize());
                drawn[index] = Some(Sheet { lang: lang(), items, live });
            }
            for (item, name) in ivars.tab_items.iter().zip(panel::tab_names()) {
                item.setLabel(&NSString::from_str(name));
            }
            // 在看的那一页多大，窗口就多大
            if let Some(page) = ivars.pages.get(selected) {
                let (fits, now) = (page.fittingSize(), page.frame().size);
                if (fits.width - now.width).abs() > 0.5 || (fits.height - now.height).abs() > 0.5 {
                    ivars.window.setContentSize(fits);
                }
            }
        }

        /// 换一种文字：记下来，菜单和窗口马上换
        fn speak(&self, choice: Choice) {
            if let Err(why) = write_choice(&self.ivars().target.base, choice) {
                eprintln!("luoke-engine: 记不下选的语言：{why}");
            }
            set_lang(resolve(None, choice, &system_languages()));
            self.relabel();
            *self.ivars().shown.borrow_mut() = View::default();
            self.ivars().model_rows.borrow_mut().clear();
        }

        /// 把一个没加载着的模型移到废纸篓，也不再启动时加载它。
        fn trash(&self, id: &str) {
            let ivars = self.ivars();
            let loaded = loaded_models(&ivars.shared.lock().unwrap());
            if !available(&ivars.model_dir).iter().any(|there| there == id) || loaded.iter().any(|(held, _)| held == id)
            {
                return;
            }
            // 指到别处的链接（别的工具下的模型，`src/found.rs`）只拿掉链接：它指着的文件不是这里的，不进废纸篓
            let place = ivars.model_dir.join(id);
            if place.symlink_metadata().is_ok_and(|meta| meta.file_type().is_symlink()) {
                match std::fs::remove_file(&place) {
                    Ok(()) => {
                        // 映射着用时写出来的专家文件跟着删：链接拿掉以后没人用了
                        crate::experts::forget(&ivars.target.base, id);
                        let _ = remember(&ivars.target.base, id, false);
                        ivars.pending.lock().unwrap().remove(id);
                    }
                    Err(why) => eprintln!("luoke-engine: remove the link {id}: {why}"),
                }
                return;
            }
            let Some(path) = place.to_str().map(NSString::from_str) else { return };
            let moved = NSFileManager::defaultManager()
                .trashItemAtURL_resultingItemURL_error(&NSURL::fileURLWithPath(&path), None);
            match moved {
                Ok(()) => {
                    // 映射着用时写出来的专家文件跟着删
                    crate::experts::forget(&ivars.target.base, id);
                    let _ = remember(&ivars.target.base, id, false);
                    ivars.pending.lock().unwrap().remove(id);
                }
                Err(why) => eprintln!("luoke-engine: trash {id}: {}", why.localizedDescription()),
            }
        }

        /// 在访达里显示随包带的许可文件（套成 .app 的在 Resources/ 下，单文件的在可执行文件旁边）。
        fn licenses(&self) {
            let beside = std::env::current_exe().ok().and_then(|exe| exe.parent().map(std::path::Path::to_path_buf));
            let Some(beside) = beside else { return };
            let places = [beside.join("../Resources/LICENSE"), beside.join("LICENSE")];
            if let Some(found) = places.into_iter().find(|place| place.is_file()) {
                open(vec!["-R".into(), found.into()]);
            }
        }

        /// 「重启引擎」：窗口里改了还没记的这时记进 `tray.json`，再让看护的那个线程把子进程停下，照记的参数再起一个。
        /// 加载着的模型会卸掉，点了图钉的起来以后自己加载。有请求在做时先问一句；答了取消的，改的还留在窗口里、不记。
        fn restart(&self) {
            let ivars = self.ivars();
            let busy = running(&ivars.shared.lock().unwrap()) > 0;
            if busy && read_prefs(&ivars.target.base).confirm_quit && !self.sure(false) {
                return;
            }
            let draft = ivars.draft.borrow_mut().take();
            if let Some((_, engine)) = draft {
                if let Err(why) = save_engine(&ivars.target.base, &engine) {
                    eprintln!("luoke-engine: 记不进 tray.json：{why}");
                }
            }
            RESTART.store(true, Ordering::SeqCst);
        }

        /// 有请求在做时退出（`quit`）或者重启引擎：问一句。答「退出」「重启」是 true。
        fn sure(&self, quit: bool) -> bool {
            let Some(mtm) = MainThreadMarker::new() else { return true };
            let alert = NSAlert::new(mtm);
            alert.setMessageText(&NSString::from_str(if quit {
                l("有请求正在生成，仍要退出？", "Requests are still generating. Quit anyway?")
            } else {
                l("有请求正在生成，仍要重启引擎？", "Requests are still generating. Restart the engine anyway?")
            }));
            alert.addButtonWithTitle(&NSString::from_str(if quit {
                l("退出", "Quit")
            } else {
                l("重启", "Restart")
            }));
            alert.addButtonWithTitle(&NSString::from_str(l("取消", "Cancel")));
            #[allow(deprecated)]
            NSApplication::sharedApplication(mtm).activateIgnoringOtherApps(true);
            alert.runModal() == NSAlertFirstButtonReturn
        }

        /// 「模型」那一层第 `index` 行的模型：加载或者卸载。另起线程去问引擎，菜单不等。
        fn command(&self, index: isize, load: bool) {
            let ivars = self.ivars();
            let id = ivars.model_rows.borrow().get(index.max(0) as usize).map(|row| row.id.clone());
            if let Some(id) = id.filter(|id| !id.is_empty()) {
                start(ivars.target.clone(), ivars.pending.clone(), id, load);
                self.render();
            }
        }

        /// 把「模型」那一层画成 `rows`。哪几个模型、各自能做什么都没变时只改字（开着的菜单不闪）；变了就重画。
        fn draw_models(&self, mtm: MainThreadMarker, drawn: &[ModelRow], rows: &[ModelRow]) {
            let menu = &self.ivars().models;
            let same = drawn.len() == rows.len()
                && drawn
                    .iter()
                    .zip(rows)
                    .all(|(old, new)| (&old.id, old.loaded, old.act) == (&new.id, new.loaded, new.act));
            if same {
                for (index, row) in rows.iter().enumerate() {
                    if let Some(entry) = menu.itemAtIndex(index as isize) {
                        entry.setTitle(&NSString::from_str(&row.line));
                    }
                }
                return;
            }
            let target: &AnyObject = self;
            let acting = |title: &str, action: Sel, index: usize| {
                let entry = item(mtm, title, Some(action));
                entry.setTag(index as isize);
                // SAFETY: 目标是弱引用，这个对象活到进程结束；`load:`、`unload:`、`reveal:` 是它的方法
                unsafe { entry.setTarget(Some(target)) };
                entry
            };
            menu.removeAllItems();
            for (index, row) in rows.iter().enumerate() {
                let entry = match row.act {
                    Act::Load => acting(&row.line, sel!(load:), index),
                    Act::Unload => {
                        let entry = item(mtm, &row.line, None);
                        let under = NSMenu::new(mtm);
                        under.setAutoenablesItems(false);
                        under.addItem(&acting(l("卸载", "Unload"), sel!(unload:), index));
                        entry.setSubmenu(Some(&under));
                        entry
                    }
                    Act::Nothing => item(mtm, &row.line, None),
                };
                // SAFETY: `setState:` 收一个整数，1 是打勾、0 是不打
                let _: () = unsafe { msg_send![&*entry, setState: isize::from(row.loaded)] };
                menu.addItem(&entry);
            }
            menu.addItem(&NSMenuItem::separatorItem(mtm));
            menu.addItem(&acting(l("在访达中显示模型目录", "Show Model Folder in Finder"), sel!(reveal:), 0));
        }

        /// 不跟着数变的那些字照现在的文字写一遍，主菜单的宽度重新量。
        fn relabel(&self) {
            let ivars = self.ivars();
            for (branch, name) in ivars.branches.iter().zip(branch_names()) {
                branch.setTitle(&NSString::from_str(name));
            }
            ivars.quit.setTitle(&NSString::from_str(l("退出螺壳引擎", "Quit Luoke Engine")));
            ivars.settings.setTitle(&NSString::from_str(l("设置…", "Settings…")));
            // 宽度照最宽的那一行定下来（见 `widest`）：量一次，之后各行怎么变都不比它宽
            ivars.menu.setMinimumWidth(0.0);
            ivars.status.setTitle(&NSString::from_str(&widest()));
            ivars.menu.setMinimumWidth(ivars.menu.size().width);
            ivars.status.setTitle(ns_string!(""));
        }

        fn render(&self) {
            let Some(mtm) = MainThreadMarker::new() else { return };
            let ivars = self.ivars();
            if ivars.stop.load(Ordering::SeqCst) {
                return;
            }
            let state = ivars.shared.lock().unwrap().clone();
            // 引擎答着的时候才对：它不答时报不上来加载着什么，标记留着
            if matches!(state, State::Up(_)) {
                super::agree(&mut ivars.pending.lock().unwrap(), &loaded_models(&state));
            }
            let mut next = view(&state, &ivars.target.address(), &clock);
            if !read_prefs(&ivars.target.base).show_speed {
                next.title = without_speed(next.title);
            }
            next.title = with_download(next.title, fetch::percent(fetch::CATALOG, &ivars.downloads.stages()));
            let mut shown = ivars.shown.borrow_mut();
            if next.title != shown.title {
                if let Some(button) = ivars.item.button(mtm) {
                    let text = if ivars.pictured { beside_icon(&next.title) } else { &next.title };
                    button.setTitle(&NSString::from_str(text));
                }
            }
            if next.status != shown.status {
                ivars.status.setTitle(&NSString::from_str(&next.status));
            }
            if next.memory != shown.memory {
                ivars.memory.setTitle(&NSString::from_str(&next.memory));
                ivars.memory.setHidden(next.memory.is_empty());
            }
            let up = matches!(state, State::Up(_));
            let rows = model_rows(&next, up, &available(&ivars.model_dir), &ivars.pending.lock().unwrap());
            let mut drawn = ivars.model_rows.borrow_mut();
            if rows != *drawn {
                self.draw_models(mtm, &drawn, &rows);
                *drawn = rows;
            }
            drop(drawn);
            if ivars.window.isVisible() {
                self.draw_panel(mtm);
            } else {
                // 窗口关了：改了没按「重启引擎」的不算数
                self.forget_draft();
            }
            let wanted: Vec<(u64, String)> =
                next.request_ids.iter().copied().zip(next.requests.iter().cloned()).collect();
            let mut rows = ivars.rows.borrow_mut();
            // 菜单开着：画着的行不挪，只改字、往下面接新的；关着：照最新的次序
            let target = if MENU_OPEN.load(Ordering::SeqCst) { frozen(&rows, &wanted) } else { wanted };
            if target != *rows {
                let lines: Vec<String> = target.iter().map(|(_, line)| line.clone()).collect();
                let kept = target.len() >= rows.len()
                    && rows.iter().zip(&target).all(|(old, new)| old.0 == new.0)
                    && ivars.requests.numberOfItems().max(0) as usize == rows.len();
                if kept {
                    // 前面的行还是那几条请求：原位改字，多出来的接在下面
                    // 只问已经画着的那几行：`itemAtIndex` 问到范围外面会抛异常，这一轮后面的（详情）就都不画了
                    let drawn = rows.len();
                    for (index, line) in lines.iter().enumerate() {
                        let row = if index < drawn { ivars.requests.itemAtIndex(index as isize) } else { None };
                        match row {
                            Some(row) => row.setTitle(&NSString::from_str(line)),
                            None => ivars.requests.addItem(&item(mtm, line, None)),
                        }
                    }
                } else {
                    ivars.requests.removeAllItems();
                    for line in &lines {
                        ivars.requests.addItem(&item(mtm, line, None));
                    }
                }
                *rows = target;
            }
            if next.details != shown.details {
                fill(mtm, &ivars.details, &next.details);
            }
            if next.snapshot != shown.snapshot {
                for (branch, name) in ivars.branches.iter().zip(branch_names()) {
                    let title = if next.snapshot.is_empty() { name.to_string() } else { as_of(name, &next.snapshot) };
                    branch.setTitle(&NSString::from_str(&title));
                }
            }
            *shown = next;
        }
    }

    /// 画图标、起事件循环。要在主线程上调；不回来（进程由看护的那个线程结束）。
    pub fn run(
        shared: Arc<Mutex<State>>,
        target: Arc<Target>,
        model_dir: std::path::PathBuf,
        pending: Arc<Pending>,
        downloads: Arc<Downloads>,
        stop: &'static AtomicBool,
    ) -> ! {
        let mtm = MainThreadMarker::new().expect("托盘要画在主线程上");
        let app = NSApplication::sharedApplication(mtm);
        // 不进 Dock、没有主菜单
        app.setActivationPolicy(NSApplicationActivationPolicy::Accessory);

        let status = item(mtm, "", None);
        let memory = item(mtm, "", None);
        memory.setHidden(true);
        // 这几项的字在 `relabel` 里写：换语言时要重写
        let (models_item, models) = branch(mtm, "");
        let (requests_item, requests) = branch(mtm, "");
        let (details_item, details) = branch(mtm, "");
        let settings = item(mtm, "", Some(sel!(settings:)));
        settings.setKeyEquivalent(ns_string!(","));
        let style = NSWindowStyleMask::Titled | NSWindowStyleMask::Closable | NSWindowStyleMask::Miniaturizable;
        let frame = NSRect::new(NSPoint::new(0.0, 0.0), NSSize::new(draw::WIDTH + 52.0, 300.0));
        // SAFETY: 在主线程上建一个普通的窗口；关掉时不释放（`setReleasedWhenClosed(false)`），留着下次再显示
        let window = unsafe {
            let window = NSWindow::initWithContentRect_styleMask_backing_defer(
                mtm.alloc(),
                frame,
                style,
                NSBackingStoreType::Buffered,
                true,
            );
            window.setReleasedWhenClosed(false);
            window
        };
        // 几页排成工具栏上的一排图标（系统设置的样子），点哪个换哪页
        let tabs = NSTabViewController::new(mtm);
        tabs.setTabStyle(NSTabViewControllerTabStyle::Toolbar);
        let pages: [Retained<NSStackView>; TABS] = std::array::from_fn(|_| draw::page(mtm));
        let controllers: [Retained<NSViewController>; TABS] = std::array::from_fn(|index| {
            let controller = NSViewController::new(mtm);
            controller.setView(&pages[index]);
            controller
        });
        let tab_items: [Retained<NSTabViewItem>; TABS] = std::array::from_fn(|index| {
            let tab = NSTabViewItem::tabViewItemWithViewController(&controllers[index]);
            let symbol = NSString::from_str(panel::TAB_SYMBOLS[index]);
            tab.setImage(NSImage::imageWithSystemSymbolName_accessibilityDescription(&symbol, None).as_deref());
            tab.setLabel(&NSString::from_str(panel::tab_names()[index]));
            tabs.addTabViewItem(&tab);
            tab
        });
        window.setContentViewController(Some(&tabs));
        let quit = item(mtm, "", Some(sel!(quit:)));
        quit.setKeyEquivalent(ns_string!("q"));

        let menu = NSMenu::new(mtm);
        menu.setAutoenablesItems(false);
        menu.addItem(&status);
        menu.addItem(&memory);
        menu.addItem(&NSMenuItem::separatorItem(mtm));
        menu.addItem(&models_item);
        menu.addItem(&requests_item);
        menu.addItem(&details_item);
        menu.addItem(&NSMenuItem::separatorItem(mtm));
        menu.addItem(&settings);
        menu.addItem(&quit);

        let bar_item = NSStatusBar::systemStatusBar().statusItemWithLength(VARIABLE_LENGTH);
        bar_item.setMenu(Some(&menu));
        let pictured = match (icon(), bar_item.button(mtm)) {
            (Some(image), Some(button)) => {
                button.setImage(Some(&image));
                true
            }
            _ => false,
        };

        let handler: Retained<Handler> = {
            let this = mtm.alloc::<Handler>().set_ivars(Ivars {
                item: bar_item,
                pictured,
                status,
                memory,
                models,
                requests,
                details,
                branches: [models_item, requests_item, details_item],
                settings,
                window,
                tabs,
                tab_items,
                controllers,
                pages,
                drawn: RefCell::new(std::array::from_fn(|_| None)),
                settling: Cell::new(false),
                draft: RefCell::new(None),
                downloads,
                quit,
                menu: menu.clone(),
                target,
                model_dir,
                pending,
                model_rows: RefCell::new(Vec::new()),
                shared,
                shown: RefCell::new(View::default()),
                rows: RefCell::new(Vec::new()),
                total_gb: crate::bench::sysctl_int("hw.memsize").unwrap_or(0) >> 30,
                stop,
            });
            // SAFETY: NSObject 的 init 没有参数，总成功
            unsafe { msg_send![super(this), init] }
        };
        let target: &AnyObject = &handler;
        // SAFETY: 目标是弱引用，`handler` 活到进程结束；`quit:`、`settings:` 是它的方法
        unsafe {
            handler.ivars().quit.setTarget(Some(target));
            handler.ivars().settings.setTarget(Some(target));
        }
        menu.setDelegate(Some(ProtocolObject::from_ref(&*handler)));
        // 设置窗口换页时叫 `handler` 一声（`observeValueForKeyPath:…`）
        // SAFETY: `handler` 和 `tabs` 都活到进程结束；`selectedTabViewItemIndex` 是 NSTabViewController 的属性
        unsafe {
            let _: () = msg_send![
                &*handler.ivars().tabs,
                addObserver: &*handler,
                forKeyPath: ns_string!("selectedTabViewItemIndex"),
                options: 0usize,
                context: std::ptr::null_mut::<std::ffi::c_void>(),
            ];
        }
        handler.relabel();
        handler.render();
        // 菜单开着时事件循环在跟踪模式里：定时器要放进 common modes 才照样走
        // SAFETY: `tick:` 是 `handler` 的方法，参数是定时器
        unsafe {
            let timer =
                NSTimer::timerWithTimeInterval_target_selector_userInfo_repeats(1.0, target, sel!(tick:), None, true);
            NSRunLoop::currentRunLoop().addTimer_forMode(&timer, NSRunLoopCommonModes);
        }
        app.run();
        // 事件循环不该回来；回来了也留着进程，等看护的线程结束它
        loop {
            std::thread::park();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(time: u64) -> String {
        format!("t{time}")
    }

    fn request(seq: u64, at: u64, result: &str, first: Option<f64>, total: f64) -> Value {
        json!({"seq": seq, "at": at, "kind": "chat", "model": "m", "result": result, "first_ms": first, "total_ms": total})
    }

    fn metrics(running: u64, samples: Value, requests: Vec<Value>) -> Value {
        json!({
            "object": "metrics", "version": "0.1.8", "now": 1000, "uptime_s": 3725, "running": running,
            "totals": {"requests": requests.len(), "prompt_tokens": 1200, "completion_tokens": 340},
            "requests": requests, "samples": samples,
            "models": [{"id": "Qwen4", "weight_bytes": 14_066_220_441u64, "running": running, "waiting": 0}],
            "memory": {"active_bytes": 17_716_740_096u64, "ceiling_bytes": 51_539_607_552u64},
        })
    }

    #[test]
    fn before_the_engine_answers_and_after_it_stops() {
        let starting = view(&State::Starting, "127.0.0.1:8000", &at);
        assert_eq!((starting.title.as_str(), starting.status.as_str()), ("螺壳 …", "◐ 引擎启动中"));
        assert!(starting.memory.is_empty() && starting.models.is_empty());
        let down = view(&State::Down(Why::Unreachable), "127.0.0.1:8000", &at);
        assert_eq!((down.title.as_str(), down.status.as_str()), ("螺壳 ✕", "✕ 连不上引擎"));
        assert_eq!(down.details, ["监听　127.0.0.1:8000"]);
    }

    #[test]
    fn why_there_are_no_numbers_is_said_exactly() {
        let status = |why| view(&State::Down(why), "a", &at).status;
        assert_eq!(status(Why::NoKey), "✕ 读不到 settings.json 里的密钥");
        assert_eq!(status(Why::Refused), "✕ 引擎无法识别 settings.json 里的密钥");
        assert_eq!(status(Why::Odd(Some(500))), "✕ 引擎答复异常（HTTP 500）");
        assert_eq!(status(Why::Odd(None)), "✕ 引擎答复异常");
        assert_eq!(view(&State::Down(Why::Refused), "a", &at).title, "螺壳 ✕");
    }

    /// 夹具：引擎里出错的、被并批拒掉的请求没法用合成请求稳定地造出来，这里拿一份合成的 `/v1/metrics` 量它们显示成什么。
    #[test]
    fn failed_and_refused_requests_from_a_made_up_answer() {
        let mut requests = vec![
            request(1, 960, "error", None, 35.0),
            request(2, 970, "refused", None, 4.0),
            request(3, 980, "error", Some(120.0), 2500.0),
            request(4, 990, "tool_calls", Some(80.0), 700.0),
        ];
        requests[1]["kind"] = json!("decide");
        let mut m = metrics(0, json!([]), requests);
        m["totals"] =
            json!({"requests": 4, "failed": 2, "cancelled": 0, "prompt_tokens": 400, "completion_tokens": 90});
        let v = view(&State::Up(m), "a", &at);
        assert_eq!(
            v.requests,
            [
                "t990　#4　对话　完成（调工具）　700 ms",
                "t980　#3　对话　失败　2.50 s",
                "t970　#2　读概率　已拒绝　4 ms",
                "t960　#1　对话　失败　35 ms",
            ]
        );
        // 被拒的和出错的在详情里都算在「失败」里；没出字就结束的不进首 token 延迟
        assert_eq!(v.details[3], "近 5 分钟　4 条请求");
        assert_eq!(v.details[4], "完成 1 · 输出截断 0 · 失败 3 · 已取消 0");
        assert_eq!(v.details[5], "首 token 延迟　100 ms");
        // 引擎没见过的结果照原样写出来，不吞掉
        let v = view(&State::Up(metrics(0, json!([]), vec![request(1, 990, "something_new", None, 1.0)])), "a", &at);
        assert_eq!(v.requests, ["t990　#1　对话　something_new　1 ms"]);
    }

    /// 加载、卸载做成以后标记留到引擎报上来对上为止；没做成的原因一直留着
    #[test]
    fn a_mark_stays_until_the_engine_reports_it() {
        let mut pending = HashMap::new();
        pending.insert("a".to_string(), Doing::Loading);
        pending.insert("b".to_string(), Doing::Unloading);
        pending.insert("c".to_string(), Doing::Failed("x".into()));
        let b = [("b".to_string(), 1u64)];
        agree(&mut pending, &b);
        assert_eq!(pending.len(), 3);
        let a = [("a".to_string(), 1u64)];
        agree(&mut pending, &a);
        assert_eq!(pending.into_iter().collect::<Vec<_>>(), [("c".to_string(), Doing::Failed("x".into()))]);
    }

    #[test]
    fn open_menu_drops_the_rows_when_there_is_nothing_to_show() {
        let row = |id: u64, line: &str| (id, line.to_string());
        let shown = vec![row(4, "进行中 8939 token"), row(3, "#3"), row(2, "#2"), row(1, "#1")];
        let none: Vec<(u64, String)> = Vec::new();
        // 密钥对不上、连不上、没应答又没有数：这一层现在一行都没有，菜单开着也不留旧行
        assert_eq!(frozen(&shown, &[]), none);
        // 之后又有数了：照现在的次序画，不按号重排
        let back = vec![row(4, "进行中 9000 token"), row(3, "#3"), row(2, "#2"), row(1, "#1")];
        assert_eq!(frozen(&[], &back), back);
        // 从头到尾经一遍 view：有数 → 密钥对不上 → 没应答（没有数）→ 又有数
        let mut m = metrics(1, json!([]), vec![request(1, 900, "stop", Some(100.0), 900.0)]);
        m["active"] =
            json!([{"id": 2, "at": 930, "kind": "chat", "model": "m", "stream": true, "completion_tokens": 5}]);
        let rows = |state: &State| -> Vec<(u64, String)> {
            let v = view(state, "a", &at);
            v.request_ids.iter().copied().zip(v.requests.iter().cloned()).collect()
        };
        let live = rows(&State::Up(m.clone()));
        assert_eq!(live.len(), 2);
        let mut drawn = frozen(&[], &live);
        for state in [State::Down(Why::Refused), State::Down(Why::Silent(12)), State::Down(Why::Unreachable)] {
            drawn = frozen(&drawn, &rows(&state));
            assert_eq!(drawn, none, "{state:?}");
        }
        assert_eq!(frozen(&drawn, &rows(&State::Up(m.clone()))), live);
        // 没应答但有数：行一条不少，留在原位
        assert_eq!(frozen(&live, &rows(&State::Stale { seconds: 12, last: m })), live);
    }

    /// 图标旁的字：名字去掉，别的照旧；不带名字的原样。图标的那份 SVG 是一条填实的路径，不带描边、不写死大小。
    #[test]
    fn beside_the_icon_the_name_is_left_out() {
        assert_eq!(
            (beside_icon("螺壳"), beside_icon("螺壳 118"), beside_icon("螺壳 …"), beside_icon("螺壳 ✕")),
            ("", "118", "…", "✕")
        );
        assert_eq!(beside_icon("118"), "118");
        assert!(SHELL.starts_with("<svg ") && SHELL.trim_end().ends_with("</svg>"));
        assert!(SHELL.contains("viewBox=") && SHELL.contains("fill-rule=\"evenodd\"") && !SHELL.contains("stroke"));
        assert_eq!(SHELL.matches("<path ").count(), 1);
    }

    #[test]
    fn rows_stay_where_they_are_while_the_menu_is_open() {
        let row = |id: u64, line: &str| (id, line.to_string());
        let shown = vec![row(7, "进行中 a"), row(5, "#3 完成"), row(4, "#2 完成")];
        // 7 做完了、来了 8 和 9、4 已经排不进最近的几条：7 在原位变成做完的，5、4 不动，新的接在下面（早开始的在前）
        let next = vec![row(9, "进行中 c"), row(8, "进行中 b"), row(7, "#4 输出截断"), row(5, "#3 完成")];
        assert_eq!(
            frozen(&shown, &next),
            [row(7, "#4 输出截断"), row(5, "#3 完成"), row(4, "#2 完成"), row(8, "进行中 b"), row(9, "进行中 c")]
        );
        // 什么都没变就是原样
        assert_eq!(frozen(&shown, &shown), shown);
        // 画着的是「还没有请求」那一行：没有可保的，照新的来
        assert_eq!(frozen(&[row(0, "还没有请求")], &next), next);
        assert_eq!(frozen(&shown, &[row(0, "还没有请求")]), [row(0, "还没有请求")]);
    }

    #[test]
    fn each_request_row_says_which_request_it_is() {
        let mut m = metrics(
            1,
            json!([]),
            vec![request(1, 900, "stop", Some(100.0), 900.0), request(2, 950, "stop", None, 20.0)],
        );
        m["requests"][0]["id"] = json!(11);
        m["requests"][1]["id"] = json!(13);
        m["active"] =
            json!([{"id": 12, "at": 930, "kind": "chat", "model": "m", "stream": true, "completion_tokens": 5}]);
        let v = view(&State::Up(m), "a", &at);
        assert_eq!(v.request_ids, [12, 13, 11]);
        assert_eq!(v.request_ids.len(), v.requests.len());
        let v = view(&State::Up(metrics(0, json!([]), vec![])), "a", &at);
        assert_eq!((v.requests, v.request_ids), (vec!["还没有请求".to_string()], vec![0]));
    }

    /// 一行大致有多宽：汉字和全角符号算两格，别的算一格。
    fn cells(line: &str) -> usize {
        line.chars().map(|c| if c.is_ascii() { 1 } else { 2 }).sum()
    }

    #[test]
    fn no_line_of_the_main_menu_is_wider_than_the_one_its_width_is_set_by() {
        let clock = |_: u64| "23:59:59".to_string();
        let busy = metrics(12, json!([[999, 99_999, 12]]), vec![]);
        let mut states = vec![
            State::Starting,
            State::Up(metrics(0, json!([]), vec![])),
            State::Up(busy.clone()),
            State::Down(Why::Unreachable),
            State::Down(Why::NoKey),
            State::Down(Why::Refused),
            State::Down(Why::Odd(Some(503))),
            State::Down(Why::Odd(None)),
        ];
        for seconds in [10, 59, 60, 3599, 3600, 86_399] {
            states.push(State::Down(Why::Silent(seconds)));
            states.push(State::Stale { seconds, last: busy.clone() });
        }
        let limit = cells(&widest());
        for state in &states {
            let v = view(state, "127.0.0.1:8000", &clock);
            for line in [&v.status, &v.memory] {
                assert!(cells(line) <= limit, "{line}（{}）比定宽度的那一行（{limit}）宽", cells(line));
            }
            // 三项的名字带上时刻也短得多
            assert!(cells(&format!("请求（{} 时）", v.snapshot)) < limit);
        }
        // 没有应答、带着时刻的那一行就是照这个样子写的
        let v = view(&State::Stale { seconds: 86_399, last: busy }, "127.0.0.1:8000", &clock);
        assert_eq!(v.status, "◐ 引擎 23 小时 59 分没有应答 · 下面是 23:59:59 的数");
        assert_eq!(cells(&v.status), limit);
    }

    #[test]
    fn the_engine_is_asked_every_second_while_it_starts_or_the_menu_is_open_and_every_five_otherwise() {
        assert_eq!(pause(true, false), Duration::from_secs(1));
        assert_eq!(pause(true, true), Duration::from_secs(1));
        assert_eq!(pause(false, true), Duration::from_secs(1));
        assert_eq!(pause(false, false), Duration::from_secs(5));
    }

    #[test]
    fn a_silent_engine_keeps_the_last_look_only_for_a_while() {
        let up = State::Up(metrics(1, json!([[999, 206, 1]]), vec![]));
        let short = Duration::from_secs(9);
        // 头一阵：留着上一次的样子
        assert_eq!(next(Asked::Busy, &up, true, short), up);
        // 久了：照实说，不再写停下前的「生成中 206 token/s」；行照最后一次的留在原位，标明是哪一刻的
        let State::Up(last) = &up else { unreachable!() };
        let silent = next(Asked::Busy, &up, true, Duration::from_secs(12));
        assert_eq!(silent, State::Stale { seconds: 12, last: last.clone() });
        let (live, v) = (view(&up, "127.0.0.1:8000", &at), view(&silent, "127.0.0.1:8000", &at));
        assert_eq!((v.title.as_str(), v.status.as_str()), ("螺壳 …", "◐ 引擎 12 秒没有应答 · 下面是 t1000 的数"));
        assert_eq!(v.snapshot, "t1000");
        assert_eq!(v.memory, format!("{}（t1000 时）", live.memory));
        assert_eq!(
            (&v.models, &v.requests, &v.request_ids, &v.details),
            (&live.models, &live.requests, &live.request_ids, &live.details)
        );
        assert_eq!(live.snapshot, "");
        // 已经在说没有应答了，再没应答就接着说（秒数跟着走，数还是那一刻的），不退回上一次的样子
        let longer = next(Asked::Busy, &silent, true, Duration::from_secs(75));
        assert_eq!(longer, State::Stale { seconds: 75, last: last.clone() });
        assert_eq!(view(&longer, "a", &at).status, "◐ 引擎 1 分 15 秒没有应答 · 下面是 t1000 的数");
        // 手上没有它答过的数（上一次是密钥对不上、连不上这些）：不留旧数，只说没有应答
        let bare = next(Asked::Busy, &State::Down(Why::Refused), true, Duration::from_secs(12));
        assert_eq!(bare, State::Down(Why::Silent(12)));
        let v = view(&bare, "127.0.0.1:8000", &at);
        assert_eq!((v.title.as_str(), v.status.as_str()), ("螺壳 …", "◐ 引擎 12 秒没有应答"));
        assert!(v.requests.is_empty() && v.models.is_empty() && v.snapshot.is_empty());
        // 没应答以后变成连不上、密钥对不上：旧数不再画
        for why in [Why::Unreachable, Why::Refused, Why::NoKey, Why::Odd(Some(500))] {
            let down = next(Asked::Failed(why), &silent, true, Duration::ZERO);
            assert_eq!(down, State::Down(why));
            assert!(view(&down, "a", &at).requests.is_empty());
        }
        // 一答就回来
        assert_eq!(
            next(Asked::Got(json!({"running": 0})), &silent, true, Duration::ZERO),
            State::Up(json!({"running": 0}))
        );
        // 还没答过的时候没应答、连不上都算还在起；密钥的事不算
        assert_eq!(next(Asked::Busy, &State::Starting, false, Duration::from_secs(60)), State::Starting);
        assert_eq!(next(Asked::Failed(Why::Unreachable), &State::Starting, false, Duration::ZERO), State::Starting);
        assert_eq!(
            next(Asked::Failed(Why::Refused), &State::Starting, false, Duration::ZERO),
            State::Down(Why::Refused)
        );
        assert_eq!(next(Asked::Failed(Why::Unreachable), &up, true, Duration::ZERO), State::Down(Why::Unreachable));
    }

    #[test]
    fn requests_in_progress_come_first() {
        let mut m = metrics(2, json!([]), vec![request(1, 900, "stop", Some(100.0), 900.0)]);
        m["active"] = json!([
            {"at": 930, "kind": "chat", "model": "m", "stream": true, "completion_tokens": 2082},
            {"at": 985, "kind": "chat", "model": "m", "stream": false, "completion_tokens": 0},
            {"at": 997, "kind": "decide", "model": "m", "stream": false, "completion_tokens": 0},
        ]);
        let v = view(&State::Up(m), "a", &at);
        assert_eq!(
            v.requests,
            [
                "t997　进行中　读概率　已 3 秒",
                "t985　进行中　对话　还没出字　已 15 秒",
                "t930　进行中　对话　2082 token　已 1 分 10 秒",
                "t900　#1　对话　完成　900 ms",
            ]
        );
        // 在做的不算进近 5 分钟的统计
        assert_eq!(v.details[3], "近 5 分钟　1 条请求");
    }

    #[test]
    fn idle_engine_says_so_and_shows_no_speed() {
        let v = view(&State::Up(metrics(0, json!([[999, 80, 1]]), vec![])), "127.0.0.1:8000", &at);
        assert_eq!(v.title, "螺壳");
        assert_eq!(v.status, "● 引擎运行中 · 无生成");
        assert_eq!(v.memory, "引擎内存　16.5 GB / 上限 48 GB");
        assert_eq!(v.models, ["Qwen4　13.1 GB"]);
        assert_eq!(v.requests, ["还没有请求"]);
        assert_eq!(v.details[0], "版本　0.1.8");
        assert_eq!(v.details[1], "已运行　1 小时 2 分");
        assert_eq!(v.details[2], "监听　127.0.0.1:8000");
        assert_eq!(v.details[5], "首 token 延迟　—");
    }

    #[test]
    fn generating_shows_the_last_whole_second() {
        // 现在是 1000：看 999 那一秒的数，不看还没过完的 1000
        let samples = json!([[998, 50, 1], [999, 118, 2], [1000, 7, 2]]);
        let v = view(&State::Up(metrics(2, samples, vec![])), "a", &at);
        assert_eq!(v.title, "螺壳 118");
        assert_eq!(v.status, "● 生成中　118 token/s");
        assert_eq!(v.models, ["Qwen4　13.1 GB　2 运行中"]);
        // 在读提示词、还没出字：不写 0 token/s
        let v = view(&State::Up(metrics(1, json!([[998, 50, 1]]), vec![])), "a", &at);
        assert_eq!((v.title.as_str(), v.status.as_str()), ("螺壳", "● 生成中　1 个请求"));
    }

    /// 英文：同一份答复，每一处字都换；挑哪种文字照环境变量、再照系统首选的第一种语言。
    #[test]
    fn the_same_answer_in_english() {
        LANG_HERE.with(|here| here.set(Some(Lang::En)));
        let samples = json!([[998, 50, 1], [999, 118, 2], [1000, 7, 2]]);
        let v = view(&State::Up(metrics(2, samples, vec![])), "a", &at);
        assert_eq!((v.title.as_str(), v.status.as_str()), ("Luoke 118", "● Generating  118 token/s"));
        assert_eq!(v.models, ["Qwen4  13.1 GB  2 running"]);
        assert_eq!((beside_icon("Luoke 118"), beside_icon("Luoke"), beside_icon("Luoke ✕")), ("118", "", "✕"));
        let v = view(&State::Up(metrics(1, json!([[998, 50, 1]]), vec![])), "a", &at);
        assert_eq!((v.title.as_str(), v.status.as_str()), ("Luoke", "● Generating  1 request"));
        let requests = vec![request(5, 990, "cancelled", Some(300.0), 650.0), request(6, 995, "length", None, 1250.0)];
        let mut m = metrics(0, json!([]), requests);
        m["memory"]["ceiling_bytes"] = Value::Null;
        m["models"] = json!([]);
        let v = view(&State::Up(m.clone()), "127.0.0.1:8000", &at);
        assert_eq!(
            (v.status.as_str(), v.memory.as_str()),
            ("● Engine running · idle", "Engine memory  16.5 GB / no limit")
        );
        assert_eq!(v.models, ["No model loaded"]);
        assert_eq!(v.requests, ["t995  #6  chat  truncated  1.25 s", "t990  #5  chat  cancelled  650 ms"]);
        assert_eq!(v.details[2], "Listening  127.0.0.1:8000");
        assert_eq!(v.details[3], "Last 5 minutes  2 requests");
        assert_eq!(v.details[4], "Done 0 · truncated 1 · failed 0 · cancelled 1");
        assert!(v.details[5].starts_with("Time to first token  300 ms"));
        let stale = view(&State::Stale { seconds: 75, last: m }, "a", &at);
        assert_eq!(stale.title, "Luoke …");
        assert_eq!(stale.status, format!("◐ No answer for 1 min 15 s · figures below are from {}", stale.snapshot));
        assert!(stale.memory.ends_with(&format!(" (at {})", stale.snapshot)));
        let starting = view(&State::Starting, "a", &at);
        assert_eq!((starting.title.as_str(), starting.status.as_str()), ("Luoke …", "◐ Engine starting"));
        assert_eq!(view(&State::Down(Why::Unreachable), "a", &at).status, "✕ Cannot reach the engine");
        assert_eq!(
            view(&State::Down(Why::Odd(Some(500))), "a", &at).status,
            "✕ Unexpected answer from the engine (HTTP 500)"
        );
        assert_eq!(lasted(7440), "2 h 4 min");
        // 这个线程以外照旧是中文
        assert_eq!(std::thread::spawn(|| lasted(42)).join().unwrap(), "42 秒");

        let list = |tags: &[&str]| tags.iter().map(|tag| tag.to_string()).collect::<Vec<String>>();
        assert_eq!(pick(None, &list(&["zh-Hans-CN", "en-US"])), Lang::Zh);
        assert_eq!(pick(None, &list(&["en-US", "zh-Hans-CN"])), Lang::En);
        assert_eq!(pick(None, &list(&["ja-JP", "zh-Hans-CN"])), Lang::En);
        assert_eq!(pick(None, &[]), Lang::Zh);
        assert_eq!(pick(Some("en"), &list(&["zh-Hans-CN"])), Lang::En);
        assert_eq!(pick(Some("zh_CN.UTF-8"), &list(&["en-US"])), Lang::Zh);
        assert_eq!(pick(Some("klingon"), &list(&["en-US"])), Lang::En);

        // 菜单里选的记在文件里：环境变量在它前面，它在系统的首选语言前面；文件里别的键留着
        let base = std::env::temp_dir().join(format!("luoke-engine-tray-prefs-{}", std::process::id()));
        fs::create_dir_all(&base).unwrap();
        assert_eq!(read_choice(&base), Choice::System);
        write_choice(&base, Choice::Fixed(Lang::En)).unwrap();
        assert_eq!(read_choice(&base), Choice::Fixed(Lang::En));
        fs::write(base.join(PREFS), r#"{"language": "zh", "other": 7}"#).unwrap();
        assert_eq!(read_choice(&base), Choice::Fixed(Lang::Zh));
        write_choice(&base, Choice::System).unwrap();
        assert_eq!(fs::read_to_string(base.join(PREFS)).unwrap(), r#"{"language":"system","other":7}"#);
        assert_eq!(read_choice(&base), Choice::System);
        fs::write(base.join(PREFS), "not json").unwrap();
        assert_eq!(read_choice(&base), Choice::System);
        assert_eq!(fs::read_dir(&base).unwrap().count(), 1);
        fs::remove_dir_all(&base).unwrap();

        // 「模型」那一层：加载着的在前、能卸载；目录里没加载的能加载；在做的不能点；没做成的写着原因、还能再点
        let mut m = metrics(0, json!([]), vec![]);
        let v = view(&State::Up(m.clone()), "a", &at);
        assert_eq!(v.model_ids, ["Qwen4"]);
        let there = list(&["Qwen4", "small", "tiny"]);
        let mut pending = HashMap::new();
        pending.insert("small".to_string(), Doing::Loading);
        pending.insert("tiny".to_string(), Doing::Failed("too big".into()));
        let rows = model_rows(&v, true, &there, &pending);
        let seen: Vec<(&str, &str, bool, Act)> =
            rows.iter().map(|r| (r.id.as_str(), r.line.as_str(), r.loaded, r.act)).collect();
        assert_eq!(
            seen,
            [
                ("Qwen4", "Qwen4  13.1 GB", true, Act::Unload),
                ("small", "small  loading…", false, Act::Nothing),
                ("tiny", "tiny  load failed: too big", false, Act::Load),
            ]
        );
        pending.insert("Qwen4".to_string(), Doing::Unloading);
        assert_eq!(model_rows(&v, true, &there, &pending)[0].line, "Qwen4  13.1 GB  unloading…");
        assert_eq!(model_rows(&v, true, &there, &pending)[0].act, Act::Nothing);
        // 不显示速度：只是一个数的拿掉，别的留着；开关没记过都是开，记了照记的
        assert_eq!(without_speed("Luoke 118".into()), "Luoke");
        assert_eq!(
            (without_speed("Luoke …".into()), without_speed("Luoke".into())),
            ("Luoke …".to_string(), "Luoke".to_string())
        );
        let up = State::Up(metrics(2, json!([]), vec![]));
        assert_eq!((loaded_models(&up), running(&up)), (vec![("Qwen4".to_string(), 14_066_220_441)], 2));
        assert_eq!((loaded_models(&State::Starting), running(&State::Starting)), (vec![], 0));
        let home = std::env::temp_dir().join(format!("luoke-engine-tray-prefs-{}", std::process::id()));
        fs::create_dir_all(&home).unwrap();
        let all = Prefs { show_speed: true, autoload: true, confirm_quit: true };
        assert_eq!(read_prefs(&home), all);
        write_pref(&home, AUTOLOAD, false).unwrap();
        assert_eq!(read_prefs(&home), Prefs { autoload: false, ..all });
        // 引擎参数：没记过的不带参数；记了的接在命令行后面；拿掉一项别的留着；占着的端口这次不用
        let b = Path::new("/b");
        assert_eq!((read_engine(&home), Engine::default().flags(b)), (Engine::default(), Vec::<String>::new()));
        write_engine(&home, PORT, Some(json!(9000))).unwrap();
        write_engine(&home, EXPERTS_GB, Some(json!(6))).unwrap();
        write_engine(&home, DISK_MB, Some(json!(0))).unwrap();
        write_engine(&home, IMAGES, Some(json!(false))).unwrap();
        let kept = read_engine(&home);
        // 专家那几个接在最后：命令行上照机器补过的默认（`app::prepare`）被它盖过
        assert_eq!(
            kept.flags(b),
            [
                "--port",
                "9000",
                "--prefix-disk-mb",
                "0",
                "--no-images",
                "--qwen4-experts-dir",
                "/b/experts",
                "--qwen4-experts-gb",
                "6"
            ]
        );
        assert_eq!(read_prefs(&home), Prefs { autoload: false, ..all });
        // 记成 0 是全部常驻：带的是把前面的映射盖掉的那个开关
        write_engine(&home, EXPERTS_GB, Some(json!(0))).unwrap();
        assert_eq!(read_engine(&home).flags(b).last().map(String::as_str), Some("--qwen4-experts-in-memory"));
        // 以前记的内存上限（`memory_guard_gb`）不再用：留在文件里也不带进参数
        write_engine(&home, "memory_guard_gb", Some(json!(48))).unwrap();
        assert!(!read_engine(&home).flags(b).iter().any(|flag| flag == "--memory-guard-gb"));
        write_engine(&home, EXPERTS_GB, None).unwrap();
        assert_eq!(read_engine(&home), Engine { experts_gb: None, ..kept.clone() });
        let held = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let taken = held.local_addr().unwrap().port();
        write_engine(&home, PORT, Some(json!(taken))).unwrap();
        assert_eq!((read_engine(&home).port, usable(&home, "127.0.0.1").port), (Some(taken), None));
        assert!(!free("127.0.0.1", taken));
        // 改了还没重启：记的和子进程起来时用的不一样
        started(read_engine(&home), false);
        assert!(!unapplied(&read_engine(&home)));
        write_engine(&home, LANES, Some(json!(2))).unwrap();
        assert!(unapplied(&read_engine(&home)));
        // 窗口里改了还没记的那一份也这样比；按了「重启引擎」整份记下：有数的记上，没有的拿掉，接受图片只在不接受时记
        let before = fs::read_to_string(home.join(PREFS)).unwrap();
        let edited = Engine { experts_gb: Some(8), lanes: None, images: Some(true), ..read_engine(&home) };
        assert!(unapplied(&edited));
        assert_eq!(read_engine(&home).experts_gb, None);
        save_engine(&home, &edited).unwrap();
        assert_eq!(read_engine(&home), Engine { images: None, ..edited.clone() });
        save_engine(&home, &Engine { images: Some(false), ..edited.clone() }).unwrap();
        assert_eq!(read_engine(&home).images, Some(false));
        fs::write(home.join(PREFS), before).unwrap();
        let state = State::Up(metrics(0, json!([]), vec![]));
        assert_eq!(memory_now(&state), (17_716_740_096, Some(51_539_607_552)));
        assert_eq!(memory_now(&State::Starting), (0, None));
        // 「诊断」的数：曲线画到上一整秒，没出字的秒是 0；没答过的全是 0；日志只取最后几行；诊断信息里有状态和改过的参数
        let mut beating = metrics(1, json!([]), vec![]);
        let now = beating["now"].as_u64().unwrap();
        beating["samples"] = json!([[now - CHART_S - 1, 9, 1], [now - CHART_S, 7, 1], [now - 1, 118, 1], [now, 5, 1]]);
        let beat = pulse(&State::Up(beating.clone()));
        assert_eq!((beat.rate, beat.series.len(), beat.series[0], beat.series[119]), (118, 120, 7.0, 118.0));
        assert_eq!(beat.series.iter().filter(|tokens| **tokens > 0.0).count(), 2);
        assert_eq!(pulse(&State::Stale { seconds: 20, last: beating }).rate, 0);
        assert_eq!(pulse(&State::Starting), Pulse { series: vec![0.0; 120], ..Pulse::default() });
        let log = home.join("engine.log");
        fs::write(&log, "a\nb\nc\n").unwrap();
        assert_eq!((tail(&log, 2), tail(&home.join("none"), 2)), ("b\nc".to_string(), String::new()));
        let told = report(&view(&state, "127.0.0.1:8000", &at), &read_engine(&home), "b\nc");
        assert!(told.contains("--max-concurrent-requests 2") && told.ends_with("engine.log:\nb\nc"), "{told}");
        assert!(told.contains("127.0.0.1:8000"));
        // 日志里的家目录换成 ~：用户名不进诊断信息
        let line = "on http://127.0.0.1:8000 models=/Users/user/Library/Application Support/LuokeEngine/models";
        assert_eq!(
            without_home(line, Path::new("/Users/user")),
            "on http://127.0.0.1:8000 models=~/Library/Application Support/LuokeEngine/models"
        );
        assert_eq!(
            (without_home(line, Path::new("")), without_home(line, Path::new("/"))),
            (line.to_string(), line.to_string())
        );
        fs::remove_dir_all(&home).unwrap();
        assert_eq!(with_download("Luoke 118".into(), Some(37)), "Luoke 118 ↓37%");
        assert_eq!((beside_icon("Luoke ↓37%"), with_download("Luoke".into(), None)), ("↓37%", "Luoke".to_string()));
        // 引擎不答时目录里的照样列着，但不能点
        let down = view(&State::Starting, "a", &at);
        assert_eq!(model_rows(&down, false, &list(&["small"]), &HashMap::new())[0].act, Act::Nothing);
        m["models"] = json!([]);
        let none = model_rows(&view(&State::Up(m), "a", &at), true, &[], &HashMap::new());
        assert_eq!(
            (none.len(), none[0].line.as_str(), none[0].act),
            (1, "No models in the model folder", Act::Nothing)
        );
        assert_eq!(escaped("Qwen3.5-0.8B_x~"), "Qwen3.5-0.8B_x~");
        assert_eq!(escaped("a b/模"), "a%20b%2F%E6%A8%A1");

        // 加载过的模型记在同一个文件里，语言那一项留着；模型目录里带 config.json 的才算模型
        let base = std::env::temp_dir().join(format!("luoke-engine-tray-models-{}", std::process::id()));
        fs::create_dir_all(base.join("models/b")).unwrap();
        fs::create_dir_all(base.join("models/a")).unwrap();
        fs::create_dir_all(base.join("models/empty")).unwrap();
        fs::write(base.join("models/a/config.json"), "{}").unwrap();
        fs::write(base.join("models/b/config.json"), "{}").unwrap();
        assert_eq!(available(&base.join("models")), ["a", "b"]);
        assert!(remembered(&base).is_empty());
        write_choice(&base, Choice::Fixed(Lang::En)).unwrap();
        remember(&base, "b", true).unwrap();
        remember(&base, "a", true).unwrap();
        remember(&base, "b", true).unwrap();
        assert_eq!(remembered(&base), ["a", "b"]);
        remember(&base, "a", false).unwrap();
        assert_eq!((remembered(&base), read_choice(&base)), (vec!["b".to_string()], Choice::Fixed(Lang::En)));
        fs::remove_dir_all(&base).unwrap();
        let english_system = list(&["en-US"]);
        assert_eq!(resolve(None, Choice::Fixed(Lang::Zh), &english_system), Lang::Zh);
        assert_eq!(resolve(None, Choice::System, &english_system), Lang::En);
        assert_eq!(resolve(Some("en"), Choice::Fixed(Lang::Zh), &list(&["zh-Hans-CN"])), Lang::En);
        assert_eq!(resolve(Some("klingon"), Choice::Fixed(Lang::Zh), &english_system), Lang::Zh);
    }

    #[test]
    fn no_ceiling_and_no_models() {
        let mut m = metrics(0, json!([]), vec![]);
        m["memory"]["ceiling_bytes"] = Value::Null;
        m["models"] = json!([]);
        let v = view(&State::Up(m), "a", &at);
        assert_eq!(v.memory, "引擎内存　16.5 GB / 无上限");
        assert_eq!(v.models, ["没有加载模型"]);
    }

    #[test]
    fn requests_newest_first_and_recent_counts() {
        let mut requests = vec![
            request(1, 600, "stop", Some(100.0), 900.0), // 5 分钟以外：列表里有，统计里没有
            request(2, 800, "stop", Some(200.0), 1250.0),
            request(3, 900, "length", Some(400.0), 3000.0),
            request(4, 950, "error", None, 20.0),
            request(5, 990, "cancelled", Some(300.0), 650.0),
        ];
        let v = view(&State::Up(metrics(0, json!([]), requests.clone())), "a", &at);
        assert_eq!(v.requests[0], "t990　#5　对话　已取消　650 ms");
        assert_eq!(v.requests[3], "t800　#2　对话　完成　1.25 s");
        assert_eq!(v.requests.len(), 5);
        assert_eq!(v.details[3], "近 5 分钟　4 条请求");
        assert_eq!(v.details[4], "完成 1 · 输出截断 1 · 失败 1 · 已取消 1");
        assert_eq!(v.details[5], "首 token 延迟　300 ms");
        assert_eq!(v.details[7], "启动以来　收到提示词 1200 token · 输出 340 token");
        assert!(v.details[6].starts_with("生成耗时　"), "{}", v.details[6]);
        // 够 20 条才给 p95；列表只留最近 10 条
        requests.extend((6..=30).map(|seq| request(seq, 995, "stop", Some(seq as f64 * 10.0), 2000.0)));
        let v = view(&State::Up(metrics(0, json!([]), requests)), "a", &at);
        assert_eq!(v.requests.len(), SHOWN_REQUESTS);
        assert_eq!(v.requests[0], "t995　#30　对话　完成　2.00 s");
        // 28 个数：60 到 300 每 10 一个，加上前面的 200、300、400
        assert_eq!(v.details[5], "首 token 延迟　195 ms / 300 ms");
    }

    #[test]
    fn spans_and_quantiles() {
        assert_eq!(span(0.4), "0 ms");
        assert_eq!(span(999.4), "999 ms");
        assert_eq!(span(1000.0), "1.00 s");
        assert_eq!(lasted(59), "59 秒");
        assert_eq!(lasted(185), "3 分 5 秒");
        assert_eq!(quantile(&[], 0.5), None);
        assert_eq!(quantile(&[3.0, 1.0, 2.0], 0.5), Some(2.0));
        assert_eq!(quantile(&[3.0, 1.0, 2.0], 0.95), Some(3.0));
    }

    /// 中位数：偶数个取中间两个的平均，不取靠上的那个；p95 的取法和「够不够条数」的边界不变。
    #[test]
    fn medians_of_even_and_odd_counts_and_the_tail_boundary() {
        assert_eq!(median(&[]), None);
        assert_eq!(median(&[7.0]), Some(7.0));
        assert_eq!(median(&[120.0, 80.0]), Some(100.0));
        assert_eq!(median(&[3.0, 1.0, 2.0]), Some(2.0));
        assert_eq!(median(&[40.0, 10.0, 30.0, 20.0]), Some(25.0));
        assert_eq!(median(&[50.0, 10.0, 40.0, 20.0, 30.0]), Some(30.0));
        // 两条：18.09 秒和 41.97 秒，中位是 30.03 秒，不是 41.97 秒
        assert_eq!(middle_and_tail(&[18087.6, 41971.7]), "30.03 s");
        assert_eq!(middle_and_tail(&[]), "—");
        assert_eq!(middle_and_tail(&[650.0]), "650 ms");
        // 100、200……：19 条还不给 p95，20 条给；20 条的中位是第 10、11 条的平均，p95 是第 19 条
        let hundreds = |n: usize| -> Vec<f64> { (1..=n).map(|i| i as f64 * 100.0).collect() };
        assert_eq!(middle_and_tail(&hundreds(19)), "1.00 s");
        assert_eq!(middle_and_tail(&hundreds(20)), "1.05 s / 1.90 s");
        assert_eq!(middle_and_tail(&hundreds(21)), "1.10 s / 2.00 s");
    }

    #[test]
    fn only_a_200_answer_has_a_body() {
        assert_eq!(body(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}"), Some(&b"{}"[..]));
        assert_eq!(body(b"HTTP/1.1 401 Unauthorized\r\n\r\n{}"), None);
        assert_eq!(body(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n"), None);
        assert_eq!(body(b""), None);
        assert_eq!(code(b"HTTP/1.1 401 Unauthorized\r\n\r\n{}"), Some(401));
        assert_eq!(code(b"HTTP/1.1 200 OK\r\n\r\n"), Some(200));
        assert_eq!((code(b"SSH-2.0"), code(b"HTTP/1.1 2"), code(b"")), (None, None, None));
    }

    #[test]
    fn the_local_clock_is_two_digits_each() {
        let text = clock(0);
        assert_eq!(text.len(), 8);
        assert_eq!(text.matches(':').count(), 2);
    }

    /// 一个只给这条测试用的状态文件路径
    fn state_path(name: &str) -> String {
        let dir = std::env::temp_dir().join(format!("luoke-engine-tray-state-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir.join("state.json").to_string_lossy().into_owned()
    }

    fn shown() -> View {
        view(&State::Starting, "127.0.0.1:8000", &at)
    }

    /// `path` 所在目录里有哪些文件
    fn beside(path: &str) -> Vec<String> {
        let dir = std::path::Path::new(path).parent().unwrap();
        let mut names: Vec<String> =
            fs::read_dir(dir).unwrap().map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned()).collect();
        names.sort();
        names
    }

    /// 改之前的「拿掉」，留着作对照：看是不是自己的、是就拿掉，当中没有锁
    fn retire_without_a_lock(file: &StateFile, between: impl FnOnce()) {
        if writer(&file.path) == Some(file.owner) {
            between();
            let _ = fs::remove_file(&file.path);
        }
    }

    #[test]
    fn the_state_file_says_who_wrote_it_and_when_and_its_writer_takes_it_away() {
        let path = state_path("own");
        let file = StateFile::at(&path, 71);
        let before = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs();
        file.dump(&shown());
        let content: Value = serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(content["pid"], json!(71));
        assert!(content["at"].as_u64().unwrap() >= before && content["at"].as_u64().unwrap() <= before + 5);
        // 要显示的那几项一项不少、原样在里面
        for (key, value) in shown().json().as_object().unwrap() {
            assert_eq!(&content[key], value, "{key}");
        }
        assert_eq!(beside(&path), ["state.json", "state.json.lock"]);
        file.retire();
        // 拿掉以后问的那个线程再转一轮：不再写回来，也不留下临时文件。锁文件留着
        file.dump(&shown());
        assert_eq!(beside(&path), ["state.json.lock"]);
        // 文件本来就不在：再拿一次也没事
        file.retire();
        // 这个进程真的进程号：从环境变量来的那一个用的是它
        assert_eq!(StateFile::at(&path, u64::from(std::process::id())).owner, u64::from(std::process::id()));
    }

    #[test]
    fn a_state_file_of_another_writer_or_of_no_known_writer_is_left_alone_on_the_way_out() {
        let kept = [
            ("other", json!({"pid": 72, "at": 5, "status": "别的实例"}).to_string()),
            ("nopid", json!({"status": "老版本写的，没有进程号"}).to_string()),
            ("text", "不是 JSON".to_string()),
            ("half", "{\"pid\": 71, \"at\"".to_string()),
            ("string", json!({"pid": "71"}).to_string()),
        ];
        for (name, content) in kept {
            let path = state_path(name);
            let file = StateFile::at(&path, 71);
            fs::write(&path, &content).unwrap();
            assert_ne!(writer(&path), Some(71), "{name}");
            file.retire();
            assert_eq!(fs::read_to_string(&path).unwrap(), content, "{name}");
            // 之后不再写，不盖掉别人的
            file.dump(&shown());
            assert_eq!(fs::read_to_string(&path).unwrap(), content, "{name}");
        }
        assert_eq!(writer(&state_path("missing")), None);
    }

    #[test]
    fn a_broken_record_or_one_left_by_a_dead_writer_is_replaced_by_the_next_write() {
        for (name, left) in [("broken", "{\"pid\": 9".to_string()), ("dead", json!({"pid": 9, "at": 1}).to_string())] {
            let path = state_path(name);
            fs::write(&path, left).unwrap();
            // 被强行结束的实例还可能留下它自己的临时文件：不碍着下一个
            fs::write(format!("{path}.9.partial"), "{").unwrap();
            let file = StateFile::at(&path, 71);
            file.dump(&shown());
            assert_eq!(writer(&path), Some(71), "{name}");
            file.retire();
            assert_eq!(beside(&path), ["state.json.9.partial", "state.json.lock"], "{name}");
        }
    }

    #[test]
    fn another_instance_cannot_take_the_file_over_between_the_look_and_the_removal() {
        // 对照（改之前的做法）：A 看完是自己的，B 换上了它的，A 接着拿掉——拿掉的是 B 的，B 还在，文件却没了
        let path = state_path("toctou-before");
        let (a, b) = (StateFile::at(&path, 71), StateFile::at(&path, 72));
        a.dump(&shown());
        retire_without_a_lock(&a, || {
            b.dump(&shown());
            assert_eq!(writer(&path), Some(72));
        });
        assert!(!std::path::Path::new(&path).exists(), "对照没有现出原来的毛病");

        // 现在的：A 看完、还没拿的当中，B 的那一份换不上去（等着锁）；A 拿掉自己的、放了锁，B 的才换上，留着
        let path = state_path("toctou-now");
        let (a, b) = (StateFile::at(&path, 71), StateFile::at(&path, 72));
        a.dump(&shown());
        let landed = AtomicBool::new(false);
        thread::scope(|scope| {
            a.retire_with(|| {
                scope.spawn(|| {
                    b.dump(&shown());
                    landed.store(true, Ordering::SeqCst);
                });
                thread::sleep(Duration::from_millis(200));
                assert!(!landed.load(Ordering::SeqCst), "B 在 A 看完、还没拿的当中换上去了");
                assert_eq!(writer(&path), Some(71));
            });
        });
        assert!(landed.load(Ordering::SeqCst));
        assert_eq!(writer(&path), Some(72), "B 还在，它的文件该在");
        b.retire();
        assert_eq!(beside(&path), ["state.json.lock"]);
    }

    #[test]
    fn while_someone_else_holds_the_lock_nothing_is_written_or_taken_away_and_nobody_waits_long() {
        let path = state_path("held");
        let file = StateFile::at(&path, 71);
        file.dump(&shown());
        let first = fs::read_to_string(&path).unwrap();
        // 另一个实例正拿着锁（这里用另开的一个句柄：文件锁是跟着句柄的，同一个进程里也互相挡）
        let other = fs::OpenOptions::new().write(true).open(format!("{path}.lock")).unwrap();
        // SAFETY: 给自己刚开的这个文件上锁
        assert_eq!(unsafe { flock(other.as_raw_fd(), LOCK_EX) }, 0);
        thread::sleep(Duration::from_millis(1100)); // 过了一秒：写得上的话 `at` 会变
        let start = Instant::now();
        file.dump(&shown());
        assert_eq!(fs::read_to_string(&path).unwrap(), first, "拿不到锁还是写了");
        assert_eq!(beside(&path), ["state.json", "state.json.lock"], "没写成的临时文件留下了");
        file.retire();
        let took = start.elapsed();
        assert!(took >= Duration::from_millis(900) && took < Duration::from_secs(5), "{took:?}");
        assert_eq!(fs::read_to_string(&path).unwrap(), first, "拿不到锁还是拿掉了");
        drop(other);
    }

    #[test]
    fn two_instances_writing_at_once_never_show_a_reader_a_broken_file() {
        // 对照（改之前两个实例共用一个临时文件名）：A 写了临时文件，B 也写了（盖掉 A 的），A 改名——
        // A 换上去的是 B 的内容，B 自己的改名落空
        let path = state_path("shared-before");
        let shared = format!("{path}.partial");
        fs::write(&shared, json!({"pid": 71}).to_string()).unwrap();
        fs::write(&shared, json!({"pid": 72}).to_string()).unwrap();
        fs::rename(&shared, &path).unwrap();
        assert_eq!(writer(&path), Some(72), "对照没有现出原来的毛病");
        assert!(fs::rename(&shared, &path).is_err());

        // 现在的：各写各的临时文件。两个实例不停地写，一个读的不停地读：读到的每一份都完整，是其中一个写的
        let path = state_path("shared-now");
        let (a, b) = (StateFile::at(&path, 71), StateFile::at(&path, 72));
        assert_ne!(a.partial(), b.partial());
        let done = AtomicBool::new(false);
        let (mut reads, mut seen) = (0u32, std::collections::BTreeSet::new());
        thread::scope(|scope| {
            let writers: Vec<_> = [&a, &b]
                .into_iter()
                .map(|file| {
                    scope.spawn(move || {
                        for _ in 0..300 {
                            file.dump(&shown());
                        }
                    })
                })
                .collect();
            let reader = scope.spawn(|| {
                let (mut reads, mut seen) = (0u32, std::collections::BTreeSet::new());
                while !done.load(Ordering::SeqCst) {
                    if let Ok(text) = fs::read_to_string(&path) {
                        let content: Value = serde_json::from_str(&text).expect("读到了写了一半的");
                        seen.insert(content["pid"].as_u64().expect("读到的没有进程号"));
                        reads += 1;
                    }
                }
                (reads, seen)
            });
            for writer in writers {
                writer.join().unwrap();
            }
            done.store(true, Ordering::SeqCst);
            (reads, seen) = reader.join().unwrap();
        });
        assert!(reads > 0);
        assert!(seen.iter().all(|pid| [71, 72].contains(pid)), "{seen:?}");
        a.retire();
        b.retire();
        assert_eq!(beside(&path), ["state.json.lock"]);
    }
}
