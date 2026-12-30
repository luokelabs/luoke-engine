//! 后端插件（`docs/plugins.md`）：一个只有数据的目录——清单 `plugin.json`、适配器要的参数、Core ML 编好的模型。
//! 引擎不从插件里加载任何代码。用之前先核：系统够不够新；目录另存一份到引擎自己的地方，核的是这一份；清单的哈希是
//! 命令行给的那个；清单里列的文件一个不多、一个不少、大小和哈希都对；没有被撤回。
//!
//! 核过的插件按 `ane.json` 打开（`crate::ane`），它的函数由工作进程加载。喂输入、取输出的适配器接上了嵌入的两个：
//! 文字编码器（`crate::ane_embed`）和声音编码器（`crate::ane_audio`），嵌入的工作进程用着时 `ane`、`ane_audio` 答 `ok`；
//! 打分、转写的工作进程算的时候还只用 GPU，核过了 `ane` 也答 `unavailable`。没核过的答原因（`plugin_manifest`、`plugin_pin`、`plugin_files`、`plugin_adapter`、
//! `revoked`、`no_package`、`macos_…_below_27`），`ane.json` 不认的答那句说明。
use std::collections::{HashMap, HashSet};
use std::ffi::{c_char, c_void, CString};
use std::fmt;
use std::fs;
use std::io::Read;
use std::ops::RangeInclusive;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{DirBuilderExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::Value;

use crate::ane;
use crate::images::Sha256;
use crate::lines::{self, Arguments};
use crate::Failure;

/// 清单的格式版本
const SCHEMA: i64 = 1;
/// 神经引擎后端的名字（`--backend ane`）
pub const BACKEND: &str = "ane";
/// 神经引擎这条路要的系统大版本；按函数名加载要 15
const MINIMUM_MAJOR: u32 = 27;
const NAMED_FUNCTIONS_MAJOR: u32 = 15;

extern "C" {
    fn open(path: *const c_char, flags: i32, ...) -> i32;
    fn close(fd: i32) -> i32;
    fn flock(fd: i32, operation: i32) -> i32;
    fn copyfile(from: *const c_char, to: *const c_char, state: *mut c_void, flags: u32) -> i32;
    fn sysctlbyname(
        name: *const c_char,
        old: *mut c_void,
        old_len: *mut usize,
        new: *mut c_void,
        new_len: usize,
    ) -> i32;
}

const O_RDONLY: i32 = 0;
const O_CREAT: i32 = 0x200;
const O_CLOEXEC: i32 = 0x100_0000;
const LOCK_SH: i32 = 1;
const LOCK_EX: i32 = 2;
const LOCK_NB: i32 = 4;
const COPYFILE_DATA: u32 = 1 << 3;
const COPYFILE_RECURSIVE: u32 = 1 << 15;
const COPYFILE_CLONE: u32 = 1 << 24;

/// 读插件的那段代码（编在引擎里）的名字和它认的约定版本。
pub struct Adapter {
    pub name: &'static str,
    pub api: RangeInclusive<i64>,
    /// 它加载包里的哪几个函数
    pub kind: ane::Kind,
}

/// 打分：Qwen3.5 的前缀打分器
pub const SCORER: Adapter = Adapter { name: "qwen35_scorer", api: 1..=1, kind: ane::Kind::Scorer };
/// 嵌入：EmbeddingGemma 2 的文字编码器
pub const EMBEDDER: Adapter = Adapter { name: "embeddinggemma2", api: 1..=1, kind: ane::Kind::Embedder };
/// 转写：Qwen3-ASR 的声音编码器
pub const AUDIO_ENCODER: Adapter = Adapter { name: "qwen3_asr_encoder", api: 1..=1, kind: ane::Kind::AudioEncoder };
/// 嵌入：EmbeddingGemma 2 的声音编码器（`--audio-plugin`）
pub const AUDIO_TOWER: Adapter = Adapter { name: "embeddinggemma2_audio", api: 1..=1, kind: ane::Kind::AudioTower };

/// 命令行里给插件的那两个参数：目录、清单哈希。
pub struct Flags {
    pub plugin: &'static str,
    pub sha256: &'static str,
}

/// 工作进程自己的插件
pub const PLUGIN_FLAGS: Flags = Flags { plugin: "--plugin", sha256: "--plugin-sha256" };
/// 嵌入另给的声音编码器的插件
pub const AUDIO_PLUGIN_FLAGS: Flags = Flags { plugin: "--audio-plugin", sha256: "--audio-plugin-sha256" };

/// 核过的插件。
#[derive(Debug, PartialEq)]
pub struct Plugin {
    pub name: String,
    pub version: String,
}

impl Plugin {
    /// 答复里 `path` 的写法
    pub fn path(&self) -> String {
        format!("{}@{}", self.name, self.version)
    }
}

/// 插件没过核对的原因。
#[derive(Debug, PartialEq)]
pub enum Rejected {
    Manifest(String),
    Pin(String),
    Files(String),
    Adapter(String),
    Revoked(String),
}

impl Rejected {
    /// `ready` 那一行里写的原因
    pub fn reason(&self) -> &'static str {
        match self {
            Rejected::Manifest(_) => "plugin_manifest",
            Rejected::Pin(_) => "plugin_pin",
            Rejected::Files(_) => "plugin_files",
            Rejected::Adapter(_) => "plugin_adapter",
            Rejected::Revoked(_) => "revoked",
        }
    }
}

impl fmt::Display for Rejected {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Rejected::Manifest(m) => write!(f, "插件的清单不对：{m}"),
            Rejected::Pin(m) => write!(f, "插件的清单哈希对不上：{m}"),
            Rejected::Files(m) => write!(f, "插件的文件和清单对不上：{m}"),
            Rejected::Adapter(m) => write!(f, "这个插件用不了：{m}"),
            Rejected::Revoked(m) => write!(f, "插件已撤回：{m}"),
        }
    }
}

/// 撤回清单里的后端那一项：名字 → 撤回的版本，`*` 是全部版本。
#[derive(Debug, Default)]
pub struct Revocations {
    backends: HashMap<String, Vec<String>>,
}

impl Revocations {
    /// 读清单。格式不对的那些情形起来时已经查过（`lines::enforce_revocations`），这里读不了一样是退出码 4。
    pub fn read(path: &Path) -> Result<Revocations, Failure> {
        let bad = |why: &str| (4u8, format!("撤回清单 {} {why}", path.display()));
        let text = fs::read_to_string(path).map_err(|_| bad("读不了"))?;
        let list: Value = serde_json::from_str(&text).map_err(|_| bad("不是 JSON"))?;
        let mut out = Revocations::default();
        match list.get("backends") {
            None => {}
            Some(Value::Object(backends)) => {
                for (name, versions) in backends {
                    let versions = versions.as_array().ok_or_else(|| bad("的格式不对"))?;
                    let versions: Option<Vec<String>> =
                        versions.iter().map(|v| v.as_str().map(str::to_string)).collect();
                    out.backends.insert(name.clone(), versions.ok_or_else(|| bad("的格式不对"))?);
                }
            }
            Some(_) => return Err(bad("的格式不对")),
        }
        Ok(out)
    }

    pub fn revokes(&self, backend: &str, version: &str) -> bool {
        self.backends.get(backend).is_some_and(|versions| versions.iter().any(|v| v == "*" || v == version))
    }
}

fn hex(digest: &[u8]) -> String {
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// JSON 里的整数（写成 `1.0` 的也认）。
fn integer(value: Option<&Value>) -> Option<i64> {
    let value = value?;
    value.as_i64().or_else(|| value.as_f64().map(|v| v as i64))
}

/// 一个文件的 SHA-256，边读边算。
fn sha256_of(file: &Path) -> Result<String, Rejected> {
    let unreadable = || Rejected::Files(format!("读不了 {}", file.file_name().unwrap_or_default().to_string_lossy()));
    let mut handle = fs::File::open(file).map_err(|_| unreadable())?;
    let mut hash = Sha256::default();
    let mut chunk = vec![0u8; 1 << 20];
    loop {
        match handle.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => hash.update(&chunk[..n]),
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(_) => return Err(unreadable()),
        }
    }
    Ok(hex(&hash.finish()))
}

/// 目录里除 `plugin.json` 以外的所有文件（相对路径）。有符号链接或别的不是普通文件的东西就不认。
fn files_under(directory: &Path) -> Result<HashSet<String>, Rejected> {
    fn walk(at: &Path, prefix: &str, out: &mut HashSet<String>) -> Result<(), Rejected> {
        let unreadable = || {
            Rejected::Files(if prefix.is_empty() { "读不了目录".into() } else { format!("读不了 {prefix}") })
        };
        for entry in fs::read_dir(at).map_err(|_| unreadable())? {
            let entry = entry.map_err(|_| unreadable())?;
            let relative = format!("{prefix}{}", entry.file_name().to_string_lossy());
            // 不跟着符号链接走：看的是这个名字自己是什么
            let kind = entry.file_type().map_err(|_| Rejected::Files(format!("读不了 {relative}")))?;
            if kind.is_symlink() {
                return Err(Rejected::Files(format!("{relative} 是符号链接")));
            } else if kind.is_dir() {
                walk(&entry.path(), &format!("{relative}/"), out)?;
            } else if !kind.is_file() {
                return Err(Rejected::Files(format!("{relative} 不是普通文件")));
            } else if relative != "plugin.json" {
                out.insert(relative);
            }
        }
        Ok(())
    }
    let mut out = HashSet::new();
    walk(directory, "", &mut out)?;
    Ok(out)
}

/// 核一个插件目录。`pinned` 是命令行给的清单哈希（十六进制的 SHA-256），不给不认；`model` 是在用的模型目录的名字。
pub fn verify(
    directory: &Path,
    pinned: Option<&str>,
    adapter: &Adapter,
    model: Option<&str>,
    revocations: Option<&Revocations>,
) -> Result<Plugin, Rejected> {
    let manifest = |why: &str| Rejected::Manifest(why.to_string());
    let data = fs::read(directory.join("plugin.json")).map_err(|_| manifest("读不了 plugin.json"))?;
    let Some(pinned) = pinned else { return Err(Rejected::Pin("没给清单哈希".into())) };
    let (actual, pinned) = (hex(&crate::images::sha256(&data)), pinned.to_lowercase());
    if actual != pinned {
        let head = |text: &str| text.chars().take(12).collect::<String>();
        return Err(Rejected::Pin(format!("plugin.json 是 {}…，要的是 {}…", head(&actual), head(&pinned))));
    }
    let root: Value = serde_json::from_slice(&data).map_err(|_| manifest("不是 JSON 对象"))?;
    let root = root.as_object().ok_or_else(|| manifest("不是 JSON 对象"))?;
    if integer(root.get("schema")) != Some(SCHEMA) {
        return Err(manifest(&format!("schema 要是 {SCHEMA}")));
    }
    let text = |key: &str| match root.get(key).and_then(Value::as_str) {
        Some(value) if !value.is_empty() => Ok(value),
        _ => Err(manifest(&format!("缺 {key}"))),
    };
    let (name, version, backend, named) = (text("name")?, text("version")?, text("backend")?, text("adapter")?);
    if text("kind")? != "backend" {
        return Err(manifest("kind 要是 backend"));
    }
    if name == backend || name.contains('@') {
        return Err(manifest("插件名不能和后端名一样，也不能带 @"));
    }
    let api = integer(root.get("adapter_api")).ok_or_else(|| manifest("缺 adapter_api"))?;
    if named != adapter.name {
        return Err(Rejected::Adapter(format!("它是给 {named} 的，这里要的是 {}", adapter.name)));
    }
    if !adapter.api.contains(&api) {
        let (low, high) = (adapter.api.start(), adapter.api.end());
        return Err(Rejected::Adapter(format!("adapter_api 是 {api}，这一版引擎认 {low}…{high}")));
    }
    if let (Some(wanted), Some(model)) = (root.get("model").and_then(Value::as_str), model) {
        if wanted != model {
            return Err(Rejected::Adapter(format!("它是给模型 {wanted} 的，现在用的是 {model}")));
        }
    }
    if let Some(revocations) = revocations {
        if revocations.revokes(name, version) {
            return Err(Rejected::Revoked(format!("{name} {version}")));
        }
        if revocations.revokes(backend, version) {
            return Err(Rejected::Revoked(format!("后端 {backend}")));
        }
    }
    let listed = match root.get("files").and_then(Value::as_object) {
        Some(listed) if !listed.is_empty() && listed.values().all(Value::is_object) => listed,
        _ => return Err(manifest("缺 files")),
    };
    let present = files_under(directory)?;
    let expected: HashSet<String> = listed.keys().cloned().collect();
    if let Some(extra) = present.difference(&expected).min() {
        return Err(Rejected::Files(format!("多了 {extra}")));
    }
    if let Some(missing) = expected.difference(&present).min() {
        return Err(Rejected::Files(format!("少了 {missing}")));
    }
    let mut listed: Vec<(&String, &Value)> = listed.iter().collect();
    listed.sort_by(|a, b| a.0.cmp(b.0));
    for (relative, entry) in listed {
        let want =
            entry.get("sha256").and_then(Value::as_str).ok_or_else(|| manifest(&format!("{relative} 没有 sha256")))?;
        let bytes = integer(entry.get("bytes")).ok_or_else(|| manifest(&format!("{relative} 没有 bytes")))?;
        let file = directory.join(relative);
        // 先比大小：对不上就不用读完整个文件算哈希
        let size = fs::symlink_metadata(&file).ok().map(|m| m.len() as i64);
        if size != Some(bytes) {
            let size = size.map(|n| n.to_string()).unwrap_or_else(|| "?".into());
            return Err(Rejected::Files(format!("{relative} 的大小是 {size}，清单里是 {bytes}")));
        }
        if sha256_of(&file)? != want.to_lowercase() {
            return Err(Rejected::Files(format!("{relative} 的内容变了")));
        }
    }
    Ok(Plugin { name: name.to_string(), version: version.to_string() })
}

/// 引擎自己存插件副本的地方：`~/Library/Caches/ai.luoke.engine/plugins/`。
pub fn default_copies() -> PathBuf {
    let caches = std::env::var_os("HOME")
        .filter(|home| !home.is_empty())
        .map(|home| PathBuf::from(home).join("Library/Caches"))
        .unwrap_or_else(std::env::temp_dir);
    caches.join("ai.luoke.engine").join("plugins")
}

fn c_path(path: &Path) -> Option<CString> {
    CString::new(path.as_os_str().as_bytes()).ok()
}

fn set_mode(path: &Path, mode: u32) {
    let _ = fs::set_permissions(path, fs::Permissions::from_mode(mode));
}

/// 目录下的每一项（不跟着符号链接走），目录在它里面的东西之前。
fn each_entry(directory: &Path, visit: &mut dyn FnMut(&Path, bool)) {
    let Ok(entries) = fs::read_dir(directory) else { return };
    for entry in entries.flatten() {
        let Ok(kind) = entry.file_type() else { continue };
        if kind.is_symlink() {
            continue;
        }
        visit(&entry.path(), kind.is_dir());
        if kind.is_dir() {
            each_entry(&entry.path(), visit);
        }
    }
}

/// 把只读的副本改回能删。
pub fn unlock(directory: &Path) {
    set_mode(directory, 0o700);
    each_entry(directory, &mut |path, is_directory| {
        if is_directory {
            set_mode(path, 0o700);
        }
    });
}

/// 存好的副本设成只读：不是防线，只是免得被顺手改了。
fn seal(directory: &Path) {
    let mut directories = vec![directory.to_path_buf()];
    each_entry(directory, &mut |path, is_directory| {
        if is_directory {
            directories.push(path.to_path_buf());
        } else {
            set_mode(path, 0o400);
        }
    });
    for directory in directories {
        set_mode(&directory, 0o500);
    }
}

/// 一份副本的锁文件：`.<副本目录名>.lock`，和副本放在一起。用着这份副本的进程在上面持共享锁（进程退出时系统自动放），
/// 删、重存之前先试独占锁，拿不到就是别的进程正用着，不动它。
fn lock_file(copy: &Path) -> PathBuf {
    let name = copy.file_name().unwrap_or_default().to_string_lossy();
    copy.with_file_name(format!(".{name}.lock"))
}

/// 在副本的锁文件上持着的锁；丢掉就放了。
#[derive(Debug)]
pub struct Hold(i32);

impl Drop for Hold {
    fn drop(&mut self) {
        unsafe { close(self.0) };
    }
}

fn locked(copy: &Path, how: i32) -> Option<Hold> {
    let path = c_path(&lock_file(copy))?;
    let fd = unsafe { open(path.as_ptr(), O_RDONLY | O_CREAT | O_CLOEXEC, 0o600) };
    if fd < 0 {
        return None;
    }
    let hold = Hold(fd);
    (unsafe { flock(fd, how | LOCK_NB) } == 0).then_some(hold)
}

/// 占用一份副本：开着就一直占着。别的进程正在删它时拿不到。
pub fn hold(copy: &Path) -> Option<Hold> {
    locked(copy, LOCK_SH)
}

/// 删掉一份副本（先改回能删）——别的进程正用着（持着共享锁）的不删。返回删了没有。
pub fn discard(copy: &Path) -> bool {
    let Some(_exclusive) = locked(copy, LOCK_EX) else { return false };
    unlock(copy);
    let _ = fs::remove_dir_all(copy);
    let _ = fs::remove_file(lock_file(copy));
    true
}

/// 系统错误的原因（「File exists」这类），不带路径：这句话会进日志。
fn os_reason(error: &std::io::Error) -> String {
    let text = error.to_string();
    text.split(" (os error").next().unwrap_or_default().to_string()
}

/// 把插件目录另存一份到引擎自己的地方（APFS 上是克隆，不占空间），核的、用的都是这一份：核完以后别人再改原来的目录，
/// 不影响它。位置按清单的哈希定，所以同一个插件每次起来用的是同一个路径——系统给神经引擎编译的结果是按路径存的。
/// 已经有这一份就直接用（调用方每次都要重新核）；`refresh` 是核没过时用的：删掉重新存。
/// `before_rename` 只有测试会给：副本存好、改名之前叫一次（参数是要改成的路径）。
pub fn private_copy(
    source: &Path,
    copies: &Path,
    refresh: bool,
    before_rename: Option<&dyn Fn(&Path)>,
) -> Result<PathBuf, Rejected> {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let manifest = fs::read(source.join("plugin.json")).map_err(|_| Rejected::Manifest("读不了 plugin.json".into()))?;
    let target = copies.join(hex(&crate::images::sha256(&manifest)));
    if target.exists() {
        if !refresh {
            return Ok(target);
        }
        if !discard(&target) {
            return Err(Rejected::Files("这份副本别的进程正用着，没法重存".into()));
        }
    }
    let failed = |e: &std::io::Error| Rejected::Files(format!("另存一份没成：{}", os_reason(e)));
    fs::DirBuilder::new().recursive(true).mode(0o700).create(copies).map_err(|e| failed(&e))?;
    // 先存到旁边再改名，免得存到一半的被当成完整的
    let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
    let serial = COUNTER.fetch_add(1, Ordering::Relaxed);
    let staging = copies.join(format!(".staging-{}-{nanos:x}-{serial}", std::process::id()));
    let (Some(from), Some(to)) = (c_path(source), c_path(&staging)) else {
        return Err(Rejected::Files("另存一份没成：路径不对".into()));
    };
    let flags = COPYFILE_DATA | COPYFILE_RECURSIVE | COPYFILE_CLONE;
    if unsafe { copyfile(from.as_ptr(), to.as_ptr(), std::ptr::null_mut(), flags) } != 0 {
        let error = std::io::Error::last_os_error();
        unlock(&staging);
        let _ = fs::remove_dir_all(&staging);
        return Err(failed(&error));
    }
    seal(&staging);
    if let Some(hook) = before_rename {
        hook(&target);
    }
    if let Err(error) = fs::rename(&staging, &target) {
        // 自己这份不留（存好时已经设成只读，先改回能删）
        unlock(&staging);
        let _ = fs::remove_dir_all(&staging);
        // 别的进程同时存了同一个插件、先改好了名：用它那一份（调用方照旧要重新核）
        if target.exists() {
            return Ok(target);
        }
        // 别的原因：当成副本的问题，调用方重存一次，还不行就不用这个插件
        return Err(Rejected::Files(format!("另存的副本改名没成：{}", os_reason(&error))));
    }
    Ok(target)
}

/// 同名插件别的版本的副本删掉（别的进程正用着的留着）。核过 `keeping` 那一份以后才调：给错了版本、新的那份没核过时，
/// 旧版本那份留着，下次给对了不用重存、重编。
pub fn discard_other_versions(name: &str, keeping: &Path) {
    let Some(copies) = keeping.parent() else { return };
    let Ok(entries) = fs::read_dir(copies) else { return };
    for entry in entries.flatten() {
        let other = entry.path();
        // 锁文件、别的进程存到一半的 .staging-…、留着的这一份不碰
        if entry.file_name().to_string_lossy().starts_with('.') || other == keeping {
            continue;
        }
        let theirs =
            fs::read(other.join("plugin.json")).ok().and_then(|data| serde_json::from_slice::<Value>(&data).ok());
        if theirs.as_ref().and_then(|root| root.get("name")).and_then(Value::as_str) == Some(name) {
            discard(&other);
        }
    }
}

/// 系统的版本。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct System {
    pub major: u32,
    pub minor: u32,
}

impl System {
    /// 这台机器的（`kern.osproductversion`）；读不到当成 0.0。
    pub fn current() -> System {
        let mut text = [0u8; 64];
        let mut length = text.len() - 1;
        let name = c"kern.osproductversion";
        let read =
            unsafe { sysctlbyname(name.as_ptr(), text.as_mut_ptr().cast(), &mut length, std::ptr::null_mut(), 0) };
        let text =
            if read == 0 { String::from_utf8_lossy(&text[..length.min(63)]).into_owned() } else { String::new() };
        let mut parts = text.trim_end_matches('\0').split('.').map(|part| part.trim().parse::<u32>().unwrap_or(0));
        System { major: parts.next().unwrap_or(0), minor: parts.next().unwrap_or(0) }
    }
}

/// 只看这台机器：是不是苹果芯片、系统够不够新。不看插件，所以在另存、核插件之前先查。用不了时返回原因。
pub fn system_policy(system: System, apple_silicon: bool) -> Result<(), String> {
    if !apple_silicon {
        return Err("not_apple_silicon".into());
    }
    if system.major < NAMED_FUNCTIONS_MAJOR {
        return Err(format!("macos_{}_below_{NAMED_FUNCTIONS_MAJOR}", system.major));
    }
    if system.major < MINIMUM_MAJOR {
        return Err(format!("macos_{}.{}_below_{MINIMUM_MAJOR}", system.major, system.minor));
    }
    Ok(())
}

/// 要了神经引擎以后选出来的：没用它算的原因，和核过、打开了的包。
pub struct Chosen {
    /// 写进 `ready`、`ping` 的 `ane`：没用上神经引擎的原因。包打开了也是 `unavailable`：函数加载了，算在哪儿由
    /// 工作进程的适配器定（没有适配器的工作进程照旧在 GPU 上算）
    pub reason: String,
    /// 核过、`ane.json` 也认的包；它的函数由工作进程加载
    pub package: Option<Arc<ane::Package>>,
    /// 答复里 `path` 的写法（插件名 @ 版本）；没用上插件是 `None`
    pub path: Option<String>,
    /// 包所在的那份副本
    copy: Option<PathBuf>,
    /// 占着那份副本：留着这个，别的进程就删不了它
    _hold: Option<Hold>,
}

impl Chosen {
    pub(crate) fn unused(reason: impl Into<String>) -> Chosen {
        Chosen { reason: reason.into(), package: None, path: None, copy: None, _hold: None }
    }

    #[cfg(test)]
    /// 测试里：一个打开了的包，不占副本
    pub fn opened(package: Arc<ane::Package>) -> Chosen {
        Chosen { reason: lines::NO_ANE.into(), package: Some(package), path: None, copy: None, _hold: None }
    }

    /// 适配器读 `ane.json` 时不认（`runtime` 里的数不对）：这个插件不能用，原因是那句说明，不再占着，副本也删掉
    /// （别的进程正用着的不删）。
    pub fn reject(&mut self, reason: impl Into<String>) {
        self.reason = reason.into();
        self.package = None;
        self.path = None;
        self._hold = None;
        if let Some(copy) = self.copy.take() {
            discard(&copy);
        }
    }
}

/// 测试里：[`choose_with`]，插件从工作进程自己的那两个参数（`--plugin`、`--plugin-sha256`）里取。
#[cfg(test)]
pub fn choose(
    parsed: &Arguments,
    adapter: &Adapter,
    copies: &Path,
    system: System,
    apple_silicon: bool,
    chip: &dyn Fn() -> String,
    loader: ane::Loader,
) -> Result<Chosen, Failure> {
    choose_with(parsed, &PLUGIN_FLAGS, adapter, copies, system, apple_silicon, chip, loader)
}

/// 照命令行核插件：目录和清单哈希从 `flags` 那两个参数里取（`--plugin <目录> --plugin-sha256 <清单哈希>`，嵌入的声音编码器是
/// `--audio-plugin`、`--audio-plugin-sha256`；调用方已经确认要的是 `--backend ane`）。
/// 先看系统够不够新，不够就不碰插件；够的话另存一份、在那一份上核。没过就是那个原因，那一份副本删掉；核过的留在固定的
/// 路径上，同名插件别的版本的副本删掉，再按 `ane.json` 打开（`chip` 拿来对 `profiles` 的行名）：清单不认的原因是那句
/// 说明，副本也删掉；认的把包交回去，函数由调用方加载（`loader` 是怎么加载）。这时原因是 `unavailable`：算在哪儿由
/// 工作进程的适配器定，接上了的由它改写。撤回清单读不了是退出码 4。
#[allow(clippy::too_many_arguments)]
pub fn choose_with(
    parsed: &Arguments,
    flags: &Flags,
    adapter: &Adapter,
    copies: &Path,
    system: System,
    apple_silicon: bool,
    chip: &dyn Fn() -> String,
    loader: ane::Loader,
) -> Result<Chosen, Failure> {
    let revocations =
        parsed.texts.get(lines::REVOCATIONS).map(|path| Revocations::read(Path::new(path))).transpose()?;
    let Some(source) = parsed.texts.get(flags.plugin) else { return Ok(Chosen::unused("no_package")) };
    if let Err(reason) = system_policy(system, apple_silicon) {
        return Ok(Chosen::unused(reason));
    }
    let model = Path::new(&parsed.model_dir).file_name().map(|name| name.to_string_lossy().into_owned());
    let pinned = parsed.texts.get(flags.sha256).map(String::as_str);
    let mut copy = None;
    let mut verified = |refresh: bool| -> Result<(Plugin, PathBuf, Hold), Rejected> {
        let made = private_copy(Path::new(source), copies, refresh, None)?;
        copy = Some(made.clone());
        // 核之前就占上：核的时候别的进程删不了它
        let held = hold(&made).ok_or_else(|| Rejected::Files("这份副本正被别的进程删掉".into()))?;
        let plugin = verify(&made, pinned, adapter, model.as_deref(), revocations.as_ref())?;
        Ok((plugin, made, held))
    };
    let outcome = match verified(false) {
        // 以前存的那一份坏了：从原目录重新存一次再核（重存时自己不占着：上一次的锁这时已经放了）
        Err(Rejected::Files(_)) => verified(true),
        other => other,
    };
    match outcome {
        Ok((plugin, kept, held)) => {
            discard_other_versions(&plugin.name, &kept);
            match ane::Package::open(&kept, &chip(), adapter.kind, loader) {
                Ok(package) => {
                    eprintln!("luoke-engine: 插件 {} 核过了", plugin.path());
                    Ok(Chosen {
                        reason: lines::NO_ANE.into(),
                        package: Some(Arc::new(package)),
                        path: Some(plugin.path()),
                        copy: Some(kept),
                        _hold: Some(held),
                    })
                }
                Err(reason) => {
                    eprintln!("luoke-engine: 插件 {}：{reason}", plugin.path());
                    // 适配器读 ane.json 时不认：这个插件不能用，不再占着，副本也删掉（别的进程正用着的不删）
                    drop(held);
                    discard(&kept);
                    Ok(Chosen::unused(reason))
                }
            }
        }
        Err(rejected) => {
            eprintln!("luoke-engine: {rejected}");
            // 核没过的副本不留。别的进程正用着的不删
            if let Some(copy) = copy {
                discard(&copy);
            }
            Ok(Chosen::unused(rejected.reason()))
        }
    }
}

/// `choose`，用这台机器的系统版本和芯片、引擎自己存副本的地方，真的去加载（Core ML）。
pub fn choose_here(parsed: &Arguments, adapter: &Adapter) -> Result<Chosen, Failure> {
    choose_here_with(parsed, &PLUGIN_FLAGS, adapter)
}

/// [`choose_here`]，插件的目录和清单哈希从 `flags` 那两个参数里取。
pub fn choose_here_with(parsed: &Arguments, flags: &Flags, adapter: &Adapter) -> Result<Chosen, Failure> {
    let (system, arm) = (System::current(), cfg!(target_arch = "aarch64"));
    choose_with(parsed, flags, adapter, &default_copies(), system, arm, &ane::device_chip, ane::core_ml())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::sync::atomic::AtomicU32;

    const NEW_ENOUGH: System = System { major: 27, minor: 0 };
    /// 嵌入的包：两个档位，按芯片分了行
    const ANE_JSON: &str = r#"{"format": 1, "backend": "coreml", "runtime": {},
        "functions": {"embed_s128": {"op": "embed", "seq": 128, "segments": 32, "inputs": [{"name": "x", "dtype": "fp16"}]},
                      "embed_s256": {"op": "embed", "seq": 256, "segments": 32, "inputs": [{"name": "x", "dtype": "fp16"}]}},
        "profiles": {"default": {"use": ["embed_s128"]}, "Apple M6": {"use": ["embed_s128", "embed_s256"]}}}"#;

    /// `choose`，芯片当成 M6，加载用替身（每个函数都成）。
    fn on(parsed: &Arguments, adapter: &Adapter, copies: &Path, system: System, arm: bool) -> Result<Chosen, Failure> {
        let loader: ane::Loader = Arc::new(|_, _| Ok(ane::Loaded::stand_in()));
        choose(parsed, adapter, copies, system, arm, &|| "Apple M6".into(), loader)
    }

    /// 一个合成的插件目录和放副本的目录，用完删掉。
    struct Fixture {
        root: PathBuf,
        dir: PathBuf,
        copies: PathBuf,
        /// 这条测试跑着的时候别的测试不起子进程（见 [`crate::starting_a_child`]）
        _quiet: std::sync::RwLockReadGuard<'static, ()>,
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            unlock(&self.root);
            let _ = fs::remove_dir_all(&self.root);
        }
    }

    impl Fixture {
        fn new() -> Fixture {
            static NEXT: AtomicU32 = AtomicU32::new(0);
            let _quiet = crate::no_child_is_starting();
            let n = NEXT.fetch_add(1, Ordering::SeqCst);
            let root = std::env::temp_dir().join(format!("luoke-rt-plugin-{}-{n}", std::process::id()));
            let _ = fs::remove_dir_all(&root);
            let dir = root.join("plugin");
            fs::create_dir_all(dir.join("model.mlmodelc/weights")).unwrap();
            fs::write(dir.join("ane.json"), ANE_JSON).unwrap();
            fs::write(dir.join("model.mlmodelc/weights/weight.bin"), [1u8, 2, 3, 4]).unwrap();
            Fixture { copies: root.join("copies"), dir, root, _quiet }
        }

        fn weight(&self) -> PathBuf {
            self.dir.join("model.mlmodelc/weights/weight.bin")
        }

        /// 写一份清单，返回它的哈希。
        fn manifest_with(&self, change: impl FnOnce(&mut Value)) -> String {
            let mut files = serde_json::Map::new();
            for name in ["ane.json", "model.mlmodelc/weights/weight.bin"] {
                let data = fs::read(self.dir.join(name)).unwrap();
                files.insert(name.into(), json!({"sha256": hex(&crate::images::sha256(&data)), "bytes": data.len()}));
            }
            let mut manifest = json!({"schema": 1, "name": "ane-test", "version": "1.2.0", "kind": "backend", "backend": "ane",
                "adapter": "embeddinggemma2", "adapter_api": 1, "model": "m", "files": files});
            change(&mut manifest);
            let data = serde_json::to_vec(&manifest).unwrap();
            fs::write(self.dir.join("plugin.json"), &data).unwrap();
            hex(&crate::images::sha256(&data))
        }

        fn manifest(&self) -> String {
            self.manifest_with(|_| {})
        }

        fn verify(&self, pinned: Option<&str>) -> Option<&'static str> {
            reason(verify(&self.dir, pinned, &EMBEDDER, Some("m"), None))
        }

        fn choose(&self, pin: &str, adapter: &Adapter, extra: &[&str]) -> String {
            let mut args =
                vec!["/models/m", "--backend", "ane", "--plugin", self.dir.to_str().unwrap(), "--plugin-sha256", pin];
            args.extend_from_slice(extra);
            let args: Vec<String> = args.into_iter().map(String::from).collect();
            let parsed =
                lines::parse(&args, lines::BACKEND_INTEGERS, lines::BACKEND_TEXTS, lines::BACKEND_FLAGS).unwrap();
            self.chosen(&parsed, adapter).reason
        }

        fn chosen(&self, parsed: &Arguments, adapter: &Adapter) -> Chosen {
            on(parsed, adapter, &self.copies, NEW_ENOUGH, true).ok().unwrap()
        }

        /// 放副本的目录里留下的副本（锁文件、存到一半的不算）。
        fn leftovers(&self) -> Vec<String> {
            let mut names: Vec<String> = fs::read_dir(&self.copies)
                .map(|entries| entries.flatten().map(|e| e.file_name().to_string_lossy().into_owned()).collect())
                .unwrap_or_default();
            names.retain(|name| !name.starts_with('.'));
            names.sort();
            names
        }

        fn hidden(&self, prefix: &str) -> usize {
            fs::read_dir(&self.copies)
                .map(|entries| {
                    entries.flatten().filter(|e| e.file_name().to_string_lossy().starts_with(prefix)).count()
                })
                .unwrap_or(0)
        }
    }

    fn reason(outcome: Result<Plugin, Rejected>) -> Option<&'static str> {
        outcome.err().map(|rejected| rejected.reason())
    }

    fn revocations(text: &str, at: &Path) -> Revocations {
        fs::write(at, text).unwrap();
        Revocations::read(at).unwrap()
    }

    #[test]
    fn a_good_plugin_verifies() {
        let fixture = Fixture::new();
        let pin = fixture.manifest();
        let plugin = verify(&fixture.dir, Some(&pin), &EMBEDDER, Some("m"), None).unwrap();
        assert_eq!(plugin.path(), "ane-test@1.2.0");
        // 哈希大小写都认；没说模型的不比模型
        assert_eq!(fixture.verify(Some(&pin.to_uppercase())), None);
        assert_eq!(reason(verify(&fixture.dir, Some(&pin), &EMBEDDER, None, None)), None);
    }

    #[test]
    fn the_pin_must_match_and_is_required() {
        let fixture = Fixture::new();
        let pin = fixture.manifest();
        let reversed: String = pin.chars().rev().collect();
        assert_eq!(fixture.verify(Some(&reversed)), Some("plugin_pin"));
        assert_eq!(fixture.verify(None), Some("plugin_pin"));
        // 清单改一个字，哈希就对不上
        fixture.manifest_with(|m| m["version"] = json!("1.2.1"));
        assert_eq!(fixture.verify(Some(&pin)), Some("plugin_pin"));
    }

    #[test]
    fn files_must_match_the_manifest_exactly() {
        let fixture = Fixture::new();
        let mut pin = fixture.manifest();
        fs::write(fixture.weight(), [1u8, 2, 3, 5]).unwrap();
        assert_eq!(fixture.verify(Some(&pin)), Some("plugin_files")); // 内容变了
        fs::write(fixture.weight(), [1u8, 2, 3, 4, 5]).unwrap();
        assert_eq!(fixture.verify(Some(&pin)), Some("plugin_files")); // 大小变了
        pin = fixture.manifest();
        fs::write(fixture.dir.join("model.mlmodelc/extra.txt"), "x").unwrap();
        assert_eq!(fixture.verify(Some(&pin)), Some("plugin_files")); // 多了一个
        fs::remove_file(fixture.dir.join("model.mlmodelc/extra.txt")).unwrap();
        assert_eq!(fixture.verify(Some(&pin)), None);
        fs::remove_file(fixture.dir.join("ane.json")).unwrap();
        assert_eq!(fixture.verify(Some(&pin)), Some("plugin_files")); // 少了一个
        std::os::unix::fs::symlink("/etc/hosts", fixture.dir.join("ane.json")).unwrap();
        assert_eq!(fixture.verify(Some(&pin)), Some("plugin_files")); // 符号链接
    }

    #[test]
    fn file_sizes_and_hashes_must_be_listed() {
        let fixture = Fixture::new();
        let pin = fixture.manifest_with(|m| m["files"]["ane.json"]["bytes"] = json!(1));
        assert_eq!(fixture.verify(Some(&pin)), Some("plugin_files"));
        let pin = fixture.manifest_with(|m| {
            m["files"]["ane.json"].as_object_mut().unwrap().remove("bytes");
        });
        assert_eq!(fixture.verify(Some(&pin)), Some("plugin_manifest"));
        let pin = fixture.manifest_with(|m| {
            m["files"]["ane.json"].as_object_mut().unwrap().remove("sha256");
        });
        assert_eq!(fixture.verify(Some(&pin)), Some("plugin_manifest"));
    }

    #[test]
    fn adapter_api_and_model_must_fit() {
        let fixture = Fixture::new();
        let pin = fixture.manifest();
        assert_eq!(reason(verify(&fixture.dir, Some(&pin), &SCORER, Some("m"), None)), Some("plugin_adapter"));
        let newer = Adapter { name: "embeddinggemma2", api: 2..=3, kind: ane::Kind::Embedder };
        assert_eq!(reason(verify(&fixture.dir, Some(&pin), &newer, Some("m"), None)), Some("plugin_adapter"));
        assert_eq!(reason(verify(&fixture.dir, Some(&pin), &EMBEDDER, Some("other"), None)), Some("plugin_adapter"));
    }

    #[test]
    fn bad_manifests() {
        let fixture = Fixture::new();
        type Change = Box<dyn Fn(&mut Value)>;
        let changes: Vec<Change> = vec![
            Box::new(|m| m["schema"] = json!(2)),
            Box::new(|m| m["kind"] = json!("structure")),
            Box::new(|m| m["name"] = json!("ane")),
            Box::new(|m| m["name"] = json!("a@b")),
            Box::new(|m| m["files"] = json!({})),
            Box::new(|m| m["files"] = json!({"ane.json": "x"})),
            Box::new(|m| {
                m.as_object_mut().unwrap().remove("adapter_api");
            }),
            Box::new(|m| {
                m.as_object_mut().unwrap().remove("version");
            }),
        ];
        for change in changes {
            let pin = fixture.manifest_with(change);
            assert_eq!(fixture.verify(Some(&pin)), Some("plugin_manifest"));
        }
        fs::write(fixture.dir.join("plugin.json"), "[]").unwrap();
        assert_eq!(fixture.verify(Some(&hex(&crate::images::sha256(b"[]")))), Some("plugin_manifest"));
        fs::remove_file(fixture.dir.join("plugin.json")).unwrap();
        assert_eq!(fixture.verify(Some("00")), Some("plugin_manifest"));
    }

    #[test]
    fn revoked_by_plugin_name_or_by_backend() {
        let fixture = Fixture::new();
        let pin = fixture.manifest();
        let list = fixture.root.join("revocations.json");
        let check = |text: &str| {
            reason(verify(&fixture.dir, Some(&pin), &EMBEDDER, Some("m"), Some(&revocations(text, &list))))
        };
        assert_eq!(check(r#"{"schema": 1, "backends": {"ane-test": ["1.2.0"]}}"#), Some("revoked"));
        assert_eq!(check(r#"{"schema": 1, "backends": {"ane": ["*"]}}"#), Some("revoked"));
        assert_eq!(check(r#"{"schema": 1, "backends": {"ane-test": ["1.1.0"], "other": ["*"]}}"#), None);
        assert_eq!(check(r#"{"schema": 1}"#), None);
        // 读不了、格式不对是退出码 4
        for text in ["[", r#"{"backends": []}"#, r#"{"backends": {"ane": "*"}}"#, r#"{"backends": {"ane": [1]}}"#] {
            fs::write(&list, text).unwrap();
            assert_eq!(Revocations::read(&list).unwrap_err().0, 4, "{text}");
        }
        assert_eq!(Revocations::read(&fixture.root.join("none.json")).unwrap_err().0, 4);
    }

    #[test]
    fn the_private_copy_is_independent_and_stable() {
        let fixture = Fixture::new();
        let pin = fixture.manifest();
        let copy = private_copy(&fixture.dir, &fixture.copies, false, None).unwrap();
        assert_eq!(copy.file_name().unwrap().to_str(), Some(pin.as_str()));
        assert_eq!(reason(verify(&copy, Some(&pin), &EMBEDDER, None, None)), None);
        fs::write(fixture.weight(), [9u8, 9]).unwrap();
        assert_eq!(fs::read(copy.join("model.mlmodelc/weights/weight.bin")).unwrap(), [1u8, 2, 3, 4]);
        // 第二次起来：还是那一份
        assert_eq!(private_copy(&fixture.dir, &fixture.copies, false, None).unwrap(), copy);
        assert_eq!(reason(verify(&copy, Some(&pin), &EMBEDDER, None, None)), None);
        // 原目录已经和清单对不上了
        assert_eq!(fixture.verify(Some(&pin)), Some("plugin_files"));
        // 副本是只读的
        assert!(fs::write(copy.join("ane.json"), "x").is_err());
        assert!(fs::write(copy.join("new.txt"), "x").is_err());
        // 新版本存进来：清单还没核，旧版本的副本先留着；核过以后才删
        fs::write(fixture.weight(), [1u8, 2, 3, 4]).unwrap();
        let pin2 = fixture.manifest_with(|m| m["version"] = json!("1.3.0"));
        let copy2 = private_copy(&fixture.dir, &fixture.copies, false, None).unwrap();
        assert_eq!(copy2.file_name().unwrap().to_str(), Some(pin2.as_str()));
        assert!(copy.exists());
        discard_other_versions("ane-test", &copy2);
        assert!(!copy.exists());
        assert_eq!(fixture.leftovers(), vec![pin2.clone()]);
        // 副本坏了：refresh 重新存
        unlock(&copy2);
        fs::remove_file(copy2.join("ane.json")).unwrap();
        assert_eq!(reason(verify(&copy2, Some(&pin2), &EMBEDDER, None, None)), Some("plugin_files"));
        let again = private_copy(&fixture.dir, &fixture.copies, true, None).unwrap();
        assert_eq!(reason(verify(&again, Some(&pin2), &EMBEDDER, None, None)), None);
        assert_eq!(fixture.hidden(".staging-"), 0);
    }

    #[test]
    fn a_copy_another_process_finished_first_is_used() {
        let fixture = Fixture::new();
        let pin = fixture.manifest();
        // 改名之前别的进程已经把同一个插件存好了（这里那一份不全，还多一个文件）
        let theirs = |target: &Path| {
            fs::create_dir_all(target).unwrap();
            fs::copy(fixture.dir.join("plugin.json"), target.join("plugin.json")).unwrap();
            fs::write(target.join("theirs"), "x").unwrap();
        };
        let copy = private_copy(&fixture.dir, &fixture.copies, false, Some(&theirs)).unwrap();
        assert_eq!(copy.file_name().unwrap().to_str(), Some(pin.as_str()));
        assert!(copy.join("theirs").exists());
        // 自己那份不留
        assert_eq!(fixture.hidden(".staging-"), 0);
        // 那一份和清单对不上：选后端时重存一次
        assert_eq!(fixture.choose(&pin, &EMBEDDER, &[]), lines::NO_ANE);
        assert!(!copy.join("theirs").exists());
    }

    #[test]
    fn rejected_copies_are_removed_and_the_verified_one_stays() {
        let fixture = Fixture::new();
        let list = fixture.root.join("revocations.json");
        fs::write(&list, r#"{"schema": 1, "backends": {"ane-test": ["1.2.0"]}}"#).unwrap();
        fixture.manifest();
        assert_eq!(fixture.choose("ab", &EMBEDDER, &[]), "plugin_pin");
        assert!(fixture.leftovers().is_empty());
        let pin = fixture.manifest_with(|m| m["schema"] = json!(2));
        assert_eq!(fixture.choose(&pin, &EMBEDDER, &[]), "plugin_manifest");
        assert!(fixture.leftovers().is_empty());
        let pin = fixture.manifest_with(|m| m["adapter"] = json!("other"));
        assert_eq!(fixture.choose(&pin, &EMBEDDER, &[]), "plugin_adapter");
        assert!(fixture.leftovers().is_empty());
        let pin = fixture.manifest();
        assert_eq!(fixture.choose(&pin, &SCORER, &[]), "plugin_adapter");
        assert_eq!(fixture.choose(&pin, &EMBEDDER, &[lines::REVOCATIONS, list.to_str().unwrap()]), "revoked");
        assert!(fixture.leftovers().is_empty());
        fs::write(fixture.weight(), [9u8, 9, 9, 9]).unwrap(); // 一样大、内容变了：重存一次还是不对
        assert_eq!(fixture.choose(&pin, &EMBEDDER, &[]), "plugin_files");
        assert!(fixture.leftovers().is_empty());
        fs::write(fixture.weight(), [1u8, 2, 3, 4]).unwrap();
        assert_eq!(fixture.choose(&pin, &EMBEDDER, &[]), lines::NO_ANE);
        assert_eq!(fixture.leftovers(), vec![pin.clone()]);
        assert_eq!(fixture.hidden(".staging-"), 0);
        // 撤回清单读不了：退出码 4
        let args: Vec<String> =
            ["/m", "--backend", "ane", "--revocations", "/nonexistent/list.json"].map(String::from).to_vec();
        let parsed = lines::parse(&args, lines::BACKEND_INTEGERS, lines::BACKEND_TEXTS, lines::BACKEND_FLAGS).unwrap();
        assert_eq!(on(&parsed, &EMBEDDER, &fixture.copies, NEW_ENOUGH, true).err().map(|failure| failure.0), Some(4));
    }

    /// 别的测试一边起子进程（经 [`crate::starting_a_child`]），这里一边反复走「副本被拒、要删掉」：一份都不留下。
    /// 不经那把锁直接起子进程的话会留下：子进程换成新程序之前带着副本锁文件的描述符，删副本要的独占锁拿不到。
    /// 引擎自己只有看护进程起子进程，它不核插件，所以产品里同一个进程不会这样。
    #[test]
    fn rejected_copies_are_removed_while_other_tests_start_children() {
        use std::sync::atomic::AtomicBool;
        use std::sync::Arc;
        static STARTED: AtomicU32 = AtomicU32::new(0);
        let stop = Arc::new(AtomicBool::new(false));
        let starting: Vec<_> = (0..2)
            .map(|_| {
                let stop = stop.clone();
                std::thread::spawn(move || {
                    while !stop.load(Ordering::SeqCst) {
                        let child = {
                            let _alone = crate::starting_a_child();
                            std::process::Command::new("/usr/bin/true").spawn()
                        };
                        if let Ok(mut child) = child {
                            let _ = child.wait();
                            STARTED.fetch_add(1, Ordering::SeqCst);
                        }
                    }
                })
            })
            .collect();
        // 每一轮开头看一眼已经起了几个：和上一轮不一样，就是两轮之间插进了新的子进程
        let (mut left, mut between, mut last) = (0, 0, 0);
        for _ in 0..150 {
            let now = STARTED.load(Ordering::SeqCst);
            between += usize::from(now != last);
            last = now;
            let fixture = Fixture::new();
            fixture.manifest();
            assert_eq!(fixture.choose("ab", &EMBEDDER, &[]), "plugin_pin");
            left += usize::from(!fixture.leftovers().is_empty());
            let pin = fixture.manifest_with(|m| m["schema"] = json!(2));
            assert_eq!(fixture.choose(&pin, &EMBEDDER, &[]), "plugin_manifest");
            left += usize::from(!fixture.leftovers().is_empty());
        }
        stop.store(true, Ordering::SeqCst);
        for thread in starting {
            thread.join().unwrap();
        }
        let started = STARTED.load(Ordering::SeqCst);
        // 这只说明起子进程和删副本是交替着来的（有那把锁，它们不会真的同时）；落在一次操作当中的那种见下一条
        assert!(between >= 20, "150 轮里只有 {between} 轮之间起过子进程（一共起了 {started} 个）");
        assert_eq!(left, 0, "起了 {started} 个子进程，300 次里有 {left} 次副本没删掉");
    }

    /// 测试起的子进程最后怎么样了。
    #[derive(Debug, PartialEq)]
    enum Left {
        /// 让它走（关掉它的标准输入）以后自己退出了，已经回收
        Exited,
        /// 时限以内没退出，强行结束了，已经回收
        Killed,
        /// 强行结束不了，或者结束以后时限以内还收不回：它还在，进程号在这里。这不是清理成功
        StillThere(u32),
        /// 问它退出了没有时出错
        Unknown(String),
    }

    /// 让测试起的子进程走、收回来；每一步都有时限。`kill` 是强行结束的那一下（测试里换成会失败的）。
    fn let_go(
        child: &mut std::process::Child,
        within: std::time::Duration,
        kill: &mut dyn FnMut(&mut std::process::Child) -> std::io::Result<()>,
    ) -> Left {
        let gone = |child: &mut std::process::Child| -> Result<bool, String> {
            let until = std::time::Instant::now() + within;
            loop {
                match child.try_wait() {
                    Ok(Some(_)) => return Ok(true),
                    Ok(None) if std::time::Instant::now() >= until => return Ok(false),
                    Ok(None) => std::thread::sleep(std::time::Duration::from_millis(5)),
                    Err(e) => return Err(e.to_string()),
                }
            }
        };
        drop(child.stdin.take());
        match gone(child) {
            Ok(true) => return Left::Exited,
            Ok(false) => {}
            Err(why) => return Left::Unknown(why),
        }
        if kill(child).is_err() {
            return Left::StillThere(child.id());
        }
        match gone(child) {
            Ok(true) => Left::Killed,
            Ok(false) => Left::StillThere(child.id()),
            Err(why) => Left::Unknown(why),
        }
    }

    /// 测试起的子进程交接的地方：起它的线程放进来，测试取走。两边谁最后放手，里面还有没取走的子进程（交晚了、
    /// 测试已经不等了、哪一边中途失败了），就在这里让它走、收回来（有时限），结果写进 `report`。
    struct Kept {
        child: std::sync::Mutex<Option<std::process::Child>>,
        report: std::sync::Arc<std::sync::Mutex<Option<Left>>>,
    }

    impl Kept {
        fn new() -> (std::sync::Arc<Kept>, std::sync::Arc<std::sync::Mutex<Option<Left>>>) {
            let report = std::sync::Arc::new(std::sync::Mutex::new(None));
            (std::sync::Arc::new(Kept { child: std::sync::Mutex::new(None), report: report.clone() }), report)
        }

        fn put(&self, child: std::process::Child) {
            *self.child.lock().unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(child);
        }

        /// 取走；`within` 以内没有就是 None。
        fn take(&self, within: std::time::Duration) -> Option<std::process::Child> {
            let until = std::time::Instant::now() + within;
            loop {
                let child = self.child.lock().unwrap_or_else(|poisoned| poisoned.into_inner()).take();
                if child.is_some() || std::time::Instant::now() >= until {
                    return child;
                }
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
        }
    }

    impl Drop for Kept {
        fn drop(&mut self) {
            let left = self.child.get_mut().unwrap_or_else(|poisoned| poisoned.into_inner()).take();
            if let Some(mut child) = left {
                let left = let_go(&mut child, std::time::Duration::from_secs(5), &mut |child| child.kill());
                *self.report.lock().unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(left);
            }
        }
    }

    /// 这个进程号现在还有没有进程（收回来了的没有）。
    fn exists(pid: u32) -> bool {
        let _alone = crate::starting_a_child();
        std::process::Command::new("/bin/ps")
            .args(["-o", "pid=", "-p", &pid.to_string()])
            .output()
            .map(|out| !String::from_utf8_lossy(&out.stdout).trim().is_empty())
            .unwrap_or(true)
    }

    const ASKED: usize = 0;
    const LOCKED: usize = 1;
    const SPAWNED: usize = 2;
    const FAILED: usize = 3;

    /// [`child_start_in_the_middle_of_saving_a_copy`] 看到的。
    #[derive(Debug)]
    struct Middle {
        /// 存副本当中：要了几次，拿到锁几次，spawn 回来说起成几次、起不成几次
        in_the_middle: [u32; 4],
        /// 夹具还拿着的时候，`early` 以内子进程交过来了没有
        early: bool,
        at_the_end: [u32; 4],
        /// 起成的那个子进程最后怎么样；没起成、或者等到最后也没交过来是 None
        left: Option<Left>,
        /// 子进程是最后那次等待过了以后、线程做完时才取到的
        late: bool,
        /// 起子进程的线程时限以内做完、汇合了
        joined: bool,
    }

    /// 存副本存到一半（存好了、还没改名）时，另一个线程去起 `program`（要是等标准输入关掉才退出的）。
    /// `through_the_lock` 是 false 时不经测试的那把锁，当对照。`early`：存完以后、夹具还拿着时，先等这么久看子进程来了没有。
    /// 子进程 spawn 一回来就记、就交给这里；这里负责让它走、收回来，各步都有时限。
    fn child_start_in_the_middle_of_saving_a_copy(
        program: &'static str,
        through_the_lock: bool,
        early: std::time::Duration,
        // 拿到锁以后先等这么久再起；夹具放掉以后最多等这么久取子进程
        (dawdle, last): (std::time::Duration, std::time::Duration),
    ) -> Middle {
        use std::sync::mpsc;
        use std::sync::Arc;
        use std::time::{Duration, Instant};
        let counts: Arc<[AtomicU32; 4]> = Arc::new(std::array::from_fn(|_| AtomicU32::new(0)));
        let read = |counts: &[AtomicU32; 4]| -> [u32; 4] { std::array::from_fn(|i| counts[i].load(Ordering::SeqCst)) };
        let (ask, told) = mpsc::channel::<()>();
        let (kept, _report) = Kept::new();
        let hand = kept.clone();
        let (done, is_done) = mpsc::channel::<()>();
        let theirs = counts.clone();
        let starter = std::thread::spawn(move || {
            if told.recv_timeout(Duration::from_secs(10)).is_ok() {
                theirs[ASKED].fetch_add(1, Ordering::SeqCst);
                let alone = through_the_lock.then(crate::starting_a_child);
                theirs[LOCKED].fetch_add(u32::from(alone.is_some()), Ordering::SeqCst);
                std::thread::sleep(dawdle);
                let child = std::process::Command::new(program)
                    .stdin(std::process::Stdio::piped())
                    .stdout(std::process::Stdio::null())
                    .spawn();
                drop(alone);
                match child {
                    Ok(child) => {
                        theirs[SPAWNED].fetch_add(1, Ordering::SeqCst);
                        hand.put(child);
                    }
                    Err(_) => {
                        theirs[FAILED].fetch_add(1, Ordering::SeqCst);
                    }
                }
            }
            // 交接的地方先放手，再说做完了：测试那边已经不等了的话，子进程在这一下里收回来
            drop(hand);
            let _ = done.send(());
        });
        let seen = std::cell::Cell::new([0; 4]);
        let (mut child, mut came_early) = (None, false);
        {
            let fixture = Fixture::new();
            fixture.manifest();
            let in_the_middle = |_: &Path| {
                ask.send(()).unwrap();
                let until = Instant::now() + Duration::from_secs(5);
                while counts[ASKED].load(Ordering::SeqCst) == 0 && Instant::now() < until {
                    std::thread::sleep(Duration::from_millis(1));
                }
                // 它已经在要了；再等一会儿，起得成的话这时候早起成了
                std::thread::sleep(Duration::from_millis(200));
                seen.set(read(&counts));
            };
            if let Ok(copy) = private_copy(&fixture.dir, &fixture.copies, false, Some(&in_the_middle)) {
                discard(&copy);
            }
            if !early.is_zero() {
                child = kept.take(early);
                came_early = child.is_some();
            }
        }
        // 夹具放掉了：起子进程的线程这才过得去。子进程、线程都等有限的时间，等不到就照实说，不当成收好了
        if child.is_none() {
            child = kept.take(last);
        }
        let joined = is_done.recv_timeout(Duration::from_secs(10)).is_ok();
        if joined {
            starter.join().unwrap();
        }
        // 那次等待过了以后才交过来的：线程做完了就再取一次。线程没做完的不在这里等，它做完时交接的地方自己收
        let late = child.is_none() && joined;
        if late {
            child = kept.take(Duration::ZERO);
        }
        let late = late && child.is_some();
        let left = child.as_mut().map(|child| let_go(child, Duration::from_secs(5), &mut |child| child.kill()));
        Middle { in_the_middle: seen.get(), early: came_early, at_the_end: read(&counts), left, late, joined }
    }

    /// 平常：拿到锁就起，夹具放掉以后最多等 10 秒取子进程。
    const USUAL: (std::time::Duration, std::time::Duration) =
        (std::time::Duration::ZERO, std::time::Duration::from_secs(10));

    /// 子进程比最后那次等待来得晚（拿到锁以后拖了 0.8 秒才起，测试只等 0.2 秒）：那次等待照实是没等到；
    /// 线程做完以后再取一次，取到了，照样让它走、收回来。
    #[test]
    fn a_child_started_later_than_the_last_wait_is_picked_up_when_the_thread_ends_and_is_reaped() {
        use std::time::Duration;
        let seen = child_start_in_the_middle_of_saving_a_copy(
            "/bin/cat",
            true,
            Duration::ZERO,
            (Duration::from_millis(800), Duration::from_millis(200)),
        );
        assert_eq!(seen.at_the_end, [1, 1, 1, 0]);
        assert_eq!((seen.late, seen.left, seen.joined), (true, Some(Left::Exited), true));
    }

    /// 没人来取的三种：测试那边已经不等了（放手了）以后子进程才交过来；交完以后线程自己失败了；
    /// 等着听进程号的那一头先没了。子进程一起来就先交给交接的地方、进程号先记下，然后才通知，通知不到不算失败：
    /// 三种都由交接的地方在最后一个放手的人那里把它结束、收回来，进程号上不再有进程。
    #[test]
    fn a_child_handed_over_when_nobody_takes_it_any_more_is_killed_and_reaped() {
        use std::sync::mpsc;
        use std::time::Duration;
        for (fails, listening) in [(false, true), (true, true), (false, false)] {
            let (kept, report) = Kept::new();
            let (go, may_start) = mpsc::channel::<()>();
            let (tell, told) = mpsc::channel::<u32>();
            let started = std::sync::Arc::new(AtomicU32::new(0));
            let theirs = started.clone();
            let (done, is_done) = mpsc::channel::<()>();
            let hand = kept.clone();
            let starter = std::thread::spawn(move || {
                // 做完（或者失败）都回报一声
                struct Done(mpsc::Sender<()>);
                impl Drop for Done {
                    fn drop(&mut self) {
                        let _ = self.0.send(());
                    }
                }
                let _done = Done(done);
                let hand = hand;
                may_start.recv_timeout(Duration::from_secs(10)).unwrap();
                let child = {
                    let _alone = crate::starting_a_child();
                    std::process::Command::new("/bin/sleep")
                        .arg("30")
                        .stdin(std::process::Stdio::piped())
                        .spawn()
                        .unwrap()
                };
                // 先记进程号、交出去，再通知：通知不到（那一头没了）也不会把子进程丢在半路
                let pid = child.id();
                theirs.store(pid, Ordering::SeqCst);
                hand.put(child);
                let heard = tell.send(pid).is_ok();
                assert!(!fails, "交完以后线程自己失败");
                assert_eq!(heard, listening);
            });
            // 测试不等了：放手以后才让它起
            drop(kept);
            let told = listening.then_some(told);
            go.send(()).unwrap();
            if let Some(told) = &told {
                told.recv_timeout(Duration::from_secs(10)).expect("子进程没起来");
            }
            let finished = is_done.recv_timeout(Duration::from_secs(20)).is_ok();
            let pid = started.load(Ordering::SeqCst);
            assert!(finished, "线程 20 秒没做完，子进程 {pid} 可能还在");
            assert!(pid != 0, "子进程没起来");
            assert_eq!(starter.join().is_err(), fails);
            // sleep 不看标准输入：让它走它不走，是强行结束的
            let left = report.lock().unwrap().take();
            assert_eq!(left, Some(Left::Killed), "fails={fails} listening={listening}");
            assert!(!exists(pid), "子进程 {pid} 还在（fails={fails} listening={listening}）");
        }
    }

    /// 存副本当中要起的子进程：已经要了，但没拿到锁，spawn 没回来（没起成也没失败）；这条测试放手以后才起成，
    /// 让它走、收回来了，线程也汇合了。
    /// 能说的只有这些：那个线程当时是不是正停在锁上，从外面看不出来。
    #[test]
    fn a_child_start_asked_for_in_the_middle_of_saving_a_copy_does_not_happen_before_the_test_lets_go() {
        let seen = child_start_in_the_middle_of_saving_a_copy("/bin/cat", true, std::time::Duration::ZERO, USUAL);
        assert_eq!(seen.in_the_middle, [1, 0, 0, 0], "存副本当中：要了、拿到锁、起成、起不成");
        assert_eq!(seen.at_the_end, [1, 1, 1, 0], "最后：要了、拿到锁、起成、起不成");
        assert_eq!((seen.left, seen.joined), (Some(Left::Exited), true));
    }

    /// 时限以内没等到子进程（夹具还拿着，它过不去）：照实是「没来」；放手以后它来了，照样让它走、收回来、线程汇合。
    #[test]
    fn a_child_start_that_does_not_come_in_time_is_said_so_and_is_still_cleaned_up_once_let_through() {
        let seen =
            child_start_in_the_middle_of_saving_a_copy("/bin/cat", true, std::time::Duration::from_millis(300), USUAL);
        assert!(!seen.early, "夹具还拿着，子进程不该来");
        assert_eq!(seen.at_the_end, [1, 1, 1, 0]);
        assert_eq!((seen.left, seen.joined), (Some(Left::Exited), true));
    }

    /// 起不成（没有这个程序）：spawn 一回来就记成起不成，没有子进程要收，线程汇合。
    #[test]
    fn a_child_that_cannot_be_started_is_counted_as_failed_and_there_is_nothing_to_reap() {
        let seen = child_start_in_the_middle_of_saving_a_copy(
            "/nonexistent/luoke-engine-test-child",
            true,
            std::time::Duration::ZERO,
            USUAL,
        );
        assert_eq!(seen.in_the_middle, [1, 0, 0, 0]);
        assert_eq!(seen.at_the_end, [1, 1, 0, 1], "最后：要了、拿到锁、起成、起不成");
        assert_eq!((seen.left, seen.joined), (None, true));
    }

    /// 让它走它不走的子进程：时限到了强行结束、收回来。强行结束不了的：说它还在、给进程号，不说收好了。
    #[test]
    fn a_test_child_that_does_not_leave_is_killed_and_one_that_cannot_be_killed_is_said_to_be_still_there() {
        use std::time::{Duration, Instant};
        let start = || {
            let _alone = crate::starting_a_child();
            std::process::Command::new("/bin/sleep").arg("30").stdin(std::process::Stdio::piped()).spawn().unwrap()
        };
        let mut deaf = start();
        let began = Instant::now();
        assert_eq!(let_go(&mut deaf, Duration::from_millis(300), &mut |child| child.kill()), Left::Killed);
        assert!(began.elapsed() < Duration::from_secs(5), "{:?}", began.elapsed());
        // 收回来了：再问一次它还是「已经退出」
        assert!(matches!(deaf.try_wait(), Ok(Some(_))));
        let mut stays = start();
        let refuse = |_: &mut std::process::Child| Err(std::io::Error::other("refused"));
        let began = Instant::now();
        assert_eq!(let_go(&mut stays, Duration::from_millis(300), &mut { refuse }), Left::StillThere(stays.id()));
        assert!(began.elapsed() < Duration::from_secs(5), "{:?}", began.elapsed());
        // 它真的还在；这条测试自己把它结束、收回来
        assert!(matches!(stays.try_wait(), Ok(None)));
        stays.kill().unwrap();
        assert!(stays.wait().is_ok());
    }

    /// 对照：不经那把锁，同样的时刻 spawn 已经回来、子进程起成了。上面的断言分得出这两种。
    /// 单独跑：它不经锁起子进程，和别的插件测试同一个进程时会让它们留下副本。
    #[test]
    #[ignore = "对照，单独一个进程里跑"]
    fn alone_without_the_lock_the_child_is_started_in_the_middle_of_saving_a_copy() {
        let seen = child_start_in_the_middle_of_saving_a_copy("/bin/cat", false, std::time::Duration::ZERO, USUAL);
        assert_eq!(seen.in_the_middle, [1, 0, 1, 0], "存副本当中：要了、拿到锁、起成、起不成");
        assert_eq!(seen.at_the_end, [1, 0, 1, 0]);
        assert_eq!((seen.left, seen.joined), (Some(Left::Exited), true));
    }

    /// 核过的插件按 `ane.json` 打开：包交回去、占着副本，原因仍是 `unavailable`（算还在 GPU 上）；函数由调用方加载。
    #[test]
    fn a_verified_plugin_is_opened_and_its_copy_is_held() {
        let fixture = Fixture::new();
        let pin = fixture.manifest();
        let source = fixture.dir.to_str().unwrap();
        let args: Vec<String> = ["/models/m", "--backend", "ane", "--plugin", source, "--plugin-sha256", pin.as_str()]
            .map(String::from)
            .to_vec();
        let parsed = lines::parse(&args, lines::BACKEND_INTEGERS, lines::BACKEND_TEXTS, lines::BACKEND_FLAGS).unwrap();
        let chosen = fixture.chosen(&parsed, &EMBEDDER);
        assert_eq!(chosen.reason, lines::NO_ANE);
        let package = chosen.package.clone().unwrap();
        // 按芯片选了行，只要那一行的档位；选的时候不加载
        assert_eq!((package.profile(), package.wanted().len()), (Some("Apple M6"), 2));
        assert!(!package.settled());
        package.load_wanted();
        assert!(package.all_loaded());
        // 占着的时候别的进程删不了那份副本，放了才删得掉
        let copy = fixture.copies.join(&pin);
        assert!(!discard(&copy) && copy.exists());
        drop(chosen);
        assert!(discard(&copy) && !copy.exists());
    }

    /// `ane.json` 不认：原因是那句说明，副本不留。
    #[test]
    fn a_plugin_whose_package_manifest_is_wrong_is_not_used() {
        let fixture = Fixture::new();
        fs::write(fixture.dir.join("ane.json"), r#"{"format": 1, "backend": "coreml", "functions": {}}"#).unwrap();
        let pin = fixture.manifest();
        assert_eq!(fixture.choose(&pin, &EMBEDDER, &[]), "ANE 包的清单不对：包里没有 embed 函数");
        assert!(fixture.leftovers().is_empty());
        fs::write(fixture.dir.join("ane.json"), "{\"format\": 1}").unwrap();
        let pin = fixture.manifest();
        assert_eq!(fixture.choose(&pin, &EMBEDDER, &[]), "ANE 包的清单不对：backend 要是 coreml");
        assert!(fixture.leftovers().is_empty());
        assert_eq!(fixture.hidden("."), 0);
    }

    #[test]
    fn other_versions_are_removed_only_after_the_new_one_is_verified() {
        let fixture = Fixture::new();
        let other = fixture.manifest_with(|m| m["name"] = json!("ane-other"));
        assert_eq!(fixture.choose(&other, &EMBEDDER, &[]), lines::NO_ANE);
        let pin = fixture.manifest();
        assert_eq!(fixture.choose(&pin, &EMBEDDER, &[]), lines::NO_ANE);
        let mut both = vec![other.clone(), pin.clone()];
        both.sort();
        assert_eq!(fixture.leftovers(), both);
        // 给了新版本的目录、钉的还是旧版本：新的那份没核过，旧版本核过的副本留着
        fixture.manifest_with(|m| m["version"] = json!("1.2.1"));
        assert_eq!(fixture.choose(&pin, &EMBEDDER, &[]), "plugin_pin");
        assert_eq!(fixture.leftovers(), both);
        // 新版本核过了才删旧版本的副本；别的插件（名字不一样）的副本不动
        let newer = fixture.manifest_with(|m| m["version"] = json!("1.2.1"));
        assert_eq!(fixture.choose(&newer, &EMBEDDER, &[]), lines::NO_ANE);
        let mut both = vec![other, newer];
        both.sort();
        assert_eq!(fixture.leftovers(), both);
    }

    #[test]
    fn copies_in_use_are_not_removed() {
        let fixture = Fixture::new();
        let pin = fixture.manifest();
        assert_eq!(fixture.choose(&pin, &EMBEDDER, &[]), lines::NO_ANE);
        let copy = fixture.copies.join(&pin);
        // 别的进程正用着（持着共享锁）：没过的调用不删它，内容也不变
        let user = hold(&copy).unwrap();
        assert_eq!(fixture.choose("ab", &EMBEDDER, &[]), "plugin_pin");
        assert_eq!(fixture.choose(&pin, &SCORER, &[]), "plugin_adapter");
        assert!(!discard(&copy));
        assert!(private_copy(&fixture.dir, &fixture.copies, true, None).is_err());
        assert_eq!(fixture.leftovers(), vec![pin.clone()]);
        assert_eq!(reason(verify(&copy, Some(&pin), &EMBEDDER, Some("m"), None)), None);
        // 没人用了以后再没过，才删
        drop(user);
        assert_eq!(fixture.choose("ab", &EMBEDDER, &[]), "plugin_pin");
        assert!(fixture.leftovers().is_empty());
        assert_eq!(fixture.hidden("."), 0); // 锁文件也不留
    }

    #[test]
    fn an_old_system_or_no_plugin_does_not_copy() {
        let fixture = Fixture::new();
        let pin = fixture.manifest();
        let source = fixture.dir.to_str().unwrap();
        let args: Vec<String> = ["/models/m", "--backend", "ane", "--plugin", source, "--plugin-sha256", pin.as_str()]
            .map(String::from)
            .to_vec();
        let parsed = lines::parse(&args, lines::BACKEND_INTEGERS, lines::BACKEND_TEXTS, lines::BACKEND_FLAGS).unwrap();
        let on = |major, minor, arm| {
            let chosen = on(&parsed, &EMBEDDER, &fixture.copies, System { major, minor }, arm).ok().unwrap();
            assert!(chosen.package.is_none());
            chosen.reason
        };
        assert_eq!(on(26, 4, true), "macos_26.4_below_27");
        assert_eq!(on(14, 6, true), "macos_14_below_15");
        assert_eq!(on(27, 0, false), "not_apple_silicon");
        assert!(!fixture.copies.exists());
        let none: Vec<String> = ["/models/m", "--backend", "ane"].map(String::from).to_vec();
        let parsed = lines::parse(&none, lines::BACKEND_INTEGERS, lines::BACKEND_TEXTS, lines::BACKEND_FLAGS).unwrap();
        assert_eq!(fixture.chosen(&parsed, &EMBEDDER).reason, "no_package");
        assert!(!fixture.copies.exists());
        assert_eq!(system_policy(System { major: 28, minor: 1 }, true), Ok(()));
        // 这台机器的版本读得到
        assert!(System::current().major >= 14);
        assert!(default_copies().ends_with("ai.luoke.engine/plugins"));
    }
}
