//! 按行收发的工作进程共用的那一层（`docs/workers.md`）：打一行 `ready`，然后标准输入一行请求、标准输出一行答复，
//! 输入关了就返回。标准输出只留给协议的那几行；30 秒没有请求就把 MLX 留着复用的缓冲还给系统。
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufRead, Write};
use std::os::fd::{FromRawFd, RawFd};
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use mlx_rt::memory;

use crate::ane;
use crate::plugin;
use crate::Failure;

/// 多久没有请求算空闲
const IDLE: Duration = Duration::from_secs(30);
/// 空闲的钟多久拨一下
const TICK: Duration = Duration::from_secs(10);
/// 没用上神经引擎的原因：这个实现还不在神经引擎上算（插件核过了、函数加载了也是它）
pub const NO_ANE: &str = "unavailable";

extern "C" {
    fn dup(fd: RawFd) -> RawFd;
    fn dup2(from: RawFd, to: RawFd) -> RawFd;
    fn close(fd: RawFd) -> i32;
    fn fcntl(fd: RawFd, command: i32, ...) -> i32;
}

const F_SETFD: i32 = 2;
const FD_CLOEXEC: i32 = 1;

/// 把 `output` 复制一份（返回新的文件描述符，子进程不继承），再让 `output` 指到 `logs`。做不成返回 `None`，`output` 不动。
fn redirect(output: RawFd, logs: RawFd) -> Option<RawFd> {
    let _ = std::io::stdout().flush();
    // SAFETY: 只动文件描述符表；复制出来的那一份做不成就关掉
    unsafe {
        let copy = dup(output);
        if copy < 0 {
            return None;
        }
        fcntl(copy, F_SETFD, FD_CLOEXEC);
        if dup2(logs, output) < 0 {
            close(copy);
            return None;
        }
        Some(copy)
    }
}

/// 协议的那几行（`ready`、答复）写到哪儿。
pub struct Replies(Box<dyn Write + Send>);

impl Replies {
    /// 工作进程一起来就调：原来的标准输出留一份只给协议的那几行用，标准输出本身改指到标准错误。依赖库或者引擎自己
    /// 往标准输出打的东西就进了日志，不会多出一行，让「第一行是 ready」和一问一答对不上。做不成就照旧写标准输出。
    pub fn reserve_stdout() -> Replies {
        match redirect(1, 2) {
            // SAFETY: 刚复制出来的文件描述符，只有这里拿着
            Some(copy) => Replies(Box::new(unsafe { File::from_raw_fd(copy) })),
            None => Replies(Box::new(std::io::stdout())),
        }
    }

    #[cfg(test)]
    /// 写到别处（测试里截下来）。
    pub fn to(sink: impl Write + Send + 'static) -> Replies {
        Replies(Box::new(sink))
    }

    /// 写一行。对端不收了不算错：接下来读标准输入会读到结束。
    pub fn emit(&mut self, line: &str) {
        let _ = self.0.write_all(format!("{line}\n").as_bytes()).and_then(|()| self.0.flush());
    }

    /// 没起来：打一行 `{"ready": false, "error": "…"}`，返回退出码 1。
    pub fn not_ready(&mut self, error: &str) -> u8 {
        self.emit(&format!("{{\"ready\": false, \"error\": {}}}", quote(&failure_message(error))));
        1
    }
}

/// 往外说的出错说明：去掉 MLX 报错末尾的源码位置（「 at /…/allocator.cpp:123」），截到 300 个字符。
pub fn failure_message(error: &str) -> String {
    let text = error.rfind(" at /").map_or(error, |at| &error[..at]);
    text.chars().take(300).collect()
}

/// 一个字符串写成 JSON。
pub fn quote(text: &str) -> String {
    serde_json::Value::from(text).to_string()
}

/// 浮点数照 Python 的 json.dumps 写。
pub fn number(x: f32) -> String {
    if x.is_nan() {
        "NaN".into()
    } else if x.is_infinite() {
        if x < 0.0 { "-Infinity" } else { "Infinity" }.into()
    } else {
        format!("{:?}", x as f64)
    }
}

/// 请求里的一个整数：数字取整，`true`、`false` 是 1、0，没有或者不是数就用 `fallback`。
pub fn int(request: &serde_json::Value, key: &str, fallback: i64) -> i64 {
    use serde_json::Value;
    match request.get(key) {
        Some(Value::Number(n)) => n.as_i64().or_else(|| n.as_f64().map(|f| f as i64)).unwrap_or(fallback),
        Some(Value::Bool(b)) => i64::from(*b),
        _ => fallback,
    }
}

/// 解 base64（标准字母表）。`strict`：只收字母表里的字符，长度是 4 的倍数，`=` 只在末尾补齐；
/// 不严的：字母表以外的字符跳过（换行、空格），补不补齐都行。解不了是 `None`。
pub fn base64(text: &str, strict: bool) -> Option<Vec<u8>> {
    let bytes = text.as_bytes();
    let padding = bytes.iter().rev().take_while(|&&byte| byte == b'=').count();
    if strict && (bytes.len() % 4 != 0 || padding > 2) {
        return None;
    }
    let body = &bytes[..bytes.len() - padding];
    let mut out = Vec::with_capacity(body.len() / 4 * 3 + 3);
    let (mut bits, mut count) = (0u32, 0u32);
    for &byte in body {
        let value = match byte {
            b'A'..=b'Z' => byte - b'A',
            b'a'..=b'z' => byte - b'a' + 26,
            b'0'..=b'9' => byte - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ if strict => return None,
            _ => continue,
        };
        bits = (bits << 6) | u32::from(value);
        count += 6;
        if count >= 8 {
            count -= 8;
            out.push((bits >> count) as u8);
        }
    }
    // 剩 6 位凑不成一个字节：不是 base64
    (count != 6).then_some(out)
}

/// `ready`、`ping` 里内存的那几项。
pub fn memory_fields(cache: bool) -> String {
    let mb = |bytes: mlx_rt::Result<usize>| bytes.unwrap_or(0) >> 20;
    let cached = if cache { format!("\"cache_mb\": {}, ", mb(memory::cache())) } else { String::new() };
    format!("\"active_mb\": {}, {cached}\"peak_mb\": {}", mb(memory::active()), mb(memory::peak()))
}

/// 工作进程的命令行。
#[derive(Debug, Default, PartialEq)]
pub struct Arguments {
    pub model_dir: String,
    pub values: HashMap<String, i64>,
    pub texts: HashMap<String, String>,
    pub flags: HashSet<String>,
}

pub const REVOCATIONS: &str = "--revocations";
/// 选后端的那几个参数（各个工作进程都认）
pub const BACKEND_TEXTS: &[&str] = &["--backend", "--plugin", "--plugin-sha256"];
pub const BACKEND_FLAGS: &[&str] = &["--compile-only"];
pub const BACKEND_INTEGERS: &[&str] = &["--compile-timeout"];

/// 命令行：一个位置参数（模型目录）加若干 `--名字 整数`、`--名字 文字`、不带值的 `--开关`。`--revocations <文件>` 都认。
pub fn parse(args: &[String], integers: &[&str], texts: &[&str], flags: &[&str]) -> Result<Arguments, String> {
    let mut out = Arguments::default();
    let mut model_dir = None;
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        let name = arg.as_str();
        let mut value = || args.next().cloned().ok_or(format!("{name} needs a value"));
        if integers.contains(&name) {
            let value = value()?;
            out.values
                .insert(arg.clone(), value.parse::<i64>().map_err(|_| format!("{value} is not a value for {name}"))?);
        } else if texts.contains(&name) || name == REVOCATIONS {
            out.texts.insert(arg.clone(), value()?);
        } else if flags.contains(&name) {
            out.flags.insert(arg.clone());
        } else if model_dir.is_none() && !name.starts_with("--") {
            model_dir = Some(arg.clone());
        } else {
            return Err(format!("unknown option: {name}"));
        }
    }
    out.model_dir = model_dir.ok_or("the model directory is required")?;
    Ok(out)
}

/// 撤回清单（契约 §10）：命令行里给了就查，引擎的版本或 `mlx` 后端被撤回是退出码 3，清单读不了是 4。
pub fn enforce_revocations(parsed: &Arguments) -> Result<(), Failure> {
    match parsed.texts.get(REVOCATIONS) {
        Some(path) => crate::revoked(Path::new(path)),
        None => Ok(()),
    }
}

/// 命令行要的后端：`mlx`（默认）或 `ane`，返回要的是不是 `ane`。别的名字是用法错。
pub fn backend(parsed: &Arguments) -> Result<bool, String> {
    match parsed.texts.get("--backend").map(String::as_str) {
        None | Some("mlx") => Ok(false),
        Some(plugin::BACKEND) => Ok(true),
        Some(other) => Err(format!("{other} is not a value for --backend")),
    }
}

/// 选后端的那几个参数合不合用法（退出码 2）；要了 `ane` 就核插件、打开它的包（`plugin::choose`）。返回要不要只编、
/// 选出来的（没用上神经引擎的原因写进 `ready` 那一行和 `ping` 的 `ane`，包的函数由调用方加载；算在哪儿由调用方的
/// 适配器定，没有适配器的留在 GPU 上）。没要 `ane` 是 `None`。
pub fn choose_backend(
    parsed: &Arguments,
    adapter: &plugin::Adapter,
    usage: &str,
) -> Result<(bool, Option<plugin::Chosen>), Failure> {
    let wrong = |e: String| (2u8, format!("{e}\n{usage}"));
    let wanted = backend(parsed).map_err(wrong)?;
    let only = compile_only(parsed).map_err(wrong)?;
    let chosen = if wanted { Some(plugin::choose_here(parsed, adapter)?) } else { None };
    Ok((only, chosen))
}

/// `ready`、`ping` 里神经引擎的那一项（后面带逗号和空格）；没要神经引擎是空的。
pub fn ane_field(chosen: Option<&plugin::Chosen>) -> String {
    chosen.map(|chosen| format!("\"ane\": {}, ", quote(&chosen.reason))).unwrap_or_default()
}

/// `ping` 里插件加载到哪儿了（后面带逗号和空格）：`"ane_functions": {…}`，包按芯片选了行时另有 `"ane_profile"`。
/// 没打开包是空的。函数加载了不等于在神经引擎上算：`backend`、`ane` 照旧说的是算在哪儿。
pub fn ane_progress(chosen: Option<&plugin::Chosen>) -> String {
    let Some(package) = chosen.and_then(|chosen| chosen.package.as_ref()) else { return String::new() };
    let row = package.profile().map(|row| format!("\"ane_profile\": {}, ", quote(row))).unwrap_or_default();
    format!("\"ane_functions\": {}, {row}", package.functions_json())
}

/// 工作进程起来时：打开了包就在后台一个一个加载它的函数（头一次系统要为神经引擎编译）。
pub fn load_plugin(chosen: Option<&plugin::Chosen>) {
    if let Some(package) = chosen.and_then(|chosen| chosen.package.as_ref()) {
        package.load_in_background();
    }
}

/// `--compile-only`、`--compile-timeout` 合不合用法：只编要 `--backend ane`；超时要和 `--compile-only` 一起给、要大于 0。
/// 返回要不要只编。
pub fn compile_only(parsed: &Arguments) -> Result<bool, String> {
    let only = parsed.flags.contains("--compile-only");
    if only && parsed.texts.get("--backend").map(String::as_str) != Some("ane") {
        return Err("--compile-only needs --backend ane".into());
    }
    if let Some(&seconds) = parsed.values.get("--compile-timeout") {
        if !only {
            return Err("--compile-timeout needs --compile-only".into());
        }
        if seconds <= 0 {
            return Err(format!("{seconds} is not a value for --compile-timeout"));
        }
    }
    Ok(only)
}

/// `--compile-timeout`：最多等多久，没给是 1800 秒（用法已经由 `compile_only` 核过）。
pub fn compile_timeout(parsed: &Arguments) -> Duration {
    let seconds = parsed.values.get("--compile-timeout").copied().unwrap_or(ane::COMPILE_TIMEOUT);
    Duration::from_secs(seconds.max(1) as u64)
}

/// `--compile-only`：只把插件的各函数编好。函数在后台一个一个加载，等它们都加载过（最多等到 `since + timeout`），
/// 打一行结果（`ane::compiled`），返回退出码：都编好了是 0，别的是 1。不读模型、不打 `ready`、不读标准输入。
/// `audio` 是嵌入另给的声音编码器的插件（没给那个参数是 `None`）：它的函数等前一个插件的都加载过才开始加载，
/// 两个插件都编好才算编好。
pub fn compile(
    replies: &mut Replies,
    chosen: Option<&plugin::Chosen>,
    audio: Option<&plugin::Chosen>,
    since: Instant,
    timeout: Duration,
) -> u8 {
    load_plugin(chosen);
    if let Some(sound) = audio.and_then(|audio| audio.package.as_ref()) {
        sound.load_in_background_after(chosen.and_then(|chosen| chosen.package.clone()));
    }
    let package = chosen.and_then(|chosen| chosen.package.as_deref());
    let text = ane::Part { package, reason: chosen.map_or(NO_ANE, |chosen| chosen.reason.as_str()) };
    let audio = audio.map(|audio| ane::Part { package: audio.package.as_deref(), reason: audio.reason.as_str() });
    let (code, line) = ane::compiled(&text, audio.as_ref(), since, timeout);
    replies.emit(&line);
    code
}

/// `--compile-only` 打完那一行就这样结束进程，不回到 main 再退：到时间时可能还有函数在编，等它编完也存不进缓存，
/// 而正常退出要卸掉已经加载好的函数，一个进程里神经引擎的编译、加载、卸载排同一个队，得等那个函数编完。
pub fn exit_now(code: u8) -> ! {
    extern "C" {
        fn _exit(code: i32) -> !;
    }
    // SAFETY: 那一行已经写出去了（`Replies::emit` 每行都冲掉）；这里不再跑任何收尾
    unsafe { _exit(i32::from(code)) }
}

/// 工作进程空闲时的收尾做得怎样。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IdleOutcome {
    /// 没什么要做的
    Nothing,
    /// 放掉了一些（要清一次 MLX 的缓存，放掉的才真的还给系统）
    Released,
    /// 有要放的，但现在还放不了：过一会儿再来
    Later,
}

/// 工作进程自己的空闲收尾（在处理请求的那把锁里调）。
pub type Idle = Box<dyn FnMut() -> IdleOutcome + Send>;

/// 空闲的钟：每 10 秒拨一下。离上次请求超过 30 秒时做一次收尾；收尾说「等会儿再来」，就过 10 秒接着做，
/// 不用等下一条请求。MLX 的缓存每段空闲清一次，放掉了东西时再清一次。
pub struct IdleClock {
    last_request: Option<Instant>,
    cleared: bool,
}

impl IdleClock {
    pub fn new(now: Instant) -> IdleClock {
        IdleClock { last_request: Some(now), cleared: false }
    }

    pub fn request(&mut self, now: Instant) {
        self.last_request = Some(now);
        self.cleared = false;
    }

    /// 拨一下。返回这次要不要清 MLX 的缓存。
    pub fn tick(&mut self, now: Instant, idle: Option<&mut Idle>) -> bool {
        if !self.last_request.is_some_and(|last| now.saturating_duration_since(last) > IDLE) {
            return false;
        }
        let outcome = idle.map_or(IdleOutcome::Nothing, |idle| idle());
        let clear = !self.cleared || outcome == IdleOutcome::Released;
        self.cleared = true;
        if outcome != IdleOutcome::Later {
            self.last_request = None;
        }
        clear
    }
}

/// 标准输入的下一行（去掉行尾）；读完了是 `None`。不是 UTF-8 的字节换成替换字符（那一行反正解不成 JSON）。
pub fn stdin_line() -> Option<String> {
    let mut bytes = Vec::new();
    match std::io::stdin().lock().read_until(b'\n', &mut bytes) {
        Ok(0) | Err(_) => None,
        Ok(_) => Some(String::from_utf8_lossy(&bytes).trim_end_matches(['\n', '\r']).to_string()),
    }
}

/// 打 `ready`，然后一行请求一行答复，直到 `next` 读完。空行不理。一次只做一条；空闲的钟在另一个线程上，
/// 和处理请求用同一把锁。返回退出码。
pub fn run(
    replies: &mut Replies,
    ready: &str,
    idle: Option<Idle>,
    mut next: impl FnMut() -> Option<String>,
    mut handle: impl FnMut(&str) -> String,
) -> u8 {
    replies.emit(ready);
    let state = Arc::new(Mutex::new((IdleClock::new(Instant::now()), idle)));
    let quiet = state.clone();
    let spawned = std::thread::Builder::new().name("idle".into()).spawn(move || loop {
        std::thread::sleep(TICK);
        let mut state = quiet.lock().unwrap_or_else(|e| e.into_inner());
        let (clock, idle) = &mut *state;
        if clock.tick(Instant::now(), idle.as_mut()) {
            let _ = memory::clear_cache();
        }
    });
    if let Err(e) = spawned {
        eprintln!("luoke-engine: 空闲时不还缓冲：{e}");
    }
    while let Some(line) = next() {
        // 空格、制表符这类去掉；换行以外的都算（和 Swift 版一样，单独一个回车不算空行）
        let line = line.trim_matches(|c: char| c.is_whitespace() && c != '\n' && c != '\r');
        if line.is_empty() {
            continue;
        }
        let reply = {
            let mut state = state.lock().unwrap_or_else(|e| e.into_inner());
            state.0.request(Instant::now());
            handle(line)
        };
        replies.emit(&reply);
    }
    0
}

#[cfg(test)]
pub mod tests {
    use super::*;

    /// 测试里截答复：写进去的行都在 `lines()` 里。
    #[derive(Clone, Default)]
    pub struct Sink(Arc<Mutex<Vec<u8>>>);

    impl Sink {
        pub fn lines(&self) -> Vec<String> {
            String::from_utf8(self.0.lock().unwrap().clone()).unwrap().lines().map(str::to_string).collect()
        }
    }

    impl Write for Sink {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(bytes);
            Ok(bytes.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    fn strings(args: &[&str]) -> Vec<String> {
        args.iter().map(|s| s.to_string()).collect()
    }

    /// 收尾说「等会儿再来」时，过 10 秒接着做，不用等下一条请求；MLX 的缓存每段空闲清一次，放掉了东西时再清一次。
    #[test]
    fn the_idle_clock_keeps_trying_until_released() {
        let start = Instant::now();
        let after = |seconds: u64| start + Duration::from_secs(seconds);
        let mut clock = IdleClock::new(start);
        let answers =
            Arc::new(Mutex::new((vec![IdleOutcome::Later, IdleOutcome::Later, IdleOutcome::Released], 0usize)));
        let asked = answers.clone();
        let mut idle: Idle = Box::new(move || {
            let mut asked = asked.lock().unwrap();
            asked.1 += 1;
            asked.0.remove(0)
        });
        let calls = || answers.lock().unwrap().1;
        assert!(!clock.tick(after(20), Some(&mut idle))); // 还没空闲 30 秒
        assert_eq!(calls(), 0);
        assert!(clock.tick(after(31), Some(&mut idle))); // 头一次：清缓存；还要再来
        assert!(!clock.tick(after(41), Some(&mut idle))); // 还是等会儿：不再清
        assert!(clock.tick(after(51), Some(&mut idle))); // 放掉了：清
        assert_eq!(calls(), 3);
        assert!(!clock.tick(after(61), Some(&mut idle))); // 这段空闲做完了
        assert_eq!(calls(), 3);
        clock.request(after(70));
        answers.lock().unwrap().0 = vec![IdleOutcome::Nothing];
        assert!(clock.tick(after(101), Some(&mut idle))); // 新的一段空闲：清一次
        assert!(!clock.tick(after(111), Some(&mut idle)));
        assert_eq!(calls(), 4);
        // 没有收尾的工作进程：每段空闲清一次
        let mut plain = IdleClock::new(start);
        assert!(plain.tick(after(31), None));
        assert!(!plain.tick(after(41), None));
    }

    /// 工作进程起来时原来的标准输出留一份给协议的那几行，标准输出本身指到标准错误：别的代码往标准输出打的进日志，
    /// 答复照样一行一行出。这里拿两个管道当标准输出、标准错误，不动测试进程自己的。
    #[test]
    fn stray_output_goes_to_the_logs_and_replies_keep_their_own_channel() {
        use std::io::Read;
        use std::os::fd::AsRawFd;
        extern "C" {
            fn pipe(ends: *mut RawFd) -> i32;
        }
        let pair = || {
            let mut ends: [RawFd; 2] = [0; 2];
            // SAFETY: 两个新的文件描述符，各只交给一个 File
            unsafe {
                assert_eq!(pipe(ends.as_mut_ptr()), 0);
                (File::from_raw_fd(ends[0]), File::from_raw_fd(ends[1]))
            }
        };
        let (mut out_read, out_write) = pair();
        let (mut logs_read, logs_write) = pair();
        let kept = redirect(out_write.as_raw_fd(), logs_write.as_raw_fd()).unwrap();
        // 往「标准输出」打的进了「标准错误」
        (&out_write).write_all(b"stray\n").unwrap();
        let mut buffer = [0u8; 64];
        let count = logs_read.read(&mut buffer).unwrap();
        assert_eq!(&buffer[..count], b"stray\n");
        // 协议的那几行走留下的那一份，到原来的标准输出
        // SAFETY: 刚复制出来的文件描述符，只有这里拿着
        let mut replies = Replies::to(unsafe { File::from_raw_fd(kept) });
        replies.emit("{\"ready\": true}");
        let count = out_read.read(&mut buffer).unwrap();
        assert_eq!(&buffer[..count], b"{\"ready\": true}\n");
    }

    #[test]
    fn the_command_line_is_one_directory_and_named_values() {
        let parsed = parse(
            &strings(&["/m", "--snapshots", "4", "--backend", "ane", "--revocations", "/r", "--compile-only"]),
            &["--snapshots", "--cache-mb"],
            BACKEND_TEXTS,
            BACKEND_FLAGS,
        )
        .unwrap();
        assert_eq!(parsed.model_dir, "/m");
        assert_eq!(parsed.values["--snapshots"], 4);
        assert_eq!((parsed.texts["--backend"].as_str(), parsed.texts[REVOCATIONS].as_str()), ("ane", "/r"));
        assert!(parsed.flags.contains("--compile-only"));
        let bad = |args: &[&str]| parse(&strings(args), &["--snapshots"], BACKEND_TEXTS, BACKEND_FLAGS).unwrap_err();
        assert!(bad(&[]).contains("the model directory is required"));
        assert!(bad(&["/m", "--snapshots"]).contains("needs a value"));
        assert!(bad(&["/m", "--snapshots", "many"]).contains("is not a value for"));
        assert!(bad(&["/m", "/n"]).contains("unknown option"));
        assert!(bad(&["/m", "--media"]).contains("unknown option"));
        assert!(bad(&["--nope", "/m"]).contains("unknown option"));
    }

    #[test]
    fn the_backend_is_mlx_and_ane_stays_on_the_gpu_with_a_reason() {
        let parsed = |args: &[&str]| parse(&strings(args), BACKEND_INTEGERS, BACKEND_TEXTS, BACKEND_FLAGS).unwrap();
        assert_eq!(backend(&parsed(&["/m"])), Ok(false));
        assert_eq!(backend(&parsed(&["/m", "--backend", "mlx"])), Ok(false));
        assert_eq!(backend(&parsed(&["/m", "--backend", "ane", "--plugin", "/p", "--plugin-sha256", "00"])), Ok(true));
        assert!(backend(&parsed(&["/m", "--backend", "cuda"])).is_err());
        // 没要神经引擎：不核插件，没有原因；用法错是退出码 2
        let choose = |args: &[&str]| {
            choose_backend(&parsed(args), &plugin::SCORER, "Usage")
                .map(|(only, chosen)| (only, chosen.map(|chosen| (chosen.reason.clone(), chosen.package.is_some()))))
                .map_err(|failure| failure.0)
        };
        assert_eq!(choose(&["/m"]), Ok((false, None)));
        let unused = Some(("no_package".to_string(), false));
        assert_eq!(choose(&["/m", "--backend", "ane"]), Ok((false, unused.clone())));
        assert_eq!(choose(&["/m", "--backend", "ane", "--compile-only"]), Ok((true, unused)));
        assert_eq!(choose(&["/m", "--backend", "cuda"]), Err(2));
        assert_eq!(choose(&["/m", "--compile-only"]), Err(2));
        assert_eq!(compile_only(&parsed(&["/m"])), Ok(false));
        assert_eq!(
            compile_only(&parsed(&["/m", "--backend", "ane", "--compile-only", "--compile-timeout", "5"])),
            Ok(true)
        );
        assert!(compile_only(&parsed(&["/m", "--compile-only"])).is_err());
        assert!(compile_only(&parsed(&["/m", "--backend", "ane", "--compile-timeout", "5"])).is_err());
        assert!(compile_only(&parsed(&["/m", "--backend", "ane", "--compile-only", "--compile-timeout", "0"])).is_err());
        assert_eq!(compile_timeout(&parsed(&["/m", "--backend", "ane", "--compile-only"])), Duration::from_secs(1800));
        let given = parsed(&["/m", "--backend", "ane", "--compile-only", "--compile-timeout", "90"]);
        assert_eq!(compile_timeout(&given), Duration::from_secs(90));
    }

    /// `--compile-only` 打的那一行。
    fn compiled(chosen: Option<&plugin::Chosen>, audio: Option<&plugin::Chosen>) -> (u8, serde_json::Value) {
        let sink = Sink::default();
        let code = compile(&mut Replies::to(sink.clone()), chosen, audio, Instant::now(), Duration::from_secs(20));
        let lines = sink.lines();
        assert_eq!(lines.len(), 1, "{lines:?}");
        let line: serde_json::Value = serde_json::from_str(&lines[0]).unwrap();
        assert_eq!(line["compiled"].as_bool(), Some(code == 0), "{line}");
        assert!(line.get("ready").is_none(), "{line}");
        (code, line)
    }

    /// `--compile-only`：没用上神经引擎是原因、退出码 1；打开了包就把它的函数都加载一遍，都成了才是 0。
    /// 给了声音编码器的插件：它也都加载好才是 0。
    #[test]
    fn compile_only_prints_one_line_and_says_whether_every_function_loaded() {
        let (code, line) = compiled(Some(&plugin::Chosen::unused("plugin_pin")), None);
        assert_eq!((code, line["ane"].as_str()), (1, Some("plugin_pin")));
        assert_eq!(line["ane_functions"], serde_json::json!({"loaded": 0, "total": 0}));

        let x = serde_json::json!([{"name": "x", "dtype": "fp16"}]);
        let manifest = serde_json::json!({"format": 1, "backend": "coreml", "functions": {
            "extend_t8": {"op": "extend", "seq": 8, "inputs": x},
            "xscore_e16_b8_t4": {"op": "xscore", "batch": 8, "seq": 4, "ext": 16, "inputs": x}}});
        let directory = ane::tests::Directory::new(&manifest);
        let open = |fail: &'static str| {
            let loader: ane::Loader = Arc::new(move |_, function| match function {
                Some(name) if name == fail => Err("编不过".into()),
                _ => Ok(ane::Loaded::stand_in()),
            });
            let package = ane::Package::open(&directory.0, "", ane::Kind::Scorer, loader).unwrap();
            plugin::Chosen::opened(Arc::new(package))
        };
        let good = open("");
        assert_eq!(ane_field(Some(&good)), "\"ane\": \"unavailable\", ");
        assert_eq!(ane_progress(Some(&good)), "\"ane_functions\": {\"loaded\": 0, \"total\": 2, \"load_secs\": {}}, ");
        let (code, line) = compiled(Some(&good), None);
        assert_eq!((code, line["ane"].as_str()), (0, Some("ok")));
        assert_eq!(
            (line["ane_functions"]["loaded"].as_i64(), line["ane_functions"]["total"].as_i64()),
            (Some(2), Some(2))
        );
        // 声音编码器的插件没用上：原因照写，算没编好
        let unused = plugin::Chosen::unused("needs_text_plugin_and_media");
        let (code, line) = compiled(Some(&good), Some(&unused));
        assert_eq!(
            (code, line["ane"].as_str(), line["ane_audio"].as_str()),
            (1, Some("ok"), Some("needs_text_plugin_and_media"))
        );
        assert_eq!(line["ane_audio_functions"], serde_json::json!({"loaded": 0, "total": 0}));
        // 打开了：它的函数也都加载一遍
        let feeds: Vec<serde_json::Value> =
            ane::AUDIO_TOWER_INPUTS.iter().map(|name| serde_json::json!({"name": name, "dtype": "fp16"})).collect();
        let sound_manifest = serde_json::json!({"format": 1, "backend": "coreml", "functions": {
            "audio_f128": {"op": "audio", "seq": 128, "inputs": feeds}, "audio_f512": {"op": "audio", "seq": 512, "inputs": feeds},
            "embed_s128": {"op": "embed", "seq": 128, "segments": 32, "inputs": x}}});
        let sound_directory = ane::tests::Directory::new(&sound_manifest);
        let sound = |fail: &'static str| {
            let loader: ane::Loader = Arc::new(move |_, function| match function {
                Some(name) if name == fail || name == "embed_s128" => Err("编不过".into()),
                _ => Ok(ane::Loaded::stand_in()),
            });
            let package = ane::Package::open(&sound_directory.0, "", ane::Kind::AudioTower, loader).unwrap();
            plugin::Chosen::opened(Arc::new(package))
        };
        let (code, line) = compiled(Some(&open("")), Some(&sound("")));
        assert_eq!((code, line["ane"].as_str(), line["ane_audio"].as_str()), (0, Some("ok"), Some("ok")));
        assert_eq!(
            line["ane_audio_functions"]["load_secs"].as_object().map(|table| table.len()),
            Some(2),
            "只加载 audio 函数：{line}"
        );
        let (code, line) = compiled(Some(&open("")), Some(&sound("audio_f512")));
        assert_eq!((code, line["ane"].as_str()), (1, Some("ok")));
        assert!(
            line["ane_audio"].as_str().unwrap().starts_with("load_failed: ANE 用不了：加载 audio_f512："),
            "{line}"
        );

        let (code, line) = compiled(Some(&open("xscore_e16_b8_t4")), None);
        assert_eq!(code, 1);
        assert!(
            line["ane"].as_str().unwrap().starts_with("load_failed: ANE 用不了：加载 xscore_e16_b8_t4："),
            "{line}"
        );
        assert!(line["ane_functions"]["failed"]["xscore_e16_b8_t4"].is_string());
        // 没要神经引擎、没打开包：ready、ping 里没有那几项
        assert_eq!((ane_field(None), ane_progress(None)), (String::new(), String::new()));
        assert_eq!(ane_progress(Some(&plugin::Chosen::unused("revoked"))), "");
    }

    #[test]
    fn numbers_are_written_as_python_writes_them() {
        assert_eq!(number(f32::NAN), "NaN");
        assert_eq!(number(f32::NEG_INFINITY), "-Infinity");
        assert_eq!(number(f32::INFINITY), "Infinity");
        assert_eq!(number(-1.5), "-1.5");
        assert_eq!(number(0.0), "0.0");
        assert_eq!(number(-3.0), "-3.0");
        assert_eq!(number(1e-10).parse::<f64>().unwrap() as f32, 1e-10);
        assert_eq!(quote("他说：“好”\n"), "\"他说：“好”\\n\"");
    }

    #[test]
    fn base64_strict_and_lenient() {
        assert_eq!(base64("aGVsbG8=", true).as_deref(), Some(&b"hello"[..]));
        assert_eq!(base64("aGk=", true).as_deref(), Some(&b"hi"[..]));
        assert_eq!(base64("", true).as_deref(), Some(&b""[..]));
        // 严的：不补齐、带换行、字母表以外的字符都不收
        assert_eq!(base64("aGk", true), None);
        assert_eq!(base64("aGVs\nbG8=", true), None);
        assert_eq!(base64("aGk*", true), None);
        assert_eq!(base64("a===", true), None);
        // 不严的：跳过别的字符，不补齐也行；只剩 6 位的不是 base64
        assert_eq!(base64("aGVs\nbG8", false).as_deref(), Some(&b"hello"[..]));
        assert_eq!(base64("aGk", false).as_deref(), Some(&b"hi"[..]));
        assert_eq!(base64("a", false), None);
    }

    #[test]
    fn integers_of_a_request() {
        let request: serde_json::Value =
            serde_json::from_str(r#"{"a": 3, "b": 2.9, "c": true, "d": "4", "e": null}"#).unwrap();
        assert_eq!(["a", "b", "c", "d", "e", "f"].map(|key| int(&request, key, 7)), [3, 2, 1, 7, 7, 7]);
    }

    /// 没起来的那一行：说明里没有 MLX 报错末尾的源码位置，也只留 300 个字符。
    #[test]
    fn a_load_failure_says_not_ready_without_source_paths() {
        let sink = Sink::default();
        let mut replies = Replies::to(sink.clone());
        assert_eq!(
            replies.not_ready("[load_safetensors] Invalid json header length at /src/build/mlx/io/safetensors.cpp:76"),
            1
        );
        assert_eq!(replies.not_ready(&"长".repeat(500)), 1);
        let lines: Vec<serde_json::Value> =
            sink.lines().iter().map(|line| serde_json::from_str(line).unwrap()).collect();
        assert_eq!(lines[0]["ready"].as_bool(), Some(false));
        assert_eq!(lines[0]["error"].as_str(), Some("[load_safetensors] Invalid json header length"));
        assert_eq!(lines[1]["error"].as_str().unwrap().chars().count(), 300);
    }

    /// 一行请求一行答复；空行不理；`ready` 在最前面；读完了返回 0。
    #[test]
    fn every_line_gets_one_reply_after_the_ready_line() {
        let sink = Sink::default();
        let mut replies = Replies::to(sink.clone());
        let mut requests = vec!["{\"op\": \"ping\"}", "", "   ", "  x \t"].into_iter();
        let code = run(
            &mut replies,
            "{\"ready\": true}",
            None,
            || requests.next().map(str::to_string),
            |line| format!("got {line}"),
        );
        assert_eq!(code, 0);
        assert_eq!(sink.lines(), ["{\"ready\": true}", "got {\"op\": \"ping\"}", "got x"]);
    }
}
