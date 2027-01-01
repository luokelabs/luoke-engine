//! 套成 `.app` 以后从访达双击起来的那一条路：没有命令、没有参数，照这里的默认值起 `serve --tray`。
//!
//! 只在可执行文件摆在 `<名字>.app/Contents/MacOS/` 里、又没给命令时走这里；单独那一个文件不带命令照旧打印用法。
//! 默认值：`B` 是 `~/Library/Application Support/LuokeEngine`（0700），模型目录是 `B/models`，日志接着写在 `B/logs/engine.log`，
//! 端口先试 [`PORT`]，被占了就让系统挑一个空的。`B/settings.json` 没有时写一份带随机密钥的（0600），有就不动。
//! 内存不大的机器上 Qwen4 的专家默认留在 `B/experts` 的文件里映射着用（`src/experts.rs`）。
use std::fs::{DirBuilder, File, OpenOptions};
use std::io::{Read, Write};
use std::net::TcpListener;
use std::os::fd::IntoRawFd;
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
use std::path::{Path, PathBuf};

use crate::experts;

/// 家目录下面放 `B` 的地方
pub const DIR: &str = "Library/Application Support/LuokeEngine";
/// 先试的端口
pub const PORT: u16 = 8000;

extern "C" {
    fn dup2(from: i32, to: i32) -> i32;
}

/// 是不是从 `.app` 里不带命令起来的。老系统的访达会塞一个 `-psn_…`，不算命令。
pub fn bare(exe: &Path, args: &[String]) -> bool {
    let bundle =
        exe.parent().filter(|macos| macos.ends_with("Contents/MacOS")).and_then(|macos| macos.ancestors().nth(2));
    bundle.is_some_and(|bundle| bundle.extension().is_some_and(|ext| ext == "app"))
        && args.iter().all(|arg| arg.starts_with("-psn_"))
}

/// 把 `B` 备好：目录（0700）建上，`B/settings.json` 没有时写一份带随机密钥的（0600），有就不动。
pub fn ready(home: &Path) -> Result<PathBuf, String> {
    let base = home.join(DIR);
    for dir in [base.clone(), base.join("models"), base.join("logs")] {
        DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(&dir)
            .map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    }
    let settings = base.join("settings.json");
    if !settings.exists() {
        let mut random = [0u8; 32];
        File::open("/dev/urandom")
            .and_then(|mut file| file.read_exact(&mut random))
            .map_err(|e| format!("cannot get random bytes: {e}"))?;
        let key: String = random.iter().map(|byte| format!("{byte:02x}")).collect();
        let body = serde_json::json!({"auth": {"api_key": key}}).to_string();
        OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&settings)
            .and_then(|mut file| file.write_all(body.as_bytes()))
            .map_err(|e| format!("cannot write {}: {e}", settings.display()))?;
    }
    Ok(base)
}

/// 家目录。没有 `HOME`、不是绝对路径的不认。
pub fn home() -> Result<PathBuf, String> {
    std::env::var_os("HOME")
        .map(PathBuf::from)
        .filter(|home| home.is_absolute())
        .ok_or_else(|| "cannot tell where the home folder is (HOME is not set)".to_string())
}

/// `B/settings.json` 里的密钥
pub fn key(base: &Path) -> Result<String, String> {
    let path = base.join("settings.json");
    std::fs::read_to_string(&path)
        .ok()
        .and_then(|text| serde_json::from_str::<serde_json::Value>(&text).ok())
        .and_then(|settings| settings.pointer("/auth/api_key").and_then(|key| key.as_str()).map(str::to_string))
        .filter(|key| !key.is_empty())
        .ok_or_else(|| format!("{} has no auth.api_key", path.display()))
}

/// 把 `B` 备好，返回 `B` 和 `serve` 要带的参数。`port` 给出要听的端口；`machine_gb` 是这台机器的内存，照它定专家
/// 默认映射不映射（设置窗口里记过的由看护进程接在后面，盖过这里的）。
pub fn prepare(
    home: &Path,
    port: impl FnOnce() -> Result<u16, String>,
    machine_gb: u64,
) -> Result<(PathBuf, Vec<String>), String> {
    let base = ready(home)?;
    let text = |path: PathBuf| path.to_string_lossy().into_owned();
    let args = [
        "--tray",
        "--base-path",
        &text(base.clone()),
        "--model-dir",
        &text(base.join("models")),
        "--host",
        "127.0.0.1",
    ]
    .iter()
    .map(|arg| arg.to_string())
    .chain(["--port".to_string(), port()?.to_string()])
    .chain(experts::defaults(&[], &base, experts::default(machine_gb)))
    .collect();
    Ok((base, args))
}

/// 终端里起的 `serve` 没给 `--base-path` 时照默认值补上（契约 §1）：`B`、`B/models`，没给端口的用 [`PORT`]。给了 `--base-path`
/// 的原样不动。[`PORT`] 被占着时不另挑一个：客户端里填的地址不该每次不一样。Qwen4 的专家照设置窗口里记的、没记过照
/// `machine_gb`（这台机器的内存）定映射不映射；命令行上说了专家怎么放的不补（`src/experts.rs`）。
pub fn with_defaults(
    args: &[String],
    home: impl FnOnce() -> Result<PathBuf, String>,
    free: impl FnOnce(u16) -> bool,
    machine_gb: u64,
) -> Result<Vec<String>, String> {
    let has = |flag: &str| args.iter().any(|arg| arg == flag);
    if has("--base-path") {
        return Ok(args.to_vec());
    }
    let base = ready(&home()?)?;
    let text = |path: PathBuf| path.to_string_lossy().into_owned();
    let mut all = args.to_vec();
    all.extend(["--base-path".to_string(), text(base.clone())]);
    if !has("--model-dir") {
        all.extend(["--model-dir".to_string(), text(base.join("models"))]);
    }
    if !has("--port") {
        if !free(PORT) {
            return Err(format!(
                "port {PORT} is in use. If Luoke Engine is already running (the menu bar app or another `serve`), use that one; \
                 otherwise pick another port with --port"
            ));
        }
        all.extend(["--port".to_string(), PORT.to_string()]);
    }
    all.extend(experts::defaults(args, &base, experts::chosen(&base, machine_gb)));
    Ok(all)
}

/// 本机的这个端口现在空着
pub fn free(port: u16) -> bool {
    TcpListener::bind(("127.0.0.1", port)).is_ok()
}

/// [`PORT`] 空着就用它，被占了让系统挑一个。挑完就放开，引擎随后自己去听。
pub fn free_port() -> Result<u16, String> {
    if TcpListener::bind(("127.0.0.1", PORT)).is_ok() {
        return Ok(PORT);
    }
    let picked = TcpListener::bind(("127.0.0.1", 0)).and_then(|listener| listener.local_addr());
    picked.map(|address| address.port()).map_err(|e| format!("cannot find a free port: {e}"))
}

/// 日志到了这么大，下次起来时换一个新的
const LOG_MOST: u64 = 10 << 20;

/// 日志到了 `most` 字节：改名成后面带 `.1` 的（原来的那一份盖掉），接着从空的写。只在起来时看一次，所以最多留两份。
fn rotate(log: &Path, most: u64) {
    if std::fs::metadata(log).is_ok_and(|meta| meta.len() >= most) {
        let mut old = log.as_os_str().to_owned();
        old.push(".1");
        let _ = std::fs::rename(log, old);
    }
}

/// 从访达起来时没有地方看标准输出、标准错误：都接到 `B/logs/engine.log` 后面。接不成就不接。
fn log_to(base: &Path) {
    rotate(&base.join("logs/engine.log"), LOG_MOST);
    let Ok(file) = OpenOptions::new().append(true).create(true).mode(0o600).open(base.join("logs/engine.log")) else {
        return;
    };
    let fd = file.into_raw_fd();
    // SAFETY: `fd` 是刚打开的文件，1 和 2 是这个进程自己的标准输出、标准错误
    unsafe {
        dup2(fd, 1);
        dup2(fd, 2);
    }
}

/// 从 `.app` 里不带命令起来的：备好 `B`，返回要跑的命令行（`serve --tray …`）。不是这种起法时没有。
pub fn launch(args: &[String]) -> Option<Result<Vec<String>, String>> {
    let exe = std::env::current_exe().ok()?;
    if !bare(&exe, args) {
        return None;
    }
    let home = match home() {
        Ok(home) => home,
        Err(why) => return Some(Err(why)),
    };
    Some(prepare(&home, free_port, experts::machine_gb()).map(|(base, args)| {
        log_to(&base);
        std::iter::once("serve".to_string()).chain(args).collect()
    }))
}

/// 这个目录以后由用户自己清：测试只在临时目录里做。
#[cfg(test)]
mod tests {
    use std::fs;
    use std::os::unix::fs::PermissionsExt;

    use super::*;

    fn strings(args: &[&str]) -> Vec<String> {
        args.iter().map(|arg| arg.to_string()).collect()
    }

    #[test]
    fn only_a_bundled_executable_without_a_command_counts() {
        let inside = Path::new("/a/LuokeEngine.app/Contents/MacOS/luoke-engine");
        assert!(bare(inside, &[]));
        assert!(bare(inside, &strings(&["-psn_0_12345"])));
        assert!(!bare(inside, &strings(&["serve"])));
        assert!(!bare(inside, &strings(&["--version"])));
        assert!(!bare(Path::new("/a/luoke-engine-0.1.8-macos-arm64/luoke-engine"), &[]));
        assert!(!bare(Path::new("/a/Other.app/Contents/Helpers/luoke-engine"), &[]));
        assert!(!bare(Path::new("/a/Contents/MacOS/luoke-engine"), &[]));
    }

    #[test]
    fn the_folder_is_made_once_and_the_key_is_kept() {
        let home =
            std::env::temp_dir().join(format!("lk-app-{}-{:?}", std::process::id(), std::thread::current().id()));
        let _ = fs::remove_dir_all(&home);
        let (base, args) = prepare(&home, || Ok(4321), 64).unwrap();
        assert_eq!(base, home.join(DIR));
        let b = base.to_string_lossy().into_owned();
        let expected = [
            "--tray",
            "--base-path",
            &b,
            "--model-dir",
            &format!("{b}/models"),
            "--host",
            "127.0.0.1",
            "--port",
            "4321",
        ];
        assert_eq!(args, strings(&expected));
        let mode = |path: &Path| fs::metadata(path).unwrap().permissions().mode() & 0o777;
        assert_eq!((mode(&base), mode(&base.join("models")), mode(&base.join("logs"))), (0o700, 0o700, 0o700));
        let settings = base.join("settings.json");
        assert_eq!(mode(&settings), 0o600);
        let first = fs::read_to_string(&settings).unwrap();
        let key =
            serde_json::from_str::<serde_json::Value>(&first).unwrap()["auth"]["api_key"].as_str().unwrap().to_string();
        assert!(key.len() == 64 && key.bytes().all(|byte| byte.is_ascii_hexdigit()));
        // 第二次：密钥是原来那个；端口挑不出来时说明白
        prepare(&home, || Ok(1), 64).unwrap();
        assert_eq!(fs::read_to_string(&settings).unwrap(), first);
        assert_eq!(prepare(&home, || Err("没有端口".into()), 64).unwrap_err(), "没有端口");
        // 32 GB 及以下的机器：专家默认映射着用，留 4 GB，文件在 B/experts
        let (_, small) = prepare(&home, || Ok(4321), 32).unwrap();
        assert_eq!(small[..args.len()], args[..]);
        assert_eq!(
            small[args.len()..],
            strings(&["--qwen4-experts-dir", &format!("{b}/experts"), "--qwen4-experts-gb", "4"])[..]
        );
        fs::remove_dir_all(&home).unwrap();
    }

    #[test]
    fn a_bare_serve_gets_the_defaults_and_a_full_one_is_left_alone() {
        let home = std::env::temp_dir().join(format!("luoke-app-defaults-{}", std::process::id()));
        let _ = fs::remove_dir_all(&home);
        fs::create_dir_all(&home).unwrap();
        let base = home.join(DIR);
        let text = |path: std::path::PathBuf| path.to_string_lossy().into_owned();
        let at = || Ok(home.clone());
        // 什么都没给：B、B/models、默认端口，密钥现写
        let all = with_defaults(&[], at, |port| port == PORT, 64).unwrap();
        let (b, m) = (text(base.clone()), text(base.join("models")));
        assert_eq!(all, strings(&["--base-path", &b, "--model-dir", &m, "--port", "8000"]));
        assert_eq!(key(&base).unwrap().len(), 64);
        let first = key(&base).unwrap();
        // 给了端口、模型目录的照给的；密钥不换
        let all = with_defaults(&strings(&["--port", "9001", "--model-dir", "/m"]), at, |_| panic!("不用看端口"), 64)
            .unwrap();
        assert_eq!(all, strings(&["--port", "9001", "--model-dir", "/m", "--base-path", &b]));
        assert_eq!(key(&base).unwrap(), first);
        // 默认端口被占着：说清楚，不另挑
        let busy = with_defaults(&[], at, |_| false, 64).unwrap_err();
        assert!(busy.starts_with("port 8000 is in use") && busy.contains("--port"), "{busy}");
        // 给了 --base-path 的原样（少了别的由 serve 自己说），家目录都不问
        let full = strings(&["--base-path", "/b", "--tray"]);
        assert_eq!(with_defaults(&full, || panic!("不用问家目录"), |_| panic!("不用看端口"), 32).unwrap(), full);
        assert!(with_defaults(&[], || Err("no home".into()), |_| true, 64).unwrap_err().contains("no home"));
        // 32 GB 及以下的机器：专家默认映射着用，留 4 GB
        let e = text(base.join("experts"));
        let plain = strings(&["--base-path", &b, "--model-dir", &m, "--port", "8000"]);
        let mapped = |extra: &[&str]| [plain.clone(), strings(extra)].concat();
        assert_eq!(
            with_defaults(&[], at, |_| true, 32).unwrap(),
            mapped(&["--qwen4-experts-dir", &e, "--qwen4-experts-gb", "4"])
        );
        // 命令行上说了专家怎么放的不补；只给了几 GB 的留着它的数
        for said in [&["--qwen4-experts-in-memory"][..], &["--qwen4-experts-dir", "/e"]] {
            let all = with_defaults(&strings(said), at, |_| true, 32).unwrap();
            assert_eq!(all, [strings(said), plain.clone()].concat());
        }
        let all = with_defaults(&strings(&["--qwen4-experts-gb", "2"]), at, |_| true, 32).unwrap();
        assert_eq!(all, [strings(&["--qwen4-experts-gb", "2"]), mapped(&["--qwen4-experts-dir", &e])].concat());
        // 设置窗口里记过的盖过机器的默认：大机器上记了 6 GB 就映射，小机器上记了 0 就全读进内存
        fs::write(base.join("tray.json"), r#"{"engine": {"qwen4_experts_gb": 6}}"#).unwrap();
        assert_eq!(
            with_defaults(&[], at, |_| true, 64).unwrap(),
            mapped(&["--qwen4-experts-dir", &e, "--qwen4-experts-gb", "6"])
        );
        fs::write(base.join("tray.json"), r#"{"engine": {"qwen4_experts_gb": 0}}"#).unwrap();
        assert_eq!(with_defaults(&[], at, |_| true, 32).unwrap(), plain);
        fs::remove_dir_all(&home).unwrap();
    }

    #[test]
    fn the_key_is_read_from_settings_or_said_to_be_missing() {
        let base = std::env::temp_dir().join(format!("luoke-app-key-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();
        assert!(key(&base).unwrap_err().ends_with("settings.json has no auth.api_key"));
        for bad in ["", "{", r#"{"auth": {}}"#, r#"{"auth": {"api_key": ""}}"#, r#"{"auth": {"api_key": 3}}"#] {
            fs::write(base.join("settings.json"), bad).unwrap();
            assert!(key(&base).is_err(), "{bad}");
        }
        fs::write(base.join("settings.json"), r#"{"auth": {"api_key": "k1"}}"#).unwrap();
        assert_eq!(key(&base).unwrap(), "k1");
        fs::remove_dir_all(&base).unwrap();
    }

    #[test]
    fn a_big_log_is_set_aside_once_and_a_small_one_is_left() {
        let dir = std::env::temp_dir().join(format!("luoke-engine-app-log-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let (log, old) = (dir.join("engine.log"), dir.join("engine.log.1"));
        fs::write(&log, "12345").unwrap();
        rotate(&log, 6);
        assert!(log.exists() && !old.exists());
        // 到了：改名，原来放着的那一份盖掉；没有日志时什么都不做
        fs::write(&old, "old").unwrap();
        rotate(&log, 5);
        assert_eq!((log.exists(), fs::read_to_string(&old).unwrap().as_str()), (false, "12345"));
        rotate(&log, 5);
        fs::remove_dir_all(&dir).unwrap();
    }
}
