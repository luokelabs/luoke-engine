//! 套成 `.app` 以后从访达双击起来的那一条路：没有命令、没有参数，照这里的默认值起 `serve --tray`。
//!
//! 只在可执行文件摆在 `<名字>.app/Contents/MacOS/` 里、又没给命令时走这里；单独那一个文件不带命令照旧打印用法。
//! 默认值：`B` 是 `~/Library/Application Support/LuokeEngine`（0700），模型目录是 `B/models`，日志接着写在 `B/logs/engine.log`，
//! 端口先试 [`PORT`]，被占了就让系统挑一个空的。`B/settings.json` 没有时写一份带随机密钥的（0600），有就不动。
use std::fs::{DirBuilder, File, OpenOptions};
use std::io::{Read, Write};
use std::net::TcpListener;
use std::os::fd::IntoRawFd;
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
use std::path::{Path, PathBuf};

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

/// 把 `B` 备好，返回 `B` 和 `serve` 要带的参数。`port` 给出要听的端口。
pub fn prepare(home: &Path, port: impl FnOnce() -> Result<u16, String>) -> Result<(PathBuf, Vec<String>), String> {
    let base = home.join(DIR);
    for dir in [base.clone(), base.join("models"), base.join("logs")] {
        DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(&dir)
            .map_err(|e| format!("建不成 {}：{e}", dir.display()))?;
    }
    let settings = base.join("settings.json");
    if !settings.exists() {
        let mut random = [0u8; 32];
        File::open("/dev/urandom")
            .and_then(|mut file| file.read_exact(&mut random))
            .map_err(|e| format!("取不到随机数：{e}"))?;
        let key: String = random.iter().map(|byte| format!("{byte:02x}")).collect();
        let body = serde_json::json!({"auth": {"api_key": key}}).to_string();
        OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&settings)
            .and_then(|mut file| file.write_all(body.as_bytes()))
            .map_err(|e| format!("写不成 {}：{e}", settings.display()))?;
    }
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
    .collect();
    Ok((base, args))
}

/// [`PORT`] 空着就用它，被占了让系统挑一个。挑完就放开，引擎随后自己去听。
pub fn free_port() -> Result<u16, String> {
    if TcpListener::bind(("127.0.0.1", PORT)).is_ok() {
        return Ok(PORT);
    }
    let picked = TcpListener::bind(("127.0.0.1", 0)).and_then(|listener| listener.local_addr());
    picked.map(|address| address.port()).map_err(|e| format!("找不到空着的端口：{e}"))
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
    let Some(home) = std::env::var_os("HOME").map(PathBuf::from).filter(|home| home.is_absolute()) else {
        return Some(Err("不知道家目录在哪儿（没有 HOME）".into()));
    };
    Some(prepare(&home, free_port).map(|(base, args)| {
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
        let (base, args) = prepare(&home, || Ok(4321)).unwrap();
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
        prepare(&home, || Ok(1)).unwrap();
        assert_eq!(fs::read_to_string(&settings).unwrap(), first);
        assert_eq!(prepare(&home, || Err("没有端口".into())).unwrap_err(), "没有端口");
        fs::remove_dir_all(&home).unwrap();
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
