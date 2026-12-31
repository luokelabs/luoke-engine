//! `serve --tray`：看护进程。
//!
//! 带 `--tray` 的这个进程自己不起服务、不碰 MLX：它把同样的参数（去掉 `--tray`）交给一个 `serve` 子进程，
//! 自己留着给菜单栏的图标用。对外看起来和直接起 `serve` 一样：
//!
//! - 标准输出、标准错误是子进程直接写的（「不认识的参数：--x」那一行原样在）；
//! - 收到 SIGTERM、SIGINT 转给子进程，等它停下；过了 [`GRACE`] 还没停下（卡死了，不理信号）就强行结束它，
//!   这个进程不会跟着一直挂着；
//! - 子进程自己退出时，这个进程用同一个退出码退出（撤回清单的 3、4 不变）；被信号结束的是 128 加信号号。
//!
//! 这个进程被强行结束（SIGKILL）时来不及转信号：子进程带着 [`PARENT`] 这个环境变量，发现父进程换了就自己停。
use std::os::unix::process::ExitStatusExt;
use std::process::{Child, Command, ExitStatus};
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant};

/// 起服务时带这个参数就多一个看护进程
pub const FLAG: &str = "--tray";

/// 看护进程给子进程的环境变量：看护进程的 PID
pub const PARENT: &str = "LUOKE_ENGINE_SUPERVISOR_PID";

const SIGTERM: i32 = 15;
/// 让子进程停下以后等它多久：它要把手上的答复出完、把缓存写出去。过了还没退出就强行结束：
/// 那时还在出的答复就断在半路，没写完的缓存不要了。契约（§1）只说「收到 SIGTERM 就退出」，没有答应把手上的做完。
const GRACE: Duration = Duration::from_secs(30);
/// 强行结束以后再等它多久：正常是马上就没了
const GONE: Duration = Duration::from_secs(5);
const POLL: Duration = Duration::from_millis(50);
const PARENT_POLL: Duration = Duration::from_secs(1);

extern "C" {
    fn kill(pid: i32, signal: i32) -> i32;
    fn getppid() -> i32;
}

/// 参数里有没有 `--tray`，和去掉它以后的参数。
pub fn split(args: &[String]) -> (bool, Vec<String>) {
    let rest: Vec<String> = args.iter().filter(|arg| arg.as_str() != FLAG).cloned().collect();
    (rest.len() != args.len(), rest)
}

/// 子进程的退出状态变成这个进程的退出码：正常退出的照原样，被信号结束的是 128 加信号号。
pub fn code(status: ExitStatus) -> u8 {
    match (status.code(), status.signal()) {
        (Some(code), _) => code as u8,
        (None, Some(signal)) => (128 + signal) as u8,
        (None, None) => 1,
    }
}

/// 起 `serve` 子进程：同一个可执行文件，带着 [`PARENT`]。
#[cfg_attr(not(feature = "tray"), allow(dead_code))]
pub fn spawn(args: &[String]) -> Result<Child, String> {
    let exe = std::env::current_exe().map_err(|e| format!("cannot find the engine's own executable: {e}"))?;
    Command::new(exe)
        .arg("serve")
        .args(args)
        .env(PARENT, std::process::id().to_string())
        .spawn()
        .map_err(|e| format!("cannot start the serve process: {e}"))
}

/// 等一个子进程退出，`stop` 置上（收到 SIGTERM、SIGINT，或者菜单里点了退出）时转一次 SIGTERM 给它，
/// 再过 [`GRACE`] 还没退出就强行结束。返回它的退出码（被强行结束的是 137）。
/// 强行结束不了、或者结束了 [`GONE`] 以内还等不到它退出：返回错误，不一直等下去。
#[cfg_attr(not(feature = "tray"), allow(dead_code))]
pub fn wait(child: Child, stop: &AtomicBool) -> Result<u8, String> {
    wait_until(child, &|| stop.load(Ordering::SeqCst))
}

/// [`wait`]，要不要停由 `stop` 答：托盘里「重启引擎」和退出都要先让子进程停下。
#[cfg_attr(not(feature = "tray"), allow(dead_code))]
pub fn wait_until(mut child: Child, stop: &dyn Fn() -> bool) -> Result<u8, String> {
    wait_within(&mut child, stop, GRACE, GONE, &mut |child| child.kill())
}

/// 看着子进程到它退出（[`wait_until`]）；退出以后 `again` 说要再起一个，就用 `respawn` 起了接着看，不然返回它的退出码。
#[cfg_attr(not(feature = "tray"), allow(dead_code))]
pub fn keep(
    first: Child,
    stop: &dyn Fn() -> bool,
    again: &mut dyn FnMut() -> bool,
    respawn: &mut dyn FnMut() -> Result<Child, String>,
) -> Result<u8, String> {
    let mut child = first;
    loop {
        let code = wait_until(child, stop);
        if !again() {
            return code;
        }
        child = respawn()?;
    }
}

/// [`wait`] 的做法；时限和「强行结束」这一下由调用方给，测试里换成会失败的。
fn wait_within(
    child: &mut Child,
    stop: &dyn Fn() -> bool,
    grace: Duration,
    gone: Duration,
    kill_now: &mut dyn FnMut(&mut Child) -> std::io::Result<()>,
) -> Result<u8, String> {
    let mut told: Option<Instant> = None;
    let mut killed: Option<Instant> = None;
    loop {
        match child.try_wait() {
            Ok(Some(status)) => return Ok(code(status)),
            Ok(None) => {}
            Err(e) => return Err(format!("cannot wait for the serve process: {e}")),
        }
        match (told, killed) {
            (None, _) if stop() => {
                told = Some(Instant::now());
                // SAFETY: 只给自己起的、还没等到退出的子进程发信号
                unsafe { kill(child.id() as i32, SIGTERM) };
            }
            (Some(since), None) if since.elapsed() >= grace => {
                eprintln!("luoke-engine: the serve process did not stop in {} s, killing it", grace.as_secs());
                // 经手上的句柄结束它：只动这一个子进程
                if let Err(e) = kill_now(child) {
                    // 这一下失败了：不靠「失败就是还活着」这个假设，再看它一次。它在这当中自己退出了的，
                    // 照它真的退出码；还在、或者看不了，带着进程号和原来的错报出去，不接着等
                    let pid = child.id();
                    let seconds = grace.as_secs();
                    return match child.try_wait() {
                        Ok(Some(status)) => Ok(code(status)),
                        Ok(None) => {
                            Err(format!("the serve process ({pid}) did not stop in {seconds} s and cannot be killed: {e}. It is still running"))
                        }
                        Err(again) => Err(format!(
                            "the serve process ({pid}) did not stop in {seconds} s and cannot be killed: {e}. Cannot tell whether it is still running: {again}"
                        )),
                    };
                }
                killed = Some(Instant::now());
            }
            (_, Some(since)) if since.elapsed() >= gone => {
                let pid = child.id();
                return Err(format!(
                    "the serve process ({pid}) had not exited {} s after it was killed. It is still running",
                    gone.as_secs()
                ));
            }
            _ => {}
        }
        thread::sleep(POLL);
    }
}

/// 在 `serve` 子进程里：是看护进程起的（带着 [`PARENT`]）就起一个线程看着它，它不在了（父进程换了）就置上 `stop`。
pub fn follow_parent(stop: &'static AtomicBool) {
    let Some(parent) = std::env::var(PARENT).ok().and_then(|pid| pid.parse::<i32>().ok()) else { return };
    thread::spawn(move || loop {
        // SAFETY: 只读这个进程的父进程号
        if unsafe { getppid() } != parent {
            stop.store(true, Ordering::SeqCst);
            return;
        }
        thread::sleep(PARENT_POLL);
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader};
    use std::process::Stdio;
    use std::sync::mpsc;

    /// 起一个子进程。起的那一下和插件的测试错开（见 [`crate::starting_a_child`]）。
    fn started(command: &mut Command) -> Child {
        let _alone = crate::starting_a_child();
        command.spawn().unwrap()
    }

    fn strings(args: &[&str]) -> Vec<String> {
        args.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn split_takes_the_flag_out_wherever_it_is() {
        assert_eq!(split(&strings(&["--port", "1"])), (false, strings(&["--port", "1"])));
        assert_eq!(split(&strings(&["--tray", "--port", "1"])), (true, strings(&["--port", "1"])));
        assert_eq!(split(&strings(&["--port", "1", "--tray", "--tray"])), (true, strings(&["--port", "1"])));
        // 只认整个参数，不认值里带这几个字的
        assert!(!split(&strings(&["--base-path", "/x/--tray-y"])).0);
    }

    #[test]
    fn exit_code_follows_the_child() {
        assert_eq!(code(ExitStatus::from_raw(0)), 0);
        assert_eq!(code(ExitStatus::from_raw(3 << 8)), 3);
        assert_eq!(code(ExitStatus::from_raw(4 << 8)), 4);
        // 被 SIGKILL（9）、SIGTERM（15）结束的
        assert_eq!(code(ExitStatus::from_raw(9)), 137);
        assert_eq!(code(ExitStatus::from_raw(15)), 143);
    }

    /// 测试里用的：照常经句柄结束
    fn really(child: &mut Child) -> std::io::Result<()> {
        child.kill()
    }

    const SOON: Duration = Duration::from_secs(5);

    #[test]
    fn wait_returns_what_the_child_exits_with() {
        let stop = AtomicBool::new(false);
        let quick = started(Command::new("/bin/sh").args(["-c", "exit 7"]));
        assert_eq!(wait(quick, &stop), Ok(7));
    }

    #[test]
    fn wait_passes_the_stop_on_as_sigterm() {
        // 要停的时候，子进程收到的是 SIGTERM：没等满 30 秒就回来，退出码是 128 + 15
        let stop = AtomicBool::new(true);
        let slow = started(Command::new("/bin/sleep").arg("30"));
        let began = Instant::now();
        assert_eq!(wait(slow, &stop), Ok(143));
        assert!(began.elapsed() < Duration::from_secs(10));
    }

    #[test]
    fn keep_starts_another_child_when_asked_and_returns_what_the_last_one_exits_with() {
        // 头一个要停下才退出；说了再起一个，第二个自己退出 7；再起不了的把原因报出去
        let restart = AtomicBool::new(true);
        let stop = || restart.load(Ordering::SeqCst);
        let mut again = || restart.swap(false, Ordering::SeqCst);
        let mut spawned = 0;
        let mut respawn = || {
            spawned += 1;
            Ok(started(Command::new("/bin/sh").args(["-c", "exit 7"])))
        };
        let slow = started(Command::new("/bin/sleep").arg("30"));
        let began = Instant::now();
        assert_eq!(keep(slow, &stop, &mut again, &mut respawn), Ok(7));
        assert!(began.elapsed() < Duration::from_secs(10));
        assert_eq!(spawned, 1);
        let quick = started(Command::new("/bin/sh").args(["-c", "exit 3"]));
        let ended = keep(quick, &|| false, &mut || true, &mut || Err("起不了".to_string()));
        assert_eq!(ended, Err("起不了".to_string()));
    }

    /// 测试起的子进程：出了作用域（断言失败也算）就收掉，不留下
    struct Owned(Child);

    impl Drop for Owned {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }

    /// 起一个不理 SIGTERM 的 sh，等它说了 ready（那时 trap 已经设好）才回来，最多等 10 秒；`then` 是它接着做的事。
    /// 它的标准输入留在 `Child` 里：关掉就是让 `read` 回来。
    fn deaf(then: &str) -> Owned {
        let mut child = started(
            Command::new("/bin/sh")
                .args(["-c", &format!("trap '' TERM; echo ready; {then}")])
                .stdin(Stdio::piped())
                .stdout(Stdio::piped()),
        );
        let out = child.stdout.take().unwrap();
        let child = Owned(child);
        let (said, heard) = mpsc::channel();
        thread::spawn(move || {
            let mut line = String::new();
            let _ = BufReader::new(out).read_line(&mut line);
            let _ = said.send(line);
        });
        assert_eq!(heard.recv_timeout(Duration::from_secs(10)).as_deref(), Ok("ready\n"), "子进程没说 ready");
        child
    }

    /// 一直不退出的
    const FOREVER: &str = "exec /bin/sleep 30";
    /// 标准输入一关就以 7 退出的
    const UNTIL_TOLD: &str = "read line; exit 7";

    /// 等到这个进程已经退出、还没被收走（`ps` 里的状态是 Z），最多 10 秒。只看，不收它。
    fn ended_unreaped(pid: u32) -> bool {
        let until = Instant::now() + Duration::from_secs(10);
        while Instant::now() < until {
            let listed = {
                let _alone = crate::starting_a_child();
                Command::new("/bin/ps").args(["-o", "stat=", "-p", &pid.to_string()]).output().unwrap()
            };
            if String::from_utf8_lossy(&listed.stdout).trim_start().starts_with('Z') {
                return true;
            }
            thread::sleep(Duration::from_millis(20));
        }
        false
    }

    #[test]
    fn a_child_that_ignores_the_stop_is_killed_once_the_grace_is_over() {
        // 等满给的时限就强行结束，退出码 128 + 9；不会等它自己的 30 秒
        let stop = AtomicBool::new(true);
        let mut child = deaf(FOREVER);
        let began = Instant::now();
        assert_eq!(
            wait_within(&mut child.0, &|| stop.load(Ordering::SeqCst), Duration::from_secs(1), SOON, &mut really),
            Ok(137)
        );
        assert!(began.elapsed() >= Duration::from_secs(1));
        assert!(began.elapsed() < Duration::from_secs(10));
    }

    #[test]
    fn a_kill_that_fails_is_reported_and_does_not_wait_for_ever() {
        // 强行结束这一下失败（这里是假装没有权限），子进程还在：马上带着原因和进程号回来，不吞掉、不接着等
        let stop = AtomicBool::new(true);
        let mut child = deaf(FOREVER);
        let began = Instant::now();
        let mut refuse = |_: &mut Child| Err(std::io::Error::from(std::io::ErrorKind::PermissionDenied));
        let ended =
            wait_within(&mut child.0, &|| stop.load(Ordering::SeqCst), Duration::from_secs(1), SOON, &mut refuse);
        assert!(began.elapsed() < Duration::from_secs(4), "{:?}", began.elapsed());
        let why = ended.unwrap_err();
        assert!(why.contains("cannot be killed") && why.contains("It is still running"), "{why}");
        assert!(why.contains(&child.0.id().to_string()), "{why}");
        assert!(why.contains(&std::io::Error::from(std::io::ErrorKind::PermissionDenied).to_string()), "{why}");
        // 它确实还活着（出了作用域由 Owned 收掉）
        assert_eq!(child.0.try_wait().unwrap(), None);
    }

    #[test]
    fn a_child_that_outlives_the_kill_is_reported_after_a_bounded_wait() {
        // 强行结束说是成功了、子进程却还在：再等给的那一会儿就带着进程号报错回来
        let stop = AtomicBool::new(true);
        let mut child = deaf(FOREVER);
        let began = Instant::now();
        let mut nothing = |_: &mut Child| Ok(());
        let ended = wait_within(
            &mut child.0,
            &|| stop.load(Ordering::SeqCst),
            Duration::from_secs(1),
            Duration::from_secs(1),
            &mut nothing,
        );
        let took = began.elapsed();
        assert!(took >= Duration::from_secs(2) && took < Duration::from_secs(6), "{took:?}");
        let why = ended.unwrap_err();
        assert!(why.contains("had not exited") && why.contains(&child.0.id().to_string()), "{why}");
        assert_eq!(child.0.try_wait().unwrap(), None);
    }

    #[test]
    fn a_child_that_ends_by_itself_before_the_grace_is_over_keeps_its_own_exit_code() {
        // 不理 SIGTERM、过一会儿自己退出的：照它自己的退出码，不是 137
        let stop = AtomicBool::new(true);
        let mut child = deaf(UNTIL_TOLD);
        let pipe = child.0.stdin.take();
        let told = thread::spawn(move || {
            thread::sleep(Duration::from_millis(300));
            drop(pipe);
        });
        assert_eq!(
            wait_within(&mut child.0, &|| stop.load(Ordering::SeqCst), Duration::from_secs(20), SOON, &mut really),
            Ok(7)
        );
        told.join().unwrap();
    }

    #[test]
    fn a_child_that_has_just_ended_when_the_grace_runs_out_is_not_an_error() {
        // 看的时候它还在，动手时它已经自己退出、还没被收走：这一下发给它照样成功（这台系统上确实如此，这条测试就是在核对），
        // 拿到的是它自己的退出码
        let stop = AtomicBool::new(true);
        let mut child = deaf(UNTIL_TOLD);
        let mut pipe = child.0.stdin.take();
        let mut reached = false;
        let mut late = |child: &mut Child| {
            reached = true;
            drop(pipe.take());
            assert!(ended_unreaped(child.id()), "子进程 10 秒以内没退出");
            child.kill()
        };
        // 时限是 0：头一圈让它停，第二圈就到期
        let ended = wait_within(&mut child.0, &|| stop.load(Ordering::SeqCst), Duration::ZERO, SOON, &mut late);
        assert!(reached, "没走到强行结束那一步，这条测试没测到要测的");
        assert_eq!(ended, Ok(7));
    }

    #[test]
    fn a_kill_that_fails_because_the_child_has_just_ended_gives_the_childs_own_exit_code() {
        // 看的时候它还在，强行结束这一下报了错，而它在这当中已经自己退出：不当成错，拿它真的退出码
        let stop = AtomicBool::new(true);
        let mut child = deaf(UNTIL_TOLD);
        let mut pipe = child.0.stdin.take();
        let mut reached = false;
        let mut fails_late = |child: &mut Child| {
            reached = true;
            drop(pipe.take());
            assert!(ended_unreaped(child.id()), "子进程 10 秒以内没退出");
            Err(std::io::Error::from(std::io::ErrorKind::PermissionDenied))
        };
        let ended = wait_within(&mut child.0, &|| stop.load(Ordering::SeqCst), Duration::ZERO, SOON, &mut fails_late);
        assert!(reached, "没走到强行结束那一步，这条测试没测到要测的");
        assert_eq!(ended, Ok(7));
    }

    #[test]
    fn a_child_that_stops_in_time_is_not_killed() {
        // 时限以内自己停下的：退出码还是 128 + 15，不是 137
        let stop = AtomicBool::new(true);
        let mut slow = started(Command::new("/bin/sleep").arg("30"));
        assert_eq!(
            wait_within(&mut slow, &|| stop.load(Ordering::SeqCst), Duration::from_secs(20), SOON, &mut really),
            Ok(143)
        );
    }
}
