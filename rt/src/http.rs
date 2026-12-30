//! 只听本机的 HTTP/1.1 服务端，带契约 §2 的各项上限。一条连接一条请求，答完就关。
//!
//! 请求头读完就交给处理的那一边，请求体等它要了才读：没有密钥的、路径不认的，请求体不读也不解析。
use std::io::{ErrorKind, Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::os::fd::AsRawFd;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, TryLockError};
use std::time::{Duration, Instant};

use serde_json::{json, Value};

/// 请求头最多这么大；读请求头时一次也最多收这么多
const HEAD_LIMIT: usize = 16 << 10;
/// 连上以后这么久要发完请求头
const HEAD_TIME: Duration = Duration::from_secs(10);
/// 请求头读完以后这么久要发完请求体
const BODY_TIME: Duration = Duration::from_secs(30);
/// 对端连续这么久一个字节都不收，当它断开了
const WRITE_TIME: Duration = Duration::from_secs(30);
/// 停的时候，结果已经定了、正在写答复的连接最多等这么久
const SETTLED_TIME: Duration = Duration::from_secs(5);
/// 停的时候拿连接表去关连接，最多试这么久（表正被别的线程拿着时）；到时还拿不到就不关了，照实说没关成
const CLOSING_TIME: Duration = Duration::from_secs(1);
/// 剩下的连接都关掉以后，再等它们的线程收尾这么久
const ENDING_TIME: Duration = Duration::from_secs(1);
/// 接不进来的连接答 503 时最多写这么久：收连接的线程不被一个不收的对端拖住
const BUSY_TIME: Duration = Duration::from_millis(100);
/// 打开的文件到了这个进程、这台机器的上限（`EMFILE`、`ENFILE`）
const TOO_MANY_FILES: [i32; 2] = [24, 23];

/// 停的时候各一步最多用多久。都是有限的宽限，不是保证：线程什么时候被调度归系统管
#[derive(Clone)]
struct Times {
    closing: Duration,
    settled: Duration,
    ending: Duration,
    /// 只给测试用：收连接的一方走到 [`Point`] 的几处时叫一声。正式用的是空的
    at: Option<At>,
}

type At = Arc<dyn Fn(Point) + Send + Sync>;

/// 收连接的一方走到的几处（见 [`Times::at`]）
#[derive(Clone, Copy, Debug, PartialEq)]
enum Point {
    /// 就要去收一条连接
    Accepting,
    /// 收下了一条，还没登记
    Accepted,
    /// 收之前要看表，表被别的线程拿着，看过还没要停，下一次还没去拿
    CheckRetry,
    /// 登记要拿表，同上
    RegisterRetry,
}

/// 停下来时连接的情况。`None` 是没看成（连接表一直被别的线程拿着）。
#[derive(Debug, PartialEq)]
pub struct Stopped {
    /// 停的时候答复还没定、要关掉的连接：（关成了几条，没关成几条）。没关成的多半是对端自己先走了
    pub cut: Option<(usize, usize)>,
    /// 等完以后线程还没结束的连接有几条：它们手上的请求没等到收尾
    pub left: Option<usize>,
    /// 运行期间连接太多、被挤掉的连接：（当时关成了几条，没关成几条）
    pub pushed_out: (usize, usize),
    /// 运行期间没接进来的连接：（503 整个写出去了的几条，没写成或者只写了一部分的几条）。都验过了、名额满了，
    /// 或者开不了它要用的文件描述符。写出去了不等于对端读到了
    pub turned_away: (usize, usize),
    /// 运行期间有几回先不收新连接：名额满了、有没验过的可挤，但先前被挤掉的连接线程还没结束的到了上限
    pub held_back: usize,
    /// 运行期间收连接因为打开的文件到了上限而没收成几次（每次隔一会儿再试，不退出）
    pub starved: usize,
}

impl Stopped {
    /// 要记进日志的：都收尾了、没有被关掉的连接时一行都没有
    pub fn lines(&self) -> Vec<String> {
        let mut lines = Vec::new();
        match self.cut {
            Some((0, 0)) => {}
            Some((closed, failed)) => lines.push(format!(
                "stop: {} connections had no answer settled: {closed} closed, {failed} could not be closed",
                closed + failed
            )),
            None => lines.push("stop: the connections could not be closed in time (their table was busy)".to_string()),
        }
        match self.left {
            Some(0) => {}
            Some(left) => lines.push(format!("stop: {left} connections still busy; leaving without waiting for them")),
            None => lines.push("stop: could not see whether the connections had ended; leaving".to_string()),
        }
        if self.pushed_out != (0, 0) {
            let (closed, failed) = self.pushed_out;
            lines.push(format!(
                "stop: {} connections were pushed out while running: {closed} closed, {failed} could not be closed",
                closed + failed
            ));
        }
        if self.turned_away != (0, 0) {
            let (sent, unsent) = self.turned_away;
            lines.push(format!(
                "stop: {} connections were turned away while running: the 503 was written out whole for {sent}, not or only in part for {unsent}",
                sent + unsent
            ));
        }
        if self.held_back > 0 {
            let paused = self.held_back;
            lines.push(format!("stop: accepting paused {paused} times until pushed-out connections had ended"));
        }
        if self.starved > 0 {
            lines.push(format!("stop: accepting failed {} times for lack of file descriptors", self.starved));
        }
        lines
    }
}

/// 拿连接表。拿着它的线程 panic 过也照常用里面的东西：表里只有连接的登记，没有做到一半的状态
fn table(table: &Mutex<Table>) -> std::sync::MutexGuard<'_, Table> {
    table.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// 不等锁地对连接表做一件事，做到 `done` 给出结果为止，最多到 `until`：表被别的线程拿着就隔一毫秒再试。
/// 到时还没做成是 `None`。停机用它，所以停机不会卡在别的线程拿着的锁上。
/// `until` 管的是等锁等多久，不管 `done` 自己用多久：先试一次才看时限，所以时限已经过了也会试一次，
/// 拿到锁以后 `done` 做完才回来
fn within<T>(table: &Mutex<Table>, until: Instant, mut done: impl FnMut(&mut Table) -> Option<T>) -> Option<T> {
    loop {
        let tried = match table.try_lock() {
            Ok(mut table) => done(&mut table),
            Err(std::sync::TryLockError::Poisoned(poisoned)) => done(&mut poisoned.into_inner()),
            Err(std::sync::TryLockError::WouldBlock) => None,
        };
        if tried.is_some() || Instant::now() >= until {
            return tried;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
}

struct Open {
    id: u64,
    stream: TcpStream,
    /// 验过密钥（或会话）了
    verified: bool,
    /// 这条请求的结果已经定了、正在写答复：停的时候不关它，等它写完
    answering: bool,
    /// 连接太多时被挤掉了：不占名额，定不了结果，它的请求到下一次看对端时就按取消放掉；登记留到它的线程结束
    pushed_out: bool,
    /// 被挤掉时连接没关成（为什么不知道：可能对端先走了，也可能还通着）：停的时候再关一次
    not_shut: bool,
    /// 和 `pushed_out` 一起置上的那一份，请求手上也有（[`Slot`]）：它看自己是不是被挤掉了不用拿表
    told: Arc<AtomicBool>,
}

/// 被挤掉、线程还没结束的连接最多留这么多条（名额的一半，至少一条）：到了就不再挤，新来的答 503。
/// 这样表里的登记和线程加起来有上限，不会因为被挤掉的线程迟迟不结束而越攒越多
fn pushed_out_limit(max: usize) -> usize {
    (max / 2).max(1)
}

#[derive(Default)]
struct Table {
    next: u64,
    open: Vec<Open>,
    /// 引擎要停、已经把连接关过了
    closed: bool,
}

/// 开着的一条连接在表里的那一项，请求拿着它定结果。放掉不动表（请求答完就放掉了，处理的一方可能还没做完）。
struct Slot {
    id: u64,
    table: Arc<Mutex<Table>>,
    /// 这条连接被挤掉了没有：表里那一项置上时在同一把锁里跟着置上，之后不再变回去。
    /// 请求在算的时候隔一会儿看一次，只读这一个数，不拿表（表被别的线程拿着也看得成）
    pushed_out: Arc<AtomicBool>,
}

/// 一条连接在表里的登记，连接的线程从头拿到尾：处理的一方返回（或者带着 panic 结束）以后才从表里拿走，
/// 所以表里没有它了，就是它的请求连结束的那一行都记完了。线程没起成时跟着没跑的闭包一起放掉
struct Registered {
    id: u64,
    table: Arc<Mutex<Table>>,
}

impl Drop for Registered {
    fn drop(&mut self) {
        table(&self.table).open.retain(|open| open.id != self.id);
    }
}

impl Slot {
    /// 连接太多、这条被挤掉了
    fn pushed_out(&self) -> bool {
        self.pushed_out.load(Ordering::SeqCst)
    }

    /// 见 [`Request::settle`]。
    fn settle(&self) -> bool {
        let mut table = table(&self.table);
        let closed = table.closed;
        match table.open.iter_mut().find(|open| open.id == self.id) {
            // 定过了：再问一次还是定了
            Some(open) if open.answering => true,
            Some(open) if !closed && !open.pushed_out => {
                open.answering = true;
                true
            }
            // 停机已经把它关了；或者连接太多、它被挤掉了（连接已经关了）
            _ => false,
        }
    }
}

/// 读完请求头的一条请求。
pub struct Request {
    pub method: String,
    /// 路径，不带 `?` 后面的
    pub path: String,
    /// `?` 后面的；没有是空的
    pub query: String,
    /// 名字都是小写
    headers: Vec<(String, String)>,
    stream: TcpStream,
    /// 跟着请求头一起到的那一截请求体
    early: Vec<u8>,
    body_by: Instant,
    slot: Slot,
}

/// 往对端写的那一头：流式答复用。
pub struct Connection {
    stream: TcpStream,
    _slot: Slot,
}

impl Connection {
    /// 对端是不是已经关了连接：流式答复还没有东西可写（在读提示词）时靠它看。
    /// 这条连接被挤掉了也算：它的答复反正送不出去，不接着算、不接着写
    pub fn gone(&self) -> bool {
        self._slot.pushed_out() || gone(&self.stream)
    }

    /// 见 [`Request::settle`]。
    pub fn settle(&self) -> bool {
        self._slot.settle()
    }
}

impl Write for Connection {
    fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
        self.stream.write(data)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.stream.flush()
    }
}

fn reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        400 => "Bad Request",
        401 => "Unauthorized",
        404 => "Not Found",
        413 => "Payload Too Large",
        500 => "Internal Server Error",
        503 => "Service Unavailable",
        507 => "Insufficient Storage",
        _ => "",
    }
}

/// 对端是不是已经关了这条连接：不等，看一眼有没有读到头。
fn gone(stream: &TcpStream) -> bool {
    if stream.set_nonblocking(true).is_err() {
        return false;
    }
    let mut byte = [0u8; 1];
    let peeked = stream.peek(&mut byte);
    let _ = stream.set_nonblocking(false);
    match peeked {
        Ok(0) => true,
        Ok(_) => false,
        Err(e) => e.kind() != ErrorKind::WouldBlock,
    }
}

fn answer(stream: &TcpStream, status: u16, body: &Value, headers: &[(&str, &str)]) -> bool {
    let sent = written(stream, status, body, headers);
    let _ = stream.shutdown(Shutdown::Write);
    sent
}

/// 把答复的头和正文写到 `out` 上：都写进去了是 true。false 不等于什么都没写：可能头写了、正文没写成，
/// 也可能哪一段只写了一部分
fn written(mut out: impl Write, status: u16, body: &Value, headers: &[(&str, &str)]) -> bool {
    let body = body.to_string();
    let mut head = format!(
        "HTTP/1.1 {status} {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n",
        reason(status),
        body.len()
    );
    for (name, value) in headers {
        head.push_str(&format!("{name}: {value}\r\n"));
    }
    head.push_str("\r\n");
    out.write_all(head.as_bytes()).and_then(|_| out.write_all(body.as_bytes())).is_ok()
}

impl Request {
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers.iter().find(|(key, _)| key == name).map(|(_, value)| value.as_str())
    }

    /// 这条连接验过密钥（或会话）了：连接数到了上限时不先关它。
    /// 返回 false：验之前它已经被挤掉了（连接太多），调用方就此放掉，不往下读、不往下做
    pub fn verified(&self) -> bool {
        let mut table = table(&self.slot.table);
        match table.open.iter_mut().find(|open| open.id == self.slot.id) {
            Some(open) if !open.pushed_out => {
                open.verified = true;
                true
            }
            _ => false,
        }
    }

    /// 请求体。比 `limit` 长是 413，不往下读；没在时限里发完是状态码 0：关连接，不答。
    /// 带 `Expect: 100-continue` 的，到这里才回 `100 Continue`。
    pub fn body(&mut self, limit: usize) -> Result<String, (u16, &'static str)> {
        let length = match self.header("content-length") {
            None => 0,
            Some(value) => value.trim().parse::<usize>().map_err(|_| (400, "Content-Length is not a number"))?,
        };
        if length > limit {
            return Err((413, "request body too large"));
        }
        let mut body = std::mem::take(&mut self.early);
        body.truncate(length);
        let expects = self.header("expect").is_some_and(|value| value.eq_ignore_ascii_case("100-continue"));
        if expects && body.len() < length && self.stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n").is_err() {
            return Err((0, ""));
        }
        let mut piece = vec![0u8; 64 << 10];
        while body.len() < length {
            let left = self.body_by.saturating_duration_since(Instant::now());
            if left.is_zero() || self.stream.set_read_timeout(Some(left)).is_err() {
                return Err((0, ""));
            }
            let want = piece.len().min(length - body.len());
            match self.stream.read(&mut piece[..want]) {
                Ok(0) => return Err((0, "")),
                Ok(n) => body.extend_from_slice(&piece[..n]),
                Err(e) if e.kind() == ErrorKind::Interrupted => {}
                Err(_) => return Err((0, "")),
            }
        }
        String::from_utf8(body).map_err(|_| (400, "the body is not UTF-8"))
    }

    /// 对端是不是已经关了连接。这条连接被挤掉了也算：它的答复反正送不出去，不接着算
    pub fn gone(&self) -> bool {
        self.slot.pushed_out() || gone(&self.stream)
    }

    /// 把这条请求的结果定下来，接着就写答复：记「做完了」之前调。
    /// 引擎停下时关连接和这一步在同一把锁里：连接已经被关过了（停机关的，或者连接太多被挤掉的）就返回 false，
    /// 答复送不出去，这条请求按取消算；返回 true 以后，停的时候不关这条连接，等它把答复写完。
    /// 等是有限的宽限（[`SETTLED_TIME`]），不是保证：对端到那时还没收完，照样关掉，这条请求记的仍是做完。
    /// 对端自己走了、写不出去，这一步管不着：那由写的返回值说。
    pub fn settle(&self) -> bool {
        self.slot.settle()
    }

    /// 答一个 JSON，关连接；状态码 0 是不答就关。返回写没写出去（交给了系统，不等于对端收到了）。
    /// 写之前先定结果：停机已经把这条连接关了就不写；定下来以后停机不会把这份答复切在半路。
    pub fn respond(self, status: u16, body: &Value, headers: &[(&str, &str)]) -> bool {
        status != 0 && self.slot.settle() && answer(&self.stream, status, body, headers)
    }

    /// 自己往连接上写答复（流式）。
    pub fn into_stream(self) -> Connection {
        Connection { stream: self.stream, _slot: self.slot }
    }
}

#[repr(C)]
struct RLimit {
    current: u64,
    max: u64,
}

extern "C" {
    fn getrlimit(resource: i32, limit: *mut RLimit) -> i32;
    fn setrlimit(resource: i32, limit: *const RLimit) -> i32;
    fn poll(fds: *mut PollFd, count: u32, timeout_ms: i32) -> i32;
}

const RLIMIT_NOFILE: i32 = 8;

/// 把本进程能打开的文件数（软上限）提到 2048，不超过硬上限；返回现在的软上限。
fn open_files() -> usize {
    let mut limit = RLimit { current: 0, max: 0 };
    // SAFETY: 两个调用都只读写这一个结构
    unsafe {
        if getrlimit(RLIMIT_NOFILE, &mut limit) != 0 {
            return 256;
        }
        if limit.current < 2048 {
            let raised = RLimit { current: limit.max.min(2048), max: limit.max };
            if setrlimit(RLIMIT_NOFILE, &raised) == 0 {
                limit.current = raised.current;
            }
        }
    }
    limit.current.min(1 << 20) as usize
}

/// 同时开着的连接最多几条：能打开的文件数的四分之一，最多 512，至少比同时处理的请求数多 32。
pub fn max_connections(concurrent: usize) -> usize {
    (open_files() / 4).min(512).max(concurrent + 32)
}

enum Head {
    Read(Vec<u8>, Vec<u8>),
    TooLarge,
    Gone,
}

fn read_head(mut stream: &TcpStream, by: Instant) -> Head {
    let mut seen = Vec::new();
    let mut piece = vec![0u8; HEAD_LIMIT];
    loop {
        if let Some(end) = seen.windows(4).position(|w| w == b"\r\n\r\n") {
            let rest = seen.split_off(end + 4);
            return Head::Read(seen, rest);
        }
        if seen.len() >= HEAD_LIMIT {
            return Head::TooLarge;
        }
        let left = by.saturating_duration_since(Instant::now());
        if left.is_zero() || stream.set_read_timeout(Some(left)).is_err() {
            return Head::Gone;
        }
        match stream.read(&mut piece[..HEAD_LIMIT - seen.len()]) {
            Ok(0) => return Head::Gone,
            Ok(n) => seen.extend_from_slice(&piece[..n]),
            Err(e) if e.kind() == ErrorKind::Interrupted => {}
            Err(_) => return Head::Gone,
        }
    }
}

/// 请求头里读出来的：方法、路径、各个头（名字小写）。
struct Parsed {
    method: String,
    path: String,
    query: String,
    headers: Vec<(String, String)>,
}

/// 请求行和各个头；不合 HTTP 的是 `None`。
fn parse(head: &[u8]) -> Option<Parsed> {
    let text = std::str::from_utf8(head).ok()?;
    let mut lines = text.split("\r\n");
    let mut first = lines.next()?.split(' ');
    let (method, target, version) = (first.next()?, first.next()?, first.next()?);
    if method.is_empty() || !target.starts_with('/') || !version.starts_with("HTTP/1.") || first.next().is_some() {
        return None;
    }
    let mut headers = Vec::new();
    for line in lines.filter(|line| !line.is_empty()) {
        let (name, value) = line.split_once(':')?;
        headers.push((name.trim().to_ascii_lowercase(), value.trim().to_string()));
    }
    let (path, query) = target.split_once('?').unwrap_or((target, ""));
    Some(Parsed { method: method.to_string(), path: path.to_string(), query: query.to_string(), headers })
}

fn connection(stream: TcpStream, slot: Slot, handler: &(dyn Fn(Request) + Send + Sync), _registered: Registered) {
    let message = |text: &str| json!({"error": {"message": text}});
    let (head, early) = match read_head(&stream, Instant::now() + HEAD_TIME) {
        Head::Read(head, early) => (head, early),
        Head::TooLarge => {
            answer(&stream, 413, &message("request headers too large"), &[]);
            return;
        }
        Head::Gone => return,
    };
    let Some(Parsed { method, path, query, headers }) = parse(&head) else {
        answer(&stream, 400, &message("not an HTTP request"), &[]);
        return;
    };
    let _ = stream.set_read_timeout(None);
    handler(Request { method, path, query, headers, stream, early, body_by: Instant::now() + BODY_TIME, slot });
}

/// 收连接，一条一个线程，到 `stop` 为止。同时开着的到了 `max` 条：先关最早一条还没验过的；
/// 都验过了，新来的答 503。
/// 没有连接来时，隔这么久看一次要不要停
const STOP_CHECK: Duration = Duration::from_millis(50);

#[repr(C)]
struct PollFd {
    fd: i32,
    events: i16,
    revents: i16,
}

const POLLIN: i16 = 0x0001;

/// 等到有连接来，最多等 `within`：来了当场返回，不是睡够了才看（睡着看的话，每条连接平白等上半个间隔）。
/// 被信号打断、出错也返回，调用方接着照常收。返回这时是不是有连接在等着收。
fn wait_readable(listener: &TcpListener, within: Duration) -> bool {
    let mut one = PollFd { fd: listener.as_raw_fd(), events: POLLIN, revents: 0 };
    // SAFETY: 传的是一个活着的 pollfd，个数是 1
    let ready = unsafe { poll(&mut one, 1, within.as_millis() as i32) };
    ready > 0 && one.revents & POLLIN != 0
}

pub fn serve(
    listener: TcpListener,
    max: usize,
    stop: &AtomicBool,
    handler: Arc<dyn Fn(Request) + Send + Sync>,
) -> std::io::Result<Stopped> {
    let times = Times { closing: CLOSING_TIME, settled: SETTLED_TIME, ending: ENDING_TIME, at: None };
    serve_on(listener, max, stop, handler, Arc::new(Mutex::new(Table::default())), times)
}

fn serve_on(
    listener: TcpListener,
    max: usize,
    stop: &AtomicBool,
    handler: Arc<dyn Fn(Request) + Send + Sync>,
    table: Arc<Mutex<Table>>,
    times: Times,
) -> std::io::Result<Stopped> {
    listener.set_nonblocking(true)?;
    let (mut turned_away, mut starved, mut pushed_out) = ((0, 0), 0, (0, 0));
    let (mut held_back, mut holding) = (0, false);
    let at = |point: Point| {
        if let Some(at) = &times.at {
            at(point);
        }
    };
    while !stop.load(Ordering::SeqCst) {
        // 名额满了、有没验过的可挤，但先前被挤掉的连接线程还没结束的已经到了上限：先不收新连接（留在系统的
        // 队列里，不关、不答），等有一条结束了再照常挤。这样线程和表里的项有上限，也不为了这个上限去答 503。
        // 都验过了的照旧收下来答 503
        let full = {
            // 表正被别的线程拿着：不死等，等的时候要停了就去收尾
            let Some(open) = until_stop(&table, stop, &|| at(Point::CheckRetry)) else { break };
            let live = open.open.iter().filter(|one| !one.pushed_out).count();
            live >= max
                && open.open.len() - live >= pushed_out_limit(max)
                && open.open.iter().any(|one| !one.verified && !one.pushed_out)
        };
        if full {
            // 这时有连接在等才算一回（没有人来，谈不上先不收）
            if wait_readable(&listener, STOP_CHECK) {
                if !holding {
                    held_back += 1;
                    holding = true;
                }
                std::thread::sleep(STOP_CHECK);
            }
            continue;
        }
        holding = false;
        at(Point::Accepting);
        let stream = match listener.accept() {
            Ok((stream, _)) => stream,
            Err(e) if e.kind() == ErrorKind::WouldBlock => {
                wait_readable(&listener, STOP_CHECK);
                continue;
            }
            Err(e) if matches!(e.kind(), ErrorKind::Interrupted | ErrorKind::ConnectionAborted) => continue,
            // 打开的文件到上限了：不退出（退出的话手上的请求都没了、也不收尾），隔一会儿再试，别的连接放掉以后接着收
            Err(e) if e.raw_os_error().is_some_and(|code| TOO_MANY_FILES.contains(&code)) => {
                starved += 1;
                std::thread::sleep(STOP_CHECK);
                continue;
            }
            Err(e) => return Err(e),
        };
        at(Point::Accepted);
        // 收进来的连接跟着监听的那一头是非阻塞的
        if stream.set_nonblocking(false).is_err() || stream.set_write_timeout(Some(WRITE_TIME)).is_err() {
            count(&mut turned_away, false);
            continue;
        }
        let _ = stream.set_nodelay(true);
        // 表里要留一份它的句柄（停的时候、挤掉的时候关它）：开不出来就接不了
        let Ok(kept) = stream.try_clone() else {
            count(&mut turned_away, busy(&stream));
            continue;
        };
        // 名额只算没被挤掉的。满了：挤掉最早一条还没验过的；都验过了，不接、答 503。
        // 被挤掉、线程还没结束的到了上限的时候走不到这里（上面先不收；从那以后被挤掉的只会少），下面那一条是多核一遍
        let registered = {
            // 同上：等表的时候要停了，手上这一条不接了（什么都没答），去收尾
            let Some(mut open) = until_stop(&table, stop, &|| at(Point::RegisterRetry)) else {
                count(&mut turned_away, false);
                break;
            };
            let live = open.open.iter().filter(|one| !one.pushed_out).count();
            let room = live < max
                || (open.open.len() - live < pushed_out_limit(max)
                    && open.open.iter_mut().find(|one| !one.verified && !one.pushed_out).is_some_and(|oldest| {
                        // 关不成也算挤掉了（照样占被挤掉的名额）：记下没关成，停的时候再关一次
                        oldest.pushed_out = true;
                        oldest.told.store(true, Ordering::SeqCst);
                        oldest.not_shut = oldest.stream.shutdown(Shutdown::Both).is_err();
                        if oldest.not_shut {
                            pushed_out.1 += 1;
                        } else {
                            pushed_out.0 += 1;
                        }
                        true
                    }));
            room.then(|| {
                let id = open.next;
                open.next += 1;
                let (pushed_out, not_shut, told) = (false, false, Arc::new(AtomicBool::new(false)));
                let theirs = told.clone();
                open.open.push(Open {
                    id,
                    stream: kept,
                    verified: false,
                    answering: false,
                    pushed_out,
                    not_shut,
                    told,
                });
                (id, theirs)
            })
        };
        // 503 在表的锁外面写
        let Some((id, pushed_out)) = registered else {
            count(&mut turned_away, busy(&stream));
            continue;
        };
        let slot = Slot { id, table: table.clone(), pushed_out };
        let registered = Registered { id, table: table.clone() };
        let handler = handler.clone();
        // 起不了线程时这条连接就放掉：没跑的闭包带着登记一起放掉，表里不留
        let _ = std::thread::Builder::new()
            .name("request".into())
            .spawn(move || connection(stream, slot, &*handler, registered));
    }
    // 要停了：还开着的连接都关掉。停在写上的请求（对端不收）这才回得来，不用等满写的时限；
    // 在算的请求隔一会儿看一次对端，看到关了也就放手。
    // 结果已经定了、正在写答复的不关：记了「做完了」的答复要送出去。从这以后再来定结果的，都算取消。
    // 表不等着拿（[`within`]）：正被别的线程拿着就过一会儿再试，到时限还拿不到就不关了，照实说
    let cut = within(&table, Instant::now() + times.closing, |table| {
        table.closed = true;
        let (mut closed, mut failed) = (0, 0);
        // 被挤掉时关成了的不再关、不算在里面；当时没关成的在这里再关一次，算在里面
        for open in table.open.iter().filter(|open| !open.answering && (!open.pushed_out || open.not_shut)) {
            match open.stream.shutdown(Shutdown::Both) {
                Ok(()) => closed += 1,
                Err(_) => failed += 1,
            }
        }
        Some((closed, failed))
    });
    // 等每一条连接的线程结束：连接是收的时候在这个线程上登记的、线程结束时才拿走，所以表空了就是手上的请求
    // 都收完尾了（被关掉的读不到东西就回来；读进来了的对话请求看到要停，记下取消的那一行再回来；
    // 定了结果的把答复写完）。表只在看的那一下拿着，不跨它们的写。
    // 不一直等：对端不收、停在写上的，线程迟迟不结束的，到时限照样往下走
    let empty = |table: &mut Table| table.open.is_empty().then_some(());
    if within(&table, Instant::now() + times.settled, empty).is_some() {
        return Ok(Stopped { cut, left: Some(0), pushed_out, turned_away, held_back, starved });
    }
    // 还没结束的全关掉（停在写上的这才回得来），再等它们一小会儿。关不成的（关过了、对端走了）不管：
    // 接下来只看它们的线程结束没有
    within(&table, Instant::now() + times.closing, |table| {
        table.closed = true;
        for open in &table.open {
            let _ = open.stream.shutdown(Shutdown::Both);
        }
        Some(())
    });
    let left = match within(&table, Instant::now() + times.ending, empty) {
        Some(()) => Some(0),
        None => within(&table, Instant::now(), |table| Some(table.open.len())),
    };
    Ok(Stopped { cut, left, pushed_out, turned_away, held_back, starved })
}

/// 接不进来的连接答 503：写不进去最多等 [`BUSY_TIME`]。
/// 写完先关写的那一头，把对端已经发到的请求读掉再放手：留着没读的就关，系统会发重置，对端可能连这个 503
/// 都读不到。只读已经到了的（最多 64 KiB），不等；比这多的、这以后才到的照样可能换来重置，所以对端读到 503
/// 不是保证。返回 503 整个写出去了没有（写出去了不等于对端读到了；没有也不等于一个字节都没出去）
fn busy(mut stream: &TcpStream) -> bool {
    let _ = stream.set_write_timeout(Some(BUSY_TIME));
    let sent = answer(stream, 503, &json!({"error": {"message": "too many connections"}}), &[]);
    let _ = stream.shutdown(Shutdown::Write);
    if stream.set_nonblocking(true).is_ok() {
        let mut arrived = [0u8; 4096];
        for _ in 0..16 {
            if !matches!(stream.read(&mut arrived), Ok(read) if read > 0) {
                break;
            }
        }
    }
    sent
}

/// 拿表，不死等：正被别的线程拿着就隔 1 毫秒再试，这期间要停了就不拿了（返回 None）。中毒的照常用。
/// 拿到了再看一次要不要停：等的时候置上的、表又刚好放开了的，也算不拿（不然接着会再收一条、再起一个线程）。
/// 这一眼以后才置上的管不着：那时已经登记的连接，停的时候照常关、照常等它的线程。
/// `retrying` 只给测试用：撞上表被拿着、看过还没要停、下一次还没去拿的时候叫一声
fn until_stop<'a>(table: &'a Mutex<Table>, stop: &AtomicBool, retrying: &dyn Fn()) -> Option<MutexGuard<'a, Table>> {
    loop {
        let table = match table.try_lock() {
            Ok(table) => table,
            Err(TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
            Err(TryLockError::WouldBlock) => {
                if stop.load(Ordering::SeqCst) {
                    return None;
                }
                retrying();
                std::thread::sleep(Duration::from_millis(1));
                continue;
            }
        };
        return (!stop.load(Ordering::SeqCst)).then_some(table);
    }
}

/// 两个数里的一个加一
fn count(into: &mut (usize, usize), first: bool) {
    if first {
        into.0 += 1;
    } else {
        into.1 += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::{serve, serve_on, Point, Request, Stopped, Table, Times, SETTLED_TIME, WRITE_TIME};
    use serde_json::json;
    use std::io::{Read, Write};
    use std::net::{TcpListener, TcpStream};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{mpsc, Arc};
    use std::thread;
    use std::time::{Duration, Instant};

    #[test]
    fn stopping_closes_the_open_connections_so_a_writer_stuck_on_a_peer_that_does_not_read_returns() {
        static STOP: AtomicBool = AtomicBool::new(false);
        let _one = one_at_a_time();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let (stuck, told) = mpsc::channel();
        let handler: Arc<dyn Fn(Request) + Send + Sync> = Arc::new(move |request: Request| {
            let mut out = request.into_stream();
            let began = Instant::now();
            // 一直写，写到写不进去为止
            let why = loop {
                if let Err(e) = out.write_all(&[0u8; 65536]) {
                    break e.kind();
                }
            };
            let _ = stuck.send((began.elapsed(), why));
        });
        let serving = thread::spawn(move || serve(listener, 4, &STOP, handler));
        let mut peer = TcpStream::connect(address).unwrap();
        peer.write_all(b"GET /x HTTP/1.1\r\nHost: x\r\n\r\n").unwrap();
        // 对端一个字节都不收：写的一方很快写满，停在写上。2 秒以内它回不来，才算停住了
        assert!(told.recv_timeout(Duration::from_secs(2)).is_err(), "写的一方没有停在写上");
        STOP.store(true, Ordering::SeqCst);
        // 不关连接的话它要等满写的时限（30 秒）
        let (took, _why) = told.recv_timeout(Duration::from_secs(5)).expect("停了以后写的一方 5 秒以内没回来");
        assert!(took < WRITE_TIME, "{took:?}");
        serving.join().unwrap().unwrap();
        drop(peer);
    }

    #[test]
    fn a_request_answered_before_the_stop_is_answered_in_full_and_stopping_with_nothing_open_returns() {
        static STOP: AtomicBool = AtomicBool::new(false);
        let _one = one_at_a_time();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let handler: Arc<dyn Fn(Request) + Send + Sync> = Arc::new(|request: Request| {
            request.respond(200, &json!({"ok": true}), &[]);
        });
        let serving = thread::spawn(move || serve(listener, 4, &STOP, handler));
        let mut peer = TcpStream::connect(address).unwrap();
        peer.write_all(b"GET /x HTTP/1.1\r\nHost: x\r\n\r\n").unwrap();
        peer.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        let mut answer = String::new();
        peer.read_to_string(&mut answer).unwrap();
        assert!(answer.starts_with("HTTP/1.1 200") && answer.ends_with("{\"ok\":true}"), "{answer}");
        // 这条连接已经做完、从表里拿走了：停的时候没有东西可关，照常回来
        STOP.store(true, Ordering::SeqCst);
        let began = Instant::now();
        serving.join().unwrap().unwrap();
        assert!(began.elapsed() < Duration::from_secs(2));
    }

    #[test]
    fn connections_that_end_while_the_others_are_being_closed_do_not_block_or_break_the_stop() {
        // 压力测试。十六条连接各自在不同的时刻做完（从表里拿走自己那一项），第一条拿到答复就让它停，其余的有的做完、有的还没有，
        // 各是几条不保证：收连接的一方照常回来，每一条要么拿到完整的答复，要么被关掉，没有卡住的
        static STOP: AtomicBool = AtomicBool::new(false);
        let _one = one_at_a_time();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let handler: Arc<dyn Fn(Request) + Send + Sync> = Arc::new(|request: Request| {
            let wait: u64 = request.path.trim_start_matches('/').parse().unwrap_or(0);
            thread::sleep(Duration::from_millis(wait));
            request.respond(200, &json!({"ok": true}), &[]);
        });
        let serving = thread::spawn(move || serve(listener, 64, &STOP, handler));
        let (answered, first) = mpsc::channel();
        let peers: Vec<_> = (0..16u64)
            .map(|i| {
                let answered = answered.clone();
                thread::spawn(move || {
                    let mut peer = TcpStream::connect(address).unwrap();
                    peer.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
                    // 做完的时刻一条比一条晚几毫秒，停的那一刻落在它们当中
                    peer.write_all(format!("GET /{} HTTP/1.1\r\nHost: x\r\n\r\n", 150 + i * 7).as_bytes()).unwrap();
                    let mut answer = String::new();
                    let read = peer.read_to_string(&mut answer);
                    if !answer.is_empty() {
                        let _ = answered.send(());
                    }
                    (read.is_ok() || !answer.is_empty(), answer)
                })
            })
            .collect();
        // 等到真有一条拿到了答复才停，不按时间猜：机器慢的时候，过了 200 毫秒可能一条都还没做完
        first.recv_timeout(Duration::from_secs(10)).expect("十秒里一条答复都没有");
        STOP.store(true, Ordering::SeqCst);
        let began = Instant::now();
        serving.join().unwrap().unwrap();
        assert!(began.elapsed() < Duration::from_secs(2), "{:?}", began.elapsed());
        let mut whole = 0;
        for peer in peers {
            let (_ended, answer) = peer.join().unwrap();
            // 没有读到一半停住的：要么整个答复，要么什么都没有（连接被关了）
            assert!(answer.is_empty() || answer.ends_with("{\"ok\":true}"), "{answer}");
            whole += usize::from(!answer.is_empty());
        }
        // 停之前做完的确实拿到了整个答复
        assert!(whole > 0, "{whole} of 16 answered in full");
    }

    #[test]
    fn closing_a_connection_whose_peer_has_already_gone_is_not_an_error() {
        // 对端先走了、处理的一方还占着这条连接：停的时候再关它一次，只是关不成，不算错，照常回来
        static STOP: AtomicBool = AtomicBool::new(false);
        let _one = one_at_a_time();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let (held, told) = mpsc::channel();
        let handler: Arc<dyn Fn(Request) + Send + Sync> = Arc::new(move |request: Request| {
            let _ = held.send(());
            thread::sleep(Duration::from_secs(1));
            drop(request);
        });
        let serving = thread::spawn(move || serve(listener, 4, &STOP, handler));
        let mut peer = TcpStream::connect(address).unwrap();
        peer.write_all(b"GET /x HTTP/1.1\r\nHost: x\r\n\r\n").unwrap();
        told.recv_timeout(Duration::from_secs(5)).expect("请求没到处理的一方");
        drop(peer);
        thread::sleep(Duration::from_millis(100));
        STOP.store(true, Ordering::SeqCst);
        let began = Instant::now();
        serving.join().unwrap().unwrap();
        assert!(began.elapsed() < Duration::from_secs(2), "{:?}", began.elapsed());
    }

    /// 这里的测试一次只跑一个：一条连接两头加起来占三个文件描述符，几个测试叠在一起会把测试进程能打开的文件数
    /// （默认 256）用完，连别的模块的测试都跟着失败。
    fn one_at_a_time() -> std::sync::MutexGuard<'static, ()> {
        static ONE: std::sync::Mutex<()> = std::sync::Mutex::new(());
        ONE.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// 没有没接进来的、没收成的时候，停下来的情况
    fn stopped_with(cut: Option<(usize, usize)>, left: Option<usize>) -> Stopped {
        Stopped { cut, left, pushed_out: (0, 0), turned_away: (0, 0), held_back: 0, starved: 0 }
    }

    /// 等请求收尾等得久的时限：先后靠放行来定的测试用
    fn long() -> Times {
        Times {
            closing: Duration::from_secs(1),
            settled: Duration::from_secs(30),
            ending: Duration::from_secs(1),
            at: None,
        }
    }

    /// 起收连接的线程，它回来时把结果从通道里送出来
    fn serving_on(
        listener: TcpListener,
        max: usize,
        stop: &'static AtomicBool,
        handler: Arc<dyn Fn(Request) + Send + Sync>,
        table: Arc<std::sync::Mutex<Table>>,
        times: Times,
    ) -> (thread::JoinHandle<()>, mpsc::Receiver<Stopped>) {
        let (returned, said) = mpsc::channel();
        let serving = thread::spawn(move || {
            returned.send(serve_on(listener, max, stop, handler, table, times).unwrap()).unwrap()
        });
        (serving, said)
    }

    #[test]
    fn the_stop_waits_for_what_the_handler_does_after_it_has_answered() {
        // 答复写完、请求已经放掉以后，处理的一方还有事要做（比如再记一行）：登记留到它返回，停的一方等到那时
        static STOP: AtomicBool = AtomicBool::new(false);
        let _one = one_at_a_time();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let (answered, was_answered) = mpsc::channel();
        let (go, may_end) = mpsc::channel::<()>();
        let may_end = std::sync::Mutex::new(may_end);
        let lines = Arc::new(std::sync::Mutex::new(Vec::new()));
        let theirs = lines.clone();
        let handler: Arc<dyn Fn(Request) + Send + Sync> = Arc::new(move |request: Request| {
            // respond 把请求用掉了：从这以后处理的一方手上没有请求、没有连接
            let sent = request.respond(200, &json!({"ok": true}), &[]);
            answered.send(sent).unwrap();
            let _ = may_end.lock().unwrap().recv_timeout(Duration::from_secs(30));
            theirs.lock().unwrap().push("ended");
        });
        let table = Arc::new(std::sync::Mutex::new(Table::default()));
        let seen = table.clone();
        let (serving, said) = serving_on(listener, 4, &STOP, handler, table, long());
        let mut peer = asked(address);
        let mut answer = String::new();
        peer.read_to_string(&mut answer).unwrap();
        assert!(answer.starts_with("HTTP/1.1 200") && answer.ends_with("{\"ok\":true}"), "{answer}");
        assert!(was_answered.recv_timeout(Duration::from_secs(5)).unwrap());
        // 答完了，登记还在
        assert_eq!(super::table(&seen).open.len(), 1);
        STOP.store(true, Ordering::SeqCst);
        assert!(said.recv_timeout(Duration::from_millis(300)).is_err(), "处理的一方还没返回，停的一方就回来了");
        assert!(lines.lock().unwrap().is_empty());
        go.send(()).unwrap();
        let stopped = said.recv_timeout(Duration::from_secs(10)).expect("处理的一方返回以后停的一方没回来");
        assert_eq!(*lines.lock().unwrap(), ["ended"]);
        // 它的答复定过了：不在被关掉的里面
        assert_eq!(stopped, stopped_with(Some((0, 0)), Some(0)));
        serving.join().unwrap();
    }

    #[test]
    fn the_stop_waits_for_a_request_whose_connection_was_pushed_out() {
        // 被挤掉的连接，线程手上可能已经有一条完整的请求：登记还在，停的一方照样等它收尾
        static STOP: AtomicBool = AtomicBool::new(false);
        let _one = one_at_a_time();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let (handler, is_in, go, lines) = held_request();
        let table = Arc::new(std::sync::Mutex::new(Table::default()));
        let seen = table.clone();
        let (serving, said) = serving_on(listener, 1, &STOP, handler, table, long());
        let first = asked(address);
        is_in.recv_timeout(Duration::from_secs(5)).expect("第一条请求没到处理的一方");
        let second = asked(address);
        is_in.recv_timeout(Duration::from_secs(5)).expect("第二条请求没到处理的一方");
        assert!(closed(first), "第一条连接没被挤掉");
        {
            let table = super::table(&seen);
            // 收连接的一方自己挤的（不是测试改的表）：表里那一项、请求手上那一份都置上了，连接关成了
            let told = |open: &super::Open| open.told.load(Ordering::SeqCst);
            let states: Vec<_> = table.open.iter().map(|open| (open.pushed_out, open.not_shut, told(open))).collect();
            assert_eq!(states, [(true, false, true), (false, false, false)]);
        }
        STOP.store(true, Ordering::SeqCst);
        assert!(closed(second), "停了以后第二条连接没被关");
        assert!(said.recv_timeout(Duration::from_millis(300)).is_err(), "请求还没结束，停的一方就回来了");
        assert!(lines.lock().unwrap().is_empty());
        go.send(()).unwrap();
        // 放走一条：还有一条没结束，停的一方还等着
        assert!(said.recv_timeout(Duration::from_millis(300)).is_err(), "还有一条请求没结束，停的一方就回来了");
        go.send(()).unwrap();
        let stopped = said.recv_timeout(Duration::from_secs(10)).expect("两条请求都结束以后停的一方没回来");
        assert_eq!(*lines.lock().unwrap(), ["ended", "ended"]);
        // 停的时候关的只有第二条；被挤掉的那条当时关成了，不再关、不算在里面，另记在被挤掉的里
        assert_eq!(stopped, Stopped { pushed_out: (1, 0), ..stopped_with(Some((1, 0)), Some(0)) });
        serving.join().unwrap();
    }

    #[test]
    fn a_pushed_out_connection_that_was_not_shut_is_let_go_at_the_next_look_and_shut_again_at_the_stop() {
        // 被挤掉时连接没关成、还通着（这里是把表里那一项直接改成这样：真连接上造不出「关不成但还通着」）。
        // 它的请求下一次看对端时就当对端走了；停的时候第一步就再关它一次，算在关的里面，对端这才读到连接结束
        static STOP: AtomicBool = AtomicBool::new(false);
        let _one = one_at_a_time();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let (arrived, has_arrived) = mpsc::channel();
        let (go, may_look) = mpsc::channel::<()>();
        let may_look = std::sync::Mutex::new(may_look);
        let (said, looked) = mpsc::channel();
        let handler: Arc<dyn Fn(Request) + Send + Sync> = Arc::new(move |request: Request| {
            arrived.send(()).unwrap();
            let before = request.gone();
            may_look.lock().unwrap().recv_timeout(Duration::from_secs(10)).unwrap();
            let after = request.gone();
            said.send((before, after, request.settle())).unwrap();
            // 留着连接，等下一次放行（停了以后）才结束
            let _ = may_look.lock().unwrap().recv_timeout(Duration::from_secs(10));
            drop(request);
        });
        let table = Arc::new(std::sync::Mutex::new(Table::default()));
        let seen = table.clone();
        let (serving, stopped) = serving_on(listener, 4, &STOP, handler, table, long());
        let mut peer = asked(address);
        has_arrived.recv_timeout(Duration::from_secs(5)).unwrap();
        {
            let mut table = super::table(&seen);
            (table.open[0].pushed_out, table.open[0].not_shut) = (true, true);
            table.open[0].told.store(true, Ordering::SeqCst);
        }
        go.send(()).unwrap();
        // 连接还通着（对端没走），挤掉以前看是没走，挤掉以后看就算走了；结果定不下来
        assert_eq!(looked.recv_timeout(Duration::from_secs(5)).unwrap(), (false, true, false));
        peer.set_read_timeout(Some(Duration::from_millis(200))).unwrap();
        assert!(peer.read(&mut [0u8; 16]).is_err(), "连接没关成，对端却读到了结束");
        STOP.store(true, Ordering::SeqCst);
        // 停的第一步就再关它：处理的一方还没结束，对端已经读到连接结束
        peer.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
        assert!(matches!(peer.read(&mut [0u8; 16]), Ok(0)), "停的时候没有再关这条被挤掉、没关成的连接");
        go.send(()).unwrap();
        let stopped = stopped.recv_timeout(Duration::from_secs(10)).expect("处理的一方结束以后停的一方没回来");
        assert_eq!(stopped, stopped_with(Some((1, 0)), Some(0)));
        serving.join().unwrap();
    }

    #[test]
    fn when_pushed_out_connections_stay_new_ones_wait_unanswered_and_come_in_when_one_ends() {
        static STOP: AtomicBool = AtomicBool::new(false);
        let _one = one_at_a_time();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let (handler, is_in, go, _lines) = held_request();
        let table = Arc::new(std::sync::Mutex::new(Table::default()));
        let seen = table.clone();
        // 名额 2，被挤掉的最多留 1 条
        let (serving, said) = serving_on(listener, 2, &STOP, handler, table, long());
        let entered = || is_in.recv_timeout(Duration::from_secs(5)).expect("请求没到处理的一方");
        let (first, _second) = (asked(address), asked(address));
        entered();
        entered();
        // 第三条：挤掉最早的一条，进来了
        let _third = asked(address);
        entered();
        assert!(closed(first), "最早的一条没被挤掉");
        assert_eq!(super::table(&seen).open.len(), 3);
        // 第四条：名额满了、有没验过的可挤，可被挤掉的那条线程还在（到上限了）。先不收它：不关、不答 503，
        // 留在系统的队列里；表里还是 3 条
        let mut fourth = asked(address);
        fourth.set_read_timeout(Some(Duration::from_millis(400))).unwrap();
        let read = fourth.read(&mut [0u8; 16]).map_err(|e| e.kind());
        let waiting = [std::io::ErrorKind::WouldBlock, std::io::ErrorKind::TimedOut];
        assert!(read.is_err_and(|kind| waiting.contains(&kind)), "没收的连接被关了或者被答了：{read:?}");
        assert_eq!(super::table(&seen).open.len(), 3);
        // 放走一条（哪一条不一定）：它的线程结束、登记拿走以后，第四条进来了（没有空位就照旧挤掉最早一条没验过的）
        go.send(()).unwrap();
        entered();
        assert!(super::table(&seen).open.len() <= 3);
        for _ in 0..3 {
            go.send(()).unwrap();
        }
        STOP.store(true, Ordering::SeqCst);
        let stopped = said.recv_timeout(Duration::from_secs(10)).expect("都放走以后停的一方没回来");
        // 挤掉了一条或两条（第三条进来时一条；第四条进来时要是没有空位再挤一条）：都关成了。没有答过 503
        assert!(stopped.pushed_out == (1, 0) || stopped.pushed_out == (2, 0), "{stopped:?}");
        // 等过的只有第四条、只有那一段：正好一回
        assert_eq!(stopped.held_back, 1, "{stopped:?}");
        assert_eq!((stopped.left, stopped.turned_away, stopped.starved), (Some(0), (0, 0), 0));
        drop(fourth);
        serving.join().unwrap();
    }

    /// 收连接的一方等表的时候要停了。把它停在「撞上了表被拿着、看过还没要停、下一次还没去拿」的地方，
    /// 这时置上要停、放开表（`poison`：拿着表的线程失败着放开，表是坏的），再放它走：下一次拿表一定拿得到。
    /// 拿到以后它得再看一次要不要停。`site` 是收之前的那一处：队列里有一条连接在等，它不该再去收；
    /// 是登记的那一处：手上那条不该登记、不该到处理的一方，记成什么都没答
    fn stop_set_while_accepting_waits_for_the_table(site: Point, poison: bool, stop: &'static AtomicBool) {
        let _one = one_at_a_time();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let (called, was_called) = mpsc::channel();
        let handler: Arc<dyn Fn(Request) + Send + Sync> = Arc::new(move |_request: Request| {
            let _ = called.send(());
        });
        let (reached, has_reached) = mpsc::channel();
        let (resume, may_go) = mpsc::channel::<()>();
        let may_go = std::sync::Mutex::new(may_go);
        let accepts = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let (counted, stopped_once) = (accepts.clone(), [AtomicBool::new(false), AtomicBool::new(false)]);
        let at: super::At = Arc::new(move |point: Point| {
            let once = match point {
                Point::Accepting => {
                    counted.fetch_add(1, Ordering::SeqCst);
                    return;
                }
                Point::Accepted if site == Point::RegisterRetry => &stopped_once[0],
                point if point == site => &stopped_once[1],
                _ => return,
            };
            if !once.swap(true, Ordering::SeqCst) {
                let _ = reached.send(point);
                // 最多停 10 秒：测试没放行也不留着停住的线程
                let _ = may_go.lock().unwrap().recv_timeout(Duration::from_secs(10));
            }
        });
        let table = Arc::new(std::sync::Mutex::new(Table::default()));
        let (seen, theirs) = (table.clone(), table.clone());
        let times = Times { at: Some(at), ..short() };
        let (serving, said) = serving_on(listener, 4, stop, handler, table, times);
        let reach = |point| assert_eq!(has_reached.recv_timeout(Duration::from_secs(5)), Ok(point));
        let (took, has_taken) = mpsc::channel();
        let (release, may_release) = mpsc::channel::<()>();
        let hold = move || {
            let holder = thread::spawn(move || {
                let _held = theirs.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
                took.send(()).unwrap();
                may_release.recv_timeout(Duration::from_secs(10)).unwrap();
                if poison {
                    panic!("拿着连接表失败（测试里故意的）");
                }
            });
            has_taken.recv_timeout(Duration::from_secs(5)).unwrap();
            holder
        };
        let (mut peer, holder) = if site == Point::CheckRetry {
            let holder = hold();
            reach(Point::CheckRetry);
            // 它停在收之前：这时连上来的进了系统的队列，没人收
            (asked(address), holder)
        } else {
            let peer = asked(address);
            reach(Point::Accepted);
            let holder = hold();
            resume.send(()).unwrap();
            reach(Point::RegisterRetry);
            (peer, holder)
        };
        let accepted_before = accepts.load(Ordering::SeqCst);
        stop.store(true, Ordering::SeqCst);
        assert!(stop.load(Ordering::SeqCst));
        release.send(()).unwrap();
        assert_eq!(holder.join().is_err(), poison);
        assert_eq!(seen.is_poisoned(), poison);
        resume.send(()).unwrap();
        let stopped = said.recv_timeout(Duration::from_secs(10)).expect("停的一方没回来");
        serving.join().unwrap();
        let mut answer = String::new();
        let read = peer.read_to_string(&mut answer).map_err(|e| e.kind());
        let accepts = accepts.load(Ordering::SeqCst) - accepted_before;
        println!(
            "stop set while accepting waited for the table at {site:?} (poisoned {poison}): accept called {accepts} \
             times afterwards; {stopped:?}; the connection read {read:?}, {} bytes",
            answer.len()
        );
        // 没有再去收、没有到处理的一方、没有答复、表里没有它
        assert_eq!(accepts, 0);
        assert!(was_called.try_recv().is_err());
        assert!(answer.is_empty(), "{answer:?}");
        assert_eq!(super::table(&seen).open.len(), 0);
        let unanswered = usize::from(site == Point::RegisterRetry);
        assert_eq!(stopped, Stopped { turned_away: (0, unanswered), ..stopped_with(Some((0, 0)), Some(0)) });
    }

    #[test]
    fn a_stop_set_while_accepting_waits_for_the_table_before_taking_a_connection_takes_none() {
        static STOP: AtomicBool = AtomicBool::new(false);
        stop_set_while_accepting_waits_for_the_table(Point::CheckRetry, false, &STOP);
    }

    #[test]
    fn a_stop_set_while_accepting_waits_for_the_table_before_taking_a_connection_takes_none_when_poisoned() {
        static STOP: AtomicBool = AtomicBool::new(false);
        stop_set_while_accepting_waits_for_the_table(Point::CheckRetry, true, &STOP);
    }

    #[test]
    fn a_stop_set_while_accepting_waits_for_the_table_to_register_a_connection_does_not_register_it() {
        static STOP: AtomicBool = AtomicBool::new(false);
        stop_set_while_accepting_waits_for_the_table(Point::RegisterRetry, false, &STOP);
    }

    #[test]
    fn a_stop_set_while_accepting_waits_for_the_table_to_register_a_connection_does_not_register_it_when_poisoned() {
        static STOP: AtomicBool = AtomicBool::new(false);
        stop_set_while_accepting_waits_for_the_table(Point::RegisterRetry, true, &STOP);
    }

    #[test]
    fn the_stop_comes_through_while_accepting_waits_for_a_connection_table_held_by_another_thread() {
        // 别的线程拿着表不放，这时来了一条连接、接着要停：收连接的一方不卡在等表上，照常去收尾、到时限就回来；
        // 表一直拿不到，关了几条、还剩几条都照实说不知道，不说是空的。
        // 它当时是等在收之前还是登记之前，这里定不了（两处走的是同一个不死等的拿法）
        static STOP: AtomicBool = AtomicBool::new(false);
        let _one = one_at_a_time();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let handler: Arc<dyn Fn(Request) + Send + Sync> = Arc::new(|_request: Request| {});
        let table = Arc::new(std::sync::Mutex::new(Table::default()));
        let seen = table.clone();
        let (serving, said) = serving_on(listener, 4, &STOP, handler, table, short());
        let held = super::table(&seen);
        let mut peer = asked(address);
        // 给它走到表前面的时间（睡出来的）
        thread::sleep(Duration::from_millis(200));
        let began = Instant::now();
        STOP.store(true, Ordering::SeqCst);
        let stopped = said.recv_timeout(Duration::from_secs(10)).expect("表被拿着的时候要停，停的一方没回来");
        let took = began.elapsed();
        let mut answer = String::new();
        let read = peer.read_to_string(&mut answer).map_err(|e| e.kind());
        println!("table held while accepting: stop returned in {took:?}; {stopped:?}; the connection read {read:?}");
        assert!(took < Duration::from_secs(2), "{took:?}");
        assert_eq!((stopped.cut, stopped.left), (None, None));
        assert!(answer.is_empty(), "{answer:?}");
        drop(held);
        serving.join().unwrap();
    }

    #[test]
    fn the_stop_comes_through_while_accepting_is_paused_for_pushed_out_connections() {
        // 先不收新连接的那段时间里要停：照常看得到，照常关、等、到时限就走；没收的那条连接没有被答过
        static STOP: AtomicBool = AtomicBool::new(false);
        let _one = one_at_a_time();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let (handler, is_in, go, _lines) = held_request();
        let table = Arc::new(std::sync::Mutex::new(Table::default()));
        let (serving, said) = serving_on(listener, 2, &STOP, handler, table, short());
        let entered = || is_in.recv_timeout(Duration::from_secs(5)).expect("请求没到处理的一方");
        let (first, _second) = (asked(address), asked(address));
        entered();
        entered();
        let _third = asked(address);
        entered();
        assert!(closed(first), "最早的一条没被挤掉");
        let mut fourth = asked(address);
        fourth.set_read_timeout(Some(Duration::from_millis(400))).unwrap();
        let read = fourth.read(&mut [0u8; 16]).map_err(|e| e.kind());
        let waiting = [std::io::ErrorKind::WouldBlock, std::io::ErrorKind::TimedOut];
        assert!(read.is_err_and(|kind| waiting.contains(&kind)), "没收的连接被关了或者被答了：{read:?}");
        // 同一段先不收的时间里又来一条，也等着：记的是先不收了几回，不是等过几条
        let mut fifth = asked(address);
        fifth.set_read_timeout(Some(Duration::from_millis(200))).unwrap();
        let read = fifth.read(&mut [0u8; 16]).map_err(|e| e.kind());
        assert!(read.is_err_and(|kind| waiting.contains(&kind)), "没收的连接被关了或者被答了：{read:?}");
        let began = Instant::now();
        STOP.store(true, Ordering::SeqCst);
        let stopped = said.recv_timeout(Duration::from_secs(10)).expect("先不收的时候要停，停的一方没回来");
        let took = began.elapsed();
        serving.join().unwrap();
        // 监听的那一头这时已经放掉了：没收的那条读到什么照实记（不是 503 就行）
        // 那一头没了以后，连改它的读时限都可能不成：照实记，不成的话读还是照先前的时限
        // 改之前、改之后这条连接是什么样也记下来：看改不成是不是和连接已经被重置一起出现
        let peer_before = fourth.peer_addr().map(|_| ()).map_err(|e| e.kind());
        let set = fourth.set_read_timeout(Some(Duration::from_secs(5))).map_err(|e| e.kind());
        let pending = fourth.take_error().map(|error| error.map(|e| e.kind())).map_err(|e| e.kind());
        let mut answer = String::new();
        let reading = Instant::now();
        let read = fourth.read_to_string(&mut answer).map_err(|e| e.kind());
        let read_took = reading.elapsed();
        println!("paused accepting: stop returned in {took:?}; {stopped:?}");
        println!(
            "paused accepting: the waiting connection: peer address before {peer_before:?}, setting its read time \
             to 5s {set:?}, pending error after {pending:?}, then read {read:?} in {read_took:?}"
        );
        assert!(took < Duration::from_secs(2), "{took:?}");
        // 时限改不成的话读照先前的 400 毫秒：不会一直等
        assert!(read_took < Duration::from_secs(1) || set.is_ok(), "{read_took:?}");
        assert!(read_took < Duration::from_secs(6), "{read_took:?}");
        assert!(stopped.held_back == 1 && stopped.turned_away == (0, 0), "{stopped:?}");
        drop(fifth);
        // 处理的一方都还停着：照实说还有三条没结束
        assert_eq!(stopped.left, Some(3));
        assert!(answer.is_empty(), "{answer:?}");
        for _ in 0..3 {
            let _ = go.send(());
        }
    }

    #[test]
    fn once_the_rest_are_verified_a_connection_that_was_waiting_is_taken_and_answered_503() {
        // 先不收的那段时间里，剩下没验过的都验过了：没有可挤的了，照合同把等着的那条收下来、答 503
        static STOP: AtomicBool = AtomicBool::new(false);
        let _one = one_at_a_time();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let (arrived, has_arrived) = mpsc::channel();
        let (verify, may_verify) = mpsc::channel::<()>();
        let may_verify = std::sync::Mutex::new(may_verify);
        let (said, verified) = mpsc::channel();
        let (end, may_end) = mpsc::channel::<()>();
        let may_end = std::sync::Mutex::new(may_end);
        let handler: Arc<dyn Fn(Request) + Send + Sync> = Arc::new(move |request: Request| {
            arrived.send(()).unwrap();
            may_verify.lock().unwrap().recv_timeout(Duration::from_secs(10)).unwrap();
            said.send(request.verified()).unwrap();
            let _ = may_end.lock().unwrap().recv_timeout(Duration::from_secs(10));
        });
        let table = Arc::new(std::sync::Mutex::new(Table::default()));
        let seen = table.clone();
        let (serving, stopped) = serving_on(listener, 2, &STOP, handler, table, long());
        let entered = || has_arrived.recv_timeout(Duration::from_secs(5)).expect("请求没到处理的一方");
        let (first, _second) = (asked(address), asked(address));
        entered();
        entered();
        let _third = asked(address);
        entered();
        assert!(closed(first), "最早的一条没被挤掉");
        let mut fourth = asked(address);
        fourth.set_read_timeout(Some(Duration::from_millis(400))).unwrap();
        let read = fourth.read(&mut [0u8; 16]).map_err(|e| e.kind());
        let waiting = [std::io::ErrorKind::WouldBlock, std::io::ErrorKind::TimedOut];
        assert!(read.is_err_and(|kind| waiting.contains(&kind)), "没收的连接被关了或者被答了：{read:?}");
        // 三条都去验：被挤掉的那条验不成，另两条验成了
        for _ in 0..3 {
            verify.send(()).unwrap();
        }
        let wait = Duration::from_secs(5);
        let mut all = [0; 3].map(|_| verified.recv_timeout(wait).unwrap());
        all.sort();
        assert_eq!(all, [false, true, true]);
        fourth.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
        let mut answer = String::new();
        let read = fourth.read_to_string(&mut answer).map_err(|e| e.kind());
        assert!(read.is_ok() && whole_503(&answer), "{read:?} {answer:?}");
        assert_eq!(super::table(&seen).open.len(), 3);
        for _ in 0..3 {
            end.send(()).unwrap();
        }
        STOP.store(true, Ordering::SeqCst);
        let stopped = stopped.recv_timeout(Duration::from_secs(10)).expect("都放走以后停的一方没回来");
        assert!(stopped.held_back >= 1, "{stopped:?}");
        assert_eq!((stopped.left, stopped.turned_away, stopped.pushed_out), (Some(0), (1, 0), (1, 0)));
        serving.join().unwrap();
    }

    /// 读到连接结束的一份答复是不是完整的 503：状态行、写明的长度和正文对得上
    fn whole_503(answer: &str) -> bool {
        let Some((head, body)) = answer.split_once("\r\n\r\n") else { return false };
        let length = head.lines().find_map(|line| line.strip_prefix("Content-Length: "));
        head.starts_with("HTTP/1.1 503 Service Unavailable\r\n")
            && length == Some(body.len().to_string().as_str())
            && body == r#"{"error":{"message":"too many connections"}}"#
    }

    /// 处理的一方验过了就停在那里（进来时说验成没有），放行了才答
    #[allow(clippy::type_complexity)]
    fn verified_and_held() -> (Arc<dyn Fn(Request) + Send + Sync>, mpsc::Receiver<bool>, mpsc::Sender<()>) {
        let (entered, is_in) = mpsc::channel();
        let (go, may_end) = mpsc::channel::<()>();
        let may_end = std::sync::Mutex::new(may_end);
        let handler: Arc<dyn Fn(Request) + Send + Sync> = Arc::new(move |request: Request| {
            let _ = entered.send(request.verified());
            let _ = may_end.lock().unwrap().recv_timeout(Duration::from_secs(20));
            request.respond(200, &json!({"ok": true}), &[]);
        });
        (handler, is_in, go)
    }

    #[test]
    fn a_connection_turned_away_after_its_request_arrived_reads_the_whole_503() {
        // 都验过了、名额满了：新来的答 503。它的请求在被拒以前已经发完（测试拿着表，收连接的一方停在表前面，
        // 这时请求发过去了）：它读到的是完整的 503、连接正常结束，不是重置
        static STOP: AtomicBool = AtomicBool::new(false);
        let _one = one_at_a_time();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let (handler, is_in, go) = verified_and_held();
        let table = Arc::new(std::sync::Mutex::new(Table::default()));
        let seen = table.clone();
        let (serving, said) = serving_on(listener, 2, &STOP, handler, table, long());
        let _both = (asked(address), asked(address));
        for _ in 0..2 {
            assert!(is_in.recv_timeout(Duration::from_secs(5)).unwrap());
        }
        let held = super::table(&seen);
        let mut refused = asked(address);
        // 给系统把请求送到那一头的时间（本机回环上写完就到了；睡出来的，不是保证）
        thread::sleep(Duration::from_millis(100));
        drop(held);
        let mut answer = String::new();
        let read = refused.read_to_string(&mut answer).map_err(|e| e.kind());
        println!("turned away, request already there: read {read:?}");
        assert!(read.is_ok() && whole_503(&answer), "{read:?} {answer:?}");
        // 另一条什么都不发，先把 503 读完再发请求：503 是完整的；之后的写和读是什么结果照实记，只是不该停住
        let mut late = watcher(address);
        let mut answer = String::new();
        let read = late.read_to_string(&mut answer).map_err(|e| e.kind());
        assert!(read.is_ok() && whole_503(&answer), "{read:?} {answer:?}");
        let wrote = late.write_all(b"GET /x HTTP/1.1\r\nHost: x\r\n\r\n").map_err(|e| e.kind());
        let then = late.read(&mut [0u8; 16]).map_err(|e| e.kind());
        println!("turned away, request sent after the 503 was read: write {wrote:?}, then read {then:?}");
        assert_eq!(super::table(&seen).open.len(), 2);
        for _ in 0..2 {
            go.send(()).unwrap();
        }
        STOP.store(true, Ordering::SeqCst);
        let stopped = said.recv_timeout(Duration::from_secs(10)).expect("都放走以后停的一方没回来");
        // 两条都记在「发了 503」里：那是引擎写成了，对端读没读到是上面读出来的
        assert_eq!(
            (stopped.left, stopped.turned_away, stopped.pushed_out, stopped.held_back),
            (Some(0), (2, 0), (0, 0), 0)
        );
        serving.join().unwrap();
    }

    #[test]
    fn turned_away_connections_that_keep_sending_or_send_a_lot_do_not_hold_the_accepting() {
        // 被拒的连接一直在发、或者先发了很多（比引擎读掉的那一点多）：它读到的是 503 还是重置不一定，照实记下来；
        // 收连接的一方不被它拖住：这期间另一条连接照常很快拿到完整的 503
        static STOP: AtomicBool = AtomicBool::new(false);
        let _one = one_at_a_time();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let (handler, is_in, go) = verified_and_held();
        let table = Arc::new(std::sync::Mutex::new(Table::default()));
        let seen = table.clone();
        let (serving, said) = serving_on(listener, 2, &STOP, handler, table, long());
        let _both = (asked(address), asked(address));
        for _ in 0..2 {
            assert!(is_in.recv_timeout(Duration::from_secs(5)).unwrap());
        }
        // 一直发：一个线程不停地写，写不进去为止（最多 3 秒）
        let mut sending = TcpStream::connect(address).unwrap();
        sending.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
        sending.set_write_timeout(Some(Duration::from_secs(1))).unwrap();
        let mut writing = sending.try_clone().unwrap();
        let writer = thread::spawn(move || {
            let (began, mut wrote) = (Instant::now(), 0usize);
            while began.elapsed() < Duration::from_secs(3) {
                match writing.write(&[b'x'; 1024]) {
                    Ok(count) => wrote += count,
                    Err(e) => return (wrote, Some(e.kind())),
                }
            }
            (wrote, None)
        });
        let began = Instant::now();
        let mut other = watcher(address);
        let mut answer = String::new();
        let read = other.read_to_string(&mut answer).map_err(|e| e.kind());
        let took = began.elapsed();
        assert!(read.is_ok() && whole_503(&answer), "{read:?} {answer:?}");
        assert!(took < Duration::from_secs(2), "有一条连接一直在发的时候，另一条等了 {took:?}");
        let (wrote, ended) = writer.join().unwrap();
        let mut answer = String::new();
        let read = sending.read_to_string(&mut answer).map_err(|e| e.kind());
        println!(
            "turned away while it kept sending: wrote {wrote} bytes, writing ended {ended:?}, read {read:?}, \
             whole 503 {}; the other one had its 503 in {took:?}",
            whole_503(&answer)
        );
        // 先发 200 KiB 再读
        let mut big = TcpStream::connect(address).unwrap();
        big.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
        big.set_write_timeout(Some(Duration::from_secs(2))).unwrap();
        let wrote = big.write_all(&vec![b'x'; 200 << 10]).map_err(|e| e.kind());
        let mut answer = String::new();
        let read = big.read_to_string(&mut answer).map_err(|e| e.kind());
        println!("turned away after sending 200 KiB: write {wrote:?}, read {read:?}, whole 503 {}", whole_503(&answer));
        assert_eq!(super::table(&seen).open.len(), 2);
        for _ in 0..2 {
            go.send(()).unwrap();
        }
        let began = Instant::now();
        STOP.store(true, Ordering::SeqCst);
        let stopped = said.recv_timeout(Duration::from_secs(10)).expect("都放走以后停的一方没回来");
        println!("turned away three: stop returned in {:?}; {stopped:?}", began.elapsed());
        assert_eq!(stopped.turned_away.0 + stopped.turned_away.1, 3, "{stopped:?}");
        assert_eq!((stopped.left, stopped.pushed_out, stopped.held_back), (Some(0), (0, 0), 0));
        serving.join().unwrap();
    }

    #[test]
    fn a_connection_pushed_out_before_it_was_verified_is_not_verified_and_goes_no_further() {
        // 请求头读进来了、还没验的时候被挤掉（收连接的一方自己挤的，不是测试改的表）：验的那一步说不成，
        // 处理的一方就此放掉，不往下读。后来的那条照常验成
        static STOP: AtomicBool = AtomicBool::new(false);
        let _one = one_at_a_time();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let (arrived, has_arrived) = mpsc::channel();
        let (go, may_verify) = mpsc::channel::<()>();
        let may_verify = std::sync::Mutex::new(may_verify);
        let (said, verified) = mpsc::channel();
        let handler: Arc<dyn Fn(Request) + Send + Sync> = Arc::new(move |request: Request| {
            arrived.send(()).unwrap();
            may_verify.lock().unwrap().recv_timeout(Duration::from_secs(10)).unwrap();
            said.send((request.gone(), request.verified())).unwrap();
        });
        let table = Arc::new(std::sync::Mutex::new(Table::default()));
        let seen = table.clone();
        let (serving, stopped) = serving_on(listener, 1, &STOP, handler, table, long());
        let first = asked(address);
        has_arrived.recv_timeout(Duration::from_secs(5)).unwrap();
        let _second = asked(address);
        has_arrived.recv_timeout(Duration::from_secs(5)).unwrap();
        assert!(closed(first), "最早的一条没被挤掉");
        go.send(()).unwrap();
        go.send(()).unwrap();
        let wait = Duration::from_secs(5);
        let mut both = [verified.recv_timeout(wait).unwrap(), verified.recv_timeout(wait).unwrap()];
        both.sort();
        // （对端走了没有，验成没有）：后来的那条没走、验成了；被挤掉的算走了、验不成。
        // 被挤掉的那条连接也真被关了，所以「算走了」分不出是看的记号还是看的连接
        assert_eq!(both, [(false, true), (true, false)]);
        registered(&seen, 0);
        STOP.store(true, Ordering::SeqCst);
        let stopped = stopped.recv_timeout(Duration::from_secs(10)).unwrap();
        assert_eq!((stopped.left, stopped.pushed_out, stopped.turned_away), (Some(0), (1, 0), (0, 0)));
        serving.join().unwrap();
    }

    #[test]
    fn a_request_looks_whether_it_was_pushed_out_without_waiting_for_the_connection_table() {
        // 表被别的线程拿着不放的时候，请求照样看得成对端走了没有、自己被挤掉没有：不等表
        static STOP: AtomicBool = AtomicBool::new(false);
        let _one = one_at_a_time();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let (arrived, has_arrived) = mpsc::channel();
        let (go, may_look) = mpsc::channel::<()>();
        let may_look = std::sync::Mutex::new(may_look);
        let (said, looked) = mpsc::channel();
        let handler: Arc<dyn Fn(Request) + Send + Sync> = Arc::new(move |request: Request| {
            arrived.send(()).unwrap();
            for _ in 0..2 {
                may_look.lock().unwrap().recv_timeout(Duration::from_secs(10)).unwrap();
                said.send(request.gone()).unwrap();
            }
            drop(request);
        });
        let table = Arc::new(std::sync::Mutex::new(Table::default()));
        let seen = table.clone();
        let (serving, stopped) = serving_on(listener, 4, &STOP, handler, table, short());
        let _peer = asked(address);
        has_arrived.recv_timeout(Duration::from_secs(5)).unwrap();
        // 测试自己拿着表。拿着的时候让它看两次：都回来了（没等表），一次是没被挤掉，置上以后一次是被挤掉了
        let mut held = super::table(&seen);
        go.send(()).unwrap();
        assert!(!looked.recv_timeout(Duration::from_secs(5)).expect("表被拿着的时候，请求看不成对端"));
        held.open[0].pushed_out = true;
        held.open[0].told.store(true, Ordering::SeqCst);
        go.send(()).unwrap();
        assert!(looked.recv_timeout(Duration::from_secs(5)).expect("表被拿着的时候，请求看不成自己被挤掉没有"));
        drop(held);
        STOP.store(true, Ordering::SeqCst);
        assert_eq!(stopped.recv_timeout(Duration::from_secs(10)).unwrap().left, Some(0));
        serving.join().unwrap();
    }

    #[test]
    fn a_handler_that_panics_still_gives_its_place_in_the_table_back() {
        static STOP: AtomicBool = AtomicBool::new(false);
        let _one = one_at_a_time();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let handler: Arc<dyn Fn(Request) + Send + Sync> =
            Arc::new(|_request: Request| panic!("处理的一方自己失败（测试里故意的）"));
        let table = Arc::new(std::sync::Mutex::new(Table::default()));
        let seen = table.clone();
        let (serving, said) = serving_on(listener, 4, &STOP, handler, table, short());
        let peer = asked(address);
        assert!(closed(peer), "处理的一方失败以后连接没关");
        registered(&seen, 0);
        STOP.store(true, Ordering::SeqCst);
        assert_eq!(said.recv_timeout(Duration::from_secs(10)).unwrap(), stopped_with(Some((0, 0)), Some(0)));
        serving.join().unwrap();
    }

    /// 测试里用的短时限
    fn short() -> Times {
        Times {
            closing: Duration::from_millis(100),
            settled: Duration::from_millis(300),
            ending: Duration::from_millis(100),
            at: None,
        }
    }

    /// 等到表里登记着 `count` 条连接（收连接的线程登记是在它那一头做的，这里看得到才往下走）
    fn registered(table: &std::sync::Mutex<Table>, count: usize) {
        let began = Instant::now();
        while super::table(table).open.len() != count {
            assert!(began.elapsed() < Duration::from_secs(10), "表里一直不是 {count} 条连接");
            thread::sleep(Duration::from_millis(1));
        }
    }

    /// 处理的一方进来以后停在那里，放行了才结束；结束前往 `lines` 里记一行（当它的结束行）
    #[allow(clippy::type_complexity)]
    fn held_request() -> (
        Arc<dyn Fn(Request) + Send + Sync>,
        mpsc::Receiver<()>,
        mpsc::Sender<()>,
        Arc<std::sync::Mutex<Vec<&'static str>>>,
    ) {
        let (entered, is_in) = mpsc::channel();
        let (go, may_end) = mpsc::channel::<()>();
        let may_end = std::sync::Mutex::new(may_end);
        let lines = Arc::new(std::sync::Mutex::new(Vec::new()));
        let theirs = lines.clone();
        let handler: Arc<dyn Fn(Request) + Send + Sync> = Arc::new(move |request: Request| {
            let _ = entered.send(());
            let _ = may_end.lock().unwrap().recv_timeout(Duration::from_secs(30));
            theirs.lock().unwrap().push("ended");
            drop(request);
        });
        (handler, is_in, go, lines)
    }

    #[test]
    fn the_stop_waits_for_a_request_in_hand_and_returns_only_after_it_has_ended() {
        static STOP: AtomicBool = AtomicBool::new(false);
        let _one = one_at_a_time();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let (handler, is_in, go, lines) = held_request();
        let table = Arc::new(std::sync::Mutex::new(Table::default()));
        let times = long();
        let (serving, said) = serving_on(listener, 4, &STOP, handler, table, times);
        let peer = asked(address);
        is_in.recv_timeout(Duration::from_secs(5)).expect("请求没到处理的一方");
        STOP.store(true, Ordering::SeqCst);
        // 它的答复没定：连接被关了。它还没结束：停的一方等着（看 300 毫秒没回来只是看了这么久；
        // 要断言的先后是下面的：放行以后才回来，回来时它的结束行已经记了）
        assert!(closed(peer), "停了以后这条连接没被关");
        assert!(said.recv_timeout(Duration::from_millis(300)).is_err(), "请求还没结束，停的一方就回来了");
        assert!(lines.lock().unwrap().is_empty());
        go.send(()).unwrap();
        let stopped = said.recv_timeout(Duration::from_secs(10)).expect("请求结束以后停的一方没回来");
        assert_eq!(*lines.lock().unwrap(), ["ended"]);
        assert_eq!(stopped, stopped_with(Some((1, 0)), Some(0)));
        assert_eq!(stopped.lines(), ["stop: 1 connections had no answer settled: 1 closed, 0 could not be closed"]);
        serving.join().unwrap();
    }

    #[test]
    fn a_request_that_does_not_end_holds_the_stop_only_for_the_set_times_and_is_said_to_be_left() {
        static STOP: AtomicBool = AtomicBool::new(false);
        let _one = one_at_a_time();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let (handler, is_in, go, lines) = held_request();
        let table = Arc::new(std::sync::Mutex::new(Table::default()));
        let (serving, said) = serving_on(listener, 4, &STOP, handler, table, short());
        let _peer = asked(address);
        is_in.recv_timeout(Duration::from_secs(5)).expect("请求没到处理的一方");
        STOP.store(true, Ordering::SeqCst);
        let began = Instant::now();
        let stopped = said.recv_timeout(Duration::from_secs(10)).expect("停的一方一直没回来");
        let took = began.elapsed();
        println!("left request: stop returned in {took:?}");
        // 等了「收尾」和「关掉以后」两段（300 + 100 毫秒）才回来，没有一直等；回来说还有一条没结束，它的结束行没有记
        assert!(took >= Duration::from_millis(400) && took < Duration::from_secs(5), "{took:?}");
        assert_eq!(stopped, stopped_with(Some((1, 0)), Some(1)));
        assert_eq!(stopped.lines().len(), 2, "{:?}", stopped.lines());
        assert!(stopped.lines()[1].contains("1 connections still busy"), "{:?}", stopped.lines());
        assert!(lines.lock().unwrap().is_empty());
        go.send(()).unwrap();
        serving.join().unwrap();
    }

    #[test]
    fn a_connection_table_held_by_another_thread_past_every_deadline_does_not_hold_the_stop() {
        static STOP: AtomicBool = AtomicBool::new(false);
        let _one = one_at_a_time();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let (handler, is_in, go, _lines) = held_request();
        let table = Arc::new(std::sync::Mutex::new(Table::default()));
        let held = table.clone();
        let (serving, said) = serving_on(listener, 4, &STOP, handler, table, short());
        let peer = asked(address);
        is_in.recv_timeout(Duration::from_secs(5)).expect("请求没到处理的一方");
        // 测试自己拿着连接表不放，一直拿到停的一方回来以后
        let guard = held.lock().unwrap();
        STOP.store(true, Ordering::SeqCst);
        let began = Instant::now();
        let stopped = said.recv_timeout(Duration::from_secs(10)).expect("表被拿着的时候停的一方一直没回来");
        let took = began.elapsed();
        println!("table held: stop returned in {took:?}");
        // 四段时限各等满（100 + 300 + 100 + 100 毫秒）就回来；关没关成、结束没结束都说不知道，不说成清空了
        assert!(took >= Duration::from_millis(600) && took < Duration::from_secs(5), "{took:?}");
        assert_eq!(stopped, stopped_with(None, None));
        assert_eq!(stopped.lines().len(), 2, "{:?}", stopped.lines());
        // 连接确实没被关：表没拿到，关不了
        peer.set_read_timeout(Some(Duration::from_millis(200))).unwrap();
        let mut peer = peer;
        assert!(peer.read(&mut [0u8; 16]).is_err(), "表被拿着，连接却被关了");
        drop(guard);
        go.send(()).unwrap();
        serving.join().unwrap();
    }

    #[test]
    fn a_poisoned_connection_table_still_settles_answers_and_stops() {
        static STOP: AtomicBool = AtomicBool::new(false);
        let _one = one_at_a_time();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let table = Arc::new(std::sync::Mutex::new(Table::default()));
        let breaking = table.clone();
        let broke = thread::spawn(move || {
            let _held = breaking.lock().unwrap();
            panic!("拿着连接表失败（测试里故意的）");
        });
        assert!(broke.join().is_err());
        assert!(table.is_poisoned());
        let handler: Arc<dyn Fn(Request) + Send + Sync> = Arc::new(|request: Request| {
            request.respond(200, &json!({"ok": true}), &[]);
        });
        let (theirs, seen) = (table.clone(), table.clone());
        let serving = thread::spawn(move || serve_on(listener, 4, &STOP, handler, theirs, short()));
        // 表坏了：登记、定结果、答复、拿走自己那一项都照常
        let mut peer = asked(address);
        let mut answer = String::new();
        peer.read_to_string(&mut answer).unwrap();
        assert!(answer.starts_with("HTTP/1.1 200") && answer.ends_with("{\"ok\":true}"), "{answer}");
        registered(&seen, 0);
        // 停：一条什么都没发的连接被关掉，它的线程读到结束就回来，表空了
        let other = watcher(address);
        registered(&seen, 1);
        STOP.store(true, Ordering::SeqCst);
        assert!(closed(other), "停了以后别的连接没被关");
        assert_eq!(serving.join().unwrap().unwrap(), stopped_with(Some((1, 0)), Some(0)));
    }

    #[test]
    fn a_connection_whose_thread_has_not_read_anything_yet_is_closed_and_waited_for() {
        static STOP: AtomicBool = AtomicBool::new(false);
        let _one = one_at_a_time();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let handler: Arc<dyn Fn(Request) + Send + Sync> =
            Arc::new(|_request: Request| panic!("没有请求，不该到处理的一方"));
        let table = Arc::new(std::sync::Mutex::new(Table::default()));
        let seen = table.clone();
        let serving = thread::spawn(move || serve_on(listener, 4, &STOP, handler, table, short()));
        let (first, second) = (watcher(address), watcher(address));
        registered(&seen, 2);
        STOP.store(true, Ordering::SeqCst);
        let stopped = serving.join().unwrap().unwrap();
        assert_eq!(stopped, stopped_with(Some((2, 0)), Some(0)));
        // 关成了：两头都读到连接结束
        assert!(closed(first) && closed(second));
        // 没有连接时：一行都不记
        assert!(stopped_with(Some((0, 0)), Some(0)).lines().is_empty());
        // 没关成的、没接进来的、没收成的都各有一行，不混在一起
        let (pushed_out, turned_away) = ((6, 1), (3, 1));
        let all = Stopped { cut: Some((2, 1)), left: Some(0), pushed_out, turned_away, held_back: 2, starved: 5 };
        let told = all.lines();
        assert_eq!(told.len(), 5, "{told:?}");
        assert!(told[0].contains("3 connections had no answer settled: 2 closed, 1 could not be closed"), "{told:?}");
        assert!(told[1].contains("7 connections were pushed out while running: 6 closed, 1 could not"), "{told:?}");
        assert!(
            told[2].contains("4 connections were turned away while running: the 503 was written out whole for 3, not or only in part for 1"),
            "{told:?}"
        );
        assert!(told[3].contains("paused 2 times") && told[4].contains("failed 5 times"), "{told:?}");
    }

    /// 连上去、发一条请求头。
    fn asked(address: std::net::SocketAddr) -> TcpStream {
        let mut peer = TcpStream::connect(address).unwrap();
        peer.write_all(b"GET /x HTTP/1.1\r\nHost: x\r\n\r\n").unwrap();
        peer.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
        peer
    }

    /// 连上去、什么都不发：停机关连接的那一步做过了，它这里读到连接结束。
    fn watcher(address: std::net::SocketAddr) -> TcpStream {
        let peer = TcpStream::connect(address).unwrap();
        peer.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
        peer
    }

    fn closed(mut peer: TcpStream) -> bool {
        matches!(peer.read(&mut [0u8; 16]), Ok(0))
    }

    fn settled_before_the_stop(stream: bool, stop: &'static AtomicBool) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let (settled, was_settled) = mpsc::channel();
        let (go, may_write) = mpsc::channel::<()>();
        let may_write = std::sync::Mutex::new(may_write);
        let handler: Arc<dyn Fn(Request) + Send + Sync> = Arc::new(move |request: Request| {
            if stream {
                let mut out = request.into_stream();
                settled.send(out.settle()).unwrap();
                may_write.lock().unwrap().recv_timeout(Duration::from_secs(10)).unwrap();
                let _ = out.write_all(b"HTTP/1.1 200 OK\r\nConnection: close\r\n\r\nlast chunks");
            } else {
                settled.send(request.settle()).unwrap();
                may_write.lock().unwrap().recv_timeout(Duration::from_secs(10)).unwrap();
                request.respond(200, &json!({"ok": true}), &[]);
            }
        });
        let serving = thread::spawn(move || serve(listener, 4, stop, handler));
        let other = watcher(address);
        let mut peer = asked(address);
        assert!(was_settled.recv_timeout(Duration::from_secs(5)).unwrap(), "还没停，结果应该定得下来");
        stop.store(true, Ordering::SeqCst);
        // 关连接的那一步做过了（另一条连接被关了），这时才让它写：定了结果的这一条没被关，答复完整送到
        assert!(closed(other), "停了以后别的连接没被关");
        go.send(()).unwrap();
        let mut answer = String::new();
        peer.read_to_string(&mut answer).unwrap();
        assert!(answer.starts_with("HTTP/1.1 200"), "{answer}");
        assert!(answer.ends_with(if stream { "last chunks" } else { "{\"ok\":true}" }), "{answer}");
        // 它写完、放手以后停才回来，不等满时限
        let began = Instant::now();
        serving.join().unwrap().unwrap();
        assert!(began.elapsed() < SETTLED_TIME, "{:?}", began.elapsed());
    }

    #[test]
    fn an_answer_settled_before_the_stop_is_not_cut_and_the_stop_waits_for_it() {
        static STOP: AtomicBool = AtomicBool::new(false);
        let _one = one_at_a_time();
        settled_before_the_stop(false, &STOP);
    }

    #[test]
    fn the_last_chunks_of_a_stream_settled_before_the_stop_are_not_cut() {
        static STOP: AtomicBool = AtomicBool::new(false);
        let _one = one_at_a_time();
        settled_before_the_stop(true, &STOP);
    }

    #[test]
    fn settling_after_the_stop_has_closed_the_connections_says_the_answer_cannot_be_sent() {
        // 末一次看「要不要停」以后、定结果以前，停机把连接关了：定结果这一步说送不出去（按取消算），不会记成做完
        static STOP: AtomicBool = AtomicBool::new(false);
        let _one = one_at_a_time();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let (arrived, has_arrived) = mpsc::channel();
        let (go, may_settle) = mpsc::channel::<()>();
        let may_settle = std::sync::Mutex::new(may_settle);
        let (said, settled) = mpsc::channel();
        let handler: Arc<dyn Fn(Request) + Send + Sync> = Arc::new(move |request: Request| {
            arrived.send(()).unwrap();
            may_settle.lock().unwrap().recv_timeout(Duration::from_secs(10)).unwrap();
            said.send(request.settle()).unwrap();
        });
        let serving = thread::spawn(move || serve(listener, 4, &STOP, handler));
        let peer = asked(address);
        has_arrived.recv_timeout(Duration::from_secs(5)).unwrap();
        STOP.store(true, Ordering::SeqCst);
        assert!(closed(peer), "停了以后这条连接没被关");
        go.send(()).unwrap();
        assert!(!settled.recv_timeout(Duration::from_secs(5)).unwrap(), "连接已经关了，结果不该定成做完");
        serving.join().unwrap().unwrap();
    }

    #[test]
    fn a_settled_answer_whose_peer_has_gone_says_it_was_not_written() {
        // 定了结果以后对端自己走了：写的返回值说没写出去。这一种定结果管不着，记的仍是做完
        static STOP: AtomicBool = AtomicBool::new(false);
        let _one = one_at_a_time();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let (arrived, has_arrived) = mpsc::channel();
        let (go, may_write) = mpsc::channel::<()>();
        let may_write = std::sync::Mutex::new(may_write);
        let (said, outcome) = mpsc::channel();
        let handler: Arc<dyn Fn(Request) + Send + Sync> = Arc::new(move |request: Request| {
            let settled = request.settle();
            arrived.send(()).unwrap();
            may_write.lock().unwrap().recv_timeout(Duration::from_secs(10)).unwrap();
            // 大到一次写不完：对端已经关了，写到一半就失败
            let wrote = request.respond(200, &json!({"text": "x".repeat(32 << 20)}), &[]);
            said.send((settled, wrote)).unwrap();
        });
        let serving = thread::spawn(move || serve(listener, 4, &STOP, handler));
        let peer = asked(address);
        has_arrived.recv_timeout(Duration::from_secs(5)).unwrap();
        drop(peer);
        go.send(()).unwrap();
        assert_eq!(outcome.recv_timeout(Duration::from_secs(10)).unwrap(), (true, false));
        STOP.store(true, Ordering::SeqCst);
        serving.join().unwrap().unwrap();
    }

    #[test]
    fn a_settled_answer_stuck_on_a_peer_that_does_not_read_holds_the_stop_only_for_the_settled_time() {
        // 定了结果、对端一个字节都不收：停下时先等它，到时限照样关掉，写的一方回得来，停也回得来，不等满写的时限
        static STOP: AtomicBool = AtomicBool::new(false);
        let _one = one_at_a_time();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let (said, outcome) = mpsc::channel();
        let handler: Arc<dyn Fn(Request) + Send + Sync> = Arc::new(move |request: Request| {
            let settled = request.settle();
            let began = Instant::now();
            let wrote = request.respond(200, &json!({"text": "x".repeat(32 << 20)}), &[]);
            said.send((settled, wrote, began.elapsed())).unwrap();
        });
        let serving = thread::spawn(move || serve(listener, 4, &STOP, handler));
        let peer = asked(address);
        // 2 秒以内写的一方回不来，才算停在写上了
        assert!(outcome.recv_timeout(Duration::from_secs(2)).is_err(), "写的一方没有停在写上");
        let began = Instant::now();
        STOP.store(true, Ordering::SeqCst);
        serving.join().unwrap().unwrap();
        let waited = began.elapsed();
        assert!(waited >= SETTLED_TIME && waited < SETTLED_TIME + Duration::from_secs(3), "{waited:?}");
        let (settled, wrote, took) = outcome.recv_timeout(Duration::from_secs(5)).expect("关了以后写的一方没回来");
        assert!(settled && !wrote && took < WRITE_TIME, "{settled} {wrote} {took:?}");
        drop(peer);
    }

    #[test]
    fn many_requests_settling_while_the_stop_closes_are_each_either_sent_in_full_or_told_they_cannot_be() {
        // 压力测试，时刻是睡出来的，不保证谁先谁后（两种先后各有一条握手的测试）。十六条请求在停的前后各自定结果：
        // 定得下来的都完整送到，定不下来的连接都被关了；没有定下来却被关掉的
        static STOP: AtomicBool = AtomicBool::new(false);
        let _one = one_at_a_time();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let (said, outcome) = mpsc::channel();
        let said = std::sync::Mutex::new(said);
        let handler: Arc<dyn Fn(Request) + Send + Sync> = Arc::new(move |request: Request| {
            let name: u64 = request.path.trim_start_matches('/').parse().unwrap_or(0);
            thread::sleep(Duration::from_millis(100 + name * 5));
            let settled = request.settle();
            said.lock().unwrap().send((name, settled)).unwrap();
            if settled {
                request.respond(200, &json!({"ok": true}), &[]);
            }
        });
        let serving = thread::spawn(move || serve(listener, 64, &STOP, handler));
        let peers: Vec<_> = (0..16u64)
            .map(|name| {
                thread::spawn(move || {
                    let mut peer = TcpStream::connect(address).unwrap();
                    peer.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
                    peer.write_all(format!("GET /{name} HTTP/1.1\r\nHost: x\r\n\r\n").as_bytes()).unwrap();
                    let mut answer = String::new();
                    let _ = peer.read_to_string(&mut answer);
                    (name, answer.starts_with("HTTP/1.1 200") && answer.ends_with("{\"ok\":true}"))
                })
            })
            .collect();
        thread::sleep(Duration::from_millis(140));
        STOP.store(true, Ordering::SeqCst);
        let began = Instant::now();
        serving.join().unwrap().unwrap();
        assert!(began.elapsed() < SETTLED_TIME, "{:?}", began.elapsed());
        let mut got: Vec<(u64, bool)> = peers.into_iter().map(|peer| peer.join().unwrap()).collect();
        let mut told: Vec<(u64, bool)> =
            (0..16).map(|_| outcome.recv_timeout(Duration::from_secs(5)).unwrap()).collect();
        got.sort();
        told.sort();
        assert_eq!(got, told, "定下来的和完整送到的不是同一批");
    }

    #[test]
    fn a_connection_pushed_out_by_too_many_others_cannot_settle() {
        // 连接到了上限、还没验过密钥的最早一条被挤掉（连接关了，登记留到它的线程结束）。它的请求随后来定结果：定不下来，按取消算
        static STOP: AtomicBool = AtomicBool::new(false);
        let _one = one_at_a_time();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let (arrived, has_arrived) = mpsc::channel();
        let (go, may_settle) = mpsc::channel::<()>();
        let may_settle = std::sync::Mutex::new(may_settle);
        let (said, outcome) = mpsc::channel();
        let handler: Arc<dyn Fn(Request) + Send + Sync> = Arc::new(move |request: Request| {
            arrived.send(()).unwrap();
            may_settle.lock().unwrap().recv_timeout(Duration::from_secs(10)).unwrap();
            let settled = request.settle();
            said.send((settled, request.respond(200, &json!({"ok": true}), &[]))).unwrap();
        });
        let serving = thread::spawn(move || serve(listener, 1, &STOP, handler));
        let first = asked(address);
        has_arrived.recv_timeout(Duration::from_secs(5)).unwrap();
        // 第二条连接进来，把第一条挤掉：第一条的对端读到连接结束，这才让它的请求去定结果
        let second = watcher(address);
        assert!(closed(first), "第一条连接没被挤掉");
        go.send(()).unwrap();
        assert_eq!(outcome.recv_timeout(Duration::from_secs(5)).unwrap(), (false, false));
        STOP.store(true, Ordering::SeqCst);
        serving.join().unwrap().unwrap();
        assert!(closed(second));
    }

    #[test]
    fn an_answer_being_written_when_the_stop_comes_is_not_cut_half_way() {
        // respond 自己先定结果：停机的关连接做过以后才放行它写，答复要么整份送到，要么一个字节都没有
        static STOP: AtomicBool = AtomicBool::new(false);
        let _one = one_at_a_time();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let (arrived, has_arrived) = mpsc::channel();
        let (go, may_answer) = mpsc::channel::<()>();
        let may_answer = std::sync::Mutex::new(may_answer);
        let (said, outcome) = mpsc::channel();
        let handler: Arc<dyn Fn(Request) + Send + Sync> = Arc::new(move |request: Request| {
            arrived.send(()).unwrap();
            may_answer.lock().unwrap().recv_timeout(Duration::from_secs(10)).unwrap();
            said.send(request.respond(200, &json!({"ok": true}), &[])).unwrap();
        });
        let serving = thread::spawn(move || serve(listener, 4, &STOP, handler));
        let mut peer = asked(address);
        has_arrived.recv_timeout(Duration::from_secs(5)).unwrap();
        STOP.store(true, Ordering::SeqCst);
        let mut got = Vec::new();
        let _ = peer.read_to_end(&mut got);
        assert!(got.is_empty(), "连接被关以前不该有字节");
        go.send(()).unwrap();
        assert!(!outcome.recv_timeout(Duration::from_secs(5)).unwrap(), "连接已经关了，不该说写出去了");
        serving.join().unwrap().unwrap();
    }

    /// 这个进程开着的文件描述符数、线程数（单独一个进程、一次一条测试时才有意义）。
    fn resources() -> (usize, usize) {
        let files = std::fs::read_dir("/dev/fd").map(|entries| entries.count()).unwrap_or(0);
        let threads = std::process::Command::new("/bin/ps")
            .args(["-M", "-p", &std::process::id().to_string()])
            .output()
            .map(|out| String::from_utf8_lossy(&out.stdout).lines().count().saturating_sub(1))
            .unwrap_or(0);
        (files, threads)
    }

    /// 写答复的替身：一次最多收 `step` 个字节，一共收满 `room` 个以后再写就报超时
    struct Sink {
        got: Vec<u8>,
        step: usize,
        room: usize,
    }

    impl Write for Sink {
        fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
            let take = data.len().min(self.step).min(self.room - self.got.len());
            if take == 0 {
                return Err(std::io::ErrorKind::TimedOut.into());
            }
            self.got.extend_from_slice(&data[..take]);
            Ok(take)
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    /// 503 算「写出去了」只在头和正文都写完的时候；写到一半断了的不算，但那时已经有字节出去了，
    /// 所以另一个数不能叫「什么都没发」（替身上测的：回环上 151 个字节的写堵不住，真连接做不出这几种情形）
    #[test]
    fn a_503_counts_as_written_only_when_all_of_it_went_out() {
        let body = json!({"error": {"message": "too many connections"}});
        let write = |step: usize, room: usize| {
            let mut sink = Sink { got: Vec::new(), step, room };
            let whole = super::written(&mut sink, 503, &body, &[]);
            (whole, sink.got)
        };
        let (sent, all) = write(usize::MAX, usize::MAX);
        let text = String::from_utf8(all.clone()).unwrap();
        let (head, rest) = text.split_once("\r\n\r\n").unwrap();
        let wanted = body.to_string();
        assert!(sent && head.starts_with("HTTP/1.1 503 ") && rest == wanted, "{text}");
        assert!(head.contains(&format!("Content-Length: {}", rest.len())), "{text}");
        // 一次只收得进 7 个字节：照样写全
        assert_eq!(write(7, usize::MAX), (true, all.clone()));
        // 头写进去了，正文写到一半
        let part = head.len() + 4 + 10;
        assert_eq!(write(usize::MAX, part), (false, all[..part].to_vec()));
        // 头写到一半；分段写的时候也一样
        assert_eq!(write(usize::MAX, 20), (false, all[..20].to_vec()));
        assert_eq!(write(7, 20), (false, all[..20].to_vec()));
        // 一个字节都没写成
        assert_eq!(write(usize::MAX, 0), (false, Vec::new()));
    }

    /// 这个进程开着的描述符的编号（读目录的那一个也在里面，读完就没了）
    fn open_files() -> Vec<i32> {
        let entries = std::fs::read_dir("/dev/fd").into_iter().flatten().flatten();
        let mut open: Vec<i32> = entries.filter_map(|entry| entry.file_name().to_str()?.parse().ok()).collect();
        open.sort();
        open
    }

    /// 等资源回到 `before`（请求的线程收尾要一点时间），最多 5 秒；返回最后看到的。
    fn settled_back(before: (usize, usize)) -> (usize, usize) {
        let until = Instant::now() + Duration::from_secs(5);
        loop {
            let now = resources();
            if now == before || Instant::now() >= until {
                return now;
            }
            thread::sleep(Duration::from_millis(50));
        }
    }

    /// 单独跑（同下）。把这个测试进程自己能打开的文件数调低（只管这一个进程，跑完调回去；不动系统的设置），
    /// 连到开不出来为止：收连接的一方不退出，接不了的有数；放掉以后接着收，停的时候照常收尾。
    /// 只是这个进程里的连接层：真引擎上模型、缓存、日志占的文件不在里面
    #[test]
    #[ignore = "单独一个进程里跑：调低这个进程能打开的文件数"]
    fn alone_running_out_of_file_descriptors_does_not_end_the_serving_and_it_recovers() {
        static STOP: AtomicBool = AtomicBool::new(false);
        static RELEASE: AtomicBool = AtomicBool::new(false);
        let before = resources();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let handler: Arc<dyn Fn(Request) + Send + Sync> = Arc::new(|request: Request| {
            while !RELEASE.load(Ordering::SeqCst) {
                thread::sleep(Duration::from_millis(5));
            }
            request.respond(200, &json!({"ok": true}), &[]);
        });
        let table = Arc::new(std::sync::Mutex::new(Table::default()));
        let seen = table.clone();
        let (serving, said) = serving_on(listener, 64, &STOP, handler, table, short());
        let mut limit = super::RLimit { current: 0, max: 0 };
        // SAFETY: 只读写这一个结构
        assert_eq!(unsafe { super::getrlimit(super::RLIMIT_NOFILE, &mut limit) }, 0);
        let (usual, used) = (limit.current, resources().0);
        let low = super::RLimit { current: (used + 24) as _, max: limit.max };
        // SAFETY: 同上
        assert_eq!(unsafe { super::setrlimit(super::RLIMIT_NOFILE, &low) }, 0);
        // 一条一条连，连到这个进程自己也开不出套接字为止
        let mut peers = Vec::new();
        while peers.len() < 64 {
            let Ok(mut peer) = TcpStream::connect(address) else { break };
            let _ = peer.write_all(b"GET /x HTTP/1.1\r\nHost: x\r\n\r\n");
            let _ = peer.set_read_timeout(Some(Duration::from_secs(10)));
            peers.push(peer);
        }
        let connected = peers.len();
        // 让收连接的一方把收得了的收完、收不了的碰上上限（睡出来的，只是给它时间）
        thread::sleep(Duration::from_millis(500));
        let still_serving = !serving.is_finished();
        let registered_then = super::table(&seen).open.len();
        RELEASE.store(true, Ordering::SeqCst);
        let (mut whole, mut refused, mut nothing) = (0, 0, 0);
        for mut peer in peers {
            let mut answer = String::new();
            let _ = peer.read_to_string(&mut answer);
            if answer.starts_with("HTTP/1.1 200") && answer.ends_with("{\"ok\":true}") {
                whole += 1;
            } else if answer.starts_with("HTTP/1.1 503") {
                refused += 1;
            } else {
                nothing += 1;
            }
        }
        // 先把上限调回去，再断言：断言不过时也不留着低上限
        let back = super::RLimit { current: usual, max: limit.max };
        // SAFETY: 同上
        let restored = unsafe { super::setrlimit(super::RLIMIT_NOFILE, &back) };
        assert!(still_serving, "打开的文件到了上限，收连接的一方退出了");
        registered(&seen, 0);
        // 放掉以后接着收：新来的拿到完整的答复
        let mut peer = asked(address);
        let mut answer = String::new();
        peer.read_to_string(&mut answer).unwrap();
        assert!(answer.starts_with("HTTP/1.1 200") && answer.ends_with("{\"ok\":true}"), "{answer}");
        STOP.store(true, Ordering::SeqCst);
        let stopped = said.recv_timeout(Duration::from_secs(10)).expect("停的一方没回来");
        serving.join().unwrap();
        // 这个测试自己最后那条连接也占一个描述符：先照实数一遍（它还开着），放掉它，再数。
        // 下面要的仍是和开头一模一样：多出来的要是别的，照样不过
        let (own, with_own, open_with_own) = (std::os::fd::AsRawFd::as_raw_fd(&peer), resources(), open_files());
        drop(peer);
        let after = settled_back(before);
        println!(
            "alone low fd: with the test's own last connection (fd {own}) still open {with_own:?}, open {open_with_own:?}; \
             after dropping it {after:?}, open {:?}",
            open_files()
        );
        println!(
            "alone low fd: limit {} (usual {usual}, restored {restored}); connected {connected}, registered then \
             {registered_then}; answered in full {whole}, 503 {refused}, nothing {nothing}; {stopped:?}; \
             before {before:?} after {after:?} (files, threads)",
            low.current
        );
        assert_eq!(restored, 0);
        let met = stopped.turned_away.0 + stopped.turned_away.1 + stopped.starved;
        assert!(met > 0, "没有碰到上限：这一遍没测到");
        assert_eq!(stopped.left, Some(0));
        assert!(whole > 0);
        assert_eq!(after, before);
    }

    /// 单独跑：`cargo test -- --ignored --test-threads=1 http::tests::alone_`。和别的测试同一个进程时数不准，也会互相挤占描述符。
    #[test]
    #[ignore = "单独一个进程里跑：数描述符和线程"]
    fn alone_forty_requests_around_the_stop_are_sent_in_full_or_not_at_all_and_nothing_is_left_open() {
        static STOP: AtomicBool = AtomicBool::new(false);
        let before = resources();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let (said, outcome) = mpsc::channel();
        let said = std::sync::Mutex::new(said);
        let handler: Arc<dyn Fn(Request) + Send + Sync> = Arc::new(move |request: Request| {
            let name: u64 = request.path.trim_start_matches('/').parse().unwrap_or(0);
            // 做完的时刻铺在 0.1 到 0.9 秒：停的那一刻（约 0.3 秒，数资源要一点时间）前后都有
            thread::sleep(Duration::from_millis(100 + name * 20));
            let settled = request.settle();
            said.lock().unwrap().send((name, settled)).unwrap();
            if settled {
                request.respond(200, &json!({"ok": true}), &[]);
            }
        });
        let serving = thread::spawn(move || serve(listener, 64, &STOP, handler));
        let peers: Vec<_> = (0..40u64)
            .map(|name| {
                thread::spawn(move || {
                    let mut peer = TcpStream::connect(address).unwrap();
                    peer.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
                    peer.write_all(format!("GET /{name} HTTP/1.1\r\nHost: x\r\n\r\n").as_bytes()).unwrap();
                    let mut answer = String::new();
                    let _ = peer.read_to_string(&mut answer);
                    (name, answer)
                })
            })
            .collect();
        thread::sleep(Duration::from_millis(250));
        let during = resources();
        STOP.store(true, Ordering::SeqCst);
        let began = Instant::now();
        serving.join().unwrap().unwrap();
        let stopped_in = began.elapsed();
        let got: Vec<(u64, String)> = peers.into_iter().map(|peer| peer.join().unwrap()).collect();
        let mut told: Vec<(u64, bool)> =
            (0..40).map(|_| outcome.recv_timeout(Duration::from_secs(5)).unwrap()).collect();
        told.sort();
        // 没有切在半路的：整份，或者一个字节都没有
        for (name, answer) in &got {
            assert!(answer.is_empty() || answer.ends_with("{\"ok\":true}"), "{name}: {answer}");
        }
        let mut whole: Vec<(u64, bool)> = got.iter().map(|(name, answer)| (*name, !answer.is_empty())).collect();
        whole.sort();
        assert_eq!(whole, told, "定下来的和完整送到的不是同一批");
        let after = settled_back(before);
        eprintln!(
            "alone forty: before {before:?} during {during:?} after {after:?} (files, threads); stop returned in {stopped_in:?}; sent in full {}",
            told.iter().filter(|(_, settled)| *settled).count()
        );
        assert_eq!(after, before, "停了以后描述符或线程没回到原数");
        assert!(stopped_in < SETTLED_TIME, "{stopped_in:?}");
        // 两种都走到了：停之前定下来送到的，停之后定不下来的
        let sent = told.iter().filter(|(_, settled)| *settled).count();
        assert!(sent > 0 && sent < 40, "{sent} of 40 sent in full");
    }

    #[test]
    #[ignore = "单独一个进程里跑：数描述符和线程"]
    fn alone_writers_stuck_on_peers_that_do_not_read_are_let_go_and_nothing_is_left_open() {
        // 两种停在写上的：流式写到一半的（没定结果，停了立刻关），定了结果的（宽限过了才关）。都回得来，资源都放掉
        static STOP: AtomicBool = AtomicBool::new(false);
        let before = resources();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let (said, outcome) = mpsc::channel();
        let said = std::sync::Mutex::new(said);
        let handler: Arc<dyn Fn(Request) + Send + Sync> = Arc::new(move |request: Request| {
            let settled = request.path == "/settled";
            let began = Instant::now();
            let mut written = 0usize;
            if settled {
                assert!(request.settle());
            }
            let mut out = request.into_stream();
            while out.write_all(&[0u8; 65536]).is_ok() {
                written += 65536;
            }
            said.lock().unwrap().send((settled, written, began.elapsed())).unwrap();
        });
        let serving = thread::spawn(move || serve(listener, 4, &STOP, handler));
        let mut peers = Vec::new();
        for path in ["/stream", "/settled"] {
            let mut peer = TcpStream::connect(address).unwrap();
            peer.write_all(format!("GET {path} HTTP/1.1\r\nHost: x\r\n\r\n").as_bytes()).unwrap();
            peers.push(peer);
        }
        // 2 秒以内两个写的一方都回不来，才算都停在写上了
        assert!(outcome.recv_timeout(Duration::from_secs(2)).is_err(), "有一个写的一方没有停在写上");
        let during = resources();
        let began = Instant::now();
        STOP.store(true, Ordering::SeqCst);
        let first = outcome.recv_timeout(Duration::from_secs(3)).expect("没定结果的那一个停了以后 3 秒以内没回来");
        let first_after = began.elapsed();
        assert!(!first.0 && first.1 > 0, "先回来的应该是没定结果的那一个：{first:?}");
        serving.join().unwrap().unwrap();
        let stopped_in = began.elapsed();
        let second = outcome.recv_timeout(Duration::from_secs(3)).expect("定了结果的那一个关了以后没回来");
        assert!(second.0 && second.1 > 0 && second.2 < WRITE_TIME, "{second:?}");
        assert!(stopped_in >= SETTLED_TIME && stopped_in < SETTLED_TIME + Duration::from_secs(3), "{stopped_in:?}");
        drop(peers);
        let after = settled_back(before);
        eprintln!(
            "alone stuck writers: before {before:?} during {during:?} after {after:?} (files, threads); unsettled writer back {first_after:?} after the stop having written {} bytes; stop returned in {stopped_in:?}; settled writer wrote {} bytes",
            first.1, second.1
        );
        assert_eq!(after, before, "停了以后描述符或线程没回到原数");
    }
}
