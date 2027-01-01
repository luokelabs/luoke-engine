//! 终端里直接用的几个命令：`run`、`models`、`pull`、`rm`、`key`。说的话是英文。
//!
//! 都用和菜单栏应用同一个目录（`src/app.rs` 的 `B`）：密钥是同一个，应用里下载的模型这里直接能用。模型可以写短名
//! （`src/names.rs`）。`run` 先看这台机器上有没有引擎在答（`serve` 或者应用），有就交给它；没有就在这个进程里加载模型，
//! 答完退出，不留后台进程。下载用的是应用那一套（`src/fetch.rs`）。本机别处已有的模型（Hugging Face 的缓存、oMLX、螺壳.app）
//! 每个命令开头认一遍，认得的和下载的一样用（`src/found.rs`）。
use std::io::{BufRead, BufReader, IsTerminal, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use mlx_rt_chat::{Detokenizer, Json};
use serde_json::{json, Value};

use crate::experts::{self, Kept};
use crate::local::Local;
use crate::{app, fetch, fit, found, names, tray};

type Failure = (u8, String);

const GIB: f64 = (1u64 << 30) as f64;
/// `run` 一次最多出几个 token
const MAX_TOKENS: u32 = 2048;
const CONNECT: Duration = Duration::from_millis(500);
const QUICK: Duration = Duration::from_secs(3);
/// 一条答复里两块之间最多等多久（读长提示词时引擎一直不出字）
const SILENT: Duration = Duration::from_secs(600);

fn failed(why: impl Into<String>) -> Failure {
    (1, why.into())
}

fn wrong(usage: &str) -> Failure {
    (2, format!("Usage: luoke-engine {usage}"))
}

/// `B` 和模型目录，备好了的
struct Place {
    base: PathBuf,
    models: PathBuf,
}

fn place() -> Result<Place, Failure> {
    // 下载那一套说的话跟着这个走
    tray::set_lang(tray::Lang::En);
    let base = app::ready(&app::home().map_err(failed)?).map_err(failed)?;
    Ok(Place { models: base.join("models"), base })
}

fn gib(bytes: u64) -> String {
    format!("{:.1} GB", bytes as f64 / GIB)
}

/// 名字指的模型：目录里的名字、清单里有没有、盘上有没有
struct Found {
    id: String,
    listed: Option<&'static fetch::Model>,
    there: bool,
}

fn find(models: &Path, name: &str) -> Found {
    let id = names::resolve(models, name);
    Found { listed: fetch::listed(&id), there: models.join(&id).join("config.json").is_file(), id }
}

/// 短名和全名一起写
fn shown(id: &str) -> String {
    names::short(id).map_or_else(|| id.to_string(), |short| format!("{short} ({id})"))
}

#[derive(Debug, PartialEq)]
enum Status {
    /// 在本机，直接能用；文件在别家的目录里时是哪一家
    Ready(Option<found::Source>),
    /// 取了一部分：百分之几
    Partial(u64),
    NotDownloaded,
}

#[derive(Debug, PartialEq)]
struct Row {
    short: &'static str,
    id: String,
    bytes: u64,
    status: Status,
}

/// `models` 列的行：清单里的在前（在本机的、取了一半的、还没取的），然后是模型目录里别的模型。`roots` 是别家的模型目录
/// （[`found::roots`]）：链到那里面的写明是哪一家。
fn rows(
    models: &Path,
    catalog: &'static [fetch::Model],
    roots: &[(found::Source, PathBuf)],
    size: &dyn Fn(&Path) -> u64,
) -> Vec<Row> {
    let there = tray::available(models);
    let ready = |id: &str| Status::Ready(found::source(models, id, roots));
    let mut rows: Vec<Row> = catalog
        .iter()
        .map(|model| {
            let downloaded = there.iter().any(|id| id == model.id);
            let staged = fetch::staged(model, models);
            let status = match (downloaded, staged) {
                (true, _) => ready(model.id),
                (false, 0) => Status::NotDownloaded,
                (false, staged) => Status::Partial(staged * 100 / model.bytes().max(1)),
            };
            Row { short: names::short(model.id).unwrap_or(""), id: model.id.to_string(), bytes: model.bytes(), status }
        })
        .collect();
    let others = there.into_iter().filter(|id| !catalog.iter().any(|model| model.id == id));
    rows.extend(others.map(|id| Row { short: "", bytes: size(&models.join(&id)), status: ready(&id), id }));
    rows
}

fn table(rows: &[Row]) -> String {
    let wide = |pick: &dyn Fn(&Row) -> usize, least: usize| rows.iter().map(pick).max().unwrap_or(0).max(least);
    let (short, id) = (wide(&|row| row.short.len(), 2), wide(&|row| row.id.len(), 5));
    let mut lines = vec![format!("{:short$}  {:id$}  {:>8}  STATUS", "ID", "MODEL", "SIZE")];
    for row in rows {
        let status = match row.status {
            Status::Ready(Some(source)) => format!("ready ({})", source.label()),
            Status::Ready(None) => "ready".to_string(),
            Status::Partial(percent) => format!("{percent}% downloaded"),
            Status::NotDownloaded => "not downloaded".to_string(),
        };
        lines.push(format!("{:short$}  {:id$}  {:>8}  {status}", row.short, row.id, gib(row.bytes)));
    }
    lines.join("\n")
}

/// `models`
pub fn models(args: &[String]) -> Result<(), Failure> {
    if !args.is_empty() {
        return Err(wrong("models"));
    }
    let place = place()?;
    let roots = found::sync(&place.models);
    println!("{}", table(&rows(&place.models, fetch::CATALOG, &roots, &found::bytes)));
    Ok(())
}

/// `key`
pub fn key(args: &[String]) -> Result<(), Failure> {
    if !args.is_empty() {
        return Err(wrong("key"));
    }
    println!("{}", app::key(&place()?.base).map_err(failed)?);
    Ok(())
}

/// 进度那一行：取到多少、百分之几、多快
fn progress(name: &str, done: u64, total: u64, rate: Option<f64>, checking: bool) -> String {
    let percent = done * 100 / total.max(1);
    let rate = match (checking, rate) {
        (true, _) => "  verifying".to_string(),
        (false, Some(rate)) if rate > 0.0 => format!("  {:.0} MB/s", rate / 1e6),
        _ => String::new(),
    };
    format!("Downloading {name}  {:.1} / {}  {percent}%{rate}", done as f64 / GIB, gib(total))
}

/// 取一个清单里的模型，等它取完；这当中在标准错误上报进度。
fn download(place: &Place, model: &'static fetch::Model) -> Result<(), Failure> {
    let downloads: Arc<fetch::Downloads> = Arc::default();
    let (doing, dir, hub) = (downloads.clone(), place.models.clone(), tray::hub(&place.base));
    let worker = std::thread::spawn(move || fetch::run(&doing, model, &dir, &hub, &crate::available_bytes));
    // 被打断时（Ctrl-C、kill）把 curl 也停下再走：取到的留着，下次接着取。这个进程后面再被打断也是从这儿走
    let watched = downloads.clone();
    // SAFETY: `stop` 只写一个原子量
    unsafe {
        crate::signal(crate::SIGINT, crate::stop);
        crate::signal(crate::SIGTERM, crate::stop);
    }
    std::thread::spawn(move || loop {
        std::thread::sleep(Duration::from_millis(100));
        if crate::stopping() {
            watched.cancel_all();
            std::thread::sleep(Duration::from_millis(300));
            eprintln!("\nStopped. What was downloaded is kept: run the command again to go on.");
            // 不跑静态量的析构：加载了模型的话工作线程还在
            // SAFETY: 结束进程
            unsafe { crate::_exit(130) }
        }
    });
    let live = std::io::stderr().is_terminal();
    let name = names::short(model.id).unwrap_or(model.id);
    let (mut before, mut at, mut told) = (fetch::staged(model, &place.models), Instant::now(), Instant::now());
    let mut rate = None;
    while !worker.is_finished() {
        std::thread::sleep(Duration::from_millis(500));
        let Some(fetch::Stage::Fetching { done, checking }) = downloads.stages().remove(model.id) else { continue };
        let lasted = at.elapsed().as_secs_f64();
        if lasted >= 2.0 {
            rate = Some(done.saturating_sub(before) as f64 / lasted);
            (before, at) = (done, Instant::now());
        }
        let line = progress(name, done, model.bytes(), rate, checking);
        if live {
            eprint!("\r\x1b[K{line}");
        } else if told.elapsed() >= Duration::from_secs(30) {
            eprintln!("{line}");
            told = Instant::now();
        }
    }
    let _ = worker.join();
    if live {
        eprint!("\r\x1b[K");
    }
    if place.models.join(model.id).join("config.json").is_file() {
        eprintln!("Downloaded {} ({})", shown(model.id), gib(model.bytes()));
        return Ok(());
    }
    // 为什么没成 `fetch::run` 已经写到标准错误了；取到的留着，下次接着取
    Err((1, String::new()))
}

/// 一个名字不认识时说什么
fn unknown(name: &str) -> Failure {
    failed(format!("there is no model called {name}. `luoke-engine models` lists the ones you can use"))
}

/// `pull <模型>`
pub fn pull(args: &[String]) -> Result<(), Failure> {
    let [name] = args else { return Err(wrong("pull <model>")) };
    let place = place()?;
    let roots = found::sync(&place.models);
    let found = find(&place.models, name);
    if found.there {
        match found::source(&place.models, &found.id, &roots) {
            Some(source) => println!("{} is already on this Mac, in {}", shown(&found.id), source.place()),
            None => println!("{} is already downloaded", shown(&found.id)),
        }
        return Ok(());
    }
    download(&place, found.listed.ok_or_else(|| unknown(name))?)
}

/// 这台机器上在答的引擎：端口
fn running(place: &Place) -> Option<u16> {
    let port = tray::read_engine(&place.base).port.unwrap_or(app::PORT);
    let key = app::key(&place.base).ok()?;
    let (code, body) = ask(port, &key, "GET", "/v1/status", QUICK).ok()?;
    let status: Value = serde_json::from_slice(&body).ok()?;
    (code == 200 && status["object"] == "status").then_some(port)
}

/// 引擎现在加载着的模型
fn loaded(port: u16, key: &str) -> Vec<String> {
    let status =
        ask(port, key, "GET", "/v1/status", QUICK).ok().and_then(|(_, body)| serde_json::from_slice(&body).ok());
    let status: Value = status.unwrap_or(Value::Null);
    let models = status["models"].as_array().cloned().unwrap_or_default();
    models.iter().filter_map(|model| model["id"].as_str().map(str::to_string)).collect()
}

/// 发一条不带请求体的请求，等整条答复：状态码和答复体。
fn ask(port: u16, key: &str, method: &str, path: &str, wait: Duration) -> Result<(u16, Vec<u8>), String> {
    let mut stream = TcpStream::connect_timeout(&SocketAddr::from(([127, 0, 0, 1], port)), CONNECT)
        .map_err(|_| "cannot reach the engine".to_string())?;
    let _ = stream.set_read_timeout(Some(wait));
    let _ = stream.set_write_timeout(Some(QUICK));
    let request = format!(
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {key}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
    );
    stream.write_all(request.as_bytes()).map_err(|_| "cannot reach the engine".to_string())?;
    let mut answer = Vec::new();
    stream.read_to_end(&mut answer).map_err(|_| "the engine did not finish answering".to_string())?;
    let code = tray::code(&answer).ok_or("the engine's answer is not HTTP")?;
    Ok((code, tray::body(&answer).unwrap_or_default().to_vec()))
}

/// 引擎说的错：`{"error": {"message"}}` 里的那句，没有就是状态码
fn complaint(code: u16, body: &[u8]) -> String {
    let said: Option<Value> = serde_json::from_slice(body).ok();
    let message = said.as_ref().and_then(|said| said.pointer("/error/message")).and_then(Value::as_str);
    message.map_or_else(|| format!("HTTP {code}"), str::to_string)
}

/// 流式答复里的一行：要写出来的字；`[DONE]` 是 None。不是 `data:` 的行、没有字的块是空串。
fn piece(line: &str) -> Option<String> {
    let Some(data) = line.strip_prefix("data:").map(str::trim) else { return Some(String::new()) };
    if data == "[DONE]" {
        return None;
    }
    let event: Value = serde_json::from_str(data).unwrap_or(Value::Null);
    Some(event.pointer("/choices/0/delta/content").and_then(Value::as_str).unwrap_or("").to_string())
}

/// 读一条分块传输（`Transfer-Encoding: chunked`）的答复体，一行一行交给 `line`；`line` 说 false 就不再读。
fn chunked(reader: &mut impl BufRead, mut line: impl FnMut(&str) -> bool) -> Result<(), String> {
    let cut = || "the engine stopped answering".to_string();
    let mut pending = Vec::new();
    loop {
        let mut size = String::new();
        reader.read_line(&mut size).map_err(|_| cut())?;
        let size = usize::from_str_radix(size.trim().split(';').next().unwrap_or(""), 16).map_err(|_| cut())?;
        if size == 0 {
            return Ok(());
        }
        let mut block = vec![0u8; size + 2];
        reader.read_exact(&mut block).map_err(|_| cut())?;
        pending.extend_from_slice(&block[..size]);
        while let Some(end) = pending.iter().position(|byte| *byte == b'\n') {
            let whole: Vec<u8> = pending.drain(..=end).collect();
            if !line(String::from_utf8_lossy(&whole).trim_end()) {
                return Ok(());
            }
        }
    }
}

/// 让在答的引擎答一轮，字一出来就交给 `each`。
fn chat(port: u16, key: &str, body: &Value, mut each: impl FnMut(&str)) -> Result<(), String> {
    let unreachable = || "cannot reach the engine".to_string();
    let mut stream =
        TcpStream::connect_timeout(&SocketAddr::from(([127, 0, 0, 1], port)), CONNECT).map_err(|_| unreachable())?;
    let _ = stream.set_read_timeout(Some(SILENT));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(30)));
    let body = body.to_string();
    let head = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {key}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(head.as_bytes()).and_then(|()| stream.write_all(body.as_bytes())).map_err(|_| unreachable())?;
    let mut reader = BufReader::new(stream);
    let mut first = String::new();
    reader.read_line(&mut first).map_err(|_| unreachable())?;
    let code: u16 =
        first.split(' ').nth(1).and_then(|code| code.parse().ok()).ok_or("the engine's answer is not HTTP")?;
    let mut streamed = false;
    loop {
        let mut header = String::new();
        reader.read_line(&mut header).map_err(|_| unreachable())?;
        if header.trim().is_empty() {
            break;
        }
        streamed |= header.to_ascii_lowercase().replace(' ', "").starts_with("transfer-encoding:chunked");
    }
    if code != 200 || !streamed {
        let mut rest = Vec::new();
        let _ = reader.read_to_end(&mut rest);
        return Err(complaint(code, &rest));
    }
    chunked(&mut reader, |line| match piece(line) {
        Some(text) => {
            each(&text);
            true
        }
        None => false,
    })
}

/// 把一个不在废纸篓里的模型目录移进去
fn trash(path: &Path) -> Result<(), String> {
    use objc2_foundation::{NSFileManager, NSString, NSURL};
    let text = path.to_str().ok_or("the path is not text")?;
    let url = NSURL::fileURLWithPath(&NSString::from_str(text));
    NSFileManager::defaultManager()
        .trashItemAtURL_resultingItemURL_error(&url, None)
        .map_err(|why| why.localizedDescription().to_string())
}

/// `rm <模型>`
pub fn rm(args: &[String]) -> Result<(), Failure> {
    let [name] = args else { return Err(wrong("rm <model>")) };
    let place = place()?;
    let roots = found::sync(&place.models);
    let found = find(&place.models, name);
    if !found.there {
        return Err(match found.listed {
            Some(_) => failed(format!("{} is not downloaded", shown(&found.id))),
            None => unknown(name),
        });
    }
    let path = place.models.join(&found.id);
    let linked = std::fs::read_link(&path).ok();
    // 别家目录里的模型不归这里删：删了链接下一遍又认出来
    if let (Some(source), Some(target)) = (found::source(&place.models, &found.id, &roots), &linked) {
        return Err(failed(format!(
            "{} is in {} ({}), not in Luoke Engine's: remove it there",
            shown(&found.id),
            source.place(),
            target.display()
        )));
    }
    if let Some(port) = running(&place) {
        let key = app::key(&place.base).map_err(failed)?;
        if loaded(port, &key).contains(&found.id) {
            return Err(failed(format!("{} is loaded in the running engine: unload it first", shown(&found.id))));
        }
    }
    // 自己放的链接只拿掉链接，它指着的文件不动
    match &linked {
        Some(_) => std::fs::remove_file(&path).map_err(|e| failed(e.to_string()))?,
        None => trash(&path).map_err(failed)?,
    }
    // 映射着用时写出来的专家文件跟着删：模型移走了、链接拿掉了，那些文件都没人用了
    experts::forget(&place.base, &found.id);
    // 应用里点过图钉的不再启动时加载
    let _ = tray::remember(&place.base, &found.id, false);
    match linked {
        Some(target) => println!("Removed the link {}. Its files are still in {}", shown(&found.id), target.display()),
        None => println!("Moved {} to the Trash", shown(&found.id)),
    }
    Ok(())
}

#[derive(Debug, PartialEq)]
struct Asked {
    model: String,
    /// 命令行上给的那一句；没有就是一轮一轮地聊
    prompt: Option<String>,
    yes: bool,
    thinking: bool,
    max_tokens: u32,
}

const RUN: &str = "run <model> [prompt] [--yes] [--thinking] [--max-tokens N]";

fn asked(args: &[String]) -> Result<Asked, Failure> {
    let (mut words, mut yes, mut thinking, mut max_tokens) = (Vec::new(), false, false, MAX_TOKENS);
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--yes" | "-y" => yes = true,
            "--thinking" => thinking = true,
            "--max-tokens" => {
                let given = args.next().and_then(|value| value.parse().ok()).filter(|given| *given > 0);
                max_tokens = given.ok_or_else(|| wrong(RUN))?;
            }
            flag if flag.starts_with("--") => return Err(wrong(RUN)),
            word => words.push(word.to_string()),
        }
    }
    let mut words = words.into_iter();
    let model = words.next().ok_or_else(|| wrong(RUN))?;
    let prompt = words.collect::<Vec<_>>().join(" ");
    Ok(Asked { model, prompt: Some(prompt).filter(|prompt| !prompt.is_empty()), yes, thinking, max_tokens })
}

/// 这个进程里加载 `id` 时专家放哪儿：照 `kept`（设置里记的或者这台机器的默认，和不带 `--base-path` 的 `serve` 一样）。
/// 映射着用时先把专家文件的目录备好，和 `serve` 加载时一样（`experts::ready`：照别的权重写的删了重写，还没写出来的层
/// 看盘上放不放得下）。没有专家的模型、全读进内存的是 `None`。
fn mapped(place: &Place, id: &str, kept: Kept) -> Result<Option<mlx_rt_models::qwen4::ExpertFiles>, String> {
    let model = place.models.join(id);
    let Kept::Gb(gb) = kept else { return Ok(None) };
    if fit::Stored::of(&model, true).experts == 0 {
        return Ok(None);
    }
    let files = experts::dir(&place.base).join(id);
    experts::prepare(id, &files, &model).map_err(experts::Unready::said)?;
    Ok(Some(mlx_rt_models::qwen4::ExpertFiles { dir: files, limit: gb << 30 }))
}

/// 答一轮的东西：在答的引擎，或者这个进程里加载的模型
enum Engine {
    Remote { port: u16, key: String, id: String },
    Here(Box<Local>),
}

impl Engine {
    /// 照 `messages` 答一轮，字一出来就写到标准输出；返回答的全文。
    fn answer(&self, messages: &[Value], asked: &Asked) -> Result<String, String> {
        let (mut said, mut out) = (String::new(), std::io::stdout());
        let mut write = |text: &str| {
            said.push_str(text);
            let _ = out.write_all(text.as_bytes()).and_then(|()| out.flush());
        };
        match self {
            Engine::Remote { port, key, id } => {
                let body = json!({
                    "model": id, "messages": messages, "stream": true, "max_tokens": asked.max_tokens,
                    "chat_template_kwargs": {"enable_thinking": asked.thinking},
                });
                chat(*port, key, &body, &mut write)?;
            }
            Engine::Here(local) => {
                let parse = |value: Value| Json::parse(&value.to_string()).map_err(|e| e.to_string());
                let extra = parse(json!({"enable_thinking": asked.thinking}))?;
                let tokens =
                    local.text.chat_tokens(&parse(json!(messages))?, None, Some(&extra)).map_err(|e| e.to_string())?;
                let stop = local.text.stop_ids.clone();
                let mut detok = Detokenizer::new(Vec::new());
                local.run(tokens, asked.max_tokens, &stop, 1, |token| {
                    if let Ok(text) = detok.push(&local.text, token) {
                        write(&text);
                    }
                })?;
                if let Ok(tail) = detok.finish(&local.text) {
                    write(&tail);
                }
            }
        }
        if !said.ends_with('\n') {
            let _ = out.write_all(b"\n").and_then(|()| out.flush());
        }
        Ok(said)
    }
}

/// 问一句 `[Y/n]`：直接回车算是
fn confirm(question: &str) -> bool {
    eprint!("{question} [Y/n] ");
    let mut said = String::new();
    let read = std::io::stdin().lock().read_line(&mut said);
    read.is_ok_and(|read| read > 0) && matches!(said.trim().to_ascii_lowercase().as_str(), "" | "y" | "yes")
}

/// `run <模型> [提示词]`
pub fn run(args: &[String]) -> Result<(), Failure> {
    let asked = asked(args)?;
    let place = place()?;
    found::sync(&place.models);
    let found = find(&place.models, &asked.model);
    if !found.there {
        let model = found.listed.ok_or_else(|| unknown(&asked.model))?;
        eprintln!("{} is not downloaded: {}, {}.", shown(model.id), gib(model.bytes()), model.license);
        let terminal = std::io::stdin().is_terminal() && std::io::stderr().is_terminal();
        if !asked.yes && !(terminal && confirm("Download it now?")) {
            return Err(failed(format!("download it with `luoke-engine pull {}`", asked.model)));
        }
        download(&place, model)?;
    }
    // 没有在聊、标准输入又不是终端：提示词从标准输入来
    let piped = asked.prompt.is_none() && !std::io::stdin().is_terminal();
    let prompt = match (&asked.prompt, piped) {
        (Some(prompt), _) => Some(prompt.clone()),
        (None, true) => {
            let mut text = String::new();
            std::io::stdin().read_to_string(&mut text).map_err(|e| failed(format!("cannot read the prompt: {e}")))?;
            Some(text).filter(|text| !text.trim().is_empty())
        }
        (None, false) => None,
    };
    if piped && prompt.is_none() {
        return Err(failed("the prompt is empty"));
    }
    let began = Instant::now();
    let engine = match running(&place) {
        Some(port) => {
            let key = app::key(&place.base).map_err(failed)?;
            if !loaded(port, &key).contains(&found.id) {
                eprintln!("Loading {} in the running engine...", shown(&found.id));
                let target = tray::Target::new(place.base.clone(), "127.0.0.1".into(), port);
                tray::command(&target, &found.id, true).map_err(failed)?;
            }
            Engine::Remote { port, key, id: found.id.clone() }
        }
        None => {
            eprintln!("Loading {}...", shown(&found.id));
            let files =
                mapped(&place, &found.id, experts::chosen(&place.base, experts::machine_gb())).map_err(failed)?;
            let local = Local::load(&place.models.join(&found.id), crate::PREFILL_STEP, files).map_err(failed)?;
            eprintln!(
                "Ready in {:.0} s. Keep `luoke-engine serve` running and the model stays loaded between runs.",
                began.elapsed().as_secs_f64()
            );
            Engine::Here(Box::new(local))
        }
    };
    let mut messages = Vec::new();
    if let Some(prompt) = prompt {
        messages.push(json!({"role": "user", "content": prompt}));
        return engine.answer(&messages, &asked).map(|_| ()).map_err(failed);
    }
    eprintln!("Type a message and press Return. /bye or Ctrl-D ends the chat.");
    let stdin = std::io::stdin();
    loop {
        eprint!(">>> ");
        let mut line = String::new();
        if stdin.lock().read_line(&mut line).map_err(|e| failed(e.to_string()))? == 0 {
            eprintln!();
            return Ok(());
        }
        match line.trim() {
            "" => continue,
            "/bye" | "/exit" | "/quit" => return Ok(()),
            said => messages.push(json!({"role": "user", "content": said})),
        }
        match engine.answer(&messages, &asked) {
            Ok(said) => messages.push(json!({"role": "assistant", "content": said})),
            Err(why) => {
                // 这一轮没答成：这一句不留在对话里，接着聊
                eprintln!("luoke-engine: {why}");
                messages.pop();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::io::Cursor;

    use super::*;

    fn strings(args: &[&str]) -> Vec<String> {
        args.iter().map(|arg| arg.to_string()).collect()
    }

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("luoke-cli-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn run_takes_a_model_then_the_prompt_and_a_few_flags() {
        let a = asked(&strings(&["qwen4-3bit"])).unwrap();
        assert_eq!(
            (a.model.as_str(), a.prompt, a.yes, a.thinking, a.max_tokens),
            ("qwen4-3bit", None, false, false, MAX_TOKENS)
        );
        let a = asked(&strings(&["--yes", "m", "say", "hello", "--thinking", "--max-tokens", "9"])).unwrap();
        assert_eq!(
            (a.model.as_str(), a.prompt.as_deref(), a.yes, a.thinking, a.max_tokens),
            ("m", Some("say hello"), true, true, 9)
        );
        assert_eq!(asked(&strings(&["m", "one prompt", "-y"])).unwrap().prompt.as_deref(), Some("one prompt"));
        for bad in [&[][..], &["--yes"], &["m", "--max-tokens"], &["m", "--max-tokens", "0"], &["m", "--what"]] {
            let (code, said) = asked(&strings(bad)).unwrap_err();
            assert_eq!((code, said.starts_with("Usage: luoke-engine run <model>")), (2, true), "{bad:?}");
        }
    }

    #[test]
    fn a_stream_line_gives_its_text_and_done_ends_it() {
        assert_eq!(piece(r#"data: {"choices":[{"delta":{"content":"你好"}}]}"#).as_deref(), Some("你好"));
        assert_eq!(piece(r#"data:{"choices":[{"delta":{"content":"a"}}]}"#).as_deref(), Some("a"));
        // 只有角色、只有思考、结束原因的块，空行、注释：没有要写的字
        for quiet in [
            r#"data: {"choices":[{"delta":{"role":"assistant"}}]}"#,
            r#"data: {"choices":[{"delta":{"reasoning_content":"想"}}]}"#,
            r#"data: {"choices":[{"delta":{},"finish_reason":"stop"}]}"#,
            "data: not json",
            "",
            ": keep-alive",
        ] {
            assert_eq!(piece(quiet).as_deref(), Some(""), "{quiet}");
        }
        assert_eq!(piece("data: [DONE]"), None);
    }

    #[test]
    fn a_chunked_body_is_read_line_by_line_whatever_the_chunk_borders() {
        // 一行拆在两块里、一块里两行、块的大小带扩展
        let body = b"6\r\ndata: \r\n5;x=1\r\none\n\n\r\nc\r\ndata: two\n\nd\r\n1\r\na\r\n0\r\n\r\n";
        let mut lines = Vec::new();
        chunked(&mut Cursor::new(&body[..]), |line| {
            lines.push(line.to_string());
            true
        })
        .unwrap();
        assert_eq!(lines, ["data: one", "", "data: two", ""]);
        // 说不读了就停
        let mut seen = 0;
        chunked(&mut Cursor::new(&body[..]), |_| {
            seen += 1;
            false
        })
        .unwrap();
        assert_eq!(seen, 1);
        // 断在半路、大小不是十六进制
        for cut in [&b"6\r\ndata"[..], b"zz\r\n", b""] {
            assert_eq!(chunked(&mut Cursor::new(cut), |_| true).unwrap_err(), "the engine stopped answering");
        }
    }

    #[test]
    fn the_engines_complaint_is_its_message_or_the_status() {
        assert_eq!(complaint(400, br#"{"error":{"message":"model x is not loaded"}}"#), "model x is not loaded");
        assert_eq!(complaint(502, b"<html>"), "HTTP 502");
    }

    fn file(name: &'static str, size: u64) -> fetch::File {
        fetch::File { name, size, sha256: "" }
    }

    #[test]
    fn models_lists_the_catalog_first_then_what_else_is_in_the_folder() {
        let catalog: &'static [fetch::Model] = Box::leak(Box::new([
            fetch::Model {
                id: "Qwen4-35B-A3B-oQ3e-mtp",
                repo: "r/a",
                revision: "1",
                license: "Apache-2.0",
                files: Box::leak(Box::new([file("config.json", 10), file("model.safetensors", 90)])),
            },
            fetch::Model {
                id: "Qwen4-35B-A3B-oQ4e-mtp",
                repo: "r/b",
                revision: "1",
                license: "Apache-2.0",
                files: Box::leak(Box::new([file("config.json", 3 << 30)])),
            },
            fetch::Model {
                id: "Other",
                repo: "r/c",
                revision: "1",
                license: "MIT",
                files: Box::leak(Box::new([file("a", 8)])),
            },
        ]));
        let dir = scratch("rows");
        // 第一个取了一半（一个文件取完了，一个取了 40 字节），第三个下载了，另有一个自己放的、一个链到别家目录里的；
        // 没有 config.json 的不算
        let staging = fetch::staging(&dir, "Qwen4-35B-A3B-oQ3e-mtp");
        fs::create_dir_all(&staging).unwrap();
        fs::write(staging.join("config.json"), [0u8; 10]).unwrap();
        fs::write(staging.join("model.safetensors.partial"), [0u8; 40]).unwrap();
        for id in ["Other", "mine"] {
            fs::create_dir_all(dir.join(id)).unwrap();
            fs::write(dir.join(id).join("config.json"), "{}").unwrap();
        }
        fs::create_dir_all(dir.join("not-a-model")).unwrap();
        let elsewhere = scratch("rows-elsewhere");
        fs::write(elsewhere.join("config.json"), r#"{"model_type":"gemma4"}"#).unwrap();
        std::os::unix::fs::symlink(&elsewhere, dir.join("theirs")).unwrap();
        let roots = [(found::Source::Omlx, elsewhere.clone())];
        let listed = rows(&dir, catalog, &roots, &|_| 5 << 30);
        let brief: Vec<(&str, &str, u64, &Status)> =
            listed.iter().map(|row| (row.short, row.id.as_str(), row.bytes, &row.status)).collect();
        assert_eq!(
            brief,
            [
                ("qwen4-3bit", "Qwen4-35B-A3B-oQ3e-mtp", 100, &Status::Partial(50)),
                ("qwen4-4bit", "Qwen4-35B-A3B-oQ4e-mtp", 3 << 30, &Status::NotDownloaded),
                ("", "Other", 8, &Status::Ready(None)),
                ("", "mine", 5 << 30, &Status::Ready(None)),
                ("", "theirs", 5 << 30, &Status::Ready(Some(found::Source::Omlx))),
            ]
        );
        let shown = table(&listed);
        let lines: Vec<&str> = shown.lines().collect();
        assert_eq!(lines[0], "ID          MODEL                       SIZE  STATUS");
        assert_eq!(lines[1], "qwen4-3bit  Qwen4-35B-A3B-oQ3e-mtp    0.0 GB  50% downloaded");
        assert_eq!(lines[2], "qwen4-4bit  Qwen4-35B-A3B-oQ4e-mtp    3.0 GB  not downloaded");
        assert_eq!(lines[4], "            mine                      5.0 GB  ready");
        assert_eq!(lines[5], "            theirs                    5.0 GB  ready (oMLX)");
        fs::remove_dir_all(&dir).unwrap();
        fs::remove_dir_all(&elsewhere).unwrap();
    }

    #[test]
    fn a_name_is_found_by_its_short_or_full_name() {
        let dir = scratch("find");
        let found = find(&dir, "qwen4-3bit");
        assert_eq!((found.id.as_str(), found.listed.is_some(), found.there), ("Qwen4-35B-A3B-oQ3e-mtp", true, false));
        fs::create_dir_all(dir.join("mine")).unwrap();
        fs::write(dir.join("mine/config.json"), "{}").unwrap();
        let found = find(&dir, "mine");
        assert_eq!((found.id.as_str(), found.listed.is_some(), found.there), ("mine", false, true));
        assert_eq!(shown("Qwen4-35B-A3B-oQ4e-mtp"), "qwen4-4bit (Qwen4-35B-A3B-oQ4e-mtp)");
        assert_eq!(shown("mine"), "mine");
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn the_progress_line_tells_how_far_and_how_fast() {
        let gib = 1u64 << 30;
        assert_eq!(progress("m", 5 * gib, 20 * gib, Some(62e6), false), "Downloading m  5.0 / 20.0 GB  25%  62 MB/s");
        assert_eq!(
            progress("m", 20 * gib, 20 * gib, Some(62e6), true),
            "Downloading m  20.0 / 20.0 GB  100%  verifying"
        );
        assert_eq!(progress("m", 0, 20 * gib, None, false), "Downloading m  0.0 / 20.0 GB  0%");
    }

    /// 清单里的每个模型都有短名
    #[test]
    fn every_listed_model_has_a_short_name() {
        for model in fetch::CATALOG {
            assert!(names::short(model.id).is_some(), "{}", model.id);
        }
    }
}
