//! `POST /v1/chat/completions`（契约 §4）。
use std::cell::RefCell;
use std::io::Write;
use std::sync::Arc;
use std::time::{Duration, Instant};

use mlx_rt::serve::{Generation, Media, MediaPlaces, Next};
use mlx_rt::{Array, Dtype, Owned, Priority, Step};
use mlx_rt_chat::json::Grammar;
use mlx_rt_chat::qwen4::ToolCall;
use mlx_rt_chat::{data_url, Failure, Json, Squeeze};
use mlx_rt_models::PreparedImage;
use mlx_rt_server::{Fitted, Invalid, Params, Prepared, Stops, Within};
use serde_json::{json, Value};

use crate::http::Request;
use crate::metrics::{Draft, Finished, Metrics};
use crate::{error, images, now, trim, Engine, Loaded, Seen, Vision};

/// 一条请求为什么是 400。
struct Refusal {
    message: String,
    /// `error.code`；带了它，`error.type` 就是 `invalid_request_error`
    code: Option<&'static str>,
}

impl From<String> for Refusal {
    fn from(message: String) -> Refusal {
        Refusal { message, code: None }
    }
}

impl From<&str> for Refusal {
    fn from(message: &str) -> Refusal {
        Refusal { message: message.to_string(), code: None }
    }
}

impl Refusal {
    fn invalid_image(message: impl Into<String>) -> Refusal {
        Refusal { message: message.into(), code: Some("invalid_image") }
    }

    /// mlx-rt-server 读请求时说的错，换成契约的说法和错误码（§4）。
    fn of(failure: Failure) -> Refusal {
        match Invalid::of(&failure) {
            Some(Invalid::TooLong { tokens, limit }) => Refusal {
                message: format!("the prompt is {tokens} tokens, over the context limit of {limit}"),
                code: Some("context_length_exceeded"),
            },
            Some(Invalid::Images { .. }) => {
                Refusal::invalid_image("the images and the places the chat template leaves for them do not match")
            }
            _ => failure.to_string().into(),
        }
    }
}

/// 一条请求里的一张图。
pub(crate) struct Picture {
    /// 图片内容的 SHA-256
    key: [u8; 32],
    /// 缩放以后的高、宽，占几个 token
    height: usize,
    width: usize,
    soft_tokens: usize,
    places: Option<MediaPlaces>,
    source: Source,
}

enum Source {
    /// 图片特征缓存里有：存着的表示
    Seen(Owned<Array>),
    /// 读好了，等视觉编码器
    Fresh(PreparedImage),
}

/// 把消息里的 `image_url` 段拿出来：各条消息的图片文件（和消息一样多项），段本身换成模板认的 `image` 段。
/// 只收 `data:` 开头、base64 的；一条请求最多 [`images::MAX_IMAGES`] 张；系统消息里不放图片。
fn take_images(request: &mut Json) -> Result<Vec<Vec<Vec<u8>>>, Refusal> {
    let Some(messages) = request.get_mut("messages").and_then(Json::as_array_mut) else { return Ok(Vec::new()) };
    let (mut files, mut total, mut system) = (Vec::with_capacity(messages.len()), 0, false);
    for message in messages {
        let role = message.get("role").and_then(Json::as_str).map(str::to_string);
        let mut mine = Vec::new();
        for part in message.get_mut("content").and_then(Json::as_array_mut).into_iter().flatten() {
            match part.get("type").and_then(Json::as_str) {
                Some("text") => {}
                Some("image_url") => {
                    let url = match part.get("image_url") {
                        Some(Json::String(url)) => Some(url.as_str()),
                        Some(entry) => entry.get("url").and_then(Json::as_str),
                        None => None,
                    };
                    let file =
                        url.and_then(|url| data_url(url).ok()).filter(|file| !file.is_empty()).ok_or_else(|| {
                            Refusal::invalid_image("an image is a `data:` URL in base64 in `image_url.url`")
                        })?;
                    total += 1;
                    if total > images::MAX_IMAGES {
                        return Err(Refusal {
                            message: format!("a request has at most {} images", images::MAX_IMAGES),
                            code: Some("too_many_images"),
                        });
                    }
                    mine.push(file);
                    *part = Json::Object(vec![("type".to_string(), Json::String("image".to_string()))]);
                }
                _ => return Err("a content part is of type `text` or `image_url`".into()),
            }
        }
        system |= role.as_deref() == Some("system") && !mine.is_empty();
        files.push(mine);
    }
    if system {
        return Err(Refusal::invalid_image("a system message has no images: they go in the user's messages"));
    }
    Ok(files)
}

/// 读一条请求的图片（不碰 GPU）：先只看文件头，格式、大小、占多少 token 超了的到这儿就拒；再解码、缩放。
/// 图片特征缓存里有的不解。
fn read_images(engine: &Engine, vision: &Vision, files: Vec<Vec<Vec<u8>>>) -> Result<Vec<Vec<Picture>>, Refusal> {
    let unreadable = || {
        Refusal::invalid_image("an image cannot be read: whole PNG and JPEG files of at most 64 million pixels, not too small or too narrow")
    };
    let over = |total: usize| Refusal {
        message: format!("the images of the request take {total} tokens, over the limit of {}", vision.limits.request),
        code: Some("too_many_image_tokens"),
    };
    let mut expected = 0usize;
    for file in files.iter().flatten() {
        let head = images::probe(file).ok_or_else(unreadable)?;
        if let Some(count) = &vision.count {
            expected += count(head.height, head.width).map_err(|_| unreadable())?;
        }
    }
    if expected > vision.limits.request {
        return Err(over(expected));
    }
    // 解出来的像素占内存，同时只让一两条请求做
    let _turn = engine.image_reading.wait();
    let mut total = 0usize;
    let mut pictures = Vec::with_capacity(files.len());
    for message in files {
        let mut mine = Vec::with_capacity(message.len());
        for file in message {
            let key = images::sha256(&file);
            let seen = vision.cache.get(&key);
            let picture = match seen {
                Some(Seen { embeddings, height, width, soft_tokens, places }) => {
                    Picture { key, height, width, soft_tokens, places, source: Source::Seen(embeddings) }
                }
                None => {
                    let image = vision.reader.prepare(&file).map_err(|_| unreadable())?;
                    Picture {
                        key,
                        height: image.height,
                        width: image.width,
                        soft_tokens: image.soft_tokens,
                        places: image.places.clone(),
                        source: Source::Fresh(image),
                    }
                }
            };
            // 不解码算不了的模型到这里才知道一张图占多少；缩不小的也在这里拒
            total += picture.soft_tokens;
            if picture.soft_tokens > vision.limits.image {
                return Err(Refusal {
                    message: format!(
                        "an image takes {} tokens, over the limit of {} for one image",
                        picture.soft_tokens, vision.limits.image
                    ),
                    code: Some("too_many_image_tokens"),
                });
            }
            if total > vision.limits.request {
                return Err(over(total));
            }
            mine.push(picture);
        }
        pictures.push(mine);
    }
    Ok(pictures)
}

/// 一张图交给并批的样子：表示在工作线程上，缓存里有就用存着的，没有就跑视觉编码器（新算的存进缓存）。
/// 返回的第二项是这张图跑没跑视觉编码器。
fn media(model: &Loaded, vision: &Vision, start: usize, picture: Picture) -> mlx_rt::Result<(Media, bool)> {
    let Picture { key, height, width, soft_tokens, places, source } = picture;
    let (embeddings, encoded) = match source {
        Source::Seen(embeddings) => (embeddings, false),
        Source::Fresh(image) => {
            // 读图以后别的请求（或者这条请求里前面的同一张图）可能已经算过了
            let seen = vision.cache.get(&key);
            match seen {
                Some(seen) => (seen.embeddings, false),
                None => {
                    let eyes = vision.eyes(&model.worker, &model.id)?;
                    let mut image = Some(image);
                    let (embeddings, bytes) = model
                        .worker
                        .spawn_task(Priority::Normal, move |cx| {
                            let eyes = cx.borrow(&eyes)?;
                            let image = image.take().ok_or_else(|| mlx_rt::Error::new("an image encoded twice"))?;
                            let embeddings = eyes.encode(&image)?;
                            drop(eyes);
                            // 现在就算出来：存着的是那一串数，不是连着像素的一张算图
                            embeddings.eval()?;
                            let bytes = embeddings.len() * embeddings.dtype().map_or(4, Dtype::size);
                            Ok(Step::Done((cx.own(embeddings), bytes)))
                        })
                        .wait()?;
                    let seen =
                        Seen { embeddings: embeddings.clone(), height, width, soft_tokens, places: places.clone() };
                    vision.keep(key, seen, bytes);
                    (embeddings, true)
                }
            }
        }
    };
    let media = Media {
        hash: images::media_hash(&key, height, width),
        start: start as u32,
        len: soft_tokens as u32,
        embeddings,
        bidirectional: vision.reader.bidirectional(),
        places,
    };
    Ok((media, encoded))
}

/// 契约和 mlx-rt-server 默认的答法不一样的地方：出错的答复。请求读得多严、`max_tokens` 和 `n` 怎么办在
/// 它的 `Limits` 里（`main.rs`），答复的各块是这边自己拼的（[`generate`]）。
pub struct Contract;

impl mlx_rt_server::Policy for Contract {
    /// 契约 §4「出错」：内存上限下放不下是 507，别的是 500。
    fn error(&self, error: &mlx_rt::Error) -> Option<mlx_rt_server::Refusal> {
        let (status, body) = failed(error);
        Some(mlx_rt_server::Refusal { status, body })
    }
}

/// 带 JSON 约束的答复里，思考以外只出空白（缩进、换行）的 token 有几个：日志里的 `blank=`（契约 §1）。
struct Blanks {
    /// 这条请求带不带 JSON 约束：不带的不数
    held: bool,
    /// 还在思考里；思考的结尾还没见全时，见到的那一截留在 `tail` 里
    thinking: bool,
    tail: String,
    count: usize,
}

impl Blanks {
    const THINK_END: &'static str = "</think>";

    fn new(held: bool, thinking: bool) -> Blanks {
        Blanks { held, thinking, tail: String::new(), count: 0 }
    }

    /// 一个 token 出的字。什么字都没出的不算。
    fn saw(&mut self, piece: &str) {
        if !self.held {
            return;
        }
        if self.thinking {
            self.tail.push_str(piece);
            match self.tail.find(Self::THINK_END) {
                Some(_) => {
                    self.thinking = false;
                    self.tail = String::new();
                }
                None => {
                    let mut keep = self.tail.len().saturating_sub(Self::THINK_END.len());
                    while !self.tail.is_char_boundary(keep) {
                        keep += 1;
                    }
                    self.tail.drain(..keep);
                }
            }
            return;
        }
        if !piece.is_empty() && piece.chars().all(char::is_whitespace) {
            self.count += 1;
        }
    }
}

/// 读好、核过的一条请求，和它的图片（各带它在提示词里从第几个 token 起）。
fn prepare(
    engine: &Engine,
    model: &Loaded,
    body: &Value,
    text: &str,
) -> Result<(Prepared, Vec<(usize, Picture)>), Refusal> {
    let served = &model.served;
    match body.get("messages") {
        Some(Value::Array(messages)) if !messages.is_empty() => {}
        _ => return Err("`messages` is a list with at least one message".into()),
    }
    let mut request = Json::parse(text).map_err(|e| e.to_string())?;
    // `tool_choice` 是 "none" 时不用工具：模板里不写工具，答复里也不找工具调用
    let no_tools = body.get("tool_choice").and_then(Value::as_str) == Some("none");
    if no_tools {
        if let Some(tools) = request.get_mut("tools") {
            *tools = Json::parse("null").map_err(|e| e.to_string())?;
        }
    }
    // 请求里没给工具（没有 `tools`、或是空的）时答复整段当正文，不找工具调用：和 Swift 版一样
    let given = body.get("tools").and_then(Value::as_array).is_some_and(|tools| !tools.is_empty());
    let files = take_images(&mut request)?;
    let pictures: Vec<Vec<Picture>> = match (files.iter().any(|mine| !mine.is_empty()), &model.vision) {
        (false, _) => files.iter().map(|_| Vec::new()).collect(),
        (true, Some(vision)) => read_images(engine, vision, files)?,
        (true, None) => {
            return Err(Refusal { message: "the model reads no images".into(), code: Some("images_not_supported") })
        }
    };
    let limit = trim::limit(body.get("max_context_tokens"), engine.max_context()).map_err(|()| Refusal {
        message: "`max_context_tokens` is an integer of at least 0".into(),
        code: Some("invalid_max_context_tokens"),
    })?;
    // 提示词、超了上限丢哪几轮（契约 §4）、留状态的位置（§6）、答复是不是以思考开头都是 mlx-rt-server 的；
    // 图片是这边读的（上限、错误码、不解码就查缓存），给它的只是各张图占几个 token
    let counts: Vec<Vec<usize>> =
        pictures.iter().map(|mine| mine.iter().map(|picture| picture.soft_tokens).collect()).collect();
    let mut within = Within::new(limit).trim(body.get("truncation").and_then(Value::as_str) == Some("auto"));
    if let Some(vision) = model.vision.as_ref().filter(|_| counts.iter().any(|mine| !mine.is_empty())) {
        within = within.images(vision.reader.tokens(), &counts);
    }
    let Fitted { mut prompt, starts, kept, dropped, .. } =
        served.prompt_within(&request, within).map_err(Refusal::of)?;
    prompt.tools = (served.text().is_qwen4() && !no_tools && given).then(|| request.get("tools").cloned());
    // 丢掉的消息的图片一起丢；留下的各从提示词的第几个 token 起
    let pictures: Vec<Picture> = match kept {
        Some(kept) => {
            let mut all: Vec<Option<Vec<Picture>>> = pictures.into_iter().map(Some).collect();
            kept.iter().filter_map(|&i| all.get_mut(i).and_then(Option::take)).flatten().collect()
        }
        None => pictures.into_iter().flatten().collect(),
    };
    let images: Vec<(usize, Picture)> = starts.into_iter().zip(pictures).collect();
    let mut params = Params::parse(body, served.limits()).map_err(Refusal::of)?;
    // 契约和 OpenAI 的写法不一样的几处（§4）：`temperature` 给了 null 是 0；`top_p`、`repetition_penalty` 给 0 是不用；
    // `seed`、`ignore_eos`、`num_draft_tokens` 不认
    if body.get("temperature") == Some(&Value::Null) {
        params.sampling.temperature = 0.0;
    }
    params.sampling.top_p = params.sampling.top_p.filter(|&p| p > 0.0);
    params.sampling.repetition_penalty = params.sampling.repetition_penalty.filter(|&p| p != 0.0);
    params.sampling.seed = now();
    (params.ignore_eos, params.num_draft_tokens) = (false, None);
    let mut prepared = served.prepare(prompt, params).map_err(|e| e.to_string())?;
    if let Some(format) = prepared.format.as_mut() {
        // 草稿（契约 §6）按任务分：系统提示和格式都一样的才是同一个任务；没有系统提示的不算任务
        format.task = match body.pointer("/messages/0") {
            Some(first) if first.get("role").and_then(Value::as_str) == Some("system") => {
                let format = body.get("response_format").map(Value::to_string).unwrap_or_default();
                let tools = body.get("tools").map(Value::to_string).unwrap_or_default();
                model.constraints.task(&format!("{first}\u{1}{tools}\u{1}{format}"))
            }
            _ => None,
        };
        // `--json-compact` 只管带 Schema 的：同一份语法，另记一份
        if let Some(schema) = body.pointer("/response_format/json_schema/schema").filter(|_| model.json_compact) {
            let build = || Grammar::from_schema(schema).map_err(|e| format!("`response_format`: {e}"));
            format.schema = model.constraints.schema(&format!("schema compact {schema}"), build)?;
            format.compact = true;
        }
    }
    if dropped > 0 {
        prepared.usage.insert("dropped_messages".to_string(), json!(dropped));
    }
    Ok((prepared, images))
}

/// 一条请求中途失败的答复（契约 §4「出错」）：内存上限下放不下是 507，别的是 500。
pub(crate) fn failed(error: &mlx_rt::Error) -> (u16, Value) {
    match error.is_no_room() {
        true => (
            507,
            json!({"error": {"message": error.to_string(), "type": "server_error", "omlx_code": "prefill_memory_aborted"}}),
        ),
        false => broken(&error.to_string()),
    }
}

pub(crate) fn broken(message: &str) -> (u16, Value) {
    (500, json!({"error": {"message": message, "type": "server_error"}}))
}

fn calls_json(id: &str, calls: &[(usize, ToolCall)], stream: bool) -> Value {
    let calls: Vec<Value> = calls
        .iter()
        .map(|(index, call)| {
            let mut value = json!({
                "id": format!("call_{id}_{index}"), "type": "function",
                "function": {"name": call.name, "arguments": call.arguments},
            });
            if stream {
                value["index"] = json!(index);
            }
            value
        })
        .collect();
    json!(calls)
}

/// 等 token 的时候隔这么久看一次对端还在不在
const PROBE: Duration = Duration::from_millis(250);

/// 等一条请求的下一个 token 等来的。
enum Came {
    Token(u32),
    Ended,
    /// 对端关了连接
    Gone,
    Failed(mlx_rt::Error),
}

/// 等下一个 token，等的时候每 [`PROBE`] 用 `gone` 看一次对端（上一次看是 `looked`）：读提示词当中没有 token 来，
/// 也照样看得到对端走了（契约 §4「取消」）。走了的，调用方放掉 `generation`，批里下一步就停下这一条。
/// 引擎要停的时候调用方给的 `gone` 也说是：手上的请求一样放手，引擎不用等它们出完。
fn next(generation: &mut Generation, looked: &mut Instant, gone: impl Fn() -> bool) -> Came {
    loop {
        if looked.elapsed() >= PROBE {
            *looked = Instant::now();
            if gone() {
                return Came::Gone;
            }
        }
        match generation.next_within(PROBE.saturating_sub(looked.elapsed())) {
            Ok(Next::Token(token)) => return Came::Token(token),
            Ok(Next::Ended) => return Came::Ended,
            Ok(Next::Pending) => {}
            Err(e) => return Came::Failed(e),
        }
    }
}

/// 放掉一条请求时最多等它结束多久（[`let_go`]）：并批在下一步放掉被取消的请求，正在算的那一步先算完
pub const LET_GO: Duration = Duration::from_millis(500);

/// 一条请求的信箱里 [`let_go`] 用得着的那几样。真的是 [`Generation`]；测试里换成能卡在任何一步上的。
pub trait Mailbox {
    /// 让并批放掉这条请求。已经结束的不受影响
    fn cancel(&self);
    /// 把信箱里的往下取，最多等 `within`：取到它结束（之后再没有消息）是 true，时限到了还没结束是 false
    fn ended_within(&mut self, within: Duration) -> bool;
    /// 已经取到的「排上了、从缓存接上多少」
    fn cached(&self) -> Option<usize>;
}

impl Mailbox for Generation {
    fn cancel(&self) {
        self.canceller().cancel();
    }

    fn ended_within(&mut self, within: Duration) -> bool {
        let start = Instant::now();
        loop {
            match self.next_within(within.saturating_sub(start.elapsed())) {
                // 出错也是结束：之后再没有消息
                Ok(Next::Ended) | Err(_) => return true,
                Ok(Next::Pending) => return false,
                // 不要了的请求在取消之前已经出的 token：跳过去
                Ok(Next::Token(_)) => {}
            }
        }
    }

    fn cached(&self) -> Option<usize> {
        Generation::cached(self)
    }
}

/// 不要一条请求了（对端走了、引擎要停、出错）：它从前缀缓存接上了几个 token，和这个数准不准。
///
/// 「排上了、接上多少」是并批发到信箱里的一条消息，得取出来才知道，而且可能正好和取消同时到。所以先取消，
/// 再把信箱取到它结束：消息按发的先后到，结束之前没有这一条，就是它没排上、什么也没接（准的 0）。
/// 最多等 `within`：到时还没结束、也没取到这一条，接没接上不知道，记 0、标成不准，不接着等。
pub fn let_go(mailbox: &mut impl Mailbox, within: Duration) -> (usize, bool) {
    mailbox.cancel();
    if let Some(cached) = mailbox.cached() {
        return (cached, true);
    }
    let ended = mailbox.ended_within(within);
    match mailbox.cached() {
        Some(cached) => (cached, true),
        None => (0, ended),
    }
}

pub fn serve(engine: &Arc<Engine>, request: Request, text: String) {
    let reply = |request: Request, status: u16, body: Value| {
        let _ = request.respond(status, &body, &[]);
    };
    let body: Value = match serde_json::from_str(&text) {
        Ok(body @ Value::Object(_)) => body,
        _ => return reply(request, 400, error("the body is not a JSON object")),
    };
    let name = body.get("model").and_then(Value::as_str).unwrap_or("");
    // 短名指的是清单里的那个模型（契约 §3）；没加载时照请求里写的名字说
    let Some(model) =
        engine.models.lock().unwrap().get(&crate::names::resolve(&engine.options.model_dir, name)).cloned()
    else {
        return reply(request, 400, error(&format!("model {name} is not loaded")));
    };
    let (prepared, images) = match prepare(engine, &model, &body, &text) {
        Ok(read) => read,
        Err(Refusal { message, code: Some(code) }) => {
            let refused = json!({"error": {"message": message, "code": code, "type": "invalid_request_error"}});
            return reply(request, 400, refused);
        }
        Err(Refusal { message, code: None }) => return reply(request, 400, error(&message)),
    };
    // 请求体（图片就写在里面）读完就放掉，不留到答完
    drop((body, text));
    generate(&engine.metrics, &model, request, prepared, images)
}

fn generate(
    metrics: &Metrics,
    model: &Loaded,
    request: Request,
    mut prepared: Prepared,
    images: Vec<(usize, Picture)>,
) {
    let began = Instant::now();
    let running = metrics.begin(now(), "chat", &model.id, prepared.stream);
    // 没交到并批里就结束的：只有模型、用时和结果
    let ended_early = |result: &str| {
        let total_ms = began.elapsed().as_secs_f64() * 1e3;
        let result = result.to_string();
        running.finished(
            now(),
            Finished { kind: "chat", model: model.id.clone(), total_ms, result, ..Finished::default() },
        );
    };
    let (served, text) = (&model.served, model.served.text());
    let (prompt_tokens, stream, usage_chunk) = (prepared.prompt.len(), prepared.stream, prepared.usage_chunk);
    // 正文是这边管的：停止词只在正文里找、留在正文里（契约 §4），`--json-compact` 的正文先去掉字符串外面的空白再比、再发
    let mut blanks = Blanks::new(prepared.format.is_some(), prepared.reasoning == Some(true));
    let mut squeeze = prepared.format.as_ref().is_some_and(|format| format.compact).then(Squeeze::default);
    let mut stops = Stops::new(std::mem::take(&mut prepared.stops)).keeping(true);
    let mut content = move |stops: &mut Stops, content: &str| -> String {
        let squeezed = squeeze.as_mut().map(|squeeze| squeeze.feed(content));
        stops.push(squeezed.as_deref().unwrap_or(content))
    };
    // 图片的表示：缓存里有的直接用，没有的在工作线程上跑视觉编码器，一步一张
    let (mut encoded, mut reused) = (0usize, 0usize);
    if let Some(vision) = &model.vision {
        for (start, picture) in images {
            match media(model, vision, start, picture) {
                Ok((media, fresh)) => {
                    prepared.media.push(media);
                    encoded += usize::from(fresh);
                    reused += usize::from(!fresh);
                }
                Err(e) => {
                    println!("chat model={} result=error: {}", model.id, e.to_string().replace('\n', "\\n"));
                    ended_early("error");
                    let (status, body) = failed(&e);
                    let _ = request.respond(status, &body, &[]);
                    return;
                }
            }
        }
    }
    let (mut generation, mut answer) = match served.submit(prepared) {
        Ok(submitted) => submitted,
        Err(refusal) => {
            println!("chat model={} result=error: {}", model.id, refusal.message().replace('\n', "\\n"));
            ended_early(if refusal.status < 500 { "refused" } else { "error" });
            let _ = request.respond(refusal.status, &refusal.body, &[]);
            return;
        }
    };
    let (id, created) = (answer.id().to_string(), answer.created());
    // 带图片的请求读完提示词多一行：只有个数和大小，图片的内容、指纹不进日志
    let mut seen = model.vision.as_ref().filter(|_| encoded + reused > 0).map(|vision| {
        let kept = match vision.cache.enabled() {
            true => {
                let cache = vision.cache.stats();
                format!(
                    "; cache {} images, {:.1} MB, {} hits / {} misses since load",
                    cache.entries,
                    cache.bytes as f64 / (1 << 20) as f64,
                    cache.hits,
                    cache.misses
                )
            }
            false => String::new(),
        };
        format!(
            "chat {} images: {encoded} encoded, {reused} from the feature cache{kept}",
            &id[id.len().saturating_sub(6)..]
        )
    });
    let mut first: Option<f64> = None;
    let drafted = answer.drafted().cloned();
    let short = id.clone();
    let images = encoded + reused;
    // `cached`：从缓存接上的，和这个数准不准（[`let_go`]）
    let log = |result: &str, completion: usize, blank: usize, (cached, known): (usize, bool), first: Option<f64>| {
        use std::sync::atomic::Ordering::Relaxed;
        let total_ms = began.elapsed().as_secs_f64() * 1e3;
        running.finished(
            now(),
            Finished {
                kind: "chat",
                model: model.id.clone(),
                stream,
                prompt_tokens,
                cached_tokens: cached,
                cached_unknown: !known,
                completion_tokens: completion,
                blank_tokens: blank,
                images,
                first_ms: first.map(|seconds| seconds * 1e3),
                total_ms,
                result: result.to_string(),
                draft: drafted.as_ref().map(|drafted| Draft {
                    passes: drafted.passes.load(Relaxed).into(),
                    offered: drafted.offered.load(Relaxed).into(),
                    accepted: drafted.accepted.load(Relaxed).into(),
                }),
                ..Finished::default()
            },
        );
        if let Some(drafted) = &drafted {
            println!(
                "chat {} draft: {completion} tokens in {} passes, {}/{} drafted tokens accepted",
                &short[short.len().saturating_sub(6)..],
                drafted.passes.load(Relaxed),
                drafted.accepted.load(Relaxed),
                drafted.offered.load(Relaxed),
            );
        }
        model.given_back();
        println!(
            "chat model={} prompt={prompt_tokens} cached={cached} out={completion} blank={blank} first_ms={:.0} total_ms={:.0} result={result}",
            model.id,
            first.unwrap_or(0.0) * 1e3,
            total_ms,
        );
    };

    if !stream {
        let (mut thought, mut out, mut calls) = (String::new(), String::new(), Vec::new());
        let mut failure = None;
        let mut looked = Instant::now();
        loop {
            // 对端走了就停下这条请求（放掉 generation，批里就取消它），读提示词当中也是
            let token = match next(&mut generation, &mut looked, || request.gone() || crate::stopping()) {
                Came::Token(token) => token,
                Came::Ended => break,
                Came::Gone => {
                    log("cancelled", answer.completion_tokens(), blanks.count, let_go(&mut generation, LET_GO), first);
                    return;
                }
                Came::Failed(e) => {
                    failure = Some(failed(&e));
                    break;
                }
            };
            let piece = answer.take(text, token);
            // 格式到头了，这个 token 不是答复的
            if answer.done() {
                break;
            }
            first.get_or_insert_with(|| began.elapsed().as_secs_f64());
            running.token(now());
            if let Some(line) = seen.take() {
                println!("{line}");
            }
            match piece {
                Ok(Some(piece)) => {
                    blanks.saw(&piece.text);
                    thought.push_str(&piece.reasoning);
                    out.push_str(&content(&mut stops, &piece.content));
                    calls.extend(piece.calls);
                }
                Ok(None) => {}
                Err(e) => failure = Some(broken(&e.to_string())),
            }
            if stops.stopped() {
                answer.end();
            }
            if answer.done() || failure.is_some() {
                break;
            }
        }
        if let Some((status, body)) = failure {
            log("error", answer.completion_tokens(), blanks.count, let_go(&mut generation, LET_GO), first);
            let _ = request.respond(status, &body, &[]);
            return;
        }
        if !stops.stopped() {
            let rest = answer.rest(text);
            thought.push_str(&rest.reasoning);
            out.push_str(&content(&mut stops, &rest.content));
            out.push_str(&stops.finish());
            calls.extend(rest.calls);
        }
        let cached = generation.cached().unwrap_or(0);
        let closing = answer.close(generation.finish(), cached);
        let mut message = json!({"role": "assistant", "content": out});
        if !thought.is_empty() {
            message["reasoning_content"] = json!(thought);
        }
        if !calls.is_empty() {
            message["tool_calls"] = calls_json(&id, &calls, false);
        }
        let body = json!({
            "id": id, "object": "chat.completion", "created": created, "model": model.id,
            "choices": [{"index": 0, "message": message, "finish_reason": closing.finish_reason}],
            "usage": closing.usage,
        });
        // 结果定下来再记、再写。引擎已经在停、连接已经关了：答复送不出去，和出字中途看到要停一样记成取消
        if !request.settle() {
            log("cancelled", answer.completion_tokens(), blanks.count, (cached, true), first);
            return;
        }
        log(closing.finish_reason, answer.completion_tokens(), blanks.count, (cached, true), first);
        let _writing = model.writing();
        let _ = request.respond(200, &body, &[]);
        return;
    }

    // SSE：直接往连接上写，一块一个事件，写一块冲一块；写不进去（对端走了）就停下这条请求
    let mut writer = request.into_stream();
    let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
    if writer.write_all(head.as_bytes()).and_then(|_| writer.flush()).is_err() {
        return;
    }
    // 写的时候才借出去：没有东西可写（在读提示词）时拿它看对端还在不在
    let writer = &RefCell::new(writer);
    let chunk = move |data: &[u8]| -> bool {
        let framed = [format!("{:x}\r\n", data.len()).as_bytes(), data, b"\r\n"].concat();
        // 对端不收时会停在这里：卸载看得见这条请求是在写、不是在算（契约 §3）
        let _writing = model.writing();
        let mut writer = writer.borrow_mut();
        writer.write_all(&framed).and_then(|_| writer.flush()).is_ok()
    };
    let event = |delta: Value, finish: Option<&str>| -> Value {
        json!({
            "id": id, "object": "chat.completion.chunk", "created": created, "model": model.id,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        })
    };
    let mut send = |value: &Value| -> bool { chunk(format!("data: {value}\n\n").as_bytes()) };
    // 一段的各部分各发一块；都是空的不发
    let pieces =
        |send: &mut dyn FnMut(&Value) -> bool, reasoning: &str, content: &str, calls: &[(usize, ToolCall)]| -> bool {
            (reasoning.is_empty() || send(&event(json!({"reasoning_content": reasoning}), None)))
                && (content.is_empty() || send(&event(json!({"content": content}), None)))
                && (calls.is_empty() || send(&event(json!({"tool_calls": calls_json(&id, calls, true)}), None)))
        };
    if !send(&event(json!({"role": "assistant", "content": ""}), None)) {
        return;
    }
    let mut failure = None;
    let mut looked = Instant::now();
    loop {
        let token = match next(&mut generation, &mut looked, || writer.borrow().gone() || crate::stopping()) {
            Came::Token(token) => token,
            Came::Ended => break,
            Came::Gone => {
                log("cancelled", answer.completion_tokens(), blanks.count, let_go(&mut generation, LET_GO), first);
                return; // 放掉 generation，批里就取消这一条
            }
            Came::Failed(e) => {
                failure = Some(failed(&e));
                break;
            }
        };
        let piece = answer.take(text, token);
        // 格式到头了，这个 token 不是答复的
        if answer.done() {
            break;
        }
        first.get_or_insert_with(|| began.elapsed().as_secs_f64());
        running.token(now());
        if let Some(line) = seen.take() {
            println!("{line}");
        }
        let piece = match piece {
            Ok(Some(piece)) => piece,
            Ok(None) => continue,
            Err(e) => {
                failure = Some(broken(&e.to_string()));
                break;
            }
        };
        blanks.saw(&piece.text);
        let said = content(&mut stops, &piece.content);
        if !pieces(&mut send, &piece.reasoning, &said, &piece.calls) {
            log("cancelled", answer.completion_tokens(), blanks.count, let_go(&mut generation, LET_GO), first);
            return; // 放掉 generation，批里就取消这一条
        }
        if stops.stopped() {
            answer.end();
            break;
        }
    }
    if let Some((_, body)) = failure {
        log("error", answer.completion_tokens(), blanks.count, let_go(&mut generation, LET_GO), first);
        // 不发 [DONE]；发结束的空块，对端就知道这条答复到头了
        if send(&body) {
            chunk(b"");
        }
        return;
    }
    let (reasoning, said, calls) = match stops.stopped() {
        true => (String::new(), String::new(), Vec::new()),
        false => {
            let rest = answer.rest(text);
            (rest.reasoning, content(&mut stops, &rest.content) + &stops.finish(), rest.calls)
        }
    };
    let cached = generation.cached().unwrap_or(0);
    let closing = answer.close(generation.finish(), cached);
    // 结果定下来再记、再写。引擎已经在停、连接已经关了：最后几块送不出去，记成取消
    if !writer.borrow().settle() {
        log("cancelled", answer.completion_tokens(), blanks.count, (cached, true), first);
        return;
    }
    log(closing.finish_reason, answer.completion_tokens(), blanks.count, (cached, true), first);
    if !pieces(&mut send, &reasoning, &said, &calls) || !send(&event(json!({}), Some(closing.finish_reason))) {
        return;
    }
    if usage_chunk {
        let alone = json!({
            "id": id, "object": "chat.completion.chunk", "created": created, "model": model.id,
            "choices": [], "usage": closing.usage,
        });
        if !send(&alone) {
            return;
        }
    }
    // 借用结束以后才能再用 chunk：最后发 [DONE] 和结束的空块
    finish_stream(chunk);
}

fn finish_stream(mut chunk: impl FnMut(&[u8]) -> bool) {
    if chunk(b"data: [DONE]\n\n") {
        chunk(b"");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokens_of_white_space_alone_are_counted_in_a_held_answer() {
        let mut blanks = Blanks::new(true, false);
        for piece in ["{", "\n", "  ", "\"a\"", ": ", " ", "", "1", "\n}", "\n"] {
            blanks.saw(piece);
        }
        assert_eq!(blanks.count, 4);
    }

    #[test]
    fn nothing_is_counted_without_a_format_or_inside_the_reasoning() {
        let mut free = Blanks::new(false, false);
        free.saw("\n");
        assert_eq!(free.count, 0);
        let mut thinking = Blanks::new(true, true);
        for piece in ["想", "\n", "\n", "</th", "ink>", "\n\n", "{", " ", "}"] {
            thinking.saw(piece);
        }
        assert_eq!(thinking.count, 2);
    }
}

#[cfg(test)]
mod let_go_tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::mpsc::{channel, Receiver, RecvTimeoutError, Sender};
    use std::thread;

    /// 并批发到信箱里的
    enum Sent {
        Admitted(usize),
        Token,
        End,
        Failed,
    }

    /// 一个信箱，那一头（并批）由测试拿着：什么时候发什么、发不发，都由测试定
    struct Fake {
        events: Receiver<Sent>,
        cached: Option<usize>,
        cancelled: Arc<AtomicBool>,
    }

    impl Mailbox for Fake {
        fn cancel(&self) {
            self.cancelled.store(true, Ordering::SeqCst);
        }

        fn ended_within(&mut self, within: Duration) -> bool {
            let start = Instant::now();
            loop {
                match self.events.recv_timeout(within.saturating_sub(start.elapsed())) {
                    Ok(Sent::Admitted(cached)) => self.cached = Some(cached),
                    Ok(Sent::Token) => {}
                    Ok(Sent::End | Sent::Failed) | Err(RecvTimeoutError::Disconnected) => return true,
                    Err(RecvTimeoutError::Timeout) => return false,
                }
            }
        }

        fn cached(&self) -> Option<usize> {
            self.cached
        }
    }

    fn fake() -> (Fake, Sender<Sent>, Arc<AtomicBool>) {
        let (send, events) = channel();
        let cancelled = Arc::new(AtomicBool::new(false));
        (Fake { events, cached: None, cancelled: cancelled.clone() }, send, cancelled)
    }

    /// 并批那一头：等到这条请求被取消了（屏障），才做 `then`
    fn once_cancelled(cancelled: Arc<AtomicBool>, then: impl FnOnce() + Send + 'static) -> thread::JoinHandle<()> {
        thread::spawn(move || {
            let start = Instant::now();
            while !cancelled.load(Ordering::SeqCst) {
                assert!(start.elapsed() < Duration::from_secs(10), "这条请求一直没被取消");
                thread::sleep(Duration::from_millis(1));
            }
            then();
        })
    }

    /// 0.1.8 早先的两种读法，留着作对照：直接看手上的；不等地取一次再看
    fn read_at_once(mailbox: &Fake) -> usize {
        mailbox.cached().unwrap_or(0)
    }

    fn read_after_one_look(mailbox: &mut Fake) -> usize {
        mailbox.ended_within(Duration::ZERO);
        mailbox.cached().unwrap_or(0)
    }

    const LONG: Duration = Duration::from_secs(10);

    #[test]
    fn cancelled_before_it_was_admitted_is_a_known_zero() {
        let (mut mailbox, send, cancelled) = fake();
        // 并批看到取消，没排它就放掉了：信箱那一头关上，当中没有「排上了」
        let batcher = once_cancelled(cancelled, move || drop(send));
        assert_eq!(let_go(&mut mailbox, LONG), (0, true));
        batcher.join().unwrap();
    }

    #[test]
    fn admitted_but_not_yet_read_from_the_mailbox_is_told() {
        let (mut mailbox, send, cancelled) = fake();
        send.send(Sent::Admitted(7168)).unwrap();
        // 对照：消息已经在信箱里，直接看手上的读到的是 0
        assert_eq!(read_at_once(&mailbox), 0);
        let batcher = once_cancelled(cancelled, move || send.send(Sent::End).unwrap());
        assert_eq!(let_go(&mut mailbox, LONG), (7168, true));
        batcher.join().unwrap();
    }

    #[test]
    fn admitted_at_the_same_time_as_the_cancel_is_told() {
        // 对照：并批在这条请求被取消之后才发「排上了」（它那一轮先排、后看取消）。不等地取一次，取的时候还没有
        let (mut early, late, _) = fake();
        assert_eq!(read_after_one_look(&mut early), 0);
        late.send(Sent::Admitted(5)).unwrap();
        // 现在的：取消了取到结束，当中到的这一条取得到
        let (mut mailbox, send, cancelled) = fake();
        let batcher = once_cancelled(cancelled, move || {
            send.send(Sent::Admitted(5)).unwrap();
            thread::sleep(Duration::from_millis(50));
            send.send(Sent::End).unwrap();
        });
        assert_eq!(let_go(&mut mailbox, LONG), (5, true));
        batcher.join().unwrap();
    }

    #[test]
    fn a_batcher_that_does_not_answer_in_time_gives_an_unknown_and_is_not_waited_for() {
        let (mut mailbox, send, cancelled) = fake();
        let start = Instant::now();
        assert_eq!(let_go(&mut mailbox, Duration::from_millis(100)), (0, false));
        let took = start.elapsed();
        assert!(took >= Duration::from_millis(100) && took < Duration::from_secs(2), "{took:?}");
        assert!(cancelled.load(Ordering::SeqCst), "没等到也得是取消了的");
        drop(send);
    }

    #[test]
    fn what_is_already_known_is_not_waited_for() {
        let (mut mailbox, send, cancelled) = fake();
        mailbox.cached = Some(3);
        let start = Instant::now();
        assert_eq!(let_go(&mut mailbox, LONG), (3, true));
        assert!(start.elapsed() < Duration::from_secs(1));
        assert!(cancelled.load(Ordering::SeqCst));
        drop(send);
    }

    #[test]
    fn admitted_and_then_silent_is_still_told_after_the_wait() {
        let (mut mailbox, send, _) = fake();
        send.send(Sent::Admitted(6)).unwrap();
        assert_eq!(let_go(&mut mailbox, Duration::from_millis(100)), (6, true));
        drop(send);
    }

    #[test]
    fn a_request_that_failed_tells_what_it_took_or_a_known_zero() {
        let (mut mailbox, send, _) = fake();
        send.send(Sent::Admitted(9)).unwrap();
        send.send(Sent::Failed).unwrap();
        assert_eq!(let_go(&mut mailbox, LONG), (9, true));
        let (mut mailbox, send, _) = fake();
        send.send(Sent::Failed).unwrap();
        assert_eq!(let_go(&mut mailbox, LONG), (0, true));
    }

    #[test]
    fn tokens_handed_out_before_the_end_are_passed_over() {
        let (mut mailbox, send, _) = fake();
        for sent in [Sent::Admitted(4), Sent::Token, Sent::Token, Sent::Token, Sent::End] {
            send.send(sent).unwrap();
        }
        assert_eq!(let_go(&mut mailbox, LONG), (4, true));
    }
}
