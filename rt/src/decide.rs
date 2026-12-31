//! `POST /v1/decisions`（契约 §8）：选择题、是否题不让模型把答案写出来，读「下一个 token 是各个选项字母」的概率。
//!
//! 一道题是一条只出一个 token 的请求：提示词是对话加上这道题，并批的分数钩子在它出第一个 token 之前
//! 把那一行分数里各选项字母的概率读出来（[`Scores`]），出的那个 token 不用。
//!
//! 几道题一道一道交：第一道读完，对话那一段的状态留在前缀缓存里，后面的题从题面开始的位置接上，
//! 共同的开头只算一遍。留状态的位置和对话请求的是同一些（系统提示词结束处、每一轮的提示词结束处），
//! 所以系统提示相同的读概率请求和对话请求互相接得上；另外在题面开始的位置留一处。这一处只由对话和
//! 这道题自己决定，和同一条请求里别的题无关：一道题单独问和跟别的题一起问，读提示词分的是同样的几块。
use std::collections::{HashMap, HashSet};
use std::sync::mpsc::{channel, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use mlx_rt::serve::{BatchHandle, FrequencyPenalty as Frequency, Generation, HookRow, LogitsHook, Request as Generate};
use mlx_rt::{Array, Dtype};
use mlx_rt_chat::held::Constraints;
use mlx_rt_chat::Json;
use serde_json::{json, Map, Value};

use crate::http::Request;
use crate::metrics::{Finished, Metrics};
use crate::{chat, error, now, Engine, Loaded};

/// 选项最多 26 个：A 到 Z。
const LETTERS: usize = 26;

/// 等着读分数的一条请求。
struct Ask {
    /// 各选项字母的 token
    options: Vec<u32>,
    /// 读到了就发过去；这条请求走了（[`LogitsHook::ended`]）就放掉，等的那一头就知道没有了
    reply: Option<Sender<Vec<f32>>>,
}

#[derive(Default)]
struct Table {
    asks: HashMap<u64, Ask>,
    /// 并批已经没了：再来的请求不记
    closed: bool,
}

/// 读概率的请求，和并批的钩子里读分数的那一半。
#[derive(Clone, Default)]
pub struct Scores(Arc<Mutex<Table>>);

impl Scores {
    fn table(&self) -> MutexGuard<'_, Table> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// 交一条请求；它出第一个 token 之前，`options` 这几个 token 在整个词表里的概率从返回的那一头收。
    /// 请求没出 token 就结束了（出错、取消），那一头收到的是「断开」。
    fn submit(
        &self,
        batcher: &BatchHandle,
        request: Generate,
        options: Vec<u32>,
    ) -> mlx_rt::Result<(Generation, Receiver<Vec<f32>>)> {
        // 工作线程要等这把锁才问得到这条请求：问的时候它已经在表里
        let mut table = self.table();
        let generation = batcher.submit(request)?;
        let (reply, read) = channel();
        if !table.closed {
            table.asks.insert(generation.id(), Ask { options, reply: Some(reply) });
        }
        Ok((generation, read))
    }

    fn wants(&self, request: u64) -> bool {
        self.table().asks.contains_key(&request)
    }

    /// 这一步的分数里，等着读的请求第一个 token 的那几行：各选项的概率读出来发走。
    /// 读不出来的不让这一步失败（同一步里还有别的请求）：放掉发的那一头，那条请求答 500。
    fn read(&self, rows: &[HookRow], logits: &Array) {
        let mut table = self.table();
        if table.asks.is_empty() {
            return;
        }
        let width = logits.shape().last().copied().unwrap_or(0);
        for (at, row) in rows.iter().enumerate() {
            if row.generated != 0 {
                continue;
            }
            let Some(ask) = table.asks.get_mut(&row.request) else { continue };
            let Some(reply) = ask.reply.take() else { continue };
            if let Ok(picked) = probabilities(logits, at as i32, width, &ask.options) {
                let _ = reply.send(picked);
            }
        }
    }

    fn ended(&self, request: u64) {
        self.table().asks.remove(&request);
    }

    fn close(&self) {
        let mut table = self.table();
        table.closed = true;
        table.asks.clear();
    }
}

/// `logits`（`[行, 词表]`）第 `row` 行在整个词表上的 softmax 里，`tokens` 这几个的概率。
fn probabilities(logits: &Array, row: i32, width: i32, tokens: &[u32]) -> mlx_rt::Result<Vec<f32>> {
    let scores = logits.slice(&[row, 0], &[row + 1, width], &[1, 1])?.astype(Dtype::Float32)?;
    let tokens: Vec<i32> = tokens.iter().map(|&token| token as i32).collect();
    let picked = scores.softmax(-1)?.take(&Array::from_i32(&tokens, &[tokens.len() as i32])?, 1)?;
    picked.to_vec_f32()
}

/// 并批的分数钩子：读概率的请求读分数，带 `frequency_penalty` 的请求减分数（[`Frequency`]），
/// 带 `response_format` 的请求照旧归 [`Constraints`]。先减再遮：语法不许出的 token 减了也还是不许出。
pub struct Hook {
    constraints: Constraints,
    scores: Scores,
    frequency: Frequency,
}

impl Hook {
    pub fn new(constraints: Constraints, scores: Scores, frequency: Frequency) -> Hook {
        Hook { constraints, scores, frequency }
    }
}

impl LogitsHook for Hook {
    fn logits(&mut self, rows: &[HookRow], logits: Array) -> mlx_rt::Result<Array> {
        self.scores.read(rows, &logits);
        self.constraints.logits(rows, logits)
    }

    fn logits_after(&mut self, rows: &[HookRow], seen: &[&[u32]], logits: Array) -> mlx_rt::Result<Array> {
        self.scores.read(rows, &logits);
        let logits = self.frequency.apply(rows, seen, logits)?;
        self.constraints.logits_after(rows, seen, logits)
    }

    fn wants(&self, request: u64) -> bool {
        self.scores.wants(request) || self.frequency.wants(request) || self.constraints.wants(request)
    }

    fn checks_proposed(&self, request: u64) -> bool {
        match self.constraints.wants(request) {
            true => self.constraints.checks_proposed(request),
            false => self.frequency.wants(request),
        }
    }

    fn admits(&mut self, request: u64, seen: &[u32], proposed: &[u32]) -> usize {
        match self.constraints.wants(request) {
            true => self.constraints.admits(request, seen, proposed),
            // 只带 `frequency_penalty` 的：猜的 token 哪个都能出
            false => proposed.len(),
        }
    }

    fn expects(&mut self, request: u64, seen: &[u32], most: usize) -> Vec<u32> {
        match self.constraints.wants(request) {
            true => self.constraints.expects(request, seen, most),
            false => Vec::new(),
        }
    }

    fn ended(&mut self, request: u64) {
        self.scores.ended(request);
        self.frequency.ended(request);
        self.constraints.ended(request);
    }
}

impl Drop for Hook {
    /// 并批没了，钩子不会再被问：还在等分数的都放掉。
    fn drop(&mut self) {
        self.scores.close();
    }
}

/// 一道题：提示词、各选项字母的 token，答的时候用的 id。
struct Question {
    id: String,
    /// 选择题各选项的 id；是否题没有
    options: Option<Vec<String>>,
    prompt: Vec<u32>,
    tokens: Vec<u32>,
    /// 提示词里留状态的位置
    snapshots: Vec<u32>,
}

struct Asked {
    questions: Vec<Question>,
    /// `usage.prompt_tokens`：几道题共同的开头算一遍，加上各道题自己的那一段
    prompt_tokens: usize,
    /// 几道题共同的开头有多长
    shared: usize,
}

/// 把一道题写成接在对话后面的一段话。
fn block(question: &str, options: &[String]) -> String {
    let mut text = format!("{question}\n\n");
    for (i, option) in options.iter().enumerate() {
        text.push_str(&format!("{}. {option}\n", letter(i)));
    }
    text + "\n只回答一个字母。"
}

fn letter(index: usize) -> String {
    char::from(b'A' + index as u8).to_string()
}

/// 请求里的消息：每条是对象；分段的 `content` 只收文字，拼成一个字符串，`null` 当空的。
fn messages(body: &Json) -> Result<Vec<Json>, String> {
    let list = match body.get("messages") {
        Some(Json::Array(list)) if !list.is_empty() => list,
        _ => return Err("`messages` is a list with at least one message".into()),
    };
    let mut out = Vec::with_capacity(list.len());
    for message in list {
        let Json::Object(fields) = message else { return Err("a message is an object".into()) };
        let mut fields = fields.clone();
        for (_, value) in fields.iter_mut().filter(|(name, _)| name == "content") {
            match value {
                Json::Array(parts) => {
                    let mut text = String::new();
                    for part in parts.iter() {
                        if part.get("type").and_then(Json::as_str) != Some("text") {
                            return Err("the messages of a decision are text only".into());
                        }
                        text.push_str(part.get("text").and_then(Json::as_str).unwrap_or_default());
                    }
                    *value = Json::String(text);
                }
                Json::Null => *value = Json::String(String::new()),
                _ => {}
            }
        }
        out.push(Json::Object(fields));
    }
    Ok(out)
}

/// 对话后面接上一道题：接在最后一条用户消息后面；最后一条不是用户消息就另起一条。
fn asking(messages: &[Json], ask: &str) -> Vec<Json> {
    let mut turn = messages.to_vec();
    let user = turn.last().and_then(|last| last.get("role")).and_then(Json::as_str) == Some("user");
    match turn.last_mut() {
        Some(Json::Object(fields)) if user => {
            let before = fields.iter().find(|(name, _)| name == "content").and_then(|(_, value)| value.as_str());
            let content = Json::String(format!("{}\n\n{ask}", before.unwrap_or_default()));
            match fields.iter_mut().find(|(name, _)| name == "content") {
                Some((_, value)) => *value = content,
                None => fields.push(("content".to_string(), content)),
            }
        }
        _ => turn.push(Json::Object(vec![
            ("role".to_string(), Json::String("user".to_string())),
            ("content".to_string(), Json::String(ask.to_string())),
        ])),
    }
    turn
}

/// 交给对话模板的请求：消息，和请求的 `chat_template_kwargs`（`enable_thinking` 固定为假：要的是紧接着的
/// 那个 token，不能先思考）。
fn templated(turn: Vec<Json>, body: &Json) -> Json {
    let mut kwargs: Vec<(String, Json)> = match body.get("chat_template_kwargs") {
        Some(Json::Object(fields)) => fields.iter().filter(|(name, _)| name != "enable_thinking").cloned().collect(),
        _ => Vec::new(),
    };
    kwargs.push(("enable_thinking".to_string(), Json::Bool(false)));
    Json::Object(vec![
        ("messages".to_string(), Json::Array(turn)),
        ("chat_template_kwargs".to_string(), Json::Object(kwargs)),
    ])
}

/// 两串 token 开头有多少个一样。
fn same_start(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(a, b)| a == b).count()
}

/// 几道题提示词共同的开头有多长（每道题至少留一个 token 不算进去）。
fn shared_prefix(prompts: &[&[u32]]) -> usize {
    let Some(first) = prompts.first() else { return 0 };
    let shortest = prompts.iter().map(|prompt| prompt.len().saturating_sub(1)).min().unwrap_or(0);
    prompts.iter().skip(1).map(|prompt| same_start(first, prompt)).fold(shortest, usize::min)
}

/// 一道题的选项：各选项的 id（是否题没有）和文字。
fn options(question: &Json) -> Result<(Option<Vec<String>>, Vec<String>), String> {
    let list = match question.get("options") {
        None | Some(Json::Null) => return Ok((None, vec!["是".to_string(), "否".to_string()])),
        Some(Json::Array(list)) if (2..=LETTERS).contains(&list.len()) => list,
        Some(_) => return Err(format!("`options` has 2 to {LETTERS} entries")),
    };
    let (mut ids, mut texts) = (Vec::with_capacity(list.len()), Vec::with_capacity(list.len()));
    for (i, option) in list.iter().enumerate() {
        let text = option.get("text").and_then(Json::as_str).or(option.as_str()).filter(|text| !text.is_empty());
        texts.push(text.ok_or("an option is a string, or an object with `text`")?.to_string());
        ids.push(option.get("id").and_then(Json::as_str).map_or_else(|| letter(i), str::to_string));
    }
    if ids.iter().collect::<HashSet<_>>().len() != ids.len() {
        return Err("the ids of a question's options differ".into());
    }
    Ok((Some(ids), texts))
}

/// 读一条请求、核一遍：不对的是 400；分词器把选项字母分成几个 token 的模型读不了，是 500。
fn prepare(model: &Loaded, body: &Json) -> Result<Asked, (u16, String)> {
    let bad = |message: String| (400u16, message);
    let messages = messages(body).map_err(bad)?;
    let list = match body.get("questions") {
        Some(Json::Array(list)) if !list.is_empty() => list,
        _ => return Err(bad("`questions` is a list with at least one question".into())),
    };
    // 题面开始的位置：对话后面换一道别的题，看提示词从哪里开始不一样（只由对话和这道题自己决定）
    let probe =
        model.served.text().request_prompt(&templated(asking(&messages, "\u{1}"), body)).ok().map(|(prompt, _)| prompt);
    let mut letters: Vec<u32> = Vec::new();
    let mut questions = Vec::with_capacity(list.len());
    for (n, question) in list.iter().enumerate() {
        let text = question.get("question").and_then(Json::as_str).filter(|text| !text.is_empty());
        let text = text.ok_or_else(|| bad("a question has a `question`".into()))?;
        let id = question.get("id").and_then(Json::as_str).map_or_else(|| n.to_string(), str::to_string);
        let (ids, texts) = options(question).map_err(bad)?;
        let request = templated(asking(&messages, &block(text, &texts)), body);
        let (prompt, _) =
            model.served.text().request_prompt(&request).map_err(|e| bad(format!("the chat template: {e}")))?;
        if prompt.is_empty() {
            return Err(bad("the prompt is empty".into()));
        }
        while letters.len() < texts.len() {
            let letter = letter(letters.len());
            match model.served.text().encode(&letter).map_err(|e| (500, e.to_string()))?.as_slice() {
                [token] => letters.push(*token),
                tokens => {
                    let message = format!(
                        "the tokenizer writes {letter} in {} tokens: its probability cannot be read",
                        tokens.len()
                    );
                    return Err((500, message));
                }
            }
        }
        let mut snapshots = model.served.points(&request, &prompt);
        if let Some(start) =
            probe.as_ref().map(|probe| same_start(probe, &prompt)).filter(|&at| at > 0 && at < prompt.len())
        {
            snapshots.push(start as u32);
        }
        snapshots.sort_unstable();
        snapshots.dedup();
        questions.push(Question { id, options: ids, prompt, tokens: letters[..texts.len()].to_vec(), snapshots });
    }
    if questions.iter().map(|question| &question.id).collect::<HashSet<_>>().len() != questions.len() {
        return Err(bad("the ids of the questions differ".into()));
    }
    let prompts: Vec<&[u32]> = questions.iter().map(|question| question.prompt.as_slice()).collect();
    let shared = shared_prefix(&prompts);
    let prompt_tokens = shared + prompts.iter().map(|prompt| prompt.len() - shared).sum::<usize>();
    Ok(Asked { questions, prompt_tokens, shared })
}

/// 一道题的答案：选择题是各选项的概率（加起来是 1）和其中最大的；是否题是「是」的概率。
/// `picked` 是各选项字母在整个词表里的概率，加起来是 `mass`。
fn answer(id: &str, options: Option<&[String]>, picked: &[f32]) -> Value {
    let mass: f64 = picked.iter().map(|&p| f64::from(p)).sum();
    let share = |p: f32| match mass > 0.0 {
        true => f64::from(p) / mass,
        false => 1.0 / picked.len().max(1) as f64,
    };
    let mut out = json!({"id": id, "mass": mass});
    match options {
        Some(ids) => {
            let mut best = 0;
            for (i, p) in picked.iter().enumerate() {
                if *p > picked[best] {
                    best = i;
                }
            }
            out["choice"] = json!(ids.get(best));
            let each: Map<String, Value> =
                ids.iter().zip(picked).map(|(id, &p)| (id.clone(), json!(share(p)))).collect();
            out["probabilities"] = Value::Object(each);
        }
        None => out["probability"] = json!(picked.first().map_or(0.0, |&p| share(p))),
    }
    out
}

pub fn serve(engine: &Arc<Engine>, request: Request, text: String) {
    let reply = |request: Request, status: u16, body: Value| {
        let _ = request.respond(status, &body, &[]);
    };
    let body = match Json::parse(&text) {
        Ok(body @ Json::Object(_)) => body,
        _ => return reply(request, 400, error("the body is not a JSON object")),
    };
    let name = body.get("model").and_then(Json::as_str).unwrap_or("");
    // 短名指的是清单里的那个模型（契约 §3）；没加载时照请求里写的名字说
    let Some(model) =
        engine.models.lock().unwrap().get(&crate::names::resolve(&engine.options.model_dir, name)).cloned()
    else {
        return reply(request, 400, error(&format!("model {name} is not loaded")));
    };
    let asked = match prepare(&model, &body) {
        Ok(asked) => asked,
        Err((status, message)) => return reply(request, status, error(&message)),
    };
    drop((body, text));
    decide(&engine.metrics, &model, request, asked)
}

/// 一条不要了的读概率请求报的「从缓存接上的」：第一道题读完时定下来的那个数；第一道题还没读完的，
/// 看手上这条请求接上了多少（[`chat::let_go`]），不超过各题共同的开头。
fn first_taken(cached: Option<usize>, generation: &mut impl chat::Mailbox, shared: usize) -> (usize, bool) {
    match cached {
        Some(cached) => (cached, true),
        None => {
            let (taken, known) = chat::let_go(generation, chat::LET_GO);
            (taken.min(shared), known)
        }
    }
}

fn decide(metrics: &Metrics, model: &Loaded, request: Request, asked: Asked) {
    let began = Instant::now();
    let running = metrics.begin(now(), "decide", &model.id, false);
    let Asked { questions, prompt_tokens, shared } = asked;
    let count = questions.len();
    // `read` 是真读了的 token 数：后面的题从前面的题留下的状态接上，共同的开头不再读
    // `cached`：从缓存接上的，和这个数准不准（[`chat::let_go`]）
    let log = |result: &str, (cached, known): (usize, bool), read: usize| {
        model.given_back();
        let total_ms = began.elapsed().as_secs_f64() * 1e3;
        println!(
            "decide model={} questions={count} prompt={prompt_tokens} cached={cached} read={read} total_ms={total_ms:.0} result={result}",
            model.id,
        );
        running.finished(
            now(),
            Finished {
                kind: "decide",
                model: model.id.clone(),
                prompt_tokens,
                cached_tokens: cached,
                cached_unknown: !known,
                questions: count,
                total_ms,
                result: result.to_string(),
                ..Finished::default()
            },
        );
    };
    let (mut answers, mut cached, mut first, mut read_tokens) = (Vec::with_capacity(count), None, None, 0usize);
    for question in questions {
        let Question { id, options, prompt, tokens, snapshots } = question;
        // 一个 token，不取样：要的只是它前面那一行分数
        let length = prompt.len();
        let mut submit = Generate::new(prompt, 1);
        submit.snapshots = snapshots;
        let (mut generation, read) = match model.scores.submit(&model.batcher, submit, tokens) {
            Ok(submitted) => submitted,
            Err(e) => {
                // 没交上去：什么也没接
                log("error", (cached.unwrap_or(0), true), read_tokens);
                let (status, body) = chat::failed(&e);
                let _ = request.respond(status, &body, &[]);
                return;
            }
        };
        first.get_or_insert(generation.id());
        // 等分数的时候看着对端：关了连接就是取消（放掉 generation，批里就停下这一条）；引擎要停了也一样
        let picked = loop {
            match read.recv_timeout(Duration::from_millis(100)) {
                Ok(picked) => break Some(picked),
                Err(RecvTimeoutError::Disconnected) => break None,
                Err(RecvTimeoutError::Timeout) if request.gone() || crate::stopping() => {
                    // 第一道题读到一半就走的：它从缓存接上的照实记，不因为没读完记成 0。「排上了、接上多少」
                    // 在它的信箱里，这里一直在等分数、还没取，还可能正好和取消同时到：取消了取到它结束再看
                    let taken = first_taken(cached, &mut generation, shared);
                    drop(generation);
                    return log("cancelled", taken, read_tokens);
                }
                Err(RecvTimeoutError::Timeout) => {}
            }
        };
        // 读到头：这条请求的提示词留在前缀缓存里，没读成的在这里报错
        let failure = generation.by_ref().find_map(Result::err);
        let failed = match (failure, picked) {
            (Some(e), _) => Err(chat::failed(&e)),
            (None, None) => Err(chat::broken("the scores of a question were not read")),
            (None, Some(picked)) => Ok(picked),
        };
        let picked = match failed {
            Ok(picked) => picked,
            Err((status, body)) => {
                log("error", first_taken(cached, &mut generation, shared), read_tokens);
                let _ = request.respond(status, &body, &[]);
                return;
            }
        };
        // 报的是第一道题接上的：后面的题接的是这条请求自己刚留下的
        let resumed = generation.cached().unwrap_or(0);
        read_tokens += length.saturating_sub(resumed);
        cached.get_or_insert(resumed.min(shared));
        answers.push(answer(&id, options.as_deref(), &picked));
    }
    let cached = cached.unwrap_or(0);
    let body = json!({
        "id": format!("decision-{}", first.unwrap_or(0)), "object": "decision", "created": now(), "model": model.id,
        "answers": answers,
        "usage": {"prompt_tokens": prompt_tokens, "prompt_tokens_details": {"cached_tokens": cached}},
    });
    // 结果定下来再记、再写。引擎已经在停、连接已经关了：答复送不出去，记成取消
    if !request.settle() {
        return log("cancelled", (cached, true), read_tokens);
    }
    log("ok", (cached, true), read_tokens);
    let _ = request.respond(200, &body, &[]);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(text: &str) -> Json {
        Json::parse(text).unwrap()
    }

    #[test]
    fn a_question_is_written_with_its_options_by_letter() {
        let options = ["需要回复".to_string(), "归档".to_string()];
        assert_eq!(
            block("这封邮件怎么处理？", &options),
            "这封邮件怎么处理？\n\nA. 需要回复\nB. 归档\n\n只回答一个字母。"
        );
        assert_eq!(letter(25), "Z");
    }

    #[test]
    fn a_question_goes_after_the_last_user_message_or_in_one_of_its_own() {
        let said = messages(&parse(r#"{"messages":[{"role":"system","content":"s"},{"role":"user","content":"u"}]}"#))
            .unwrap();
        let turn = asking(&said, "q");
        assert_eq!(turn.len(), 2);
        assert_eq!(turn[1].get("content").and_then(Json::as_str), Some("u\n\nq"));
        let said =
            messages(&parse(r#"{"messages":[{"role":"user","content":"u"},{"role":"assistant","content":"a"}]}"#))
                .unwrap();
        let turn = asking(&said, "q");
        assert_eq!(turn.len(), 3);
        assert_eq!(turn[2].get("role").and_then(Json::as_str), Some("user"));
        assert_eq!(turn[2].get("content").and_then(Json::as_str), Some("q"));
    }

    #[test]
    fn messages_are_text() {
        let parts = r#"{"messages":[{"role":"user","content":[{"type":"text","text":"a"},{"type":"text","text":"b"}]},{"role":"assistant","content":null}]}"#;
        let said = messages(&parse(parts)).unwrap();
        assert_eq!(said[0].get("content").and_then(Json::as_str), Some("ab"));
        assert_eq!(said[1].get("content").and_then(Json::as_str), Some(""));
        assert!(messages(&parse(r#"{"messages":[]}"#)).is_err());
        assert!(messages(&parse(r#"{"messages":["hi"]}"#)).is_err());
        assert!(messages(&parse(r#"{}"#)).is_err());
        let image = r#"{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,AA=="}}]}]}"#;
        assert!(messages(&parse(image)).is_err());
    }

    #[test]
    fn thinking_is_off_whatever_the_request_says() {
        let body = parse(r#"{"chat_template_kwargs":{"enable_thinking":true,"preserve_thinking":false}}"#);
        let request = templated(Vec::new(), &body);
        let kwargs = request.get("chat_template_kwargs").unwrap();
        assert_eq!(kwargs.get("enable_thinking"), Some(&Json::Bool(false)));
        assert_eq!(kwargs.get("preserve_thinking"), Some(&Json::Bool(false)));
        let Json::Object(fields) = kwargs else { panic!("not an object") };
        assert_eq!(fields.len(), 2);
    }

    #[test]
    fn options_are_two_to_twenty_six_with_ids_that_differ() {
        assert_eq!(options(&parse(r#"{"question":"q"}"#)).unwrap(), (None, vec!["是".to_string(), "否".to_string()]));
        let (ids, texts) =
            options(&parse(r#"{"options":[{"id":"reply","text":"回复"},"归档",{"text":"不管"}]}"#)).unwrap();
        assert_eq!(ids.unwrap(), ["reply", "B", "C"]);
        assert_eq!(texts, ["回复", "归档", "不管"]);
        assert!(options(&parse(r#"{"options":["只有一个"]}"#)).is_err());
        assert!(options(&parse(r#"{"options":"是"}"#)).is_err());
        assert!(options(&parse(r#"{"options":[{"id":"a","text":"x"},{"id":"a","text":"y"}]}"#)).is_err());
        assert!(options(&parse(r#"{"options":["x",{"id":"y"}]}"#)).is_err());
        let many: Vec<String> = (0..27).map(|i| format!("\"{i}\"")).collect();
        assert!(options(&parse(&format!(r#"{{"options":[{}]}}"#, many.join(",")))).is_err());
    }

    #[test]
    fn the_shared_start_leaves_every_question_a_token() {
        assert_eq!(shared_prefix(&[&[1, 2, 3, 4], &[1, 2, 3, 5, 6], &[1, 2, 9]]), 2);
        assert_eq!(shared_prefix(&[&[1, 2, 3]]), 2);
        assert_eq!(shared_prefix(&[&[1, 2, 3], &[1, 2, 3, 4]]), 2);
        assert_eq!(shared_prefix(&[]), 0);
    }

    #[test]
    fn an_answer_shares_the_mass_among_its_options() {
        let ids = ["reply".to_string(), "archive".to_string()];
        let chosen = answer("action", Some(&ids), &[0.6, 0.2]);
        assert_eq!(chosen["choice"], "reply");
        assert!((chosen["probabilities"]["reply"].as_f64().unwrap() - 0.75).abs() < 1e-6);
        assert!((chosen["probabilities"]["archive"].as_f64().unwrap() - 0.25).abs() < 1e-6);
        assert!((chosen["mass"].as_f64().unwrap() - 0.8).abs() < 1e-6);
        let yes = answer("suspicious", None, &[0.1, 0.3]);
        assert!((yes["probability"].as_f64().unwrap() - 0.25).abs() < 1e-6);
        assert!(yes.get("choice").is_none());
        // 模型一点都不想答选项：各选项平分，`mass` 是 0
        let none = answer("x", None, &[0.0, 0.0]);
        assert_eq!(none["probability"], 0.5);
        assert_eq!(none["mass"], 0.0);
    }
}
