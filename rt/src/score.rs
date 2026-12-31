//! 打分工作进程（`docs/workers.md`）：用一个小的续写模型按行协议给候选打分、做联想和续写。
//!
//! ```text
//! 入：{"ctx": "前文", "cands": ["候选一", …]}                出：{"lp": [log 概率之和, …], "ms", "hit", "path"}
//! 入：{"op": "ping"}                                          出：{"ok": true, …内存}
//! 入：{"op": "predict", "ctx", "k": 8, "n": 6}                出：{"cont": [[文字, 总 log 概率, 首 token 文字, 它的 log 概率], …], "ms", "hit", "path"}
//! 入：{"op": "continue", "ctx", "k": 8, "max_tokens": 6, "stop": […]}
//!                                                             出：{"branches": [{"tokens": [{"text", "logprob"}, …], "finish"}, …], "ms", "hit", "path"}
//! ```
//!
//! 模型在 mlx-rt 的并批里跑：
//!
//! - 走到前文末尾：一条只出一个 token 的请求，并批的分数钩子（[`Hook`]）在它出 token 之前把那一行的 log 概率
//!   （整个词表）读回来。这一行跟着前文留着（[`Scorer::firsts`]）：同一条前文再来不用再算。每个候选的头一个
//!   token、联想和续写的各个开头都从这一行取，候选只有一个 token 的请求到这里就答完了。
//! - 候选剩下的 token：两个 token 以上的候选各交一条打分请求（[`BatchHandle::score`]），一起交、并在同一步里：
//!   各自从前文最后一个整块的末尾接上，末尾那几个 token 连同候选一段读完，不出字、不是一步一个 token。
//!   头一个 token 的数仍用上面那一行的（见 [`Scorer::score`]）。
//! - 联想、续写的各支：每支一行，提示词是前文加这一支的开头，贪心地出，钩子每一步读出的那个 token 的 log 概率；
//!   到头了的那一支就撤。
//!
//! 前文算过的部分留在并批的前缀缓存里，按 [`BLOCK`] 个 token 一块存：后面的请求（候选的打分请求、各支、接着往下
//! 写的前文）从块的边界接上，不满一块的那几个 token 重读。`hit` 照 Swift 版的规则给：最近 `--snapshots` 条前文里有一条是这次前文的
//! 开头（[`Recent`]）；它说的是「有没有可接的」，真接上多少由并批的缓存定（见 `rt/README.md`）。
use std::collections::{HashMap, VecDeque};
use std::path::Path;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use mlx_rt::serve::{BatchHandle, Batcher, BatcherOptions, Generation, HookRow, LogitsHook, Request, ScoreRequest};
use mlx_rt::{eval_all, memory, Array, ChunkSize, Dtype, Priority, Step, Worker};
use mlx_rt_chat::{markers, Text};
use mlx_rt_models::qwen4;
use serde_json::Value;

use crate::lines::{self, int, number, quote, Replies};
use crate::plugin::Chosen;
use crate::{models, Failure};

/// 文字里出现了停止串里任何一个（空串不算）。
fn hit_stop(text: &str, stop: &[String]) -> bool {
    stop.iter().any(|stop| !stop.is_empty() && text.contains(stop.as_str()))
}

/// 所有请求的前文前面都加一个换行再分词
const PREFIX: &str = "\n";
/// 联想遇到这些字就停
const STOP_CHARS: &str = "，。！？、；：,.!?;:\n\r\t 　“”‘’\"'（）()《》【】[]";
/// 联想一支最多几个字
const CHARS: usize = 6;
/// 前缀缓存一块几个 token：前文从块的边界接上，块小，末尾重读的就少；太小（1）每个 token 一块，长前文反而慢
const BLOCK: i32 = 8;
/// 一批最多几条（两个 token 以上的候选、各支）；多出来的排着
const ROWS: usize = 64;
/// 前缀缓存里每条前文算多少字节（`--snapshots` 乘它是缓存的上限）：量到的一处状态 20 MB，一个 token 的块 12 KB
const BYTES_PER_CONTEXT: usize = 24 << 20;
/// 并批起来时每条前文备几块：留着的前文占的块不算「在用」，块用完了并批先拿它们、不先加块，所以备的块数就是
/// 留得住多少 token 的前文。48 块是 384 个 token，一条前文 24 MB 里状态以外的那 4 MB 上下
const BLOCKS_PER_CONTEXT: usize = 48;
const USAGE: &str = "Usage: luoke-engine score-worker <model directory> [--snapshots 16] [--cache-mb 1024] [--backend mlx] [--revocations <file>]";

/// 一条请求要钩子读什么。
#[derive(Debug)]
enum Want {
    /// 头一步：整个词表的 log 概率
    Row,
    /// 每一步：分数最高的那个 token 的 log 概率
    Greedy,
}

/// 钩子给一条请求读到的。
#[derive(Debug, Default)]
struct Read {
    lps: Vec<f32>,
    /// 读的时候 MLX 报了错：这条请求的数不能用
    failed: bool,
}

struct Ask {
    want: Want,
    read: Read,
}

/// 等着读分数的请求，和并批的钩子里读分数的那一半。
#[derive(Clone, Default)]
struct Asks(Arc<Mutex<HashMap<u64, Ask>>>);

impl Asks {
    fn table(&self) -> MutexGuard<'_, HashMap<u64, Ask>> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// 交一条请求，钩子照 `want` 读。
    fn submit(&self, batcher: &BatchHandle, request: Request, want: Want) -> mlx_rt::Result<Asked> {
        // 工作线程要等这把锁才问得到这条请求：问的时候它已经在表里
        let mut table = self.table();
        let generation = batcher.submit(request)?;
        table.insert(generation.id(), Ask { want, read: Read::default() });
        Ok(Asked { generation, asks: self.clone() })
    }
}

/// 交上去的一条请求；放掉就取消，钩子不再读它。
struct Asked {
    generation: Generation,
    asks: Asks,
}

impl Asked {
    /// 等它出完，拿钩子读到的。
    fn finish(mut self) -> mlx_rt::Result<Read> {
        for token in self.generation.by_ref() {
            token?;
        }
        let read = self.asks.table().remove(&self.generation.id()).map(|ask| ask.read).unwrap_or_default();
        match read.failed {
            true => Err(mlx_rt::Error::new("the scores could not be read")),
            false => Ok(read),
        }
    }

    /// 等下一个 token：它和它的 log 概率（钩子在并批挑它之前读的）。
    fn next(&mut self, step: usize) -> mlx_rt::Result<(u32, f32)> {
        let token = self.generation.next().ok_or_else(|| mlx_rt::Error::new("the generation ended early"))??;
        let table = self.asks.table();
        let read = table.get(&self.generation.id()).map(|ask| &ask.read);
        match read.filter(|read| !read.failed).and_then(|read| read.lps.get(step)) {
            Some(&lp) => Ok((token, lp)),
            None => Err(mlx_rt::Error::new("the scores could not be read")),
        }
    }
}

impl Drop for Asked {
    fn drop(&mut self) {
        self.asks.table().remove(&self.generation.id());
    }
}

/// `logits`（`[行, 词表]`）每一行的 log 概率，float32。
fn log_probabilities(logits: &Array) -> mlx_rt::Result<Array> {
    let wide = logits.astype(Dtype::Float32)?;
    wide.sub(&wide.logsumexp(Some(-1), true)?)
}

/// 并批的分数钩子：给表里的请求读分数，分数本身不改。
struct Hook(Asks);

impl Hook {
    /// 读这一步的分数。
    fn read(table: &mut HashMap<u64, Ask>, rows: &[HookRow], logits: &Array) -> mlx_rt::Result<()> {
        let lp = log_probabilities(logits)?;
        let greedy = |ask: &&mut Ask| matches!(ask.want, Want::Greedy);
        // 每一步都读的那几行：一次取回
        if rows.iter().any(|row| table.get_mut(&row.request).filter(greedy).is_some()) {
            let best = lp.max(Some(-1), false)?;
            eval_all(&[&best])?;
            let best = best.to_vec_f32()?;
            for (at, row) in rows.iter().enumerate() {
                if let Some(ask) = table.get_mut(&row.request).filter(greedy) {
                    ask.read.lps.push(*best.get(at).ok_or_else(|| mlx_rt::Error::new("fewer rows than requests"))?);
                }
            }
        }
        // 只读头一步的那几行
        for (at, row) in rows.iter().enumerate() {
            if row.generated != 0 {
                continue;
            }
            if let Some(ask) = table.get_mut(&row.request).filter(|ask| matches!(ask.want, Want::Row)) {
                ask.read.lps = lp.at(0, at as i32)?.to_vec_f32()?;
            }
        }
        Ok(())
    }
}

impl LogitsHook for Hook {
    fn logits(&mut self, rows: &[HookRow], logits: Array) -> mlx_rt::Result<Array> {
        let mut table = self.0.table();
        if !rows.iter().any(|row| table.contains_key(&row.request)) {
            return Ok(logits);
        }
        // 读不出来的不让这一步失败（别的请求照常走）：这一步里要读的请求都记成读坏了
        if Hook::read(&mut table, rows, &logits).is_err() {
            for row in rows {
                if let Some(ask) = table.get_mut(&row.request) {
                    ask.read.failed = true;
                }
            }
        }
        Ok(logits)
    }

    fn wants(&self, request: u64) -> bool {
        self.0.table().contains_key(&request)
    }
}

/// 最近几条前文（走到过的 token 串），越靠后越是最近用过的。`hit` 照它给：有一条是这次前文的开头。
struct Recent {
    keys: VecDeque<Vec<u32>>,
    limit: usize,
}

impl Recent {
    fn new(limit: usize) -> Recent {
        Recent { keys: VecDeque::new(), limit: limit.max(1) }
    }

    /// 留着的前文里是 `tokens` 开头的那几条各自留状态的位置（它最后一个 token 之前；并批再取整到块的边界）。
    fn ends(&self, tokens: &[u32]) -> Vec<u32> {
        self.keys
            .iter()
            .filter(|key| key.len() > 1 && tokens.starts_with(key))
            .map(|key| key.len() as u32 - 1)
            .collect()
    }

    /// 留着的前文里最长的、是 `tokens` 开头的那一条：有就挪到最后（最近用过）。返回有没有。
    fn touch(&mut self, tokens: &[u32]) -> bool {
        let mut best: Option<usize> = None;
        for (at, key) in self.keys.iter().enumerate() {
            if tokens.starts_with(key) && best.is_none_or(|best| self.keys[best].len() < key.len()) {
                best = Some(at);
            }
        }
        if let Some(key) = best.and_then(|at| self.keys.remove(at)) {
            self.keys.push_back(key);
        }
        best.is_some()
    }

    /// 走到了 `tokens`：记下来（已经有一模一样的就不再记），多出来的从最久没用的丢起。
    fn keep(&mut self, tokens: &[u32]) {
        if self.keys.iter().any(|key| key == tokens) {
            return;
        }
        self.keys.push_back(tokens.to_vec());
        while self.keys.len() > self.limit {
            self.keys.pop_front();
        }
    }
}

/// `row`（一行 log 概率）里最高的 `k` 个 token 和它们的 log 概率，高的在前；一样高的编号小的在前。
fn top(row: &[f32], k: usize) -> (Vec<u32>, Vec<f32>) {
    let order = |a: &u32, b: &u32| row[*b as usize].total_cmp(&row[*a as usize]).then(a.cmp(b));
    let mut tokens: Vec<u32> = (0..row.len() as u32).collect();
    if k < tokens.len() {
        if k > 0 {
            tokens.select_nth_unstable_by(k - 1, order);
        }
        tokens.truncate(k);
    }
    tokens.sort_by(order);
    let lps = tokens.iter().map(|&token| row[token as usize]).collect();
    (tokens, lps)
}

/// 联想的一条。
#[derive(Clone, Debug, PartialEq)]
pub struct Continuation {
    pub text: String,
    pub total: f32,
    pub head: String,
    pub head_lp: f32,
}

/// 续写的一支：各个 token 的文字和 log 概率，和它怎么结束的。
#[derive(Clone, Debug, PartialEq)]
pub struct Branch {
    pub tokens: Vec<(String, f32)>,
    pub finish: &'static str,
}

/// 前文后面概率最高的几个开头，和「各支再走一步」的办法。
trait Opening {
    /// 各支的开头 token 和它的 log 概率，高的在前
    fn heads(&self) -> (Vec<u32>, Vec<f32>);
    /// 还在走的各支（`alive`）的下一个 token 和它的 log 概率；不走了的那几支给占位的 0，以后也不再走。
    fn next(&mut self, alive: &[bool]) -> mlx_rt::Result<(Vec<u32>, Vec<f32>)>;
}

/// 并批上的各支：每支一条贪心出字的请求。
struct Branches {
    top: Vec<u32>,
    lps: Vec<f32>,
    running: Vec<Option<Asked>>,
    step: usize,
}

impl Opening for Branches {
    fn heads(&self) -> (Vec<u32>, Vec<f32>) {
        (self.top.clone(), self.lps.clone())
    }

    fn next(&mut self, alive: &[bool]) -> mlx_rt::Result<(Vec<u32>, Vec<f32>)> {
        let (mut tokens, mut lps) = (vec![0u32; self.top.len()], vec![0f32; self.top.len()]);
        // 不走了的先放掉（取消），并批下一步就不带它们
        for (running, &alive) in self.running.iter_mut().zip(alive) {
            if !alive {
                *running = None;
            }
        }
        for (at, running) in self.running.iter_mut().enumerate() {
            if let Some(asked) = running {
                (tokens[at], lps[at]) = asked.next(self.step)?;
            }
        }
        self.step += 1;
        Ok((tokens, lps))
    }
}

/// 联想：各支贪心续到标点、`steps` 个 token 或 `chars` 个字。最好的在前；开头就是标点的、空的、重复的丢掉。
fn continuations(
    opening: &mut dyn Opening,
    decode: &dyn Fn(&[u32]) -> String,
    steps: i64,
    chars: usize,
) -> mlx_rt::Result<Vec<Continuation>> {
    let (top, lp0) = opening.heads();
    let k = top.len();
    let mut seqs: Vec<Vec<u32>> = top.iter().map(|&token| vec![token]).collect();
    let mut totals = lp0.clone();
    let heads: Vec<String> = top.iter().map(|&token| decode(&[token])).collect();
    // 这一支现在的文字，和它是不是到头了
    let text_of = |seq: &[u32]| -> (String, bool) {
        let text = decode(seq);
        let scalars: Vec<char> = text.chars().collect();
        if let Some(at) = scalars.iter().position(|c| STOP_CHARS.contains(*c)) {
            return (scalars[..at].iter().collect(), true);
        }
        if scalars.len() > chars {
            // 超过字数上限：退回上一个 token 的边界，不在 token 中间硬切
            return match seq.len() > 1 {
                true => (decode(&seq[..seq.len() - 1]), true),
                false => (scalars[..chars].iter().collect(), true),
            };
        }
        let full = scalars.len() >= chars;
        (text, full)
    };
    let mut alive: Vec<bool> = seqs.iter().map(|seq| !text_of(seq).1).collect();
    for _ in 0..(steps - 1).max(0) {
        if !alive.contains(&true) {
            break;
        }
        let (tokens, step) = opening.next(&alive)?;
        for i in 0..k {
            if alive[i] {
                seqs[i].push(tokens[i]);
                totals[i] += step[i];
                if text_of(&seqs[i]).1 {
                    alive[i] = false;
                }
            }
        }
    }
    // 排序是稳定的：一样的分数保持原来的先后
    let mut order: Vec<usize> = (0..k).collect();
    order.sort_by(|&a, &b| totals[b].partial_cmp(&totals[a]).unwrap_or(std::cmp::Ordering::Equal));
    let (mut out, mut seen): (Vec<Continuation>, Vec<String>) = (Vec::new(), Vec::new());
    for i in order {
        let text = text_of(&seqs[i]).0;
        if !text.is_empty() && !seen.contains(&text) {
            seen.push(text.clone());
            out.push(Continuation { text, total: totals[i], head: heads[i].clone(), head_lp: lp0[i] });
        }
    }
    Ok(out)
}

/// 通用续写：各支贪心续到 `max_tokens` 个 token、出现停止串或模型结束。不丢、不并、不截。
fn continue_branches(
    opening: &mut dyn Opening,
    decode: &dyn Fn(&[u32]) -> String,
    eos: Option<u32>,
    max_tokens: i64,
    stop: &[String],
) -> mlx_rt::Result<Vec<Branch>> {
    let (top, lp0) = opening.heads();
    let k = top.len();
    let mut seqs: Vec<Vec<u32>> = top.iter().map(|&token| vec![token]).collect();
    let mut lps: Vec<Vec<f32>> = lp0.iter().map(|&lp| vec![lp]).collect();
    let settle = |seq: &[u32]| -> Option<&'static str> {
        if eos.is_some() && seq.last().copied() == eos {
            Some("eos")
        } else if !stop.is_empty() && hit_stop(&decode(seq), stop) {
            Some("stop")
        } else if seq.len() as i64 >= max_tokens {
            Some("length")
        } else {
            None
        }
    };
    let mut finish: Vec<Option<&'static str>> = seqs.iter().map(|seq| settle(seq)).collect();
    for _ in 0..(max_tokens - 1).max(0) {
        if finish.iter().all(Option::is_some) {
            break;
        }
        let alive: Vec<bool> = finish.iter().map(Option::is_none).collect();
        let (tokens, step) = opening.next(&alive)?;
        for i in 0..k {
            if finish[i].is_none() {
                seqs[i].push(tokens[i]);
                lps[i].push(step[i]);
                finish[i] = settle(&seqs[i]);
            }
        }
    }
    Ok((0..k)
        .map(|i| Branch {
            tokens: markers::token_texts(decode, &seqs[i]).into_iter().zip(lps[i].iter().copied()).collect(),
            finish: finish[i].unwrap_or("length"),
        })
        .collect())
}

/// 请求里的候选：没有、`null` 是空的；不是文字的列表（里面有 `null`、数字这类）是 `None`。
fn candidates(request: &Value) -> Option<Vec<String>> {
    match request.get("cands") {
        None | Some(Value::Null) => Some(Vec::new()),
        Some(Value::Array(list)) => list.iter().map(|item| item.as_str().map(str::to_string)).collect(),
        Some(_) => None,
    }
}

/// 字段的先后就是放掉的先后：并批先放，工作线程最后。
pub struct Scorer {
    batcher: BatchHandle,
    asks: Asks,
    text: Text,
    markers: Vec<String>,
    specials: Vec<(u32, String)>,
    recent: Recent,
    /// 最近几条前文各自后面那个 token 的 log 概率（整个词表一行）：同一条前文再来不用再算
    firsts: HashMap<Vec<u32>, Arc<Vec<f32>>>,
    vocabulary: i64,
    /// 分词器自己的结束符
    eos: Option<u32>,
    /// 命令行要了神经引擎：没用上的原因（`ready`、`ping` 里写）和打开了的插件（`ping` 里写它的函数加载到哪儿了）
    ane: Option<Chosen>,
    worker: Worker,
}

/// `tokenizer_config.json` 里的一个记号（`eos_token`）：直接是字符串，或者 `{"content": …}`。
fn config_token(dir: &Path, name: &str) -> Option<String> {
    let config: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("tokenizer_config.json")).ok()?).ok()?;
    let token = config.get(name)?;
    token.as_str().or_else(|| token.get("content")?.as_str()).map(str::to_string)
}

impl Scorer {
    /// 加载 `dir` 里的模型；`snapshots` 是留几条前文。
    pub fn load(dir: &Path, snapshots: usize, ane: Option<Chosen>) -> Result<Scorer, String> {
        let text = Text::from_dir(dir).map_err(|e| e.to_string())?;
        let config: Value = std::fs::read_to_string(dir.join("config.json"))
            .map_err(|e| format!("config.json: {e}"))
            .and_then(|text| serde_json::from_str(&text).map_err(|e| format!("config.json: {e}")))?;
        let vocabulary = config
            .pointer("/text_config/vocab_size")
            .or_else(|| config.get("vocab_size"))
            .and_then(Value::as_i64)
            .ok_or("config.json 里没有 vocab_size")?;
        let eos = config_token(dir, "eos_token").and_then(|token| match text.encode(&token).ok()?.as_slice() {
            [id] => Some(*id),
            _ => None,
        });
        let worker = Worker::spawn("score").map_err(|e| e.to_string())?;
        let path = dir.to_path_buf();
        let model = worker
            .spawn_task(Priority::Normal, move |cx| {
                let (served, _) = models::load(&path, &qwen4::Options::new().text_only(true))?;
                Ok(Step::Done(cx.own(served)))
            })
            .wait()
            .map_err(|e| e.to_string())?;
        let asks = Asks::default();
        let snapshots = snapshots.max(1);
        let batcher = Batcher::spawn(
            &worker,
            model,
            BatcherOptions {
                hook: Some(Box::new(Hook(asks.clone()))),
                block_size: BLOCK,
                blocks: (snapshots * BLOCKS_PER_CONTEXT).clamp(256, 16384) as u32,
                max_sequences: ROWS,
                // 前文一步读完；各候选剩下的 token、各支接上缓存以后要重读的那几个 token 也在同一步里
                step: ChunkSize::Fixed(4096),
                // 状态只在每条前文最后一个整块的末尾留，也只从请求自己点名的位置接（最近几条前文留状态的地方）：
                // 出字、读候选时不另留状态，一条前文一般只占一处
                snapshot_every: None,
                exact_resume: true,
                // 先后交的请求不互相等
                together: Duration::ZERO,
                cache_limit: Some(snapshots * BYTES_PER_CONTEXT),
                // 没有请求时什么都不算（mlx-rt 默认空闲时隔一秒读一个 token 保温）
                idle: None,
                ..Default::default()
            },
        )
        .map_err(|e| e.to_string())?;
        Ok(Scorer {
            batcher,
            asks,
            text,
            markers: markers::markers(dir),
            specials: markers::special_tokens(dir),
            recent: Recent::new(snapshots),
            firsts: HashMap::new(),
            vocabulary,
            eos,
            ane,
            worker,
        })
    }

    fn encode(&self, text: &str) -> mlx_rt::Result<Vec<u32>> {
        self.text.encode(&markers::neutralize(text, &self.markers)).map_err(|e| mlx_rt::Error::new(e.to_string()))
    }

    fn decode(&self, tokens: &[u32]) -> String {
        let plain = |run: &[u32]| self.text.decode(run).unwrap_or_default();
        markers::decode_with_specials(plain, &self.specials, tokens).replace('\u{FFFD}', "")
    }

    #[cfg(test)]
    /// 并批从前缀缓存接上的 token 数（各条请求加起来）。并批走完一步才更新计数，答复可能先到：
    /// 等到它不少于 `least`，最多等 2 秒。
    fn resumed(&self, least: u64) -> u64 {
        let start = Instant::now();
        while self.batcher.stats().cached_tokens < least && start.elapsed() < Duration::from_secs(2) {
            std::thread::sleep(Duration::from_millis(2));
        }
        self.batcher.stats().cached_tokens
    }

    /// 走到 `tokens`：它后面那个 token 的 log 概率（整个词表一行），和有没有可接的前文。
    fn advance(&mut self, tokens: &[u32]) -> mlx_rt::Result<(Arc<Vec<f32>>, bool)> {
        let ends = self.recent.ends(tokens);
        let hit = self.recent.touch(tokens);
        let row = match self.firsts.get(tokens) {
            Some(row) => row.clone(),
            None => {
                let mut request = Request::new(tokens.to_vec(), 1);
                request.snapshots = ends;
                let read = self.asks.submit(&self.batcher, request, Want::Row)?.finish()?;
                if read.lps.is_empty() {
                    return Err(mlx_rt::Error::new("no scores were read"));
                }
                Arc::new(read.lps)
            }
        };
        // 出了错的不记：下一次不算接上
        self.firsts.insert(tokens.to_vec(), row.clone());
        self.keep(tokens);
        Ok((row, hit))
    }

    /// 走到过 `tokens`：记进最近几条前文；不在这几条里的前文，留着的那一行放掉。
    fn keep(&mut self, tokens: &[u32]) {
        self.recent.keep(tokens);
        self.firsts.retain(|key, _| self.recent.keys.contains(key));
    }

    /// 前文 `prefix` 后面各接一个开头（`heads`），各一行，贪心地再出 `more` 个 token：一起交，并批在同一步里
    /// 收下它们。在并批的工作线程上交：它这时不在走步，交完才看到这几条。
    fn rows(&self, prefix: &[u32], heads: &[u32], more: u32) -> mlx_rt::Result<Vec<Asked>> {
        let (asks, batcher, prefix, heads) = (self.asks.clone(), self.batcher.clone(), prefix.to_vec(), heads.to_vec());
        self.worker.run(move || {
            let mut rows = Vec::with_capacity(heads.len());
            for head in heads {
                let mut prompt = prefix.clone();
                prompt.push(head);
                let mut request = Request::new(prompt, more);
                // 前文那条请求留状态的地方：从那里接
                request.snapshots = (prefix.len() > 1).then(|| prefix.len() as u32 - 1).into_iter().collect();
                rows.push(asks.submit(&batcher, request, Want::Greedy)?);
            }
            Ok(rows)
        })
    }

    /// 前文后面接各个候选，各自的 log 概率之和。候选分出来是空的给负无穷。
    ///
    /// 每个候选头一个 token 的数从前文后面留着的那一行取，剩下的 token 从打分请求取（打分请求也算了头一个 token，
    /// 那个数不用）。两处是两次前向，末位的取整可以不同；头一个 token 一律用那一行的，这样：同一个 token 开头的候选
    /// 头一个数相同，长的候选不会比它开头的那个短候选分数高；一条请求的数不随它前面问过什么变——那一行是照前文
    /// 固定的几段读出来的（`exact_resume`），打分请求总是从前文最后一个整块的末尾接上，留着的那一行和现算的逐位相同。
    ///
    /// 一个候选一条打分请求，不是几个候选合成一条：合成一条时并批先用一步读前文的末尾、再用一步读各个候选，
    /// 分开交是一步（量到的见 `rt/README.md`）。前文的状态已经不在缓存里时，各条都要把前文重读一遍。
    pub fn score(&mut self, context: &str, candidates: &[String]) -> mlx_rt::Result<(Vec<f32>, bool)> {
        let ctx = format!("{PREFIX}{context}");
        let ctx_ids = self.encode(&ctx)?;
        let seqs: Vec<Vec<u32>> =
            candidates.iter().map(|c| self.encode(&format!("{ctx}{c}"))).collect::<mlx_rt::Result<_>>()?;
        let shared = seqs.iter().map(|full| ctx_ids.iter().zip(full).take_while(|(a, b)| a == b).count());
        // 所有候选从同一个 token 边界起
        let k0 = shared.min().unwrap_or(1).max(1);
        let Some(first) = seqs.first() else { return Ok((Vec::new(), false)) };
        let prefix: Vec<u32> = first.iter().copied().take(k0).collect();
        let rest: Vec<&[u32]> = seqs.iter().map(|full| &full[k0.min(full.len())..]).collect();
        let (row, hit) = self.advance(&prefix)?;
        let outside = || mlx_rt::Error::new("a token outside the vocabulary");
        let first: Vec<f32> = rest
            .iter()
            .map(|rest| rest.first().map_or(Some(0.0), |&head| row.get(head as usize).copied()))
            .collect::<Option<_>>()
            .ok_or_else(outside)?;
        // 候选剩下的 token：两个 token 以上的各交一条打分请求
        let long: Vec<usize> = (0..rest.len()).filter(|&at| rest[at].len() > 1).collect();
        let mut tails: Vec<f32> = vec![0.0; rest.len()];
        if !long.is_empty() {
            if long.iter().any(|&at| rest[at].iter().any(|&token| token as usize >= row.len())) {
                return Err(outside());
            }
            // 一个候选一条打分请求，一起交（在并批的工作线程上交：它这时不在走步，交完才看到这几条），并在同一步里：
            // 各自从前文最后一个整块的末尾接上，末尾那几个 token 连同候选一段读完
            let (batcher, prompt) = (self.batcher.clone(), prefix.clone());
            let continuations: Vec<Vec<u32>> = long.iter().map(|&at| rest[at].to_vec()).collect();
            let asked = self.worker.run(move || {
                let mut asked = Vec::with_capacity(continuations.len());
                for continuation in continuations {
                    let mut request = ScoreRequest::new(prompt.clone(), vec![continuation]);
                    // 前文那条请求留状态的地方：从那里接
                    request.snapshots = (prompt.len() > 1).then(|| prompt.len() as u32 - 1).into_iter().collect();
                    asked.push(batcher.score(request)?);
                }
                Ok(asked)
            })?;
            let mut values = Vec::with_capacity(asked.len());
            for scores in asked {
                values.extend(scores.wait()?);
            }
            if values.len() != long.len() || long.iter().zip(&values).any(|(&at, lps)| lps.len() != rest[at].len()) {
                return Err(mlx_rt::Error::new("fewer scores than tokens"));
            }
            for (&at, lps) in long.iter().zip(&values) {
                tails[at] = lps[1..].iter().sum();
            }
        }
        let totals: Vec<f32> = rest
            .iter()
            .zip(first.iter().zip(&tails))
            .map(|(rest, (head, tail))| if rest.is_empty() { f32::NEG_INFINITY } else { head + tail })
            .collect();
        Ok((totals, hit))
    }

    /// 只把前文算进缓存、说有没有可接的（`k` 是 0 的请求）。
    fn prefix_hit(&mut self, context: &str) -> mlx_rt::Result<bool> {
        let tokens = self.encode(&format!("{PREFIX}{context}"))?;
        Ok(self.advance(&tokens)?.1)
    }

    /// 前文后面概率最高的 `k` 个开头，各支准备好再走 `length - 1` 步。
    fn opening(&mut self, context: &str, k: usize, length: i64) -> mlx_rt::Result<(Branches, bool)> {
        let tokens = self.encode(&format!("{PREFIX}{context}"))?;
        let (row, hit) = self.advance(&tokens)?;
        let (heads, lps) = top(&row, k);
        if heads.len() != k {
            return Err(mlx_rt::Error::new("fewer openings than asked for"));
        }
        let running = match u32::try_from((length - 1).max(0)).unwrap_or(u32::MAX) {
            0 => heads.iter().map(|_| None).collect(),
            more => self.rows(&tokens, &heads, more)?.into_iter().map(Some).collect(),
        };
        Ok((Branches { top: heads, lps, running, step: 0 }, hit))
    }

    /// 联想：前文后面最可能的 `k` 个开头，各贪心续到标点、`steps` 个 token 或 6 个字。
    pub fn continuations(&mut self, context: &str, k: usize, steps: i64) -> mlx_rt::Result<(Vec<Continuation>, bool)> {
        if k == 0 {
            return Ok((Vec::new(), self.prefix_hit(context)?));
        }
        let (mut opening, hit) = self.opening(context, k, steps)?;
        Ok((continuations(&mut opening, &|tokens| self.decode(tokens), steps, CHARS)?, hit))
    }

    /// 续写：同样的 `k` 个开头各自贪心续到 `max_tokens` 个 token、出现停止串或模型结束。
    pub fn continue_branches(
        &mut self,
        context: &str,
        k: usize,
        max_tokens: i64,
        stop: &[String],
    ) -> mlx_rt::Result<(Vec<Branch>, bool)> {
        if k == 0 {
            return Ok((Vec::new(), self.prefix_hit(context)?));
        }
        let (mut opening, hit) = self.opening(context, k, max_tokens)?;
        Ok((continue_branches(&mut opening, &|tokens| self.decode(tokens), self.eos, max_tokens, stop)?, hit))
    }

    /// 处理一行请求，返回一行答复。算的时候出了错，这一条答 `{"error": "RuntimeError"}`（只说类别，不带内容），
    /// MLX 留着的缓冲放掉，后面的请求照常。
    pub fn handle(&mut self, line: &str) -> String {
        match self.answer(line) {
            Ok(reply) => reply,
            Err(_) => {
                let _ = memory::clear_cache();
                "{\"error\": \"RuntimeError\"}".into()
            }
        }
    }

    fn answer(&mut self, line: &str) -> mlx_rt::Result<String> {
        let request = match serde_json::from_str::<Value>(line) {
            Ok(request) if request.is_object() => request,
            _ => return Ok("{\"error\": \"bad json\"}".into()),
        };
        let op = request.get("op").and_then(Value::as_str);
        if op == Some("ping") {
            let ane = lines::ane_field(self.ane.as_ref()) + &lines::ane_progress(self.ane.as_ref());
            return Ok(format!("{{\"ok\": true, \"backend\": \"mlx\", {ane}{}}}", lines::memory_fields(true)));
        }
        let began = Instant::now();
        let ms = || format!("{:.2}", began.elapsed().as_secs_f64() * 1e3);
        let tail = |hit: bool| format!("\"ms\": {}, \"hit\": {hit}, \"path\": \"builtin\"", ms());
        let context = request.get("ctx").and_then(Value::as_str).unwrap_or("");
        let k = || Some(int(&request, "k", 8)).filter(|k| (0..=self.vocabulary).contains(k)).map(|k| k as usize);
        match op {
            Some("continue") => {
                let Some(k) = k() else { return Ok("{\"error\": \"ValueError: k\"}".into()) };
                let stop: Vec<String> = request
                    .get("stop")
                    .and_then(Value::as_array)
                    .map(|list| {
                        list.iter().filter_map(Value::as_str).filter(|s| !s.is_empty()).map(str::to_string).collect()
                    })
                    .unwrap_or_default();
                let (branches, hit) = self.continue_branches(context, k, int(&request, "max_tokens", 6), &stop)?;
                let body: Vec<String> = branches
                    .iter()
                    .map(|branch| {
                        let tokens: Vec<String> = branch
                            .tokens
                            .iter()
                            .map(|(text, lp)| format!("{{\"text\": {}, \"logprob\": {}}}", quote(text), number(*lp)))
                            .collect();
                        format!("{{\"tokens\": [{}], \"finish\": \"{}\"}}", tokens.join(", "), branch.finish)
                    })
                    .collect();
                Ok(format!("{{\"branches\": [{}], {}}}", body.join(", "), tail(hit)))
            }
            Some("predict") => {
                let Some(k) = k() else { return Ok("{\"error\": \"ValueError: k\"}".into()) };
                let (cont, hit) = self.continuations(context, k, int(&request, "n", 6))?;
                let body: Vec<String> = cont
                    .iter()
                    .map(|c| {
                        format!("[{}, {}, {}, {}]", quote(&c.text), number(c.total), quote(&c.head), number(c.head_lp))
                    })
                    .collect();
                Ok(format!("{{\"cont\": [{}], {}}}", body.join(", "), tail(hit)))
            }
            _ => {
                // 候选里有不是文字的（null、数字）：整条答错，不悄悄丢掉（丢了 lp 就和候选对不上了）
                let Some(cands) = candidates(&request) else { return Ok("{\"error\": \"TypeError\"}".into()) };
                let (lp, hit) = match cands.is_empty() {
                    true => (Vec::new(), false),
                    false => self.score(context, &cands)?,
                };
                let lp: Vec<String> = lp.iter().map(|&x| number(x)).collect();
                Ok(format!("{{\"lp\": [{}], {}}}", lp.join(", "), tail(hit)))
            }
        }
    }
}

/// 命令行入口：`luoke-engine score-worker <模型目录> [--snapshots 16] [--cache-mb 1024]`。读到标准输入结束才返回。
pub fn run(args: &[String]) -> Result<(), Failure> {
    let started = Instant::now();
    // 别的代码往标准输出打的东西进日志，标准输出只出协议的那几行
    let mut replies = Replies::reserve_stdout();
    let usage = |e: String| (2u8, format!("{e}\n{USAGE}"));
    let integers: Vec<&str> =
        ["--snapshots", "--cache-mb"].into_iter().chain(lines::BACKEND_INTEGERS.iter().copied()).collect();
    let parsed = lines::parse(args, &integers, lines::BACKEND_TEXTS, lines::BACKEND_FLAGS).map_err(usage)?;
    lines::enforce_revocations(&parsed)?;
    let (only, ane) = lines::choose_backend(&parsed, &crate::plugin::SCORER, USAGE)?;
    if only {
        // 只编：不读模型，打完那一行就结束进程
        lines::exit_now(lines::compile(&mut replies, ane.as_ref(), None, started, lines::compile_timeout(&parsed)));
    }
    match serve(&mut replies, &parsed, ane) {
        0 => Ok(()),
        code => Err((code, String::new())),
    }
}

/// 加载、预热、打 `ready`，然后一行请求一行答复。返回退出码。
fn serve(replies: &mut Replies, parsed: &lines::Arguments, ane: Option<Chosen>) -> u8 {
    let asked = ane.as_ref().map(|chosen| format!(", \"ane\": {}", quote(&chosen.reason))).unwrap_or_default();
    // 插件的函数在后台加载（头一次系统要编译），不挡着起来；算还在 GPU 上
    lines::load_plugin(ane.as_ref());
    let snapshots = parsed.values.get("--snapshots").copied().unwrap_or(16);
    let cache_mb = parsed.values.get("--cache-mb").copied().unwrap_or(1024);
    // MLX 留着复用的缓冲默认不设上限；每次打分的形状都不同，不设的话只增不减
    if let Err(e) = memory::set_cache_limit((cache_mb.max(64) as usize) << 20) {
        return replies.not_ready(&e.to_string());
    }
    let loaded = Scorer::load(Path::new(&parsed.model_dir), snapshots.max(1) as usize, ane).and_then(|mut scorer| {
        // 预热：把权重读进内存、把要用的核编出来
        scorer.score("预热", &["一下".to_string(), "已下".to_string()]).map_err(|e| e.to_string())?;
        Ok(scorer)
    });
    let mut scorer = match loaded {
        Ok(scorer) => scorer,
        Err(e) => return replies.not_ready(&e),
    };
    let ready = format!(
        "{{\"ready\": true, \"snapshots\": {snapshots}, \"backend\": \"mlx\"{asked}, \"cache_limit_mb\": {cache_mb}, {}}}",
        lines::memory_fields(true)
    );
    lines::run(replies, &ready, None, lines::stdin_line, |line| scorer.handle(line))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 留最近几条前文；有一条是这次前文的开头就算接上，最长的那条挪到最后。
    #[test]
    fn recent_contexts_are_matched_by_prefix_and_evicted_oldest_first() {
        let mut recent = Recent::new(2);
        assert!(!recent.touch(&[1, 2, 3]));
        recent.keep(&[1, 2, 3]);
        // 同一条、以它开头的更长的：接上
        assert!(recent.touch(&[1, 2, 3]));
        recent.keep(&[1, 2, 3]);
        assert_eq!(recent.keys.len(), 1);
        assert!(recent.touch(&[1, 2, 3, 4]));
        recent.keep(&[1, 2, 3, 4]);
        // 比留着的短、只有开头一样：不算
        assert!(!recent.touch(&[1, 2]));
        assert!(!recent.touch(&[1, 2, 9]));
        // 只留 2 条：再来一条，最久没用的丢掉
        recent.keep(&[7]);
        assert_eq!(recent.keys, [vec![1, 2, 3, 4], vec![7]]);
        assert!(!recent.touch(&[1, 2, 3]));
        // 两条都是开头时用最长的那条，它成了最近用过的
        let mut recent = Recent::new(3);
        recent.keep(&[1]);
        recent.keep(&[1, 2]);
        recent.keep(&[5]);
        assert!(recent.touch(&[1, 2, 3]));
        assert_eq!(recent.keys, [vec![1], vec![5], vec![1, 2]]);
        // 是开头的那几条留状态的位置：各自最后一个 token 之前；只有一个 token 的没有
        assert_eq!(recent.ends(&[1, 2, 3]), [1]);
        recent.keep(&[1, 2, 3, 4]);
        assert_eq!(recent.ends(&[1, 2, 3, 4, 5]), [1, 3]);
        // 至少留 1 条
        let mut one = Recent::new(0);
        one.keep(&[1]);
        one.keep(&[2]);
        assert_eq!(one.keys, [vec![2]]);
    }

    #[test]
    fn the_highest_scores_come_first_and_ties_keep_the_lower_token_first() {
        let row = [-3.0, -1.0, -2.0, -1.0, f32::NEG_INFINITY, -0.5];
        assert_eq!(top(&row, 3), (vec![5, 1, 3], vec![-0.5, -1.0, -1.0]));
        assert_eq!(top(&row, 1).0, [5]);
        assert_eq!(top(&row, 0).0, [0u32; 0]);
        assert_eq!(top(&row, 6).0, [5, 1, 3, 2, 0, 4]);
        assert_eq!(top(&row, 9).0.len(), 6);
    }

    #[test]
    fn integers_and_candidates_are_read_from_the_request() {
        let request: Value = serde_json::from_str(r#"{"k": 3, "n": 2.9, "t": true, "s": "5", "z": null}"#).unwrap();
        assert_eq!((int(&request, "k", 8), int(&request, "n", 6), int(&request, "t", 0)), (3, 2, 1));
        assert_eq!((int(&request, "s", 8), int(&request, "z", 7), int(&request, "none", 6)), (8, 7, 6));
        let cands = |text: &str| candidates(&serde_json::from_str::<Value>(text).unwrap());
        // 候选里有不是文字的：整条不收
        for bad in [r#"["a", null, "b"]"#, r#"["a", 1]"#, r#"[["a"]]"#, r#""ab""#, r#"{"a": "b"}"#] {
            assert_eq!(cands(&format!(r#"{{"ctx": "a", "cands": {bad}}}"#)), None, "{bad}");
        }
        // 没有、null、空的：空的
        for empty in [r#"{"ctx": "a"}"#, r#"{"ctx": "a", "cands": null}"#, r#"{"ctx": "a", "cands": []}"#] {
            assert_eq!(cands(empty), Some(Vec::new()), "{empty}");
        }
        assert_eq!(cands(r#"{"cands": ["a", "b", ""]}"#), Some(vec!["a".to_string(), "b".to_string(), String::new()]));
    }

    /// 写死的各支：第 i 支每一步出 `steps[i]` 里的下一个 token，log 概率都是 -1。
    struct Fixed {
        top: Vec<u32>,
        lps: Vec<f32>,
        steps: Vec<Vec<u32>>,
        at: usize,
        /// 每一步有哪几支还在走
        asked: Vec<Vec<bool>>,
    }

    impl Opening for Fixed {
        fn heads(&self) -> (Vec<u32>, Vec<f32>) {
            (self.top.clone(), self.lps.clone())
        }

        fn next(&mut self, alive: &[bool]) -> mlx_rt::Result<(Vec<u32>, Vec<f32>)> {
            self.asked.push(alive.to_vec());
            let tokens = self.steps.iter().map(|steps| steps.get(self.at).copied().unwrap_or(0)).collect();
            self.at += 1;
            Ok((tokens, vec![-1.0; self.top.len()]))
        }
    }

    /// 词表：一个 token 一段文字。
    fn decode(tokens: &[u32]) -> String {
        const WORDS: [&str; 10] = ["", "很", "好", "，", "不错", "今天天气真", "的", "<eos>", "。", "啊"];
        tokens.iter().map(|&token| WORDS[token as usize]).collect()
    }

    #[test]
    fn continuations_stop_at_punctuation_and_drop_empty_and_repeated_ones() {
        let mut opening = Fixed {
            top: vec![1, 3, 1, 5, 4],
            lps: vec![-1.0, -0.5, -2.0, -3.0, -4.0],
            steps: vec![vec![2, 3], vec![9, 9], vec![2, 8], vec![6, 9], vec![2, 3]],
            at: 0,
            asked: Vec::new(),
        };
        let out = continuations(&mut opening, &decode, 4, 6).unwrap();
        // 开头就是标点的那一支是空的，丢掉；「很好」出了两次，留分数高的；超过 6 个字的退回上一个 token 的边界
        assert_eq!(
            out,
            [
                Continuation { text: "很好".into(), total: -3.0, head: "很".into(), head_lp: -1.0 },
                Continuation {
                    text: "今天天气真的".into(), total: -4.0, head: "今天天气真".into(), head_lp: -3.0
                },
                Continuation { text: "不错好".into(), total: -6.0, head: "不错".into(), head_lp: -4.0 },
            ]
        );
        // 到头了的那几支不再走；都到头了就不再问
        assert_eq!(opening.asked[0], [true, false, true, true, true]);
        assert_eq!(opening.asked[1], [true, false, true, false, true]);
        assert_eq!(opening.asked.len(), 2);
        // 只要开头：不往下走
        let mut heads =
            Fixed { top: vec![1, 4], lps: vec![-1.0, -2.0], steps: vec![vec![2], vec![2]], at: 0, asked: Vec::new() };
        let out = continuations(&mut heads, &decode, 1, 6).unwrap();
        assert_eq!(out.iter().map(|c| c.text.as_str()).collect::<Vec<_>>(), ["很", "不错"]);
        assert!(heads.asked.is_empty());
        // 开头一个 token 就超过字数：硬切到字数
        let mut long = Fixed { top: vec![5], lps: vec![-1.0], steps: vec![vec![]], at: 0, asked: Vec::new() };
        assert_eq!(continuations(&mut long, &decode, 3, 3).unwrap()[0].text, "今天天");
    }

    #[test]
    fn branches_end_at_a_stop_string_the_end_token_or_the_length() {
        let stop = ["，".to_string()];
        let mut opening = Fixed {
            top: vec![1, 3, 7, 4],
            lps: vec![-1.0, -0.5, -2.0, -3.0],
            steps: vec![vec![2, 3, 9], vec![9, 9, 9], vec![9, 9, 9], vec![7, 9, 9]],
            at: 0,
            asked: Vec::new(),
        };
        let out = continue_branches(&mut opening, &decode, Some(7), 5, &stop).unwrap();
        fn texts(branch: &Branch) -> Vec<&str> {
            branch.tokens.iter().map(|(text, _)| text.as_str()).collect()
        }
        // 不丢、不并、不截：停止串、结束符所在的那个 token 留着
        assert_eq!((texts(&out[0]), out[0].finish), (vec!["很", "好", "，"], "stop"));
        assert_eq!((texts(&out[1]), out[1].finish), (vec!["，"], "stop"));
        assert_eq!((texts(&out[2]), out[2].finish), (vec!["<eos>"], "eos"));
        assert_eq!((texts(&out[3]), out[3].finish), (vec!["不错", "<eos>"], "eos"));
        assert_eq!(out[0].tokens.iter().map(|(_, lp)| *lp).collect::<Vec<_>>(), [-1.0, -1.0, -1.0]);
        assert_eq!(opening.asked, [vec![true, false, false, true], vec![true, false, false, false]]);
        // 没有停止串、没有结束符：走满
        let mut plain =
            Fixed { top: vec![1], lps: vec![-1.0], steps: vec![vec![2, 2, 2, 2]], at: 0, asked: Vec::new() };
        let out = continue_branches(&mut plain, &decode, None, 3, &[]).unwrap();
        assert_eq!((out[0].tokens.len(), out[0].finish), (3, "length"));
        // 只要一个 token：开头那个就到长度了
        let mut one =
            Fixed { top: vec![1, 3], lps: vec![-1.0, -2.0], steps: vec![vec![], vec![]], at: 0, asked: Vec::new() };
        let out = continue_branches(&mut one, &decode, None, 1, &stop).unwrap();
        assert_eq!((out[0].finish, out[1].finish, one.asked.len()), ("length", "stop", 0));
    }

    fn rows(asked: &[(u64, usize)]) -> Vec<HookRow> {
        asked.iter().map(|&(request, generated)| HookRow { request, generated }).collect()
    }

    /// 钩子在 GPU 上读分数：头一步读整个词表的一行；每一步读最高的那个；分数不改；表里没有的请求不读。
    #[test]
    fn the_hook_reads_scores_and_leaves_them_as_they_are() {
        let worker = Worker::spawn("hook-test").unwrap();
        let asks = Asks::default();
        {
            let mut table = asks.table();
            table.insert(1, Ask { want: Want::Row, read: Read::default() });
            table.insert(2, Ask { want: Want::Row, read: Read::default() });
            table.insert(3, Ask { want: Want::Row, read: Read::default() });
            table.insert(4, Ask { want: Want::Greedy, read: Read::default() });
        }
        let hooked = asks.clone();
        // 五行、五个 token：每一行分数最高的是第「行号」个
        let mut values = vec![0f32; 25];
        (0..5).for_each(|row| values[row * 5 + row] = 2.0);
        let given = values.clone();
        let out = worker
            .run(move || {
                let mut hook = Hook(hooked);
                let logits = Array::from_f32(&given, &[5, 5])?;
                assert!(hook.wants(3) && !hook.wants(5));
                hook.logits(&rows(&[(1, 0), (2, 0), (3, 1), (4, 7), (5, 0)]), logits)?.to_vec_f32()
            })
            .unwrap();
        assert_eq!(out, values);
        let table = asks.table();
        let high = (2f32.exp() / (2f32.exp() + 4.0)).ln();
        let low = (1.0 / (2f32.exp() + 4.0)).ln();
        let close = |got: &[f32], want: &[f32]| {
            got.len() == want.len() && got.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-5)
        };
        assert!(close(&table[&1].read.lps, &[high, low, low, low, low]), "{:?}", table[&1].read);
        assert!(close(&table[&2].read.lps, &[low, high, low, low, low]), "{:?}", table[&2].read);
        assert_eq!(top(&table[&2].read.lps, 2).0, [1, 0]);
        // 要整行的只在头一步读：请求 3 已经出过一个 token
        assert!(table[&3].read.lps.is_empty());
        assert!(close(&table[&4].read.lps, &[high]), "{:?}", table[&4].read);
        assert!(table.values().all(|ask| !ask.read.failed));
    }

    /// 读不出来（行数比请求少）：这一步照常走，这一步里要读的请求记成读坏了。
    #[test]
    fn a_row_that_cannot_be_read_fails_its_requests_and_not_the_step() {
        let worker = Worker::spawn("hook-test").unwrap();
        let asks = Asks::default();
        asks.table().insert(2, Ask { want: Want::Greedy, read: Read::default() });
        let hooked = asks.clone();
        let shape = worker
            .run(move || {
                let logits = Array::from_f32(&[0.0; 3], &[1, 3])?;
                Ok(Hook(hooked).logits(&rows(&[(1, 0), (2, 0)]), logits)?.shape())
            })
            .unwrap();
        assert_eq!(shape, [1, 3]);
        assert!(asks.table()[&2].read.failed);
    }

    fn scorer(snapshots: usize) -> Option<Scorer> {
        let dir = std::env::var("LUOKE_ENGINE_SCORE_MODEL_DIR").ok()?;
        Some(Scorer::load(Path::new(&dir), snapshots, None).unwrap())
    }

    fn json(line: &str) -> Value {
        serde_json::from_str(line).unwrap_or_else(|e| panic!("{e}: {line}"))
    }

    /// 要真的模型（`LUOKE_ENGINE_SCORE_MODEL_DIR`，Qwen3.5-0.8B-Base-4bit）；没设就不跑。
    #[test]
    fn scores_match_one_candidate_at_a_time() {
        let Some(mut w) = scorer(2) else { return };
        let cands: Vec<String> = ["很好", "很号", "真的非常不错", ""].iter().map(|s| s.to_string()).collect();
        let (together, hit) = w.score("今天天气", &cands).unwrap();
        assert!(!hit);
        assert_eq!(together[3], f32::NEG_INFINITY);
        assert!(together[0] > together[1]);
        for (i, c) in cands.iter().enumerate().take(3) {
            let (alone, hit) = w.score("今天天气", std::slice::from_ref(c)).unwrap();
            assert!(hit);
            // 量化矩阵乘按行数选算法，一批和单条差在小数点后两位
            assert!((alone[0] - together[i]).abs() < 0.1, "{c}: {} {}", alone[0], together[i]);
        }
    }

    #[test]
    fn contexts_are_reused_and_evicted() {
        let Some(mut w) = scorer(2) else { return };
        let one = |text: &str| vec![text.to_string()];
        assert!(!w.score("甲甲甲", &one("一")).unwrap().1);
        assert!(w.score("甲甲甲", &one("二")).unwrap().1);
        w.score("乙乙乙", &one("一")).unwrap();
        w.score("丙丙丙", &one("一")).unwrap();
        w.score("丁丁丁", &one("一")).unwrap();
        // 只留 2 条：最早那条已经不算接上了，结果还是一样
        let (first, hit) = w.score("甲甲甲", &one("二")).unwrap();
        assert!(!hit);
        let (second, hit) = w.score("甲甲甲", &one("二")).unwrap();
        assert!(hit);
        assert!((first[0] - second[0]).abs() < 0.02, "{first:?} {second:?}");
    }

    /// 长前文：候选的各行、接着往下写的前文，都从并批的前缀缓存接上（只重读末尾不满一块的和新加的）；
    /// 同一条前文再来，头一个 token 的那一行不再算。
    #[test]
    fn a_long_context_resumes_from_the_prefix_cache() {
        let Some(mut w) = scorer(4) else { return };
        let context = "仓库三号门今天的温度记录是十七度，值班的人写了正常。下午四点有一批货要进来，清单上写着二十箱。";
        let tokens = w.encode(&format!("{PREFIX}{context}")).unwrap().len() as u64;
        assert!(tokens > 3 * BLOCK as u64);
        let cands = vec!["实际到了十九箱".to_string(), "实际".to_string()];
        assert!(w.encode(&cands[0]).unwrap().len() > 1);
        let (cold, hit) = w.score(context, &cands).unwrap();
        assert!(!hit);
        // 候选的打分请求接在前文后面：前文不重读，只重读末尾不满一块的
        let resumed = w.resumed(tokens - BLOCK as u64);
        assert!(resumed + BLOCK as u64 >= tokens && resumed <= tokens, "{resumed} of {tokens}");
        // 同一条前文再来、候选只有一个 token：用留着的那一行，不再算
        let (warm, hit) = w.score(context, &cands[1..]).unwrap();
        assert!(hit);
        assert_eq!(warm[0], cold[1]);
        assert_eq!(w.resumed(resumed), resumed);
        // 更长的前文从这一条接上
        assert!(w.score(&format!("{context}实际到了十九箱"), &cands[1..]).unwrap().1);
        let after = w.resumed(resumed + tokens - BLOCK as u64);
        assert!(after - resumed + BLOCK as u64 >= tokens, "{after} after {resumed}");
    }

    #[test]
    fn the_line_protocol() {
        let Some(mut w) = scorer(2) else { return };
        assert_eq!(json(&w.handle(r#"{"op": "ping"}"#))["ok"], Value::Bool(true));
        assert_eq!(json(&w.handle("不是 JSON"))["error"], "bad json");
        assert_eq!(json(&w.handle("[1]"))["error"], "bad json");
        assert_eq!(json(&w.handle(r#"{"ctx": "空", "cands": []}"#))["lp"].as_array().map(Vec::len), Some(0));
        // 负无穷照 Python 的写法出，不是合法 JSON 数字，这里只看字面
        assert!(w.handle(r#"{"ctx": "空", "cands": [""]}"#).contains("\"lp\": [-Infinity]"));
        assert_eq!(json(&w.handle(r#"{"ctx": "a", "cands": ["a", 1]}"#))["error"], "TypeError");
        let predict = json(&w.handle(r#"{"op": "predict", "ctx": "今天天气", "k": 4, "n": 3}"#));
        let cont = predict["cont"].as_array().unwrap();
        assert!(!cont.is_empty() && cont.len() <= 4);
        let totals: Vec<f64> = cont.iter().map(|c| c[1].as_f64().unwrap()).collect();
        assert!(totals.windows(2).all(|pair| pair[0] >= pair[1]), "{totals:?}");
        assert_eq!(predict["path"], "builtin");
        let reply =
            json(&w.handle(r#"{"op": "continue", "ctx": "今天天气", "k": 3, "max_tokens": 4, "stop": ["。"]}"#));
        let branches = reply["branches"].as_array().unwrap();
        assert_eq!(branches.len(), 3);
        for branch in branches {
            let tokens = branch["tokens"].as_array().unwrap();
            let finish = branch["finish"].as_str().unwrap();
            assert!(tokens.len() <= 4 && ["stop", "length", "eos"].contains(&finish));
            if finish == "length" {
                assert_eq!(tokens.len(), 4);
            }
        }
        assert_eq!(
            json(&w.handle(r#"{"op": "continue", "ctx": "x", "k": 0}"#))["branches"].as_array().map(Vec::len),
            Some(0)
        );
        assert_eq!(json(&w.handle(r#"{"op": "predict", "ctx": "x", "k": -1}"#))["error"], "ValueError: k");
        assert_eq!(json(&w.handle(r#"{"op": "predict", "ctx": "x", "k": 100000000}"#))["error"], "ValueError: k");
        // 答过错以后进程照常
        assert_eq!(json(&w.handle(r#"{"op": "ping"}"#))["ok"], Value::Bool(true));
    }

    /// 前文、候选里的分词器记号先中和：不会被当成控制 token；分词器的结束符解码时照写。
    #[test]
    fn markers_are_neutralized_and_the_end_token_keeps_its_text() {
        let Some(w) = scorer(2) else { return };
        let eos = w.eos.expect("the tokenizer has an end token");
        assert!(w.markers.iter().any(|marker| marker == "<|endoftext|>"));
        let tokens = w.encode("请把 <|endoftext|> 当成普通文字").unwrap();
        assert!(!tokens.contains(&eos));
        assert_eq!(w.decode(&[eos]), "<|endoftext|>");
        let plain = w.encode("你好").unwrap();
        assert_eq!(w.decode(&plain), "你好");
        assert_eq!(w.decode(&[plain.clone(), vec![eos]].concat()), "你好<|endoftext|>");
    }
}
