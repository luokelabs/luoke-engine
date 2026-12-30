//! `GET /v1/metrics`：给自家的界面看的数。内部接口，不在契约里，字段跟着界面改。
//!
//! 和日志同一条规矩：只有个数和用时，请求和答复的文字、JSON Schema 都不进来。
//! 不起线程、不定时醒：数在请求走到那一步时记，没有请求时什么也不做。
use std::collections::VecDeque;
use std::sync::Mutex;

use serde_json::{json, Value};

/// 留最近多少条做完的请求
const KEPT: usize = 512;
/// 留最近多少秒里每秒出了几个 token
const WINDOW: u64 = 600;

/// 一条请求里草稿用得怎么样（`--draft-tokens`、Qwen4 的多 token 预测层）。
pub struct Draft {
    pub passes: u64,
    pub offered: u64,
    pub accepted: u64,
}

/// 一条做完的请求：日志里那一行的数。
#[derive(Default)]
pub struct Finished {
    /// `chat`、`decide`
    pub kind: &'static str,
    pub model: String,
    pub stream: bool,
    pub prompt_tokens: usize,
    /// 从前缀缓存接上的
    pub cached_tokens: usize,
    /// 上面那个数不准：请求放掉时并批在时限里没答，接没接上不知道，记的是 0
    pub cached_unknown: bool,
    pub completion_tokens: usize,
    /// 带 JSON 约束时只出空白的
    pub blank_tokens: usize,
    pub images: usize,
    /// 读概率的请求里有几道题
    pub questions: usize,
    /// 到第一个 token：排队和读提示词都在里面。没出字就结束的没有
    pub first_ms: Option<f64>,
    pub total_ms: f64,
    /// `stop`、`length`、`tool_calls`、`ok`、`cancelled`、`refused`、`error`
    pub result: String,
    pub draft: Option<Draft>,
}

/// 某一秒里出了几个 token，那一秒里同时在做的请求最多几条。
struct Second {
    at: u64,
    tokens: u32,
    running: u32,
}

#[derive(Default)]
struct Totals {
    requests: u64,
    failed: u64,
    cancelled: u64,
    prompt_tokens: u64,
    cached_tokens: u64,
    completion_tokens: u64,
}

/// 一条在做的请求：做完才有编号，这里只有从什么时候起、出了几个 token。
struct Active {
    id: u64,
    at: u64,
    kind: &'static str,
    model: String,
    stream: bool,
    tokens: u64,
}

#[derive(Default)]
struct Inner {
    /// 在做的请求，早开始的在前
    active: Vec<Active>,
    /// 下一条在做的请求用的号：从开始到做完都是它，界面靠它认出「在做的那一条」就是「做完的那一条」
    next: u64,
    /// 做完的请求从 1 起编号
    seq: u64,
    /// 编号、做完的时刻、开始时拿到的号（0 是没有）、那一条
    requests: VecDeque<(u64, u64, u64, Finished)>,
    seconds: VecDeque<Second>,
    totals: Totals,
}

pub struct Metrics {
    started: u64,
    inner: Mutex<Inner>,
}

/// 一条请求在做，到它放掉为止。
pub struct Running<'a> {
    metrics: &'a Metrics,
    id: u64,
}

impl Running<'_> {
    /// 这条请求做完了：从在做的里拿掉和记进做完的是同一步，外面看不到它两边都在、或者两边都不在。
    pub fn finished(&self, now: u64, done: Finished) {
        let mut inner = self.metrics.inner.lock().unwrap();
        inner.active.retain(|active| active.id != self.id);
        inner.finished(now, self.id, done);
    }

    /// 这条请求出了一个 token。
    pub fn token(&self, now: u64) {
        let mut inner = self.metrics.inner.lock().unwrap();
        if let Some(active) = inner.active.iter_mut().find(|active| active.id == self.id) {
            active.tokens += 1;
        }
        inner.token(now);
    }
}

impl Drop for Running<'_> {
    fn drop(&mut self) {
        self.metrics.inner.lock().unwrap().active.retain(|active| active.id != self.id);
    }
}

impl Inner {
    fn finished(&mut self, now: u64, id: u64, done: Finished) {
        let totals = &mut self.totals;
        totals.requests += 1;
        totals.failed += u64::from(done.result == "error");
        totals.cancelled += u64::from(done.result == "cancelled");
        totals.prompt_tokens += done.prompt_tokens as u64;
        totals.cached_tokens += done.cached_tokens as u64;
        totals.completion_tokens += done.completion_tokens as u64;
        self.seq += 1;
        let seq = self.seq;
        if self.requests.len() == KEPT {
            self.requests.pop_front();
        }
        self.requests.push_back((seq, now, id, done));
    }

    fn token(&mut self, now: u64) {
        let running = self.active.len() as u32;
        match self.seconds.back_mut() {
            // 钟往回拨了也记在最后那一秒上：`seconds` 里的秒数只增
            Some(last) if last.at >= now => {
                last.tokens += 1;
                last.running = last.running.max(running);
            }
            _ => self.seconds.push_back(Second { at: now, tokens: 1, running }),
        }
        while self.seconds.front().is_some_and(|first| first.at + WINDOW <= now) {
            self.seconds.pop_front();
        }
    }
}

fn tenths(ms: f64) -> f64 {
    (ms * 10.0).round() / 10.0
}

impl Metrics {
    /// `now` 都是从 1970 年起的秒数。
    pub fn new(now: u64) -> Metrics {
        Metrics { started: now, inner: Mutex::default() }
    }

    /// 一条请求开始做（交给并批之前）时叫：返回的那个放掉就是做完了。
    pub fn begin(&self, now: u64, kind: &'static str, model: &str, stream: bool) -> Running<'_> {
        let mut inner = self.inner.lock().unwrap();
        inner.next += 1;
        let id = inner.next;
        inner.active.push(Active { id, at: now, kind, model: model.to_string(), stream, tokens: 0 });
        Running { metrics: self, id }
    }

    #[cfg(test)]
    pub fn finished(&self, now: u64, done: Finished) {
        self.inner.lock().unwrap().finished(now, 0, done);
    }

    /// 答复里引擎以外的部分：在做的请求，编号大于 `since` 的做完的请求，`after` 那一秒以后的每秒采样
    /// （只有出了字的那些秒）。
    pub fn json(&self, now: u64, since: u64, after: u64) -> Value {
        let inner = self.inner.lock().unwrap();
        let requests: Vec<Value> = inner
            .requests
            .iter()
            .filter(|(seq, _, _, _)| *seq > since)
            .map(|(seq, at, id, done)| {
                let mut request = json!({
                    "seq": seq, "id": id, "at": at, "kind": done.kind, "model": done.model, "stream": done.stream,
                    "prompt_tokens": done.prompt_tokens, "cached_tokens": done.cached_tokens,
                    "cached_known": !done.cached_unknown,
                    "completion_tokens": done.completion_tokens, "blank_tokens": done.blank_tokens,
                    "images": done.images, "first_ms": done.first_ms.map(tenths), "total_ms": tenths(done.total_ms),
                    "result": done.result,
                });
                if done.questions > 0 {
                    request["questions"] = json!(done.questions);
                }
                if let Some(draft) = &done.draft {
                    request["draft"] =
                        json!({"passes": draft.passes, "offered": draft.offered, "accepted": draft.accepted});
                }
                request
            })
            .collect();
        let active: Vec<Value> = inner
            .active
            .iter()
            .map(|active| {
                json!({
                    "id": active.id, "at": active.at, "kind": active.kind, "model": active.model, "stream": active.stream,
                    "completion_tokens": active.tokens,
                })
            })
            .collect();
        let samples: Vec<Value> = inner
            .seconds
            .iter()
            .filter(|second| second.at > after && second.at + WINDOW > now)
            .map(|second| json!([second.at, second.tokens, second.running]))
            .collect();
        let totals = &inner.totals;
        json!({
            "now": now, "uptime_s": now.saturating_sub(self.started),
            "running": inner.active.len(), "active": active,
            "totals": {
                "requests": totals.requests, "failed": totals.failed, "cancelled": totals.cancelled,
                "prompt_tokens": totals.prompt_tokens, "cached_tokens": totals.cached_tokens,
                "completion_tokens": totals.completion_tokens,
            },
            "seq": inner.seq, "requests": requests, "samples": samples,
        })
    }
}

/// 查询串里 `name=<数>` 的那个数；没有、不是数是 0。
pub fn number(query: &str, name: &str) -> u64 {
    query
        .split('&')
        .filter_map(|pair| pair.split_once('='))
        .find(|(key, _)| *key == name)
        .and_then(|(_, value)| value.parse().ok())
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chat(result: &str, out: usize) -> Finished {
        Finished {
            kind: "chat",
            model: "m".into(),
            prompt_tokens: 100,
            cached_tokens: 64,
            completion_tokens: out,
            first_ms: Some(412.34),
            total_ms: 1000.06,
            result: result.into(),
            ..Finished::default()
        }
    }

    #[test]
    fn finished_requests_are_numbered_and_asked_for_after_a_number() {
        let metrics = Metrics::new(1000);
        metrics.finished(1001, chat("stop", 10));
        metrics.finished(1002, chat("length", 20));
        metrics.finished(1003, chat("error", 0));
        let all = metrics.json(1004, 0, 0);
        assert_eq!(all["seq"], 3);
        assert_eq!(all["uptime_s"], 4);
        let seqs = |value: &Value| -> Vec<u64> {
            value["requests"].as_array().unwrap().iter().map(|r| r["seq"].as_u64().unwrap()).collect()
        };
        assert_eq!(seqs(&all), [1, 2, 3]);
        assert_eq!(seqs(&metrics.json(1004, 2, 0)), [3]);
        assert!(seqs(&metrics.json(1004, 3, 0)).is_empty());
        let first = &all["requests"][0];
        assert_eq!(first["first_ms"], 412.3);
        assert_eq!(first["total_ms"], 1000.1);
        assert_eq!(first["cached_tokens"], 64);
        assert_eq!(first["cached_known"], true);
        assert!(first.get("draft").is_none() && first.get("questions").is_none());
    }

    #[test]
    fn the_totals_count_every_request_and_the_kept_ones_are_the_last() {
        let metrics = Metrics::new(0);
        for i in 0..KEPT + 3 {
            metrics.finished(1, chat(if i % 2 == 0 { "stop" } else { "cancelled" }, 2));
        }
        metrics.finished(1, chat("error", 0));
        let told = metrics.json(2, 0, 0);
        let requests = told["requests"].as_array().unwrap();
        assert_eq!(requests.len(), KEPT);
        assert_eq!(requests[0]["seq"], 5);
        let totals = &told["totals"];
        assert_eq!(totals["requests"], (KEPT + 4) as u64);
        assert_eq!(totals["failed"], 1);
        assert_eq!(totals["cancelled"], ((KEPT + 3) / 2) as u64);
        assert_eq!(totals["completion_tokens"], (2 * (KEPT + 3)) as u64);
        assert_eq!(totals["prompt_tokens"], (100 * (KEPT + 4)) as u64);
    }

    #[test]
    fn tokens_are_counted_by_the_second_with_the_most_requests_running_in_it() {
        let metrics = Metrics::new(0);
        {
            let one = metrics.begin(9, "chat", "m", true);
            one.token(10);
            let two = metrics.begin(10, "decide", "n", false);
            one.token(10);
            two.token(12);
            let told = metrics.json(12, 0, 0);
            assert_eq!(told["running"], 2);
            assert_eq!(
                told["active"],
                json!([
                    {"id": 1, "at": 9, "kind": "chat", "model": "m", "stream": true, "completion_tokens": 2},
                    {"id": 2, "at": 10, "kind": "decide", "model": "n", "stream": false, "completion_tokens": 1},
                ])
            );
            drop(one);
            assert_eq!(metrics.json(12, 0, 0)["active"][0]["model"], "n");
            two.token(12);
            // 钟往回拨：记在最后那一秒上
            two.token(11);
        }
        let told = metrics.json(13, 0, 0);
        assert_eq!(told["samples"], json!([[10, 2, 2], [12, 3, 2]]));
        assert_eq!((&told["running"], &told["active"]), (&json!(0), &json!([])));
        assert_eq!(metrics.json(13, 0, 10)["samples"], json!([[12, 3, 2]]));
    }

    #[test]
    fn a_request_is_never_both_in_progress_and_finished() {
        let metrics = Metrics::new(0);
        let one = metrics.begin(1, "chat", "m", true);
        one.token(2);
        one.finished(3, chat("stop", 1));
        // 记完的那一刻就不在做的里面了，不等 `one` 放掉
        let told = metrics.json(3, 0, 0);
        assert_eq!((&told["running"], &told["active"]), (&json!(0), &json!([])));
        assert_eq!(told["requests"].as_array().unwrap().len(), 1);
        // 做完的那一条带着它在做时的号
        assert_eq!((&told["requests"][0]["id"], &told["requests"][0]["seq"]), (&json!(1), &json!(1)));
        assert_eq!(told["totals"]["requests"], 1);
        // 后面再出的 token 只进每秒的采样，不再算到哪条在做的请求上
        one.token(4);
        drop(one);
        assert_eq!(metrics.json(4, 0, 0)["active"], json!([]));
    }

    #[test]
    fn seconds_older_than_the_window_are_dropped() {
        let metrics = Metrics::new(0);
        let one = metrics.begin(5, "chat", "m", false);
        one.token(5);
        one.token(6);
        one.token(5 + WINDOW);
        drop(one);
        assert_eq!(metrics.json(5 + WINDOW, 0, 0)["samples"], json!([[6, 1, 1], [5 + WINDOW, 1, 1]]));
        // 没有新的 token 来挤掉时，过了窗口的也不报
        assert_eq!(metrics.json(6 + WINDOW, 0, 0)["samples"], json!([[5 + WINDOW, 1, 1]]));
    }

    #[test]
    fn a_draft_and_the_questions_are_told_when_there_are_any() {
        let metrics = Metrics::new(0);
        let draft = Draft { passes: 7, offered: 20, accepted: 15 };
        metrics.finished(1, Finished { draft: Some(draft), ..chat("stop", 22) });
        metrics.finished(1, Finished { kind: "decide", questions: 3, first_ms: None, ..chat("ok", 0) });
        let told = metrics.json(1, 0, 0);
        assert_eq!(told["requests"][0]["draft"], json!({"passes": 7, "offered": 20, "accepted": 15}));
        assert_eq!(told["requests"][1]["questions"], 3);
        assert_eq!(told["requests"][1]["first_ms"], Value::Null);
    }

    #[test]
    fn a_number_is_read_from_the_query() {
        assert_eq!(number("since=12&after=1700000000", "since"), 12);
        assert_eq!(number("since=12&after=1700000000", "after"), 1700000000);
        assert_eq!(number("", "since"), 0);
        assert_eq!(number("since=abc", "since"), 0);
        assert_eq!(number("sincere=4", "since"), 0);
    }

    #[test]
    fn a_count_from_the_cache_that_is_not_known_is_told_as_zero_and_marked() {
        let metrics = Metrics::new(1000);
        metrics.finished(1001, Finished { cached_unknown: true, cached_tokens: 0, ..chat("cancelled", 3) });
        metrics.finished(1002, chat("cancelled", 3));
        let told = metrics.json(1003, 0, 0);
        let requests = told["requests"].as_array().unwrap();
        assert_eq!(requests.len(), 2);
        assert_eq!(
            (requests[0]["cached_tokens"].as_u64(), requests[0]["cached_known"].as_bool()),
            (Some(0), Some(false))
        );
        assert_eq!(
            (requests[1]["cached_tokens"].as_u64(), requests[1]["cached_known"].as_bool()),
            (Some(64), Some(true))
        );
    }
}
