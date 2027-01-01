//! 不起服务、在这个进程里用一个模型：`bench`、`generate` 用。模型、并批和 `serve` 加载的是同一套，
//! 只走一条请求，不留前缀缓存，不加载视觉部分。
use std::path::Path;
use std::time::{Duration, Instant};

use mlx_rt::serve::{
    BatchHandle, BatchModel, Batcher, BatcherOptions, Finish, ModelProposer, Proposer, Request, Speculation,
};
use mlx_rt::{ChunkSize, Priority, Step, Worker};
use mlx_rt_chat::Text;
use mlx_rt_models::qwen4;

use crate::models;

/// 一个加载着的模型。字段的先后就是放掉的先后：并批先放，工作线程最后。
pub struct Local {
    pub batcher: BatchHandle,
    pub text: Text,
    /// 模型带着多 token 预测层，每一步都猜
    pub proposes: bool,
    /// 加载以后权重在内存里占的
    pub weight_bytes: usize,
    worker: Worker,
}

/// 一条请求量到的。
pub struct Run {
    pub tokens: Vec<u32>,
    /// 交上去到第一个 token（读提示词）
    pub first: Duration,
    /// 第一个 token 到最后一个
    pub rest: Duration,
    pub finish: Option<Finish>,
}

impl Run {
    /// 读提示词每秒几个 token
    pub fn prompt_rate(&self, prompt_tokens: usize) -> f64 {
        rate(prompt_tokens, self.first)
    }

    /// 出字每秒几个 token：第一个以后的那些除以它们用的时间
    pub fn decode_rate(&self) -> f64 {
        rate(self.tokens.len().saturating_sub(1), self.rest)
    }
}

fn rate(count: usize, time: Duration) -> f64 {
    match time.as_secs_f64() {
        seconds if seconds > 0.0 => count as f64 / seconds,
        _ => 0.0,
    }
}

impl Local {
    /// 加载 `dir` 里的模型；`step` 是读提示词一块几个 token。`experts`：Qwen4 的专家留在这些文件里映射着用（`serve` 的
    /// `--qwen4-experts-dir`），不给就全读进内存。
    pub fn load(dir: &Path, step: usize, experts: Option<qwen4::ExpertFiles>) -> Result<Local, String> {
        let text = Text::from_dir(dir).map_err(|e| e.to_string())?;
        let worker = Worker::spawn("model").map_err(|e| e.to_string())?;
        let options = qwen4::Options::new().text_only(true).experts(experts).experts_slots(true);
        let path = dir.to_path_buf();
        let (model, proposes, weight_bytes) = worker
            .spawn_task(Priority::Normal, move |cx| {
                let (served, _) = models::load(&path, &options)?;
                let proposes = served.proposes() || served.drafts();
                let weight_bytes = served.weight_bytes();
                Ok(Step::Done((cx.own(served), proposes, weight_bytes)))
            })
            .wait()
            .map_err(|e| e.to_string())?;
        let speculation = proposes.then(|| Speculation {
            proposer: Box::new(ModelProposer::new()) as Box<dyn Proposer>,
            max_tokens: 16,
            step_tokens: 32,
            adaptive: false,
        });
        let batcher = Batcher::spawn(
            &worker,
            model,
            BatcherOptions {
                max_sequences: 1,
                // 一条请求答完什么都不留：每一遍都从头读提示词
                cache_limit: Some(0),
                speculation,
                step: ChunkSize::Fixed(step.max(1)),
                snapshot_every: Some((step / 32).max(16) as i32),
                exact_resume: true,
                // 两遍之间什么都不算（mlx-rt 默认空闲时隔一秒读一个 token 保温）：量的是引擎自己
                idle: None,
                ..Default::default()
            },
        )
        .map_err(|e| e.to_string())?;
        Ok(Local { batcher, text, proposes, weight_bytes, worker })
    }

    /// 贪心地出最多 `max_tokens` 个 token；出到 `stop` 里的 token 就停（那一个不交给 `each`）。
    /// `salt` 不同的两条请求互不共用前缀缓存。
    pub fn run(
        &self,
        prompt: Vec<u32>,
        max_tokens: u32,
        stop: &[u32],
        salt: u64,
        mut each: impl FnMut(u32),
    ) -> Result<Run, String> {
        let mut request = Request::new(prompt, max_tokens);
        request.stop = stop.iter().map(|&id| vec![id]).collect();
        request.speculate = u32::from(self.proposes);
        let mut bytes = [0u8; 16];
        bytes[..8].copy_from_slice(&salt.to_le_bytes());
        request.cache_salt = Some(bytes);
        let began = Instant::now();
        let mut generation = self.batcher.submit(request).map_err(|e| e.to_string())?;
        let (mut tokens, mut first, mut last) = (Vec::new(), None, began);
        for token in generation.by_ref() {
            let token = token.map_err(|e| e.to_string())?;
            last = Instant::now();
            first.get_or_insert(last);
            tokens.push(token);
            if !stop.contains(&token) {
                each(token);
            }
        }
        let first = first.unwrap_or(last);
        Ok(Run { tokens, first: first - began, rest: last - first, finish: generation.finish().cloned() })
    }

    /// 在模型的工作线程上跑一段（碰 GPU 的都在那儿）。
    pub fn on_worker<T: Send + 'static>(
        &self,
        job: impl FnOnce() -> mlx_rt::Result<T> + Send + 'static,
    ) -> Result<T, String> {
        self.worker.run(job).map_err(|e| e.to_string())
    }
}
