//! 嵌入工作进程（`docs/workers.md`）：按行协议把文字、图片算成向量。模型是 EmbeddingGemma 2，在 mlx-rt 里
//! （`mlx_rt_models::embedding_gemma2`）；这里只有协议这一层、分词和分批。
//!
//! ```text
//! 入：{"op": "embed", "texts": ["…", …], "max_tokens": 2048}     出：{"vectors": [[…], …], "dims": 768, "ms", "path"}
//! 入：{"op": "embed_inputs", "inputs": [条目, …], …}              出：{"vectors": [[…] | null, …], "errors": [null | "原因", …], "dims", "ms", "path"}
//! 入：{"op": "ping"}                                              出：{"ok": true, "dims": 768, …内存}
//! ```
//!
//! 检索用的提示前缀由调用方加好。一条文字是「开头的 token、正文、结尾的 token」，超过 `max_tokens` 截正文、头尾留着；
//! 每批 [`BATCH`] 条。`embed_inputs` 要带 `--media` 起：文字、图片、声音各一条向量。图片、声音各自过自己的
//! 编码器，同一批的行再一起过文字的那一摞层；声音是 WAV，在这里读、混成单声道、重采样到 16 kHz（`mlx_rt_models::wav`）。
//!
//! `--backend ane --plugin <目录> --plugin-sha256 <清单哈希>`：文字改在神经引擎上算（[`crate::ane_embed`]）。有一条比最长的
//! 档位还长、要用的档位系统还没编好、或者神经引擎那边出了错，这一批整批在 GPU 上算；10 分钟里出错 3 次就不再试
//! （`ane` 写 `tripped`）。图片照旧在 GPU 上算。答复里的 `path` 写这条答复的向量是谁算的。
//!
//! 另带 `--audio-plugin <目录> --audio-plugin-sha256 <清单哈希>`（要 `--media`、文字的插件也用上了）：声音编码器也在神经引擎上算
//! （[`crate::ane_audio`]），出来的表示交给文字的插件算成向量。它的函数等文字的在后台加载过才开始加载。一批声音里有一条
//! 比最长的档位还长、要用的档位还没加载好、或者出了错，这一批在 GPU 上算；两个插件各数各的出错次数（`ane_audio` 写
//! `tripped`）。
use std::collections::HashMap;
use std::ops::Range;
use std::path::Path;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use mlx_rt::{memory, Array, Owned, Parameters, Worker};
use mlx_rt_chat::{markers, Text};
use mlx_rt_models::embedding_gemma2::features::{Extractor, Features};
use mlx_rt_models::embedding_gemma2::{Config, Model, Towers, IMAGE_BUDGETS};
use mlx_rt_models::gemma4::image::{self, ImageOptions, Prepared};
use mlx_rt_models::{wav, Checkpoint};
use serde_json::Value;

use crate::ane_audio::{self, Tower};
use crate::ane_embed::{Adapter, Refused};
use crate::lines::{self, base64, int, number, quote, Replies};
use crate::plugin::{self, Chosen};
use crate::{ane, Failure};

/// 文字一批几条
const BATCH: usize = 16;
const DEFAULT_MAX_TOKENS: i64 = 2048;
/// 图片、声音一批几条（请求没给时），声音最长几秒（请求没给时）
const IMAGE_BATCH: i64 = 8;
const AUDIO_BATCH: i64 = 2;
const MAX_AUDIO_SECS: f64 = 30.0;
/// 一批图片最多这么多个 token（张数 × 预算）：默认的 8 张 × 280，超过的拆成小批
const IMAGE_TOKENS_PER_BATCH: i64 = 2240;
/// 条目的三种
const KINDS: [&str; 3] = ["text", "image", "audio"];
const USAGE: &str = "Usage: luoke-engine embed-worker <model directory> [--cache-mb 512] [--media] [--backend mlx|ane --plugin <directory> --plugin-sha256 <manifest hash> [--audio-plugin <directory> --audio-plugin-sha256 <manifest hash>]] [--revocations <file>]";
/// 答复里的 `path`：GPU 上算的
const BUILTIN: &str = "builtin";
/// 神经引擎那条路这么久里出错这么多次就不再试
const TRIP_WINDOW: Duration = Duration::from_secs(600);
const TRIP_COUNT: usize = 3;
/// 熔断以后 `ane` 写的
const TRIPPED: &str = "tripped";
/// 这个检查点神经引擎那条路走不了时 `ane` 写的
const UNSUPPORTED_MODEL: &str = "unsupported_model";
/// 给了声音编码器的插件、但文字的插件没用上或者没带 `--media` 时 `ane_audio` 写的
const NEEDS_TEXT_AND_MEDIA: &str = "needs_text_plugin_and_media";
/// 给了声音编码器的插件、检查点却没有声音编码器时 `ane_audio` 写的
const NO_AUDIO_TOWER: &str = "no_audio_tower";

/// 一个插件近来出错的时刻。
#[derive(Default)]
struct Trip {
    failures: Vec<Instant>,
}

impl Trip {
    /// 记一次出错；返回是不是该停用了（[`TRIP_WINDOW`] 里第 [`TRIP_COUNT`] 次）。
    fn failed(&mut self, now: Instant) -> bool {
        self.failures.retain(|&at| now.duration_since(at) < TRIP_WINDOW);
        self.failures.push(now);
        self.failures.len() >= TRIP_COUNT
    }
}

/// 神经引擎那条路：文字的适配器、声音编码器的适配器（没用上、熔断了是 `None`）。两个插件各数各的出错次数：声音那边
/// 停用了，不带着文字的一起停。
#[derive(Default)]
struct OnAne {
    adapter: Option<Adapter>,
    tripped: bool,
    text: Trip,
    tower: Option<Tower>,
    audio_tripped: bool,
    audio: Trip,
}

/// 一条答复的 `path`：向量全是插件算的才写插件。只有文字、各批都走了神经引擎是文字的插件（`text`）；另有声音、各批
/// 也都走了神经引擎是 `文字的插件+声音的插件`；有在 GPU 上算的图片或声音的（`media_on_gpu`），文字有一批退回了 GPU 的，
/// 什么都没算的，都是 `builtin`。
fn reply_path(text: &str, audio: &str, texts_on_ane: &[bool], media_on_gpu: bool, sounds_on_ane: bool) -> String {
    let nothing = texts_on_ane.is_empty() && !sounds_on_ane;
    if media_on_gpu || nothing || !texts_on_ane.iter().all(|&on| on) {
        BUILTIN.into()
    } else if sounds_on_ane {
        format!("{text}+{audio}")
    } else {
        text.into()
    }
}

/// 一条声音单独成的一行：开头的 token、声音开始、`count` 个占位、声音结束、结尾的 token。
fn sound_row(ends: (u32, u32), sound: &SoundTokens, count: usize) -> Vec<u32> {
    let mut row = vec![ends.0, sound.begin];
    row.resize(2 + count, sound.placeholder);
    row.extend([sound.end, ends.1]);
    row
}

/// 检查点里声音的那几个 token。
#[derive(Debug, Clone, Copy, PartialEq)]
struct SoundTokens {
    begin: u32,
    placeholder: u32,
    end: u32,
}

/// 字段的先后就是放掉的先后：模型先放，工作线程最后。
pub struct Embedder {
    model: Owned<Model>,
    text: Text,
    markers: Vec<String>,
    /// 一行的头、尾两个 token
    ends: (u32, u32),
    dims: usize,
    /// 开了才收 `embed_inputs`（`--media`）
    media: bool,
    /// 各个预算的图片怎么缩放
    budgets: HashMap<usize, ImageOptions>,
    /// 声音的特征怎么算；检查点没有声音编码器、没带 `--media` 时没有
    extractor: Option<Extractor>,
    /// 命令行要了神经引擎：没用上的原因（`ready`、`ping` 里写）和打开了的插件（`ping` 里写它的函数加载到哪儿了）
    ane: Option<Chosen>,
    /// 文字、声音在神经引擎上算的那条路
    on_ane: Mutex<OnAne>,
    /// 命令行带了声音编码器的插件：没用上的原因和打开了的包
    audio: Option<Chosen>,
    /// 声音编码器的插件要对的数、声音的那几个 token；检查点没有声音编码器、没带 `--media` 时没有
    sound: Option<(ane_audio::Model, SoundTokens)>,
    worker: Worker,
}

/// `embed_inputs` 的结果：和条目对齐的向量、做不成的原因、答复里的 `path`。
type Embedded = (Vec<Option<Vec<f32>>>, Vec<Option<Fault>>, String);

/// 一条做不成的原因。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Fault {
    /// 图片本身读不了（base64、格式、预算不对）
    Image,
    /// 声音本身读不了（base64、不是认得的 WAV、采样率不收）
    Audio,
    /// 声音比请求许的长
    TooLong,
    /// 算的时候出的错
    Failed,
}

impl Fault {
    fn name(self) -> &'static str {
        match self {
            Fault::Image => "image_unreadable",
            Fault::Audio => "audio_unreadable",
            Fault::TooLong => "audio_too_long",
            Fault::Failed => "embed_failed",
        }
    }
}

/// 这个预算的图片一批放几张：请求要的张数，但张数 × 预算不超过 [`IMAGE_TOKENS_PER_BATCH`]，至少一张。
fn image_batch_size(requested: i64, budget: i64) -> usize {
    requested.max(1).min(IMAGE_TOKENS_PER_BATCH / budget.max(1)).max(1) as usize
}

/// 带头尾的一行：超过 `max_tokens` 截正文，头尾留着。
fn row(plain: &[u32], ends: (u32, u32), max_tokens: i64) -> Vec<u32> {
    let keep = usize::try_from(max_tokens - 2).unwrap_or(0).min(plain.len());
    let mut row = Vec::with_capacity(keep + 2);
    row.push(ends.0);
    row.extend_from_slice(&plain[..keep]);
    row.push(ends.1);
    row
}

/// 条目各是哪一种、图片的预算：`(种类, 预算)`，不认的（不是对象、三种键不是正好有一个）是 `None`。
fn kinds(inputs: &[Value]) -> Vec<Option<(usize, i64)>> {
    inputs
        .iter()
        .map(|item| {
            let keys = item.as_object()?;
            let mut present = (0..KINDS.len()).filter(|&kind| keys.contains_key(KINDS[kind]));
            let kind = present.next().filter(|_| present.next().is_none())?;
            let budget = if kind == 1 { int(item, "budget", 0) } else { 0 };
            Some((kind, budget))
        })
        .collect()
}

/// 读检查点。不收图片、声音时不读那两个编码器：它们的权重留在文件里，不占内存。在工作线程上调。
fn open(path: &Path, media: bool) -> mlx_rt::Result<Model> {
    if media {
        // 检查点有哪个就建哪个
        return Model::open_with(path, Towers::ALL);
    }
    let Checkpoint { config, params, .. } = Checkpoint::open(path)?;
    let model = Model::new(&Config::from_json(&config)?, None, &params)?;
    for unread in ["vision_tower", "embed_vision", "audio_tower", "embed_audio"] {
        params.ignore(unread);
    }
    params.finish()?;
    model.eval()?;
    Ok(model)
}

impl Embedder {
    /// 加载 `dir` 里的模型。
    pub fn load(dir: &Path, media: bool, mut ane: Option<Chosen>) -> Result<Embedder, String> {
        // 权重文件里不能有头没说到的字节（契约 §3）
        crate::weights::check_dir(dir)?;
        let text = Text::from_dir(dir).map_err(|e| e.to_string())?;
        let worker = Worker::spawn("embed").map_err(|e| e.to_string())?;
        let path = dir.to_path_buf();
        let model = worker.own(move || open(&path, media)).map_err(|e| e.to_string())?;
        let (config, vision, features, tower) = worker
            .run_with(&model, |model| {
                Ok((
                    model.config.clone(),
                    model.vision().is_some(),
                    model.audio().is_some().then(|| model.feature_options()).transpose()?,
                    model.audio().map(|audio| audio.config.clone()),
                ))
            })
            .map_err(|e| e.to_string())?;
        let sound = features.as_ref().zip(tower).map(|(options, tower)| {
            let numbers = ane_audio::Model {
                mels: options.mel_bins as i64,
                width: i64::from(config.hidden_size),
                past: i64::from(tower.past),
                future: i64::from(tower.future),
            };
            let tokens = SoundTokens {
                begin: tower.begin_audio_token,
                placeholder: tower.audio_token,
                end: tower.end_audio_token,
            };
            (numbers, tokens)
        });
        let (ends, dims) = ((config.bos_token, config.eos_token), config.embedding_dim as usize);
        // 插件打开了：适配器核清单里它用的数、取模型的词表。不认的原因写进 `ane`，照旧在 GPU 上算
        let mut on_ane = OnAne::default();
        if let Some(chosen) = ane.as_mut() {
            if let Some(package) = chosen.package.clone() {
                match Adapter::new(package, &worker, &model, &config) {
                    Ok(adapter) => on_ane.adapter = Some(adapter),
                    Err(Refused::Manifest(why)) => {
                        let reason = ane::manifest_failure(&why);
                        eprintln!("luoke-engine: {reason}");
                        chosen.reject(reason);
                    }
                    Err(Refused::Model(why)) => {
                        eprintln!("luoke-engine: ANE 用不了：{why}");
                        chosen.reason = UNSUPPORTED_MODEL.into();
                    }
                }
            }
        }
        if media && !vision {
            return Err("这个检查点没有视觉部分（--media 要用）".into());
        }
        // 没有声音编码器的检查点照样收图片，声音的条目答 embed_failed
        let extractor = features.map(|options| Extractor::new(&options)).transpose().map_err(|e| e.to_string())?;
        let mut budgets = HashMap::new();
        if media {
            for budget in IMAGE_BUDGETS {
                let options =
                    worker.run_with(&model, move |model| model.image_options(budget)).map_err(|e| e.to_string())?;
                budgets.insert(budget, options);
            }
        }
        Ok(Embedder {
            model,
            text,
            markers: markers::markers(dir),
            ends,
            dims,
            media,
            budgets,
            extractor,
            ane,
            on_ane: Mutex::new(on_ane),
            audio: None,
            sound,
            worker,
        })
    }

    /// 命令行带了声音编码器的插件（`--audio-plugin`）：`chosen` 是核出来的结果。包打开了就让适配器核清单里它用的数；
    /// 不认的原因写进 `ane_audio`，声音照旧在 GPU 上算。
    pub fn use_audio(&mut self, mut chosen: Chosen) {
        if let Some(package) = chosen.package.clone() {
            match self.sound.map(|(numbers, _)| Tower::new(package, &numbers)) {
                Some(Ok(tower)) => self.on_ane().tower = Some(tower),
                Some(Err(why)) => {
                    let reason = ane::manifest_failure(&why);
                    eprintln!("luoke-engine: {reason}");
                    chosen.reject(reason);
                }
                None => {
                    chosen.package = None;
                    chosen.reason = NO_AUDIO_TOWER.into();
                }
            }
        }
        self.audio = Some(chosen);
    }

    /// 声音是不是也在神经引擎上算（声音编码器的适配器接上了、没熔断）。
    pub fn uses_ane_audio(&self) -> bool {
        self.on_ane().tower.is_some()
    }

    /// 声音编码器的插件能不能用得上：文字的插件用着、开了图片和声音（`--media`）。用不上时返回 `ane_audio` 写的原因。
    pub fn audio_plugin_wanted(&self) -> Result<(), &'static str> {
        if !(self.uses_ane() && self.media) {
            Err(NEEDS_TEXT_AND_MEDIA)
        } else if self.sound.is_none() {
            Err(NO_AUDIO_TOWER)
        } else {
            Ok(())
        }
    }

    fn on_ane(&self) -> MutexGuard<'_, OnAne> {
        self.on_ane.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// 文字是不是在神经引擎上算（适配器接上了、没熔断）。
    pub fn uses_ane(&self) -> bool {
        self.on_ane().adapter.is_some()
    }

    /// `ready`、`ping` 里的 `backend`：这个进程的文字在哪儿算。
    fn backend(&self) -> &'static str {
        if self.uses_ane() {
            plugin::BACKEND
        } else {
            "mlx"
        }
    }

    /// 用着神经引擎：在后台一个一个加载选中的档位（头一次系统要编译），不挡着起来；没加载好的档位这期间走 GPU。
    /// 没用上的不加载。
    pub fn load_functions(&self) {
        if self.uses_ane() {
            lines::load_plugin(self.ane.as_ref());
        }
    }

    /// 声音编码器的各档也在后台加载，等文字的加载过才开始：声音的要现编时，文字的函数不用排在它后面。
    pub fn load_audio_functions(&self) {
        let text = self.ane.as_ref().and_then(|chosen| chosen.package.clone());
        if let (true, Some(package)) = (self.uses_ane_audio(), self.audio.as_ref().and_then(|c| c.package.as_ref())) {
            package.load_in_background_after(text.filter(|_| self.uses_ane()));
        }
    }

    /// 声音走神经引擎时 `path` 里加号后面的那一截（声音编码器的插件名 @ 版本）
    fn audio_plugin_path(&self) -> &str {
        self.audio.as_ref().and_then(|chosen| chosen.path.as_deref()).unwrap_or(plugin::BACKEND)
    }

    /// 走神经引擎时答复里的 `path`（插件名 @ 版本）
    fn plugin_path(&self) -> &str {
        self.ane.as_ref().and_then(|chosen| chosen.path.as_deref()).unwrap_or(plugin::BACKEND)
    }

    fn tokens(&self, text: &str, max_tokens: i64) -> mlx_rt::Result<Vec<u32>> {
        let plain = self
            .text
            .encode(&markers::neutralize(text, &self.markers))
            .map_err(|e| mlx_rt::Error::new(e.to_string()))?;
        Ok(row(&plain, self.ends, max_tokens))
    }

    /// 一批行各一条向量。
    fn embed_rows(&self, rows: Vec<Vec<u32>>) -> mlx_rt::Result<Vec<Vec<f32>>> {
        if rows.is_empty() {
            return Ok(Vec::new());
        }
        let (count, dims) = (rows.len(), self.dims);
        let flat = self.worker.run_with(&self.model, move |model| {
            let rows: Vec<&[u32]> = rows.iter().map(Vec::as_slice).collect();
            model.embed_tokens(&rows)?.to_vec_f32()
        })?;
        if flat.len() != count * dims {
            return Err(mlx_rt::Error::new("the vectors are not of the model's width"));
        }
        Ok(flat.chunks_exact(dims).map(<[f32]>::to_vec).collect())
    }

    /// 每条文字一条向量。
    pub fn embed(&self, texts: &[&str], max_tokens: i64) -> mlx_rt::Result<Vec<Vec<f32>>> {
        Ok(self.embed_traced(texts, max_tokens)?.0)
    }

    /// 每条文字一条向量，和它们是不是神经引擎算的。用着神经引擎就先试它（这一次的文字一起挑档位）；有一条装不下、
    /// 要用的档位还没编好、出了错，这一次整批在 GPU 上算（每批 [`BATCH`] 条）。
    fn embed_traced(&self, texts: &[&str], max_tokens: i64) -> mlx_rt::Result<(Vec<Vec<f32>>, bool)> {
        if texts.is_empty() {
            return Ok((Vec::new(), false));
        }
        let rows = texts.iter().map(|text| self.tokens(text, max_tokens)).collect::<mlx_rt::Result<Vec<_>>>()?;
        {
            let mut on_ane = self.on_ane();
            let tried = on_ane.adapter.as_ref().map(|adapter| adapter.embed(&self.worker, &rows));
            match tried {
                Some(Ok(Some(vectors))) => return Ok((vectors, true)),
                Some(Err(why)) => {
                    // 出错的这次走 GPU；10 分钟里第 3 次就不再试了
                    eprintln!("luoke-engine: ANE 上算嵌入出错：{why}");
                    let _ = memory::clear_cache();
                    if on_ane.text.failed(Instant::now()) {
                        on_ane.adapter = None;
                        on_ane.tripped = true;
                        eprintln!("luoke-engine: ANE 那条路出错太多，这个进程不再用它");
                    }
                }
                Some(Ok(None)) | None => {}
            }
        }
        let mut out = Vec::with_capacity(rows.len());
        for batch in rows.chunks(BATCH) {
            out.extend(self.embed_rows(batch.to_vec())?);
        }
        Ok((out, false))
    }

    /// 一张图片（base64 的文件）解出来、缩放好。不碰 GPU，在这个线程上做；文件头里写的像素超了的不解（mlx-rt 的上限）。
    fn picture(&self, file: Option<&str>, budget: i64) -> Result<Prepared, Fault> {
        let options = usize::try_from(budget).ok().and_then(|budget| self.budgets.get(&budget)).ok_or(Fault::Image)?;
        let bytes = file.and_then(|text| base64(text, false)).ok_or(Fault::Image)?;
        image::decode(&bytes).and_then(|picture| image::prepare(&picture, options)).map_err(|_| Fault::Image)
    }

    /// 一条声音（base64 的 WAV）的特征。读文件、重采样、算特征都不碰 GPU，在这个线程上做。
    fn sound(&self, file: Option<&str>, max_seconds: f64) -> Result<Features, Fault> {
        let bytes = file.and_then(|text| base64(text, true)).ok_or(Fault::Audio)?;
        // 没有声音编码器：文件读得了、不太长的才轮到说做不了（和 Swift 版一样的先后）
        let rate = self.extractor.as_ref().map_or(16_000, |extractor| extractor.options().sampling_rate as usize);
        let samples = wav::decode(&bytes, rate, max_seconds).map_err(|fault| match fault {
            wav::Fault::Unreadable => Fault::Audio,
            wav::Fault::TooLong => Fault::TooLong,
        })?;
        // 短得连一帧都没有的声音在这里出错
        self.extractor.as_ref().and_then(|extractor| extractor.log_mel(&samples).ok()).ok_or(Fault::Failed)
    }

    /// 同一种的一批（图片或声音）各一条向量：先一起算，算不成就放掉 MLX 留着的缓冲、逐条重算，还不成的那条是 `None`。
    fn vectors_of<T: Send + Sync + 'static>(
        &self,
        items: Vec<T>,
        run: fn(&Model, &[&T]) -> mlx_rt::Result<Array>,
    ) -> Vec<Option<Vec<f32>>> {
        let items = Arc::new(items);
        let attempt = |range: Range<usize>| -> Option<Vec<Vec<f32>>> {
            let (held, count, dims) = (items.clone(), range.len(), self.dims);
            let flat = self.worker.run_with(&self.model, move |model| {
                let batch: Vec<&T> = held[range].iter().collect();
                run(model, &batch)?.to_vec_f32()
            });
            match flat {
                Ok(flat) if flat.len() == count * dims => Some(flat.chunks_exact(dims).map(<[f32]>::to_vec).collect()),
                _ => {
                    let _ = memory::clear_cache();
                    None
                }
            }
        };
        if let Some(all) = attempt(0..items.len()) {
            return all.into_iter().map(Some).collect();
        }
        (0..items.len()).map(|one| attempt(one..one + 1).and_then(|mut vector| vector.pop())).collect()
    }

    /// 文字、图片、声音混着来的一批条目：每条一条向量；做不成的那条向量是 `None`、原因在第二个返回值里。
    /// 不认的条目两样都是 `None`。顺序：文字（每批 16 条），图片（预算从小到大，同一个预算的一批），声音。
    fn embed_inputs(&self, inputs: &[Value], max_tokens: i64, batches: (i64, i64), max_audio_secs: f64) -> Embedded {
        let mut vectors: Vec<Option<Vec<f32>>> = vec![None; inputs.len()];
        let mut errors: Vec<Option<Fault>> = vec![None; inputs.len()];
        let kinds = kinds(inputs);
        let of = |kind: usize| -> Vec<usize> {
            (0..inputs.len()).filter(|&i| kinds[i].is_some_and(|(k, _)| k == kind)).collect()
        };
        let field = |i: usize, kind: usize| inputs[i].get(KINDS[kind]).and_then(Value::as_str);
        // 文字的各批是不是神经引擎算的
        let mut texts_on_ane = Vec::new();

        for batch in of(0).chunks(BATCH) {
            let texts: Vec<&str> = batch.iter().map(|&i| field(i, 0).unwrap_or("")).collect();
            match self.embed_traced(&texts, max_tokens) {
                Ok((done, on_ane)) => {
                    texts_on_ane.push(on_ane);
                    batch.iter().zip(done).for_each(|(&i, vector)| vectors[i] = Some(vector));
                }
                Err(_) => {
                    // 一条坏的别连累同批的：逐条重算
                    let _ = memory::clear_cache();
                    for (&i, text) in batch.iter().zip(texts) {
                        match self.embed_traced(&[text], max_tokens) {
                            Ok((mut one, on_ane)) if one.len() == 1 => {
                                texts_on_ane.push(on_ane);
                                vectors[i] = one.pop();
                            }
                            _ => {
                                let _ = memory::clear_cache();
                                errors[i] = Some(Fault::Failed);
                            }
                        }
                    }
                }
            }
        }
        let mut put = |i: usize, one: Result<Vec<f32>, Fault>| match one {
            Ok(vector) => vectors[i] = Some(vector),
            Err(fault) => errors[i] = Some(fault),
        };
        let budget = |i: usize| kinds[i].map_or(0, |(_, budget)| budget);
        let mut pictures = of(1);
        pictures.sort_by_key(|&i| budget(i));
        for same in pictures.chunk_by(|&a, &b| budget(a) == budget(b)) {
            for batch in same.chunks(image_batch_size(batches.0, budget(same[0]))) {
                let prepared = batch.iter().map(|&i| self.picture(field(i, 1), budget(i))).collect();
                let done = self.several(prepared, |model, batch| model.embed_images(batch));
                batch.iter().zip(done).for_each(|(&i, one)| put(i, one));
            }
        }
        // 声音：各批是神经引擎算的还是 GPU 算的
        let (mut sounds_on_ane, mut sounds_on_gpu) = (false, false);
        for batch in of(2).chunks(batches.1.max(1) as usize) {
            let heard: Vec<Result<Features, Fault>> =
                batch.iter().map(|&i| self.sound(field(i, 2), max_audio_secs)).collect();
            let readable: Vec<&Features> = heard.iter().filter_map(|one| one.as_ref().ok()).collect();
            if readable.is_empty() {
                // 这一批没有一条读得了：什么都没算，不算走了哪条路
                for (&i, one) in batch.iter().zip(heard) {
                    put(i, one.map(|_| Vec::new()));
                }
                continue;
            }
            match self.sounds_on_ane(&readable) {
                Some(done) => {
                    sounds_on_ane = true;
                    let mut done = done.into_iter();
                    for (&i, one) in batch.iter().zip(&heard) {
                        put(i, one.as_ref().map_err(|&fault| fault).and_then(|_| done.next().ok_or(Fault::Failed)));
                    }
                }
                None => {
                    sounds_on_gpu = true;
                    let done = self.several(heard, |model, batch| model.embed_sounds(batch));
                    batch.iter().zip(done).for_each(|(&i, one)| put(i, one));
                }
            }
        }
        let media = !pictures.is_empty() || sounds_on_gpu;
        let path = reply_path(self.plugin_path(), self.audio_plugin_path(), &texts_on_ane, media, sounds_on_ane);
        (vectors, errors, path)
    }

    /// 一批声音全在神经引擎上算（声音编码器的插件加文字的插件），各一条向量。有一条做不了（比最长的档位还长、要用的
    /// 档位还没加载好、位置数对不上）或者出了错，返回 `None`：整批走 GPU。两段各算各的错：声音编码器出的错记在声音的
    /// 插件上，文字那一段出的错记在文字的插件上。
    fn sounds_on_ane(&self, sounds: &[&Features]) -> Option<Vec<Vec<f32>>> {
        let (_, tokens) = self.sound?;
        let mut on_ane = self.on_ane();
        let mut out = Vec::with_capacity(sounds.len());
        for sound in sounds {
            // 文字的插件停用了：声音也走不成
            on_ane.adapter.as_ref()?;
            let wanted = sound.soft_tokens();
            let rows = match on_ane.tower.as_ref()?.encode(&self.worker, sound) {
                Ok(Some((rows, count))) if count == wanted => rows,
                Ok(_) => return None,
                Err(why) => {
                    eprintln!("luoke-engine: ANE 上算声音出错：{why}");
                    let _ = memory::clear_cache();
                    if on_ane.audio.failed(Instant::now()) {
                        on_ane.tower = None;
                        on_ane.audio_tripped = true;
                        eprintln!("luoke-engine: 声音编码器的插件出错太多，这个进程不再用它");
                    }
                    return None;
                }
            };
            let row = sound_row(self.ends, &tokens, wanted);
            match on_ane.adapter.as_ref()?.embed_media(&self.worker, &row, tokens.placeholder, &rows) {
                Ok(Some(vector)) => out.push(vector),
                Ok(None) => return None,
                Err(why) => {
                    eprintln!("luoke-engine: ANE 上算嵌入出错：{why}");
                    let _ = memory::clear_cache();
                    if on_ane.text.failed(Instant::now()) {
                        on_ane.adapter = None;
                        on_ane.tripped = true;
                        eprintln!("luoke-engine: ANE 那条路出错太多，这个进程不再用它");
                    }
                    return None;
                }
            }
        }
        Some(out)
    }

    /// 一批图片或声音：读得了的一起算（[`Embedder::vectors_of`]），读不了的留着它的原因，算不成的是 `embed_failed`。
    fn several<T: Send + Sync + 'static>(
        &self,
        items: Vec<Result<T, Fault>>,
        run: fn(&Model, &[&T]) -> mlx_rt::Result<Array>,
    ) -> Vec<Result<Vec<f32>, Fault>> {
        let mut out: Vec<Result<Vec<f32>, Fault>> = Vec::with_capacity(items.len());
        let (mut readable, mut places) = (Vec::new(), Vec::new());
        for item in items {
            match item {
                Ok(item) => {
                    places.push(out.len());
                    readable.push(item);
                    out.push(Err(Fault::Failed));
                }
                Err(fault) => out.push(Err(fault)),
            }
        }
        if !readable.is_empty() {
            for (place, vector) in places.into_iter().zip(self.vectors_of(readable, run)) {
                out[place] = vector.ok_or(Fault::Failed);
            }
        }
        out
    }

    /// `ready`、`ping` 里的 `ane`：没要神经引擎是 `None`；用着是 `ok`，后台加载出过错是 `load_failed: …`（加载成了的
    /// 档位照用）；熔断了是 `tripped`；没用上是原因。
    fn ane_state(&self) -> Option<String> {
        let chosen = self.ane.as_ref()?;
        let on_ane = self.on_ane();
        Some(match (&on_ane.adapter, &chosen.package) {
            _ if on_ane.tripped => TRIPPED.into(),
            (Some(_), Some(package)) => package.outcome(),
            _ => chosen.reason.clone(),
        })
    }

    /// `ready` 里的 `"ane_profile": "<行名>", `：用着神经引擎、插件按芯片选了一行时才有（`ping` 里的那一项在
    /// [`lines::ane_progress`]）。
    fn profile_field(&self) -> String {
        let row = self.ane.as_ref().and_then(|chosen| chosen.package.as_ref()).and_then(|package| package.profile());
        match row {
            Some(row) if self.uses_ane() => format!("\"ane_profile\": {}, ", quote(row)),
            _ => String::new(),
        }
    }

    /// `ready`、`ping` 里的 `ane_audio`：没给声音编码器的插件是 `None`；用着是 `ok`，后台加载出过错是 `load_failed: …`
    /// （加载成了的档位照用）；熔断了是 `tripped`；没用上是原因。
    fn audio_state(&self) -> Option<String> {
        let chosen = self.audio.as_ref()?;
        let on_ane = self.on_ane();
        Some(match (&on_ane.tower, &chosen.package) {
            _ if on_ane.audio_tripped => TRIPPED.into(),
            (Some(_), Some(package)) => package.outcome(),
            _ => chosen.reason.clone(),
        })
    }

    /// `ready`、`ping` 里神经引擎的那几项（前面不带逗号，后面带）。
    fn ane_fields(&self) -> String {
        let mut out = self.ane_state().map(|state| format!("\"ane\": {}, ", quote(&state))).unwrap_or_default();
        if let Some(state) = self.audio_state() {
            out.push_str(&format!("\"ane_audio\": {}, ", quote(&state)));
        }
        out
    }

    /// `ping` 里声音编码器的插件加载到哪儿了（后面带逗号和空格）：`"ane_audio_functions": {…}`，写法同 `ane_functions`。
    /// 没打开包是空的。
    fn audio_progress(&self) -> String {
        let package = self.audio.as_ref().and_then(|chosen| chosen.package.as_ref());
        package.map(|package| format!("\"ane_audio_functions\": {}, ", package.functions_json())).unwrap_or_default()
    }

    /// 处理一行请求，返回一行答复。算的时候出了错，这一条答 `{"error": "RuntimeError"}`（只说类别，不带内容），
    /// MLX 留着的缓冲放掉，后面的请求照常。
    pub fn handle(&self, line: &str) -> String {
        match self.answer(line) {
            Ok(reply) => reply,
            Err(_) => {
                let _ = memory::clear_cache();
                "{\"error\": \"RuntimeError\"}".into()
            }
        }
    }

    fn answer(&self, line: &str) -> mlx_rt::Result<String> {
        let request = match serde_json::from_str::<Value>(line) {
            Ok(request) if request.is_object() => request,
            _ => return Ok("{\"error\": \"bad json\"}".into()),
        };
        let op = request.get("op").and_then(Value::as_str);
        if op == Some("ping") {
            return Ok(format!(
                "{{\"ok\": true, \"dims\": {}, \"backend\": {}, {}{}{}{}}}",
                self.dims,
                quote(self.backend()),
                self.ane_fields(),
                lines::ane_progress(self.ane.as_ref()),
                self.audio_progress(),
                lines::memory_fields(true)
            ));
        }
        let began = Instant::now();
        let tail = |path: &str| {
            format!(
                "\"dims\": {}, \"ms\": {:.2}, \"path\": {}",
                self.dims,
                began.elapsed().as_secs_f64() * 1e3,
                quote(path)
            )
        };
        let vector = |v: &[f32]| format!("[{}]", v.iter().map(|&x| number(x)).collect::<Vec<_>>().join(", "));
        if op == Some("embed_inputs") {
            if !self.media {
                return Err(mlx_rt::Error::new("embed_inputs needs --media"));
            }
            // 0 当没给；负数原样（正文一个 token 都不留）
            let max_tokens = Some(int(&request, "max_tokens", 0)).filter(|&n| n != 0).unwrap_or(DEFAULT_MAX_TOKENS);
            let none = Vec::new();
            let inputs = request.get("inputs").and_then(Value::as_array).unwrap_or(&none);
            let batches = (int(&request, "image_batch", IMAGE_BATCH), int(&request, "audio_batch", AUDIO_BATCH));
            // 0 当没给
            let seconds = request.get("max_audio_secs").and_then(Value::as_f64).filter(|&seconds| seconds != 0.0);
            let (vectors, errors, path) =
                self.embed_inputs(inputs, max_tokens, batches, seconds.unwrap_or(MAX_AUDIO_SECS));
            let vectors: Vec<String> = vectors.iter().map(|v| v.as_deref().map_or("null".into(), vector)).collect();
            let errors: Vec<String> =
                errors.iter().map(|e| e.map_or("null".into(), |fault| quote(fault.name()))).collect();
            return Ok(format!(
                "{{\"vectors\": [{}], \"errors\": [{}], {}}}",
                vectors.join(", "),
                errors.join(", "),
                tail(&path)
            ));
        }
        let texts: Vec<&str> = match request.get("texts") {
            None | Some(Value::Null) => Vec::new(),
            Some(Value::Array(list)) => match list.iter().map(Value::as_str).collect::<Option<Vec<_>>>() {
                Some(texts) => texts,
                None => return Ok("{\"error\": \"TypeError\"}".into()),
            },
            Some(_) => return Ok("{\"error\": \"TypeError\"}".into()),
        };
        let max_tokens = Some(int(&request, "max_tokens", 0)).filter(|&n| n > 0).unwrap_or(DEFAULT_MAX_TOKENS);
        let (vectors, on_ane) = self.embed_traced(&texts, max_tokens)?;
        let vectors: Vec<String> = vectors.iter().map(|v| vector(v)).collect();
        let path = if on_ane { self.plugin_path() } else { BUILTIN };
        Ok(format!("{{\"vectors\": [{}], {}}}", vectors.join(", "), tail(path)))
    }
}

/// 命令行入口：`luoke-engine embed-worker <模型目录> [--cache-mb 512] [--media]`。读到标准输入结束才返回。
pub fn run(args: &[String]) -> Result<(), Failure> {
    let started = Instant::now();
    // 别的代码往标准输出打的东西进日志，标准输出只出协议的那几行
    let mut replies = Replies::reserve_stdout();
    let usage = |e: String| (2u8, format!("{e}\n{USAGE}"));
    let integers: Vec<&str> = ["--cache-mb"].into_iter().chain(lines::BACKEND_INTEGERS.iter().copied()).collect();
    let texts: Vec<&str> =
        lines::BACKEND_TEXTS.iter().copied().chain(["--audio-plugin", "--audio-plugin-sha256"]).collect();
    let flags: Vec<&str> = lines::BACKEND_FLAGS.iter().copied().chain(["--media"]).collect();
    let parsed = lines::parse(args, &integers, &texts, &flags).map_err(usage)?;
    lines::enforce_revocations(&parsed)?;
    let (only, ane) = lines::choose_backend(&parsed, &crate::plugin::EMBEDDER, USAGE)?;
    if only {
        // 只编：不读模型，打完那一行就结束进程。声音编码器的插件要文字的插件核过、带了 --media 才核、才编，
        // 排在文字的后面
        let audio = match parsed.texts.contains_key(plugin::AUDIO_PLUGIN_FLAGS.plugin) {
            false => None,
            true if ane.as_ref().is_some_and(|chosen| chosen.package.is_some()) && parsed.flags.contains("--media") => {
                Some(plugin::choose_here_with(&parsed, &plugin::AUDIO_PLUGIN_FLAGS, &plugin::AUDIO_TOWER)?)
            }
            true => Some(Chosen::unused(NEEDS_TEXT_AND_MEDIA)),
        };
        let timeout = lines::compile_timeout(&parsed);
        lines::exit_now(lines::compile(&mut replies, ane.as_ref(), audio.as_ref(), started, timeout));
    }
    match serve(&mut replies, &parsed, ane) {
        0 => Ok(()),
        code => Err((code, String::new())),
    }
}

/// 加载、预热、打 `ready`，然后一行请求一行答复。返回退出码。
fn serve(replies: &mut Replies, parsed: &lines::Arguments, ane: Option<Chosen>) -> u8 {
    let cache_mb = parsed.values.get("--cache-mb").copied().unwrap_or(512);
    if let Err(e) = memory::set_cache_limit((cache_mb.max(64) as usize) << 20) {
        return replies.not_ready(&e.to_string());
    }
    let media = parsed.flags.contains("--media");
    let loaded = Embedder::load(Path::new(&parsed.model_dir), media, ane).and_then(|embedder| {
        if embedder.uses_ane() {
            // 插件的档位在后台加载（头一次系统要编译），不挡着起来。GPU 的预热不付：那条路用到再说
            embedder.load_functions();
            return Ok(embedder);
        }
        // 预热：头两次要编译内核，起来时先付掉
        for _ in 0..2 {
            embedder.embed(&["task: search result | query: warm up"], DEFAULT_MAX_TOKENS).map_err(|e| e.to_string())?;
        }
        Ok(embedder)
    });
    let mut embedder = match loaded {
        Ok(embedder) => embedder,
        Err(e) => return replies.not_ready(&e),
    };
    // 声音编码器的插件：文字的插件用上了、又开了图片和声音才核它；它的各档排在文字的后面加载
    if parsed.texts.contains_key(plugin::AUDIO_PLUGIN_FLAGS.plugin) {
        let chosen = match embedder.audio_plugin_wanted() {
            Err(reason) => Chosen::unused(reason),
            Ok(()) => match plugin::choose_here_with(parsed, &plugin::AUDIO_PLUGIN_FLAGS, &plugin::AUDIO_TOWER) {
                Ok(chosen) => chosen,
                Err((code, message)) => {
                    eprintln!("{message}");
                    return code;
                }
            },
        };
        embedder.use_audio(chosen);
        embedder.load_audio_functions();
    }
    // `audio`：`embed_inputs` 里声音的条目做不做得了
    let audio = if media { format!(", \"audio\": {}", embedder.extractor.is_some()) } else { String::new() };
    let ready = format!(
        "{{\"ready\": true, \"dims\": {}, \"module\": \"rt\", \"media\": {media}{audio}, \"backend\": {}, {}{}\"cache_limit_mb\": {cache_mb}, {}}}",
        embedder.dims,
        quote(embedder.backend()),
        embedder.ane_fields(),
        embedder.profile_field(),
        lines::memory_fields(true)
    );
    lines::run(replies, &ready, None, lines::stdin_line, |line| embedder.handle(line))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_row_keeps_its_ends_when_the_text_is_cut() {
        let plain = [10, 11, 12, 13];
        assert_eq!(row(&plain, (2, 1), 2048), [2, 10, 11, 12, 13, 1]);
        assert_eq!(row(&plain, (2, 1), 6), [2, 10, 11, 12, 13, 1]);
        assert_eq!(row(&plain, (2, 1), 4), [2, 10, 11, 1]);
        assert_eq!(row(&plain, (2, 1), 2), [2, 1]);
        assert_eq!(row(&plain, (2, 1), 1), [2, 1]);
        assert_eq!(row(&plain, (2, 1), -3), [2, 1]);
        assert_eq!(row(&[], (2, 1), 2048), [2, 1]);
    }

    #[test]
    fn an_entry_is_one_of_three_kinds() {
        let inputs = [
            json!({"text": "x"}),
            json!({"image": "AA==", "budget": 280}),
            json!({"image": "AA=="}),
            json!({"audio": "AA=="}),
            json!({"text": "x", "image": "AA=="}),
            json!({"text": null}),
            json!({"video": "x"}),
            json!("text"),
            json!(null),
        ];
        assert_eq!(
            kinds(&inputs),
            [Some((0, 0)), Some((1, 280)), Some((1, 0)), Some((2, 0)), None, Some((0, 0)), None, None, None]
        );
        assert_eq!((Fault::Image.name(), Fault::Failed.name()), ("image_unreadable", "embed_failed"));
        assert_eq!((Fault::Audio.name(), Fault::TooLong.name()), ("audio_unreadable", "audio_too_long"));
    }

    #[test]
    fn a_batch_of_images_stays_under_the_token_limit() {
        // 请求要的张数，但张数 × 预算不超过 2240；至少一张
        assert_eq!([70, 140, 280, 560, 1120].map(|budget| image_batch_size(8, budget)), [8, 8, 8, 4, 2]);
        assert_eq!([70, 140, 280, 560, 1120].map(|budget| image_batch_size(64, budget)), [32, 16, 8, 4, 2]);
        assert_eq!((image_batch_size(0, 280), image_batch_size(-3, 280), image_batch_size(3, 0)), (1, 1, 3));
        assert_eq!(image_batch_size(8, 4480), 1);
    }

    fn wav_base64(rate: u32, seconds: f64) -> String {
        use base64_for_tests::encode;
        // 一个 440 Hz 的音，单声道 16 位
        let frames: Vec<Vec<f64>> = (0..(f64::from(rate) * seconds) as usize)
            .map(|i| vec![0.5 * (2.0 * std::f64::consts::PI * 440.0 * i as f64 / f64::from(rate)).sin()])
            .collect();
        encode(&wav::encode(1, 16, rate, &frames, false))
    }

    /// 测试里写 base64 用的（引擎里只有解的那一半）。
    mod base64_for_tests {
        pub fn encode(bytes: &[u8]) -> String {
            const LETTERS: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
            let mut out = String::new();
            for three in bytes.chunks(3) {
                let word =
                    three.iter().fold(0u32, |word, &byte| word << 8 | u32::from(byte)) << (8 * (3 - three.len()));
                for place in 0..4 {
                    if place <= three.len() {
                        out.push(LETTERS[(word >> (18 - 6 * place) & 63) as usize] as char);
                    } else {
                        out.push('=');
                    }
                }
            }
            out
        }

        #[test]
        fn what_is_written_reads_back() {
            for text in ["", "a", "ab", "abc", "abcd", "声音"] {
                assert_eq!(crate::lines::base64(&encode(text.as_bytes()), true).as_deref(), Some(text.as_bytes()));
            }
            assert_eq!(encode(b"ab"), "YWI=");
        }
    }

    /// 要真的模型；没设就不跑。声音各一条向量，读不了的、太长的、太短的只坏自己。
    #[test]
    fn sounds_become_unit_vectors() {
        let Some(w) = embedder(true) else { return };
        assert!(w.extractor.is_some());
        let (one, other) = (wav_base64(16_000, 1.0), wav_base64(44_100, 1.0));
        let request = json!({"op": "embed_inputs", "max_audio_secs": 2, "inputs": [
            {"audio": one}, {"audio": other}, {"audio": wav_base64(16_000, 2.5)}, {"audio": "bm90IGEgc291bmQ="},
            {"audio": "not base64!"}, {"audio": wav_base64(16_000, 0.005)}, {"audio": wav_base64(8_000, 1.5)}]});
        let answer = reply(&w.handle(&request.to_string()));
        let (vectors, errors) = (answer["vectors"].as_array().unwrap(), answer["errors"].as_array().unwrap());
        assert_eq!(
            errors,
            &[
                json!(null),
                json!(null),
                json!("audio_too_long"),
                json!("audio_unreadable"),
                json!("audio_unreadable"),
                json!("embed_failed"),
                json!(null)
            ]
        );
        for i in [0, 1, 6] {
            assert_eq!(vectors[i].as_array().unwrap().len(), 768);
            assert!((cosine(&vectors[i], &vectors[i]) - 1.0).abs() < 1e-3);
        }
        // 同一个声音，16 kHz 的和 44.1 kHz 重采样过来的，几乎是同一条向量
        assert!(cosine(&vectors[0], &vectors[1]) > 0.99, "{}", cosine(&vectors[0], &vectors[1]));
        // 单独算和跟别的一起算是同一条向量
        let alone = reply(&w.handle(&json!({"op": "embed_inputs", "inputs": [{"audio": one}]}).to_string()));
        assert!(cosine(&alone["vectors"][0], &vectors[0]) > 0.999);
        assert_eq!(alone["path"], json!("builtin"));
    }

    fn embedder(media: bool) -> Option<Embedder> {
        let dir = std::env::var("LUOKE_ENGINE_EMBED_MODEL_DIR").ok()?;
        Some(Embedder::load(Path::new(&dir), media, None).unwrap())
    }

    fn reply(line: &str) -> Value {
        serde_json::from_str(line).unwrap_or_else(|e| panic!("{e}: {line}"))
    }

    fn cosine(a: &Value, b: &Value) -> f64 {
        let numbers = |v: &Value| -> Vec<f64> { v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect() };
        numbers(a).iter().zip(numbers(b)).map(|(x, y)| x * y).sum()
    }

    /// 要真的模型（`LUOKE_ENGINE_EMBED_MODEL_DIR`，embeddinggemma-2）；没设就不跑。
    #[test]
    fn texts_become_unit_vectors_whatever_is_beside_them() {
        let Some(w) = embedder(false) else { return };
        let long = "螺壳在本机整理邮件、日程和文件。".repeat(40);
        let together = reply(
            &w.handle(&json!({"op": "embed", "texts": ["短", long, "task: search result | query: 发票"]}).to_string()),
        );
        assert_eq!(together["dims"], json!(768));
        assert_eq!(together["path"], json!("builtin"));
        let vectors = together["vectors"].as_array().unwrap();
        assert_eq!(vectors.len(), 3);
        for vector in vectors {
            assert_eq!(vector.as_array().unwrap().len(), 768);
            assert!((cosine(vector, vector) - 1.0).abs() < 1e-3);
        }
        // 单独算和跟别的一起算（补齐到一样长）是同一条向量
        let alone = reply(&w.handle(&json!({"op": "embed", "texts": ["短"]}).to_string()));
        assert!(cosine(&alone["vectors"][0], &vectors[0]) > 0.999);
        // 截短了就不是原来那条
        let cut = reply(&w.handle(&json!({"op": "embed", "texts": [long], "max_tokens": 8}).to_string()));
        assert!(cosine(&cut["vectors"][0], &vectors[1]) < 0.999);
        // 没有文字、不是文字、不是 JSON、没带 --media 的 embed_inputs
        assert_eq!(reply(&w.handle("{\"op\": \"embed\"}"))["vectors"], json!([]));
        assert_eq!(reply(&w.handle("{\"op\": \"embed\", \"texts\": [1]}")), json!({"error": "TypeError"}));
        assert_eq!(reply(&w.handle("nope")), json!({"error": "bad json"}));
        assert_eq!(
            reply(&w.handle("{\"op\": \"embed_inputs\", \"inputs\": [{\"text\": \"x\"}]}")),
            json!({"error": "RuntimeError"})
        );
        assert_eq!(reply(&w.handle("{\"op\": \"ping\"}"))["dims"], json!(768));
    }

    #[test]
    fn the_path_names_the_plugin_only_when_it_made_every_vector() {
        let (text, audio) = ("ane-embeddinggemma2@1.0.0", "ane-embeddinggemma2-audio@0.1.0");
        let both = "ane-embeddinggemma2@1.0.0+ane-embeddinggemma2-audio@0.1.0";
        let path = |texts: &[bool], media: bool, sounds: bool| reply_path(text, audio, texts, media, sounds);
        assert_eq!(path(&[true], false, false), text);
        assert_eq!(path(&[true, true], false, false), text);
        assert_eq!(path(&[true, false], false, false), BUILTIN);
        assert_eq!(path(&[], true, false), BUILTIN);
        assert_eq!(path(&[true], true, false), BUILTIN);
        assert_eq!(path(&[], false, false), BUILTIN);
        // 声音也是插件算的：文字的插件 + 声音的插件
        assert_eq!(path(&[], false, true), both);
        assert_eq!(path(&[true], false, true), both);
        // 有在 GPU 上算的图片或声音、文字退回了 GPU
        assert_eq!(path(&[true], true, true), BUILTIN);
        assert_eq!(path(&[false], false, true), BUILTIN);
    }

    #[test]
    fn the_third_failure_in_ten_minutes_trips() {
        let mut trip = Trip::default();
        let start = Instant::now();
        let after = |seconds: u64| start + Duration::from_secs(seconds);
        assert!(!trip.failed(after(0)));
        assert!(!trip.failed(after(100)));
        // 头一次已经过了 10 分钟：不算
        assert!(!trip.failed(after(650)));
        assert!(trip.failed(after(690)));
    }

    /// 声音编码器的插件和文字的插件各数各的：声音错 3 次停了以后，文字再错 1 次、2 次都还用着，第 3 次才停。
    #[test]
    fn audio_and_text_failures_are_counted_separately() {
        let mut on_ane = OnAne::default();
        let start = Instant::now();
        let after = |seconds: u64| start + Duration::from_secs(seconds);
        assert!(!on_ane.audio.failed(after(0)));
        assert!(!on_ane.audio.failed(after(1)));
        assert!(on_ane.audio.failed(after(2)));
        assert!(!on_ane.text.failed(after(3)));
        assert!(!on_ane.text.failed(after(4)));
        assert!(on_ane.text.failed(after(5)));
    }

    #[test]
    fn a_sound_alone_is_a_row_of_placeholders_between_its_ends() {
        let tokens = SoundTokens { begin: 7, placeholder: 8, end: 9 };
        assert_eq!(sound_row((2, 1), &tokens, 3), [2, 7, 8, 8, 8, 9, 1]);
        assert_eq!(sound_row((2, 1), &tokens, 0), [2, 7, 9, 1]);
    }

    /// 要真的模型和转好的插件目录（`LUOKE_ENGINE_ANE_EMBED_PLUGIN_DIR`，ane-embeddinggemma2）；没设就不跑。头一次系统要
    /// 为神经引擎编译各档位，几分钟。神经引擎上算的和 GPU 上算的是同一条向量（fp16 的精度）；装不下的、没编好的走 GPU。
    #[test]
    fn texts_on_the_neural_engine_match_the_gpu() {
        let (Some(gpu), Ok(plugin)) = (embedder(false), std::env::var("LUOKE_ENGINE_ANE_EMBED_PLUGIN_DIR")) else {
            return;
        };
        let dir = std::env::var("LUOKE_ENGINE_EMBED_MODEL_DIR").unwrap();
        let chip = ane::device_chip();
        let package =
            Arc::new(ane::Package::open(Path::new(&plugin), &chip, ane::Kind::Embedder, ane::core_ml()).unwrap());
        let w = Embedder::load(Path::new(&dir), false, Some(Chosen::opened(package.clone()))).unwrap();
        assert!(w.uses_ane());
        let ask = |w: &Embedder, texts: &[&str]| reply(&w.handle(&json!({"op": "embed", "texts": texts}).to_string()));
        // 档位还没加载：这一次走 GPU
        assert_eq!(ask(&w, &["短"])["path"], json!("builtin"));
        package.load_wanted();
        assert!(package.all_loaded(), "{}", package.outcome());
        let ping = reply(&w.handle("{\"op\": \"ping\"}"));
        assert_eq!((ping["backend"].as_str(), ping["ane"].as_str()), (Some("ane"), Some("ok")));
        let unit = "螺壳在本机整理邮件、日程和文件。The quarterly report is attached. ";
        let (middle, long, longest) = (unit.repeat(8), unit.repeat(30), unit.repeat(55));
        let texts =
            ["短", "task: search result | query: 发票", middle.as_str(), long.as_str(), longest.as_str(), "b", "c d e"];
        let (on_ane, on_gpu) = (ask(&w, &texts), ask(&gpu, &texts));
        assert_eq!((on_ane["path"].as_str(), on_gpu["path"].as_str()), (Some("ane"), Some("builtin")));
        for (i, (a, b)) in
            on_ane["vectors"].as_array().unwrap().iter().zip(on_gpu["vectors"].as_array().unwrap()).enumerate()
        {
            assert_eq!(a.as_array().unwrap().len(), 768);
            assert!((cosine(a, a) - 1.0).abs() < 2e-3, "{i}: {}", cosine(a, a));
            assert!(cosine(a, b) > 0.999, "{i}: {}", cosine(a, b));
        }
        // 单独算和跟别的拼在一次调用里是同一条向量
        let alone = ask(&w, &["短"]);
        assert_eq!(alone["path"], json!("ane"));
        assert!(cosine(&alone["vectors"][0], &on_ane["vectors"][0]) > 0.9999);
        // 比最长的档位还长：整批走 GPU，和 GPU 的工作进程逐位一样
        let over = unit.repeat(400);
        let request = json!({"op": "embed", "texts": ["短", over], "max_tokens": 4096}).to_string();
        let (fell_back, reference) = (reply(&w.handle(&request)), reply(&gpu.handle(&request)));
        assert_eq!(fell_back["path"], json!("builtin"));
        assert_eq!(fell_back["vectors"], reference["vectors"]);
    }

    /// 文字的插件的清单（只有清单，没有 model.mlmodelc）：数是 embeddinggemma-2 的。
    fn text_manifest() -> Value {
        let embed =
            |seq: i64| json!({"op": "embed", "seq": seq, "segments": 32, "inputs": [{"name": "x", "dtype": "fp16"}]});
        json!({"format": 1, "backend": "coreml",
            "runtime": {"dims": 768, "hidden": 512, "embed_scale": 22.627416997969522, "sliding_window": 512,
                "rope": {"local": {"theta": 10000.0, "dim": 256}, "global": {"theta": 1000000.0, "dim": 256}}},
            "functions": {"embed_s128": embed(128), "embed_s256": embed(256)}})
    }

    /// 两个插件都接上的工作进程。
    struct Both {
        w: Embedder,
        text: Arc<ane::Package>,
        sound: Arc<ane::Package>,
        _directories: [ane::tests::Directory; 2],
    }

    /// 要真的模型（带声音编码器的）；没设就不跑。两个插件都只有清单，过得了清单这一关；函数怎么加载由 `loader` 定。
    fn with_both_plugins(loader: ane::Loader) -> Option<Both> {
        let dir = std::env::var("LUOKE_ENGINE_EMBED_MODEL_DIR").ok()?;
        let text_directory = ane::tests::Directory::new(&text_manifest());
        let text = Arc::new(ane::Package::open(&text_directory.0, "", ane::Kind::Embedder, loader.clone()).unwrap());
        let mut w = Embedder::load(Path::new(&dir), true, Some(Chosen::opened(text.clone()))).unwrap();
        assert!(w.uses_ane(), "{:?}", w.ane_state());
        let (numbers, _) = w.sound.expect("这个嵌入模型没有声音编码器");
        let runtime = json!({"mels": numbers.mels, "width": numbers.width, "past": numbers.past});
        let sound_directory = ane::tests::Directory::new(&ane_audio::tests::manifest(runtime, None));
        let sound = Arc::new(ane::Package::open(&sound_directory.0, "", ane::Kind::AudioTower, loader).unwrap());
        assert_eq!(w.audio_plugin_wanted(), Ok(()));
        w.use_audio(Chosen::opened(sound.clone()));
        assert!(w.uses_ane_audio(), "{:?}", w.audio_state());
        Some(Both { w, text, sound, _directories: [text_directory, sound_directory] })
    }

    fn until(what: &str, done: impl Fn() -> bool) {
        let deadline = Instant::now() + Duration::from_secs(60);
        while !done() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(50));
        }
        assert!(done(), "{what}");
    }

    /// 要真的模型；没设就不跑。两个插件后台加载出的错各记各的，`ping` 里 `ane`、`ane_audio` 写的是各自的原因；
    /// 声音的等文字的加载过才开始；答复照常，走 GPU。
    #[test]
    fn both_plugins_report_their_own_load_failures_and_replies_go_on() {
        let Some(Both { w, text, sound, .. }) = with_both_plugins(ane::core_ml()) else { return };
        // 还没开始加载：都是 ok，声音的一个都没加载
        let ping = reply(&w.handle("{\"op\": \"ping\"}"));
        assert_eq!((ping["ane"].as_str(), ping["ane_audio"].as_str()), (Some("ok"), Some("ok")));
        assert_eq!(ping["ane_audio_functions"], json!({"loaded": 0, "total": 2, "load_secs": {}}));
        w.load_audio_functions();
        std::thread::sleep(Duration::from_millis(300));
        assert!(!sound.settled(), "文字的还没加载，声音的不该开始");
        w.load_functions();
        until("两个插件的函数都加载过", || text.settled() && sound.settled());
        let ping = reply(&w.handle("{\"op\": \"ping\"}"));
        let (text_state, audio_state) = (ping["ane"].as_str().unwrap(), ping["ane_audio"].as_str().unwrap());
        assert!(text_state.starts_with("load_failed: ") && audio_state.starts_with("load_failed: "), "{ping}");
        assert!(text_state.contains("embed_s") && !text_state.contains("audio_f"), "{text_state}");
        assert!(audio_state.contains("audio_f") && !audio_state.contains("embed_s"), "{audio_state}");
        let failed: Vec<&String> = ping["ane_audio_functions"]["failed"].as_object().unwrap().keys().collect();
        assert_eq!(failed, ["audio_f128", "audio_f512"]);
        assert_eq!(ping["backend"], json!("ane"));
        // 答复照常，走 GPU
        let texts =
            reply(&w.handle(&json!({"op": "embed", "texts": ["task: search result | query: 今天天气"]}).to_string()));
        assert_eq!((texts["vectors"].as_array().unwrap().len(), texts["path"].as_str()), (1, Some("builtin")));
        let sounds = json!({"op": "embed_inputs", "inputs": [{"audio": wav_base64(16_000, 1.0)}]}).to_string();
        let sounds = reply(&w.handle(&sounds));
        assert_eq!((sounds["errors"][0].clone(), sounds["path"].as_str()), (json!(null), Some("builtin")));
        assert_eq!(sounds["vectors"][0].as_array().unwrap().len(), 768);
    }

    /// 要真的模型；没设就不跑。算的时候出的错：声音编码器那段出的错只记在声音的插件上，文字那一段出的错只记在文字的
    /// 插件上，答复都照常（退回 GPU）。两段都成了：声音的表示放在这一行占位的那几个位置上，`path` 是两个插件。
    #[test]
    fn audio_and_text_stage_errors_count_on_their_own_plugin() {
        let stand_in: ane::Loader = Arc::new(|_, _| Ok(ane::Loaded::stand_in()));
        let Some(Both { w, text, sound, .. }) = with_both_plugins(stand_in) else { return };
        let request = json!({"op": "embed_inputs", "inputs": [{"audio": wav_base64(16_000, 1.0)}]}).to_string();
        let failures = |w: &Embedder| {
            let on_ane = w.on_ane();
            (on_ane.audio.failures.len(), on_ane.text.failures.len())
        };
        // 函数还没加载好：走 GPU，不算出错
        let reference = reply(&w.handle(&request));
        assert_eq!((reference["errors"][0].clone(), reference["path"].as_str()), (json!(null), Some("builtin")));
        assert_eq!(failures(&w), (0, 0));

        // 声音那段出错
        for name in ["audio_f128", "audio_f512"] {
            sound.stand_in(name, Arc::new(|_| Err("坏了".into())));
        }
        let answer = reply(&w.handle(&request));
        assert_eq!(answer["vectors"], reference["vectors"]);
        assert_eq!(answer["path"], json!("builtin"));
        assert_eq!(failures(&w), (1, 0), "声音那段的错只记在声音的插件上");

        // 声音那段好了（第 s 个位置的数都是 0.25 × (s + 1)），文字那段出错
        for name in ["audio_f128", "audio_f512"] {
            sound.stand_in(
                name,
                Arc::new(|inputs| {
                    let size = inputs.iter().find(|input| input.name == "valid2").map_or(0, |input| input.values.len());
                    Ok((0..512).flat_map(|_| (0..size).map(|s| 0.25 * (s + 1) as f32)).collect())
                }),
            );
        }
        for name in ["embed_s128", "embed_s256"] {
            text.stand_in(name, Arc::new(|_| Err("坏了".into())));
        }
        let answer = reply(&w.handle(&request));
        assert_eq!(answer["vectors"], reference["vectors"]);
        assert_eq!(answer["path"], json!("builtin"));
        assert_eq!(failures(&w), (1, 1), "文字那段的错只记在文字的插件上");

        // 两段都成了
        type Seen = Vec<(String, Vec<i32>, Vec<f32>)>;
        let seen: Arc<Mutex<Seen>> = Arc::default();
        let keep = seen.clone();
        text.stand_in(
            "embed_s128",
            Arc::new(move |inputs| {
                *keep.lock().unwrap() = inputs
                    .iter()
                    .map(|input| {
                        (input.name.clone(), input.shape.clone(), input.values.iter().map(|x| x.to_f32()).collect())
                    })
                    .collect();
                Ok((0..768 * 32).map(|i| if i == 5 { 1.0 } else { 0.0 }).collect())
            }),
        );
        let answer = reply(&w.handle(&request));
        assert_eq!(answer["path"], json!("ane+ane"));
        let vector: Vec<f64> = answer["vectors"][0].as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect();
        assert_eq!((vector.len(), vector[5], vector[6]), (768, 1.0, 0.0));
        assert_eq!(failures(&w), (1, 1));
        // 另一批里没有一条读得了的声音：那一批什么都没算，`path` 还是两个插件
        let inputs = json!([{"audio": wav_base64(16_000, 1.0)}, {"audio": "AAAA"}]);
        let apart = reply(&w.handle(&json!({"op": "embed_inputs", "audio_batch": 1, "inputs": inputs}).to_string()));
        assert_eq!(
            (apart["errors"].clone(), apart["path"].clone()),
            (json!([null, "audio_unreadable"]), json!("ane+ane"))
        );
        let seen = seen.lock().unwrap();
        let x = seen.iter().find(|(name, _, _)| name == "x").unwrap();
        assert_eq!(x.1, [1, 512, 1, 128]);
        // 1 秒的声音是 25 个位置：这一行是头、声音开始、25 个占位、声音结束、尾，共 29 个
        let pool = seen.iter().find(|(name, _, _)| name == "pool").unwrap();
        let share = mlx_rt::F16::from_f32(1.0 / 29.0).to_f32();
        assert!(pool.2[..29].iter().all(|&p| p == share) && pool.2[29..].iter().all(|&p| p == 0.0));
        for c in [0usize, 1, 511] {
            for s in 0..25 {
                assert_eq!(x.2[c * 128 + 2 + s], 0.25 * (s + 1) as f32, "第 {s} 个位置第 {c} 维");
            }
            // 占位以外的位置是词表里查的
            assert_ne!(x.2[c * 128 + 27], 0.25 * 26.0);
        }
        // 文字照旧（顶替的函数背后没有模型：走 GPU），不算出错
        let texts = reply(&w.handle(&json!({"op": "embed", "texts": ["短"]}).to_string()));
        assert_eq!(texts["path"], json!("builtin"));
        assert_eq!(failures(&w), (1, 1));
    }

    /// 要真的模型；没设就不跑。声音编码器的插件错到第 3 次停用（`ane_audio` 是 `tripped`），文字的插件照用。
    #[test]
    fn the_audio_plugin_trips_on_its_own() {
        let stand_in: ane::Loader = Arc::new(|_, _| Ok(ane::Loaded::stand_in()));
        let Some(Both { w, sound, .. }) = with_both_plugins(stand_in) else { return };
        for name in ["audio_f128", "audio_f512"] {
            sound.stand_in(name, Arc::new(|_| Err("坏了".into())));
        }
        let request = json!({"op": "embed_inputs", "inputs": [{"audio": wav_base64(16_000, 1.0)}]}).to_string();
        for _ in 0..3 {
            assert!(w.uses_ane_audio());
            assert_eq!(reply(&w.handle(&request))["errors"][0], json!(null));
        }
        assert!(!w.uses_ane_audio() && w.uses_ane());
        let ping = reply(&w.handle("{\"op\": \"ping\"}"));
        assert_eq!((ping["ane"].as_str(), ping["ane_audio"].as_str()), (Some("ok"), Some("tripped")));
        assert_eq!(reply(&w.handle(&request))["path"], json!("builtin"));
    }

    /// 给了声音编码器的插件却用不上的几种：`ane_audio` 写原因，声音照旧在 GPU 上。要真的模型；没设就不跑。
    #[test]
    fn an_audio_plugin_that_cannot_be_used_says_why() {
        let Ok(dir) = std::env::var("LUOKE_ENGINE_EMBED_MODEL_DIR") else { return };
        let stand_in: ane::Loader = Arc::new(|_, _| Ok(ane::Loaded::stand_in()));
        // 文字的插件没用上
        let mut w = Embedder::load(Path::new(&dir), true, None).unwrap();
        assert_eq!(w.audio_plugin_wanted(), Err(NEEDS_TEXT_AND_MEDIA));
        w.use_audio(Chosen::unused(NEEDS_TEXT_AND_MEDIA));
        let ping = reply(&w.handle("{\"op\": \"ping\"}"));
        assert_eq!(ping["ane_audio"], json!(NEEDS_TEXT_AND_MEDIA));
        assert!(ping.get("ane_audio_functions").is_none() && ping.get("ane").is_none(), "{ping}");
        // 没带 --media
        let text_directory = ane::tests::Directory::new(&text_manifest());
        let text = || {
            let package = ane::Package::open(&text_directory.0, "", ane::Kind::Embedder, stand_in.clone()).unwrap();
            Some(Chosen::opened(Arc::new(package)))
        };
        let w = Embedder::load(Path::new(&dir), false, text()).unwrap();
        assert_eq!(w.audio_plugin_wanted(), Err(NEEDS_TEXT_AND_MEDIA));
        // 清单里的数和模型的对不上：不用这个包，原因是那句说明
        let mut w = Embedder::load(Path::new(&dir), true, text()).unwrap();
        assert!(w.uses_ane(), "{:?}", w.ane_state());
        let wrong = ane::tests::Directory::new(&ane_audio::tests::manifest(json!({"past": 3}), None));
        let package = ane::Package::open(&wrong.0, "", ane::Kind::AudioTower, stand_in.clone()).unwrap();
        w.use_audio(Chosen::opened(Arc::new(package)));
        assert!(!w.uses_ane_audio());
        let ping = reply(&w.handle("{\"op\": \"ping\"}"));
        assert_eq!(ping["ane_audio"], json!("ANE 包的清单不对：runtime 里的数和这个模型的声音编码器对不上"));
        assert!(ping.get("ane_audio_functions").is_none(), "{ping}");
    }

    /// 要真的模型和两个转好的插件目录（`LUOKE_ENGINE_ANE_EMBED_PLUGIN_DIR`，ane-embeddinggemma2；
    /// `LUOKE_ENGINE_ANE_AUDIO_PLUGIN_DIR`，声音编码器的）；没设就不跑。头一次系统要为神经引擎编译各档位，几分钟。
    /// 神经引擎上算的声音和 GPU 上算的是同一条向量（fp16 的精度）；比最长的档位还长的走 GPU。
    #[test]
    fn sounds_on_the_neural_engine_match_the_gpu() {
        let plugins =
            (std::env::var("LUOKE_ENGINE_ANE_EMBED_PLUGIN_DIR"), std::env::var("LUOKE_ENGINE_ANE_AUDIO_PLUGIN_DIR"));
        let (Some(gpu), (Ok(text), Ok(sound))) = (embedder(true), plugins) else { return };
        let dir = std::env::var("LUOKE_ENGINE_EMBED_MODEL_DIR").unwrap();
        let chip = ane::device_chip();
        let open = |plugin: &str, kind: ane::Kind| {
            Arc::new(ane::Package::open(Path::new(plugin), &chip, kind, ane::core_ml()).unwrap())
        };
        let (text, sound) = (open(&text, ane::Kind::Embedder), open(&sound, ane::Kind::AudioTower));
        let mut w = Embedder::load(Path::new(&dir), true, Some(Chosen::opened(text.clone()))).unwrap();
        w.use_audio(Chosen::opened(sound.clone()));
        assert!(w.uses_ane() && w.uses_ane_audio(), "{:?} {:?}", w.ane_state(), w.audio_state());
        let (one, other) = (wav_base64(16_000, 1.0), wav_base64(44_100, 4.0));
        let request =
            json!({"op": "embed_inputs", "inputs": [{"audio": one}, {"audio": other}, {"audio": "AAAA"}]}).to_string();
        // 档位还没加载：这一次走 GPU
        assert_eq!(reply(&w.handle(&request))["path"], json!("builtin"));
        text.load_wanted();
        sound.load_wanted();
        assert!(text.all_loaded() && sound.all_loaded(), "{} {}", text.outcome(), sound.outcome());
        let (on_ane, on_gpu) = (reply(&w.handle(&request)), reply(&gpu.handle(&request)));
        assert_eq!((on_ane["path"].as_str(), on_gpu["path"].as_str()), (Some("ane+ane"), Some("builtin")));
        assert_eq!(on_ane["errors"], json!([null, null, "audio_unreadable"]));
        for i in 0..2 {
            let (a, b) = (&on_ane["vectors"][i], &on_gpu["vectors"][i]);
            assert_eq!(a.as_array().unwrap().len(), 768);
            assert!((cosine(a, a) - 1.0).abs() < 2e-3, "{i}: {}", cosine(a, a));
            assert!(cosine(a, b) > 0.995, "{i}: {}", cosine(a, b));
        }
        // 和文字一起来：都是插件算的
        let mixed = json!({"op": "embed_inputs", "inputs": [{"text": "短"}, {"audio": one}]}).to_string();
        let mixed = reply(&w.handle(&mixed));
        assert_eq!(mixed["path"], json!("ane+ane"));
        assert!(cosine(&mixed["vectors"][1], &on_ane["vectors"][0]) > 0.9999);
        // 比最长的档位还长：这一批走 GPU，和 GPU 的工作进程逐位一样
        let long = json!({"op": "embed_inputs", "audio_batch": 1, "inputs": [{"audio": wav_base64(16_000, 25.0)}]})
            .to_string();
        let (fell_back, reference) = (reply(&w.handle(&long)), reply(&gpu.handle(&long)));
        assert_eq!(fell_back["path"], json!("builtin"));
        assert_eq!(fell_back["vectors"], reference["vectors"]);
        let ping = reply(&w.handle("{\"op\": \"ping\"}"));
        assert_eq!((ping["ane"].as_str(), ping["ane_audio"].as_str()), (Some("ok"), Some("ok")));
    }

    /// 要真的模型；没设就不跑。坏的条目只坏自己。
    #[test]
    fn entries_fail_one_by_one() {
        let Some(w) = embedder(true) else { return };
        // 4×4 的纯色 PNG 太小切不出块；不是图片的、预算不对的、不是 base64 的都是 image_unreadable
        let request = json!({"op": "embed_inputs", "inputs": [
            {"text": "a"}, {"image": "bm90IGFuIGltYWdl", "budget": 280}, {"image": "bm90IGFuIGltYWdl", "budget": 100},
            {"image": "a", "budget": 280}, {"audio": "AAAA"}, {"video": "x"}, {"text": "b"}]});
        let answer = reply(&w.handle(&request.to_string()));
        let (vectors, errors) = (answer["vectors"].as_array().unwrap(), answer["errors"].as_array().unwrap());
        assert_eq!(
            errors,
            &[
                json!(null),
                json!("image_unreadable"),
                json!("image_unreadable"),
                json!("image_unreadable"),
                json!("audio_unreadable"),
                json!(null),
                json!(null)
            ]
        );
        let present: Vec<bool> = vectors.iter().map(|v| !v.is_null()).collect();
        assert_eq!(present, [true, false, false, false, false, false, true]);
    }
}
