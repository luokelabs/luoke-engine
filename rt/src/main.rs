//! 螺壳引擎（契约 v1，`docs/contract.md`），底下是 mlx-rt：模型、并批、前缀缓存、多 token 预测都用它的。
//!
//! ```text
//! luoke-engine serve --base-path B --model-dir M --host 127.0.0.1 --port P --memory-guard-gb G [...] [--tray]
//! luoke-engine score-worker <模型目录> [--snapshots 16] [--cache-mb 1024]
//! luoke-engine embed-worker <模型目录> [--cache-mb 512] [--media]
//! luoke-engine transcribe-worker <模型目录> [--cache-mb 512]
//! luoke-engine generate --model-dir M --user "..."
//! luoke-engine inspect <模型目录>
//! luoke-engine bench [--model-dir M]
//! luoke-engine selftest
//! luoke-engine --version
//! ```
//!
//! 子命令在 [`COMMANDS`] 这张表里，一个命令一个模块。做了的、还没做的见 `rt/README.md`。
mod ane;
mod ane_audio;
mod ane_embed;
mod app;
mod bench;
mod chat;
#[cfg(feature = "tray")]
mod cli;
mod decide;
mod embed;
mod experts;
#[cfg(feature = "tray")]
mod fetch;
mod fit;
#[cfg(feature = "tray")]
mod found;
mod generate;
mod http;
mod images;
mod inspect;
mod later;
mod lines;
mod local;
mod metrics;
mod models;
mod names;
#[cfg(feature = "tray")]
mod panel;
mod plugin;
mod score;
mod selftest;
mod supervise;
mod transcribe;
#[cfg(feature = "tray")]
mod tray;
mod trim;
mod weights;

use std::collections::HashMap;
use std::fs;
use std::io::Read;
use std::net::TcpListener;
use std::os::unix::fs::{DirBuilderExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use mlx_rt::serve::{
    Account, BatchHandle, BatchModel, Batcher, BatcherOptions, DiskTier, FrequencyPenalty, Idle, MediaCache,
    MediaPlaces, MemoryBudget, ModelProposer, Proposer, Speculation,
};
use mlx_rt::{memory, Array, ChunkSize, Owned, Priority, Quantization, Step, Worker};
use mlx_rt_chat::held::Constraints;
use mlx_rt_chat::Text;
use mlx_rt_models::{qwen4, ImageEncoder, ImageReader};
use serde_json::{json, Value};

use http::Request;
use later::Later;

/// `frequency_penalty` 往回数多少个 token（契约 §4）；提示词也算在里面。
const FREQUENCY_WINDOW: usize = 20;

pub const VERSION: &str = env!("CARGO_PKG_VERSION");
const GIB: f64 = (1u64 << 30) as f64;
const MIB: usize = 1 << 20;
/// 没设内存上限时预算的上限
const UNLIMITED: usize = usize::MAX / 4;
/// 内存预算要地方时谁先让（契约 §6）：先是各个模型前缀缓存里没人用的块和状态，都让完了才是图片特征缓存
const RECLAIM_PREFIX: u8 = 0;
const RECLAIM_IMAGES: u8 = 1;
/// 不给 `--keep-alive-s` 时没有请求后保温多少秒；0 是不保温
const KEEP_ALIVE_S: u64 = 0;
/// 没指定 `--prefill-step-size` 时一块提示词多少 token。量出来的（M6 32 GB，Qwen4-35B-A3B oQ3e）：
/// 专家映射着用、读 1.6 万 token 时，512、768、1024、2048 一档比一档快（每秒 976、1090、1177、1309 个 token）；
/// 一块读完之前在出字的请求不出下一个 token，这一停是 0.7、0.9、1.0、1.8 秒。取 1024：比 2048 慢一成，停顿短四成多
pub(crate) const PREFILL_STEP: usize = 1024;
/// 卸载时，剩下的请求都停在写答复上（对端不收）以后最多再等多久就答复（契约 §3）
const UNLOAD_REPLY: Duration = Duration::from_secs(5);

struct Options {
    base: PathBuf,
    model_dir: PathBuf,
    host: String,
    port: u16,
    /// 内存上限（GB），0 是不设
    guard_gb: f64,
    /// 内存上限不高过系统建议的工作集乘这个数（0 到 1）；0 是不看系统的数
    working_set: f64,
    /// 加载模型时就把 JSON 约束要用的词表读好，不等第一条带约束的请求
    grammar_at_load: bool,
    /// 加载完先让模型走一小步，把第一条请求要付的那一笔付在加载里
    warm_at_load: bool,
    max_concurrent: usize,
    prefix_cache_mb: usize,
    /// 前缀缓存落盘，每个模型各自的上限（MB）；0 是不落盘；不给就照磁盘上空着的地方定（`automatic_disk_limit`）
    prefix_disk_mb: Option<usize>,
    /// 落盘定下来的每个模型的上限（字节），0 是不落盘；起来时定一次（`settle_prefix_disk`）
    prefix_disk_bytes: u64,
    /// 留给以后接缓存的状态最多占多少（MB），算在 `--prefix-cache-mb` 里面；0 是不另设；不给就看落不落盘（`snapshot_limit`）
    prefix_snapshot_mb: Option<usize>,
    /// 读提示词时两个快照断点之间至少隔多少 token（向上取整到 32-token 块，mlx-rt 的 `point_spacing`）；0 是每个断点都切
    prefix_point_spacing: usize,
    /// MLX 留着准备复用的缓冲的上限（MB）；0 是跟着并批的步子定（`fit_mlx_cache`）
    mlx_cache_mb: usize,
    /// 读提示词的那几步里 MLX 留着准备复用的缓冲最多留多少（MB）；不给是不另压（mlx-rt 的 `prompt_mlx_cache`）
    prompt_mlx_cache_mb: Option<usize>,
    kv_bits: i32,
    mtp: bool,
    /// 多 token 预测层只给这么多个 token 打分，不给整个词表；不给是整个词表（mlx-rt 的 `mtp_rows`）
    mtp_rows: Option<usize>,
    /// Qwen4 输入的词向量表留在权重文件里，用到哪几行读哪几行（mlx-rt 的 `embedding_in_files`）
    embedding_in_files: bool,
    /// 没有请求时隔一秒让模型读一个 token，到并批最后一次有活之后这么多秒为止；0 是不做（`keep_alive`）
    keep_alive_s: u64,
    /// 专家映射着用时，读提示词的那几步把挑中的专家摆进一摞里一起算（默认）
    experts_slots: bool,
    /// 带 Schema 的输出发出去时字符串外面没有空白
    json_compact: bool,
    /// 一步最多带几个照前几条答复猜的 token；0 是不带
    draft_tokens: usize,
    /// Qwen4 几条在出字的请求并成一批（默认）；关着时几条轮流各走一步，每条和单独来时逐字相同（契约 §5）
    qwen4_batching: bool,
    /// Qwen4 的专家留在这个目录的文件里、按页映射着用；不给就全读进内存
    experts_dir: Option<PathBuf>,
    /// 留用的专家上限（GB）
    experts_gb: f64,
    /// 读提示词一块几个 token；不给就是 [`PREFILL_STEP`]（1024）
    prefill_step: Option<usize>,
    /// 上下文的上限（提示词的 token 数）；0 是不限
    max_context: usize,
    /// 一张图、一条请求的图片最多占几个 token
    image_limits: images::Limits,
    /// 图片特征缓存的上限（MB），每个模型各自的；0 是不用
    image_cache_mb: usize,
    /// 加载模型的视觉部分（默认）；关着时不加载，带图片的请求答 `images_not_supported`
    images: bool,
    revocations: Option<PathBuf>,
}

/// 带一个值的开关里，认了但不起作用的：契约 §1「下列旧开关照旧认、不起作用」那一条和「现在的主控带着它们」那一行列的
/// 就是这张表和下面那张，改一处时契约一起改。
const IGNORED_VALUES: &[&str] =
    &["--prefill-slice-tokens", "--prefill-slice-ms", "--keep-warm-seconds", "--grammar-cache-mb", "--log-level"];
/// 不带值的开关里，认了但不起作用的。
const IGNORED_FLAGS: &[&str] = &[
    "--force-fused-attention",
    "--copy-conv-state",
    "--reserve-attention-cache",
    "--ngram-table-in-memory",
    "--small-batch-kernel",
    "--no-small-batch-kernel",
    "--gemma-fuse-norm",
    "--calibrate-batch",
    "--calibrate-drafts",
    "--no-calibrate-drafts",
    "--prefix-snapshots",
    "--prefix-evict-ends-first",
    "--no-cache",
    "--no-hf-cache",
];

/// `serve` 遇到不认识的开关时那一行的开头，后面紧跟开关的名字；这一行前面不加 `luoke-engine: `。
const UNKNOWN_FLAG: &str = "不认识的参数：";

fn options(args: &[String]) -> Result<Options, String> {
    let mut parsed = Options {
        base: PathBuf::new(),
        model_dir: PathBuf::new(),
        host: "127.0.0.1".into(),
        port: 0,
        guard_gb: 0.0,
        working_set: 0.0,
        grammar_at_load: false,
        warm_at_load: false,
        max_concurrent: 8,
        prefix_cache_mb: 512,
        prefix_disk_mb: None,
        prefix_disk_bytes: 0,
        prefix_snapshot_mb: None,
        prefix_point_spacing: 0,
        mlx_cache_mb: 0,
        prompt_mlx_cache_mb: None,
        kv_bits: 16,
        mtp: true,
        mtp_rows: None,
        embedding_in_files: false,
        keep_alive_s: KEEP_ALIVE_S,
        experts_slots: true,
        json_compact: false,
        draft_tokens: 16,
        qwen4_batching: true,
        experts_dir: None,
        experts_gb: 4.0,
        prefill_step: None,
        max_context: 0,
        image_limits: images::Limits::new(1280, 8192),
        image_cache_mb: 128,
        images: true,
        revocations: None,
    };
    let (mut image_tokens, mut request_image_tokens) = (1280, 8192);
    let mut args = args.iter();
    while let Some(flag) = args.next() {
        let mut value = || args.next().cloned().ok_or(format!("{flag} needs a value"));
        let number = |flag: &str, value: String| value.parse::<f64>().map_err(|_| format!("{flag} needs a number"));
        match flag.as_str() {
            "--base-path" => parsed.base = PathBuf::from(value()?),
            "--model-dir" => parsed.model_dir = PathBuf::from(value()?),
            "--host" => parsed.host = value()?,
            "--port" => {
                parsed.port = value()?
                    .parse::<u16>()
                    .ok()
                    .filter(|&port| port != 0)
                    .ok_or("--port needs a port number from 1 to 65535")?
            }
            "--memory-guard-gb" => parsed.guard_gb = number(flag, value()?)?,
            "--memory-guard-working-set" => {
                parsed.working_set = number(flag, value()?)?;
                if !(0.0..=1.0).contains(&parsed.working_set) {
                    return Err("--memory-guard-working-set needs a number from 0 to 1".into());
                }
            }
            "--grammar-at-load" => parsed.grammar_at_load = true,
            "--warm-at-load" => parsed.warm_at_load = true,
            "--max-concurrent-requests" => parsed.max_concurrent = (number(flag, value()?)? as usize).max(1),
            "--prefix-cache-mb" => parsed.prefix_cache_mb = number(flag, value()?)? as usize,
            "--prefix-disk-mb" => parsed.prefix_disk_mb = Some(number(flag, value()?)? as usize),
            "--prefix-snapshot-mb" => parsed.prefix_snapshot_mb = Some(number(flag, value()?)? as usize),
            "--prefix-point-spacing" => {
                parsed.prefix_point_spacing = value()?
                    .parse::<usize>()
                    .map_err(|_| "--prefix-point-spacing needs a whole number of tokens, 0 or more")?;
            }
            "--mlx-cache-mb" => parsed.mlx_cache_mb = number(flag, value()?)? as usize,
            "--prompt-mlx-cache-mb" => parsed.prompt_mlx_cache_mb = Some(number(flag, value()?)? as usize),
            "--kv-cache-bits" => {
                parsed.kv_bits = match value()?.as_str() {
                    "8" => 8,
                    "16" => 16,
                    _ => return Err("--kv-cache-bits takes 8 or 16".into()),
                }
            }
            "--no-qwen4-mtp" => parsed.mtp = false,
            "--no-qwen4-experts-slots" => parsed.experts_slots = false,
            "--json-compact" => parsed.json_compact = true,
            "--draft-tokens" => parsed.draft_tokens = (number(flag, value()?)? as usize).min(64),
            "--qwen4-batching" => parsed.qwen4_batching = true,
            "--no-qwen4-batching" => parsed.qwen4_batching = false,
            "--qwen4-mtp" => parsed.mtp = true,
            "--qwen4-mtp-rows" => {
                parsed.mtp_rows = match value()?.as_str() {
                    "all" => None,
                    given => Some(
                        given
                            .parse::<usize>()
                            .ok()
                            .filter(|&rows| rows > 0)
                            .ok_or("--qwen4-mtp-rows needs a positive integer or all")?,
                    ),
                }
            }
            "--qwen4-embedding-in-files" => parsed.embedding_in_files = true,
            "--keep-alive-s" => {
                parsed.keep_alive_s =
                    value()?.parse::<u64>().map_err(|_| "--keep-alive-s needs a whole number of seconds, 0 or more")?
            }
            "--qwen4-experts-dir" => parsed.experts_dir = Some(PathBuf::from(value()?)),
            "--qwen4-experts-in-memory" => parsed.experts_dir = None,
            "--qwen4-experts-gb" => parsed.experts_gb = number(flag, value()?)?,
            "--prefill-step-size" => parsed.prefill_step = Some((number(flag, value()?)? as usize).max(1)),
            "--max-context-tokens" => parsed.max_context = number(flag, value()?)? as usize,
            "--max-image-tokens" => image_tokens = number(flag, value()?)? as usize,
            "--max-request-image-tokens" => request_image_tokens = number(flag, value()?)? as usize,
            "--no-images" => parsed.images = false,
            "--image-cache-mb" => parsed.image_cache_mb = number(flag, value()?)? as usize,
            "--revocations" => parsed.revocations = Some(PathBuf::from(value()?)),
            other if IGNORED_VALUES.contains(&other) => {
                value()?;
            }
            other if IGNORED_FLAGS.contains(&other) => {}
            // 这一行的写法主控靠着：它带了引擎不认的开关时，从日志里的「不认识的参数：--x」认出是哪一个，去掉再起
            other => return Err(format!("{UNKNOWN_FLAG}{other}")),
        }
    }
    parsed.image_limits = images::Limits::new(image_tokens, request_image_tokens);
    if parsed.base.as_os_str().is_empty() || parsed.model_dir.as_os_str().is_empty() {
        return Err("--base-path and --model-dir are required".into());
    }
    if parsed.port == 0 {
        return Err("--port is required (1 to 65535)".into());
    }
    if !["127.0.0.1", "localhost", "::1"].contains(&parsed.host.as_str()) {
        return Err(format!("the engine listens on this machine only: --host {} is not allowed", parsed.host));
    }
    Ok(parsed)
}

/// 内存上限（字节）：`--memory-guard-gb` 给的；开了 `--memory-guard-working-set` 时不高过系统建议的
/// 工作集乘它，系统的数读不到（`None`）就不看。`None` 是不设。
fn ceiling(guard_gb: f64, working_set: f64, recommended: Option<usize>) -> Option<usize> {
    let given = (guard_gb > 0.0).then_some((guard_gb * GIB) as usize);
    let held = recommended.filter(|_| working_set > 0.0).map(|bytes| (bytes as f64 * working_set) as usize);
    match (given, held) {
        (Some(given), Some(held)) => Some(given.min(held)),
        (given, held) => given.or(held),
    }
}

/// `--keep-alive-s`：并批没有请求时做的事。给了秒数就照 mlx-rt 默认的那样，隔一秒让模型读一个 token（GPU 不降下来，
/// 下一条请求的首字早），到最后一条请求以后这么多秒为止，之后什么都不算，到下一条请求再开始；0 是一直什么都不算。
/// 只在模型说有用时做：Qwen4 的专家映射着用时首字晚不是 GPU 降下来的缘故，读了也不早，mlx-rt 不做（`idle_work_helps`）。
fn keep_alive(seconds: u64) -> Option<Idle> {
    (seconds > 0).then(|| Idle { window: Some(Duration::from_secs(seconds)), ..Idle::default() })
}

/// 没给 `--prefix-snapshot-mb`、落盘开着时，留的状态的上限是 `--prefix-cache-mb` 的几分之一
const SNAPSHOT_SHARE: usize = 4;
/// ……最少这么多（MB）：留得住两处（Qwen4 一处 63 MiB），一处是上一条提示词结束的地方，一处是系统提示词结束的地方
const SNAPSHOT_FLOOR_MB: usize = 128;

/// `--prefix-point-spacing`（token 数）换算成 32-token 的块数：0 是不跳过任何断点，正数向上取整到整块。
fn point_spacing_blocks(tokens: usize) -> i32 {
    tokens.div_ceil(32).min(i32::MAX as usize) as i32
}

/// 留给以后接缓存的状态的上限（字节）；`None` 是不另设，只由 `--prefix-cache-mb` 管。
///
/// 不另设时，在读的请求自己的块不算在 `--prefix-cache-mb` 里，读长提示词时留的状态比请求结束后留得住的多，多的那些一直占到答完
/// （bench/2026-12-22-rt-footprint-m6）。另设了以后超出的当场丢、最久没用的先丢：落盘开着时丢的写在盘上，后来的请求读回来照样接上，
/// 所以默认只在落盘开着时设；不落盘时丢了就没了（几种系统提示词轮着来的请求接不上，bench/2026-12-22-rt-footprint-fix），要设就给开关。
/// 前缀缓存关着时不设：本来就不留。
fn snapshot_limit(cache_mb: usize, given_mb: Option<usize>, on_disk: bool) -> Option<usize> {
    if cache_mb == 0 {
        return None;
    }
    let mb = match given_mb {
        Some(0) => return None,
        Some(mb) => mb,
        None if on_disk => (cache_mb / SNAPSHOT_SHARE).max(SNAPSHOT_FLOOR_MB),
        None => return None,
    };
    Some(mb.min(cache_mb) * MIB)
}

/// 卸载等请求时的那块表：还占着模型的请求是不是都停在写答复上，停了多久。
#[derive(Default)]
struct Stall(Option<Instant>);

impl Stall {
    /// `holders` 条请求还占着模型，其中 `writing` 条正在写答复。返回它们全都在写已经连着多久；
    /// 有一条在算（或者在等 token）就从头计。
    fn seen(&mut self, holders: usize, writing: usize, now: Instant) -> Duration {
        if writing < holders {
            self.0 = None;
            return Duration::ZERO;
        }
        now.duration_since(*self.0.get_or_insert(now))
    }
}

/// 图片特征缓存里的一张：视觉编码器算出来的表示（留在工作线程上），和不解码就要知道的几样。
#[derive(Clone)]
pub struct Seen {
    pub embeddings: Owned<Array>,
    pub height: usize,
    pub width: usize,
    pub soft_tokens: usize,
    pub places: Option<MediaPlaces>,
}

/// 模型的视觉部分：编码器在工作线程上，读图（解码、缩放）在哪个线程都行。
pub struct Vision {
    /// 视觉编码器。Qwen4 的加载模型时不读，第一张要算的图来时才读（[`Vision::eyes`]）；别的模型的加载时就读好了
    eyes: Later<Owned<Box<dyn ImageEncoder>>>,
    /// 后读的编码器从哪个目录读、占的内存记在哪个预算里
    tower: Tower,
    pub reader: Arc<dyn ImageReader>,
    /// 这么大的图（文件头里的高、宽）缩放以后占几个 token，不解码就能算；切不出块的是 `Err`。
    /// 没有的模型要解了才知道
    pub count: Option<models::Count>,
    pub limits: images::Limits,
    /// 图片特征缓存（契约 §4）：键是图片内容的 SHA-256，算在内存预算里；预算要地方时排在前缀缓存后面让
    /// （[`RECLAIM_IMAGES`]），先丢最久没用的
    pub cache: MediaCache<[u8; 32], Seen>,
    /// 内存预算从缓存里收走的字节里，日志里记过的
    told: AtomicU64,
}

/// 后读的视觉编码器要的几样，和读了以后占的。
struct Tower {
    dir: PathBuf,
    budget: MemoryBudget,
    /// 读进来以后在内存预算里的一笔（加载时就读的算在并批的权重里，这里是空的）；卸载时放掉
    account: Mutex<Option<Account>>,
    /// 后读进来的编码器占的字节数；没读、加载时就读了的是 0
    bytes: AtomicU64,
}

impl Vision {
    /// 视觉编码器。加载时没读的在这里读：只读一次，同时来的几条请求等同一次；
    /// 读不成时错给这一条请求，下一条带图的再读。读进来的权重在内存预算里记一笔，状态里的 `weight_bytes` 跟着加。
    pub fn eyes(&self, worker: &Worker, id: &str) -> mlx_rt::Result<Owned<Box<dyn ImageEncoder>>> {
        self.eyes.get(|| {
            let began = Instant::now();
            let dir = self.tower.dir.clone();
            let (eyes, bytes) = worker
                .spawn_task(Priority::Normal, move |cx| {
                    let (eyes, bytes) = models::tower(&dir)?;
                    Ok(Step::Done((cx.own(eyes), bytes)))
                })
                .wait()?;
            let account = self.tower.budget.account("vision tower");
            account.set(bytes);
            *self.tower.account.lock().unwrap() = Some(account);
            self.tower.bytes.store(bytes as u64, Ordering::SeqCst);
            println!(
                "images: model={id} vision tower read at the first image in {:.0} ms, weight_bytes={bytes}",
                began.elapsed().as_secs_f64() * 1e3
            );
            Ok(eyes)
        })
    }

    /// 视觉编码器在不在内存里。
    pub fn ready(&self) -> bool {
        self.eyes.ready()
    }

    /// 存一张图的表示。
    pub fn keep(&self, key: [u8; 32], seen: Seen, bytes: usize) {
        self.cache.insert(key, seen, bytes);
    }

    /// 内存预算要地方时从缓存里收走的（契约 §4「图片」、§6）：每条请求结束时看一次，有就在日志里记一行。
    /// 存的时候为守 `--image-cache-mb` 挤掉的不算。
    fn given_back(&self) {
        if let Some(bytes) = since(&self.told, self.cache.stats().reclaimed_bytes) {
            println!(
                "image feature cache: dropped {:.1} MB to stay under the memory ceiling",
                bytes as f64 / MIB as f64
            );
        }
    }
}

/// 一个只增的计数现在是 `now`，上一次看是 `told`：多了多少（没多是 `None`），并记下现在的。
/// 同时来看的几条请求里只有一条看得到多出来的那些。
fn since(told: &AtomicU64, now: u64) -> Option<u64> {
    let before = told.fetch_max(now, Ordering::SeqCst);
    now.checked_sub(before).filter(|&more| more > 0)
}

/// 一个加载着的模型。字段的先后就是放掉的先后：先放掉往批里发请求的那一头，工作线程最后。
pub struct Loaded {
    pub id: String,
    pub batcher: BatchHandle,
    /// 没有视觉部分的模型不看图
    pub vision: Option<Vision>,
    pub constraints: Constraints,
    /// 读概率的请求（契约 §8）
    pub scores: decide::Scores,
    /// 带 `frequency_penalty` 的请求
    pub frequency: FrequencyPenalty,
    /// 正在往连接上写答复的请求有几条：卸载靠它分出停在写上的（对端不收）和还在算的
    writing: AtomicUsize,
    /// 对话请求走的那一层（mlx-rt-server）：分词器和对话模板在它里面，一步给一条请求猜几个 token 也是
    pub served: mlx_rt_server::Engine,
    /// `--json-compact`
    pub json_compact: bool,
    pub weight_bytes: u64,
    /// 内存预算从前缀缓存里收走的块数、字节数里，日志里记过的
    told: (AtomicU64, AtomicU64),
    /// 权重里读进内存的那一部分
    resident_bytes: u64,
    /// 映射着用的专家留用的那部分在内存预算里的一笔（`--qwen4-experts-dir`）；卸载时放掉
    _experts: Option<Account>,
    /// 前缀缓存落盘的那一层（`--prefix-disk-mb`）
    disk: Option<DiskTier>,
    disk_limit: u64,
    /// 并批没有请求时保温的话，保多少秒（`--keep-alive-s`）
    keep_alive: Option<u64>,
    pub worker: Worker,
}

/// 一条请求正在写答复，到它放掉为止。
pub struct Writing<'a>(&'a AtomicUsize);

impl Drop for Writing<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

impl Loaded {
    /// 往连接上写答复之前叫：返回的那个放掉就是写完了。
    pub fn writing(&self) -> Writing<'_> {
        self.writing.fetch_add(1, Ordering::SeqCst);
        Writing(&self.writing)
    }

    /// 内存预算要地方时收走的缓存（契约 §6）：每条请求结束时看一次，前缀缓存、图片特征缓存各自有就在日志里记一行。
    /// 前缀缓存的一条是 32 个 token 的一块，字节数里带跟着块一起丢的状态；为守 `--prefix-cache-mb` 丢的不算。
    pub fn given_back(&self) {
        let stats = self.batcher.stats();
        let blocks = since(&self.told.0, stats.reclaimed_blocks);
        let bytes = since(&self.told.1, stats.reclaimed_bytes);
        if blocks.is_some() || bytes.is_some() {
            println!(
                "prefix cache: dropped {} entries ({:.1} MB) to stay under the memory ceiling",
                blocks.unwrap_or(0),
                bytes.unwrap_or(0) as f64 / MIB as f64
            );
        }
        if let Some(vision) = &self.vision {
            vision.given_back();
        }
    }

    /// `/v1/status` 的 `models` 里的一项
    fn status(&self) -> Value {
        let stats = self.batcher.stats();
        let mut status = json!({
            // 后读的视觉编码器读进来以后算进来
            "id": self.id,
            "weight_bytes": self.weight_bytes
                + self.vision.as_ref().map_or(0, |vision| vision.tower.bytes.load(Ordering::SeqCst)),
            // 加载以来内存预算收走的缓存
            "reclaimed": {
                "prefix_cache_entries": stats.reclaimed_blocks, "prefix_cache_bytes": stats.reclaimed_bytes,
                "image_cache_bytes": self.vision.as_ref().map_or(0, |vision| vision.cache.stats().reclaimed_bytes),
            },
        });
        if let Some(disk) = &self.disk {
            status["prefix_disk"] =
                json!({"entries": disk.len(), "bytes": disk.bytes(), "limit_bytes": self.disk_limit});
        }
        // 保温做了几次、一共花了多久，它自己的缓存占多少（窗口过了就放掉，是 0）
        if let Some(window) = self.keep_alive {
            status["keep_alive"] = json!({
                "window_s": window, "runs": stats.idle_runs, "run_ms": stats.idle_micros / 1000,
                "bytes": stats.idle_bytes,
            });
        }
        status
    }
}

/// 落盘的前缀缓存放的地方
fn prefix_dir(base: &Path) -> PathBuf {
    base.join("prefix-cache")
}

/// 这个模型落盘的那一层：`<base-path>/prefix-cache/<模型>/`，目录 0700。没开、内存里的缓存关着、目录是链接或建不成时没有。
fn prefix_disk(options: &Options, id: &str) -> Option<DiskTier> {
    if options.prefix_disk_bytes == 0 {
        return None;
    }
    let off = |why: String| -> Option<DiskTier> {
        println!("prefix disk: off for {id}: {why}");
        None
    };
    let root = prefix_dir(&options.base);
    let dir = root.join(id);
    for dir in [&root, &dir] {
        if dir.symlink_metadata().is_ok_and(|m| m.file_type().is_symlink()) {
            return off(format!("{} is a symbolic link", dir.display()));
        }
        if let Err(e) = fs::DirBuilder::new().recursive(true).mode(0o700).create(dir) {
            return off(e.to_string());
        }
        if let Err(e) = fs::set_permissions(dir, fs::Permissions::from_mode(0o700)) {
            return off(e.to_string());
        }
    }
    match DiskTier::open(&dir, options.prefix_disk_bytes) {
        Ok(disk) => Some(disk),
        Err(e) => off(e.to_string()),
    }
}

/// 没给 `--prefix-disk-mb` 时，落盘以后磁盘上至少还空着这么多；不够就不落盘。
/// 系统自己要地方（交换文件、更新、快照），可用空间只剩几个 GB 时别的程序已经会出错。
const DISK_FLOOR: u64 = 8 << 30;

/// 没给 `--prefix-disk-mb` 时每个模型的上限（字节）：落盘的目录所在的卷上可用的空间加上缓存已经占的，取一半，
/// 各个模型平分（加起来不过这一半）。剩下的那一半不到 `DISK_FLOOR` 时不落盘。
fn automatic_disk_limit(available: u64, held: u64, models: usize) -> Option<u64> {
    let room = available.saturating_add(held);
    let total = room / 2;
    (total >= DISK_FLOOR).then(|| total / models.max(1) as u64).filter(|&limit| limit > 0)
}

/// 一个目录所在的卷上，这个用户还能用的字节数。
fn available_bytes(dir: &Path) -> Option<u64> {
    use std::os::unix::ffi::OsStrExt;
    let path = std::ffi::CString::new(dir.as_os_str().as_bytes()).ok()?;
    let mut stat = StatVfs::default();
    // SAFETY: 路径以 0 结尾，结构体的布局照 macOS 的 <sys/statvfs.h>
    let failed = unsafe { statvfs(path.as_ptr(), &mut stat) } != 0;
    (!failed).then(|| stat.f_bavail as u64 * stat.f_frsize)
}

/// 目录下的文件加起来多大（链接不跟着走，也不算）。
fn tree_bytes(dir: &Path) -> u64 {
    let Ok(entries) = fs::read_dir(dir) else { return 0 };
    entries
        .flatten()
        .filter_map(|entry| entry.path().symlink_metadata().ok().map(|meta| (entry.path(), meta)))
        .map(|(path, meta)| match meta.is_dir() {
            true => tree_bytes(&path),
            false if meta.is_file() => meta.len(),
            false => 0,
        })
        .sum()
}

/// `--model-dir` 里现有的模型（带 `config.json` 的目录）有几个。
fn models_in(dir: &Path) -> usize {
    fs::read_dir(dir).into_iter().flatten().flatten().filter(|entry| entry.path().join("config.json").is_file()).count()
}

/// 起来时定落盘开不开、每个模型的上限多大，并清磁盘上的（`sweep_prefix_disk`）。返回每个模型的上限（字节），0 是不落盘。
fn settle_prefix_disk(options: &Options) -> u64 {
    if options.prefix_cache_mb == 0 || options.prefix_disk_mb == Some(0) {
        sweep_prefix_disk(options, false);
        return 0;
    }
    sweep_prefix_disk(options, true);
    if let Some(megabytes) = options.prefix_disk_mb {
        return (megabytes * MIB) as u64;
    }
    let root = prefix_dir(&options.base);
    let held = match root.symlink_metadata().is_ok_and(|m| m.file_type().is_symlink()) {
        true => 0,
        false => tree_bytes(&root),
    };
    let models = models_in(&options.model_dir);
    let gb = |bytes: u64| bytes as f64 / GIB;
    let limit = available_bytes(&options.base).and_then(|available| {
        let limit = automatic_disk_limit(available, held, models);
        match limit {
            Some(limit) => println!(
                "prefix disk: automatic limit {:.1} GB a model ({} models share half of the {:.1} GB available, {:.1} GB of it held by the cache)",
                gb(limit), models.max(1), gb(available + held), gb(held)
            ),
            None => println!(
                "prefix disk: off: {:.1} GB available, half of it would leave less than {:.0} GB free",
                gb(available + held), gb(DISK_FLOOR)
            ),
        }
        limit
    });
    if limit.is_none() {
        sweep_prefix_disk(options, false);
    }
    limit.unwrap_or(0)
}

/// 起来时清落盘的前缀缓存：没开就整个删掉；开着就删掉不是现有模型的目录。链接只删链接本身。
fn sweep_prefix_disk(options: &Options, on: bool) {
    let root = prefix_dir(&options.base);
    let remove = |path: &Path| {
        let link = path.symlink_metadata().is_ok_and(|m| !m.is_dir());
        let _ = if link { fs::remove_file(path) } else { fs::remove_dir_all(path) };
    };
    if !on {
        if root.symlink_metadata().is_ok() {
            remove(&root);
        }
        return;
    }
    if root.symlink_metadata().is_ok_and(|m| m.file_type().is_symlink()) {
        return;
    }
    let Ok(entries) = fs::read_dir(&root) else { return };
    let mut removed = 0;
    for entry in entries.flatten() {
        let model = options.model_dir.join(entry.file_name()).join("config.json").is_file();
        if !model {
            remove(&entry.path());
            removed += 1;
        }
    }
    if removed > 0 {
        println!("prefix disk: removed {removed} leftovers of models no longer in the model directory");
    }
}

pub struct Engine {
    options: Options,
    key: String,
    pub models: Mutex<HashMap<String, Arc<Loaded>>>,
    /// 加载、卸载一次只做一个
    loading: Mutex<()>,
    /// 内存上限（字节）；没设是 `None`
    ceiling: Mutex<Option<usize>>,
    /// 各个模型的并批共用的内存预算；上限跟着 `ceiling` 走，没设时是 [`UNLIMITED`]
    budget: MemoryBudget,
    recommended: Option<usize>,
    sessions: Mutex<Vec<String>>,
    /// 同时在读图的请求最多 [`images::READERS`] 条
    pub image_reading: images::Turns,
    /// `/v1/metrics` 报的数
    pub metrics: metrics::Metrics,
}

impl Engine {
    /// 启动时定的上下文上限；0 是不限
    pub fn max_context(&self) -> usize {
        self.options.max_context
    }
}

pub fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

static STOP: AtomicBool = AtomicBool::new(false);

/// 测试用：起子进程的那一下和插件的测试错开。子进程换成新程序之前带着这个进程开着的描述符；里面有插件副本的锁文件时，
/// 那一刻删副本要的独占锁拿不到，副本就留下了（「别的进程正用着」），断言「被拒的副本已经删掉」的测试跟着失败。
#[cfg(test)]
static CHILD_START: std::sync::RwLock<()> = std::sync::RwLock::new(());

/// 测试里起子进程之前拿着，起完放掉。
#[cfg(test)]
pub fn starting_a_child() -> std::sync::RwLockWriteGuard<'static, ()> {
    CHILD_START.write().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// 插件的测试从头到尾拿着：这当中没有别的测试在起子进程。
#[cfg(test)]
pub fn no_child_is_starting() -> std::sync::RwLockReadGuard<'static, ()> {
    CHILD_START.read().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// 引擎是不是要停了（收到 SIGTERM、SIGINT，或者看护进程不在了）。在做的请求隔一会儿看一次：要停了就和对端走了一样放手，
/// 不然落盘开着时停下来要等它们一条条出完（卸载等着手上的请求），等多久没有准数。
pub fn stopping() -> bool {
    STOP.load(Ordering::SeqCst)
}

extern "C" fn stop(_signal: i32) {
    STOP.store(true, Ordering::SeqCst);
}

extern "C" {
    fn signal(signal: i32, handler: extern "C" fn(i32)) -> usize;
    fn _exit(status: i32) -> !;
    fn umask(mask: u16) -> u16;
    fn statvfs(path: *const std::ffi::c_char, stat: *mut StatVfs) -> i32;
}

/// macOS 的 `struct statvfs`（`<sys/statvfs.h>`）：块数是 32 位的。
#[repr(C)]
#[derive(Default)]
struct StatVfs {
    f_bsize: u64,
    f_frsize: u64,
    f_blocks: u32,
    f_bfree: u32,
    f_bavail: u32,
    f_files: u32,
    f_ffree: u32,
    f_favail: u32,
    f_fsid: u64,
    f_flag: u64,
    f_namemax: u64,
}

const SIGINT: i32 = 2;
const SIGTERM: i32 = 15;

/// 子命令出错时：进程的退出码，和写到标准错误的话。
type Failure = (u8, String);

/// 一个子命令：拿到的是命令名后面的参数。
struct Command {
    name: &'static str,
    /// 用法里的那一行
    usage: &'static str,
    run: fn(&[String]) -> Result<(), Failure>,
}

/// 全部子命令。新加的命令放进这张表就接上了。
const COMMANDS: &[Command] = &[
    #[cfg(feature = "tray")]
    Command {
        name: "run",
        usage: "run <model> [prompt]        chat with a model, or answer one prompt",
        run: cli::run,
    },
    #[cfg(feature = "tray")]
    Command {
        name: "models",
        usage: "models                      list the models you have and can download",
        run: cli::models,
    },
    #[cfg(feature = "tray")]
    Command { name: "pull", usage: "pull <model>                download a model", run: cli::pull },
    #[cfg(feature = "tray")]
    Command { name: "rm", usage: "rm <model>                  move a model to the Trash", run: cli::rm },
    #[cfg(feature = "tray")]
    Command { name: "key", usage: "key                         print the API key", run: cli::key },
    Command {
        name: "serve",
        usage: "serve [--port 8000]         start the OpenAI-compatible server\n      \
                luoke-engine serve --base-path B --model-dir M --host 127.0.0.1 --port P --memory-guard-gb G",
        run: serve_until_stopped,
    },
    Command {
        name: "score-worker",
        usage: "score-worker <model directory> [--snapshots 16] [--cache-mb 1024]",
        run: score::run,
    },
    Command {
        name: "embed-worker",
        usage: "embed-worker <model directory> [--cache-mb 512] [--media]",
        run: embed::run,
    },
    Command {
        name: "transcribe-worker",
        usage: "transcribe-worker <model directory> [--cache-mb 512]",
        run: transcribe::run,
    },
    Command { name: "generate", usage: "generate --model-dir <model directory> --user <text> ...", run: generate::run },
    Command { name: "inspect", usage: "inspect <model directory>", run: inspect::run },
    Command { name: "bench", usage: "bench [--model-dir <model directory>]", run: bench::run },
    Command { name: "selftest", usage: "selftest", run: selftest::run },
    #[cfg(feature = "tray")]
    Command { name: "tray-shot", usage: "tray-shot <directory> [zh|en]", run: tray_shot },
];

/// `tray-shot`：把设置窗口的各页照样例画成 PNG（开发时看排版用；不起引擎、不显示窗口）。
#[cfg(feature = "tray")]
fn tray_shot(args: &[String]) -> Result<(), Failure> {
    let (dir, lang, look) = match args {
        [dir] => (dir, None, "light"),
        [dir, lang] => (dir, Some(lang.as_str()), "light"),
        [dir, lang, look] if matches!(look.as_str(), "light" | "dark") => (dir, Some(lang.as_str()), look.as_str()),
        _ => return Err((2, "Usage: luoke-engine tray-shot <directory> [zh|en] [light|dark]".into())),
    };
    tray::set_lang(tray::resolve(lang, tray::Choice::Fixed(tray::Lang::Zh), &[]));
    panel::draw::shot(Path::new(dir), look == "dark").map_err(|why| (1, why))
}

/// 用法那一段开头的字
const USAGE: &str = "Usage: ";

fn usage(commands: &[Command]) -> String {
    let mut lines: Vec<String> = commands.iter().map(|command| format!("luoke-engine {}", command.usage)).collect();
    lines.push("luoke-engine --version".into());
    format!("{USAGE}{}", lines.join("\n      "))
}

/// 照第一个参数挑命令去跑。`--version` 和用法提示（没给命令、不认识的命令）不碰 MLX：没有 Metal 设备的机器上也要能用。
fn dispatch(commands: &[Command], args: &[String]) -> Result<(), Failure> {
    match args.split_first() {
        Some((name, [])) if name == "--version" => {
            println!("{VERSION}");
            Ok(())
        }
        Some((name, rest)) => match commands.iter().find(|command| command.name == name) {
            Some(command) => (command.run)(rest),
            None => Err((2, usage(commands))),
        },
        None => Err((2, usage(commands))),
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    // 套成 .app 从访达双击起来的：没有命令，照默认值起 `serve --tray`（`src/app.rs`）
    let args = match app::launch(&args) {
        Some(Ok(args)) => {
            #[cfg(feature = "tray")]
            find_models();
            args
        }
        Some(Err(why)) => {
            eprintln!("luoke-engine: {why}");
            return ExitCode::from(1);
        }
        None => args,
    };
    match dispatch(COMMANDS, &args) {
        Ok(()) => ExitCode::SUCCESS,
        Err((code, message)) => {
            // 工作进程没起来时说明已经在 `ready` 那一行里，这里没有要说的
            if !message.is_empty() {
                // `serve` 不认识的开关：那一行原样写（起引擎的程序照它认是哪一个开关，`UNKNOWN_FLAG`），再用英文说一遍
                match message.strip_prefix(UNKNOWN_FLAG) {
                    Some(flag) => eprintln!("{message}\nluoke-engine: unknown option: {flag}"),
                    None if message.starts_with(USAGE) => eprintln!("{message}"),
                    None => eprintln!("luoke-engine: {message}"),
                }
            }
            ExitCode::from(code)
        }
    }
}

/// 照默认的目录起的（终端里不带 `--base-path`、`--model-dir` 的 `serve`，双击应用）：起之前认一遍本机别处已有的模型，
/// 认得的在模型目录里放好链接（`src/found.rs`）。带 `--base-path` 起的（主控）不走这里。
#[cfg(feature = "tray")]
fn find_models() {
    if let Ok(home) = app::home() {
        found::sync(&home.join(app::DIR).join("models"));
    }
}

/// `serve`：SIGTERM、SIGINT 让它停下。带 `--tray` 的是看护进程（`src/supervise.rs`），服务在它起的子进程里。
fn serve_until_stopped(args: &[String]) -> Result<(), Failure> {
    // SAFETY: `stop` 只写一个原子量
    unsafe {
        signal(SIGTERM, stop);
        signal(SIGINT, stop);
    }
    // 终端里不带 `--base-path` 起的：照默认值补上（`src/app.rs`），密钥没有就现写一份
    let bare = !args.iter().any(|arg| arg == "--base-path");
    let own_models = args.iter().any(|arg| arg == "--model-dir");
    let args = &app::with_defaults(args, app::home, app::free, experts::machine_gb()).map_err(|why| (1, why))?;
    #[cfg(feature = "tray")]
    if bare && !own_models {
        find_models();
    }
    #[cfg(not(feature = "tray"))]
    let _ = own_models;
    if bare && options(&supervise::split(args).1).is_ok() {
        eprintln!("API key: run `luoke-engine key`. Stop with Ctrl-C.");
    }
    let (tray, args) = supervise::split(args);
    if tray {
        #[cfg(feature = "tray")]
        return supervised(&args);
        #[cfg(not(feature = "tray"))]
        eprintln!("luoke-engine: this build has no menu bar icon, {} does nothing; serving as usual", supervise::FLAG);
    }
    supervise::follow_parent(&STOP);
    serve(&args)
}

/// 看护进程：起 `serve` 子进程，等它退出；有图形会话时在主线程上画菜单栏的图标（`src/tray.rs`）。
#[cfg(feature = "tray")]
fn supervised(args: &[String]) -> Result<(), Failure> {
    let ended = |code: Result<u8, String>| match code {
        Ok(0) => Ok(()),
        // 子进程要说的话它自己已经写到标准错误了
        Ok(code) => Err((code, String::new())),
        Err(why) => Err((1, why)),
    };
    // 设置窗口里改过的引擎参数（`B/tray.json` 的 `engine`）接在命令行给的后面：后给的算数
    let given = options(args).ok();
    let kept = given.as_ref().map(|given| (tray::usable(&given.base, &given.host), given.base.clone()));
    let with = |(kept, base): &(tray::Engine, PathBuf)| -> Vec<String> {
        args.iter().cloned().chain(kept.flags(base)).collect()
    };
    let all = kept.as_ref().map_or_else(|| args.to_vec(), with);
    let child = supervise::spawn(&all).map_err(|why| (1, why))?;
    if let Some((kept, _)) = kept {
        tray::started(kept, false);
    }
    // 参数不对时子进程自己会说、会退出，这里只是不知道该问哪个端口
    let parsed = options(&all).ok();
    let model_dir = parsed.as_ref().map(|options| options.model_dir.clone()).unwrap_or_default();
    let target = parsed.map(|options| tray::Target::new(options.base, options.host, options.port));
    // 菜单用哪种文字：环境变量、菜单里选过的（`B/tray.json`）、系统的首选语言，前面的先算
    let chosen = target.as_ref().map_or(tray::Choice::System, |target| tray::read_choice(&target.base));
    tray::set_lang(tray::resolve(std::env::var(tray::LANG_ENV).ok().as_deref(), chosen, &tray::system_languages()));
    let gui = tray::gui_session();
    let file = tray::StateFile::from_env().map(Arc::new);
    let Some(target) = target.filter(|_| gui || file.is_some()) else {
        return ended(supervise::wait(child, &STOP));
    };
    let shared = Arc::new(Mutex::new(tray::State::Starting));
    let target = Arc::new(target);
    let (asked, polled, dumped) = (target.clone(), shared.clone(), file.clone());
    std::thread::spawn(move || tray::poll(&asked, &polled, &STOP, dumped.as_deref()));
    // 上次在菜单里加载过的模型：引擎一答就加载上
    let pending: Arc<tray::Pending> = Arc::default();
    let (asked, watched, doing, models) = (target.clone(), shared.clone(), pending.clone(), model_dir.clone());
    std::thread::spawn(move || tray::autoload(&asked, &models, &doing, &watched, &STOP));
    // 子进程退出、自己也要结束时把状态文件拿掉：留着的话读的一方会当引擎还在
    let retire = move || {
        if let Some(file) = &file {
            file.retire();
        }
    };
    if !gui {
        let code = supervise::wait(child, &STOP);
        retire();
        return ended(code);
    }
    // 主线程归 AppKit 的事件循环：看护放到另一个线程上，子进程退出时由它结束整个进程
    let downloads: Arc<fetch::Downloads> = Arc::default();
    let fetching = downloads.clone();
    let (asked, watched, doing, models) = (target.clone(), shared.clone(), pending.clone(), model_dir.clone());
    let args = args.to_vec();
    std::thread::spawn(move || {
        let halt = || STOP.load(Ordering::SeqCst) || tray::RESTART.load(Ordering::SeqCst);
        // 设置窗口里要重启的才再起一个；子进程自己退出了、或者要退出，就到此为止
        let mut again = || tray::RESTART.swap(false, Ordering::SeqCst) && !STOP.load(Ordering::SeqCst);
        // 「重启引擎」：照 `tray.json` 里现在记的参数再起一个，端口换了的话以后问新的
        let mut respawn = || {
            let kept = tray::usable(&asked.base, &asked.host);
            let all: Vec<String> = args.iter().cloned().chain(kept.flags(&asked.base)).collect();
            let child = supervise::spawn(&all)?;
            if let Ok(options) = options(&all) {
                asked.port.store(options.port, Ordering::SeqCst);
            }
            tray::started(kept, true);
            *watched.lock().unwrap() = tray::State::Starting;
            // 点了图钉的模型：新的引擎一答就加载上
            let (asked, watched, doing, models) = (asked.clone(), watched.clone(), doing.clone(), models.clone());
            std::thread::spawn(move || tray::autoload(&asked, &models, &doing, &watched, &STOP));
            Ok(child)
        };
        let code = supervise::keep(child, &halt, &mut again, &mut respawn);
        let code = code.unwrap_or_else(|why| {
            eprintln!("luoke-engine: {why}");
            1
        });
        retire();
        // 在下载的也停下（取到的留着，下次接着取）
        fetching.cancel_all();
        std::process::exit(code.into());
    });
    tray::ui::run(shared, target, model_dir, pending, downloads, &STOP)
}

/// 撤回清单（契约 §10）：引擎的版本或 `mlx` 后端在清单里是 3，清单读不了是 4。
fn revoked(path: &Path) -> Result<(), Failure> {
    let bad = |why: &str| (4u8, format!("revocation list {} {why}", path.display()));
    let text = fs::read_to_string(path).map_err(|_| bad("cannot be read"))?;
    let list: Value = serde_json::from_str(&text).map_err(|_| bad("is not JSON"))?;
    if list.get("schema").and_then(Value::as_u64) != Some(1) {
        return Err(bad("does not have schema 1"));
    }
    let strings = |value: Option<&Value>| -> Result<Vec<String>, Failure> {
        match value {
            None => Ok(Vec::new()),
            Some(Value::Array(items)) => {
                items.iter().map(|v| v.as_str().map(str::to_string).ok_or_else(|| bad("is malformed"))).collect()
            }
            Some(_) => Err(bad("is malformed")),
        }
    };
    if strings(list.get("engine_versions"))?.iter().any(|v| v == VERSION) {
        return Err((3, format!("engine {VERSION} has been revoked")));
    }
    match list.get("backends") {
        None => {}
        Some(Value::Object(backends)) => {
            for (name, versions) in backends {
                let versions = strings(Some(versions))?;
                if name == "mlx" && versions.iter().any(|v| v == "*" || v == VERSION) {
                    return Err((3, format!("backend mlx {VERSION} has been revoked")));
                }
            }
        }
        Some(_) => return Err(bad("is malformed")),
    }
    Ok(())
}

fn serve(args: &[String]) -> Result<(), Failure> {
    let mut options = options(args).map_err(|e| (1, e))?;
    if let Some(path) = &options.revocations {
        revoked(path)?;
    }
    let settings = fs::read_to_string(options.base.join("settings.json"))
        .map_err(|_| (1, "cannot read settings.json".to_string()))?;
    let key = serde_json::from_str::<Value>(&settings)
        .ok()
        .and_then(|v| v.pointer("/auth/api_key").and_then(Value::as_str).map(str::to_string))
        .filter(|key| !key.is_empty())
        .ok_or((1, "settings.json has no auth.api_key".to_string()))?;
    if options.mlx_cache_mb > 0 {
        memory::set_cache_limit(options.mlx_cache_mb * MIB).map_err(|e| (1, e.to_string()))?;
    }
    options.prefix_disk_bytes = settle_prefix_disk(&options);
    if options.prefix_disk_bytes > 0 {
        // 落盘的文件只有自己读得了（契约 §6）
        // SAFETY: 只改这个进程新建文件的权限
        unsafe { umask(0o077) };
    }
    let listener = TcpListener::bind((options.host.as_str(), options.port))
        .map_err(|e| (1, format!("cannot listen on the port: {e}")))?;
    let connections = http::max_connections(options.max_concurrent);
    let recommended = memory::recommended_working_set().ok().filter(|&bytes| bytes > 0);
    let ceiling = ceiling(options.guard_gb, options.working_set, recommended);
    let working_set = match (options.working_set > 0.0, recommended) {
        (false, _) => String::new(),
        (true, None) => " (recommended working set unknown, not applied)".to_string(),
        (true, Some(bytes)) => {
            format!(" (at most {:.2} of the recommended working set {:.1} GB)", options.working_set, bytes as f64 / GIB)
        }
    };
    println!(
        "luoke-engine {VERSION} (mlx-rt) on http://{}:{} models={} ceiling={}{working_set}",
        options.host,
        options.port,
        options.model_dir.display(),
        ceiling.map_or("none".to_string(), |b| format!("{:.1}GB", b as f64 / GIB)),
    );
    let engine = Arc::new(Engine {
        options,
        key,
        models: Mutex::new(HashMap::new()),
        loading: Mutex::new(()),
        ceiling: Mutex::new(ceiling),
        budget: MemoryBudget::new(ceiling.unwrap_or(UNLIMITED)),
        recommended,
        sessions: Mutex::new(Vec::new()),
        image_reading: images::Turns::new(images::READERS),
        metrics: metrics::Metrics::new(now()),
    });
    let serving = engine.clone();
    let handler = Arc::new(move |request: Request| handle(&serving, request));
    let stopped =
        http::serve(listener, connections, &STOP, handler).map_err(|e| (1, format!("accepting requests: {e}")))?;
    // 停的时候连接上还有请求的，收连接的那一层等过它们收尾了（各自记下结束的那一行）。没等到的、看不成的照实记一行
    for line in stopped.lines() {
        println!("{line}");
    }
    // 落盘开着时，缓存里还留着的在卸载时写出去
    if engine.options.prefix_disk_bytes > 0 {
        let ids: Vec<String> = engine.models.lock().unwrap().keys().cloned().collect();
        for id in ids {
            unload(&engine, &id, None);
        }
    }
    // 不跑进程里各个静态量的析构：工作线程和请求的线程还在跑，MLX 的设备不能先没了
    // SAFETY: 结束进程
    unsafe { _exit(0) }
}

pub fn error(message: &str) -> Value {
    json!({"error": {"message": message}})
}

/// 模型目录下带 `config.json` 的目录，按名字排。
fn model_ids(dir: &Path) -> Vec<String> {
    let mut ids: Vec<String> = fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter(|entry| entry.path().join("config.json").is_file())
        .filter_map(|entry| entry.file_name().into_string().ok())
        .collect();
    ids.sort();
    ids
}

fn percent_decode(text: &str) -> String {
    let bytes = text.as_bytes();
    let (mut out, mut i) = (Vec::with_capacity(bytes.len()), 0);
    while i < bytes.len() {
        let hex = |b: u8| (b as char).to_digit(16).map(|d| d as u8);
        match (bytes[i], bytes.get(i + 1).copied().and_then(hex), bytes.get(i + 2).copied().and_then(hex)) {
            (b'%', Some(high), Some(low)) => {
                out.push(high * 16 + low);
                i += 3;
            }
            (b, _, _) => {
                out.push(b);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn handle(engine: &Arc<Engine>, mut request: Request) {
    let url = request.path.clone();
    let method = request.method.clone();
    let reply = |request: Request, status: u16, body: Value| {
        let _ = request.respond(status, &body, &[]);
    };
    // 改内存上限的两个兼容接口（契约 §7）自己验
    if method == "POST" && url == "/admin/api/login" {
        let given = match request.body(4 << 10) {
            Ok(text) => serde_json::from_str::<Value>(&text).ok(),
            Err((status, message)) => return reply(request, status, error(message)),
        };
        if given.as_ref().and_then(|v| v.get("api_key")).and_then(Value::as_str) != Some(engine.key.as_str()) {
            return reply(request, 401, error("unauthorized"));
        }
        let mut random = [0u8; 16];
        if fs::File::open("/dev/urandom").and_then(|mut f| f.read_exact(&mut random)).is_err() {
            return reply(request, 500, error("no randomness"));
        }
        let session: String = random.iter().map(|b| format!("{b:02x}")).collect();
        engine.sessions.lock().unwrap().push(session.clone());
        // 调用方原样带回来就行，不用认名字
        let cookie = format!("thin_session={session}; Path=/; HttpOnly; SameSite=Strict");
        let _ = request.respond(200, &json!({"ok": true}), &[("Set-Cookie", &cookie)]);
        return;
    }
    if method == "POST" && url == "/admin/api/global-settings" {
        let known = request.header("cookie").is_some_and(|cookie| {
            let sessions = engine.sessions.lock().unwrap();
            cookie
                .split(';')
                .filter_map(|part| part.trim().strip_prefix("thin_session="))
                .any(|s| sessions.iter().any(|k| k == s))
        });
        if !known {
            return reply(request, 401, error("unauthorized"));
        }
        // 连接太多、这条已经被挤掉了：不往下读，放掉
        if !request.verified() {
            return;
        }
        let given = match request.body(8 << 20) {
            Ok(text) => serde_json::from_str::<Value>(&text).unwrap_or(Value::Null),
            Err((status, message)) => return reply(request, status, error(message)),
        };
        match given.get("memory_guard_custom_ceiling_gb") {
            None | Some(Value::Null) => {}
            Some(Value::Number(n)) if n.as_f64().is_some_and(|gb| (0.0..=1e6).contains(&gb)) => {
                let gb = n.as_f64().unwrap();
                let ceiling = ceiling(gb, engine.options.working_set, engine.recommended);
                *engine.ceiling.lock().unwrap() = ceiling;
                engine.budget.set_limit(ceiling.unwrap_or(UNLIMITED));
            }
            Some(_) => {
                return reply(request, 400, error("memory_guard_custom_ceiling_gb is a number from 0 to 1000000"))
            }
        }
        return reply(request, 200, json!({"ok": true}));
    }
    let authorized = request
        .header("authorization")
        .and_then(|value| value.strip_prefix("Bearer "))
        .is_some_and(|given| given.trim() == engine.key);
    if !authorized {
        return reply(request, 401, error("unauthorized"));
    }
    // 连接太多、这条已经被挤掉了：不往下读，放掉
    if !request.verified() {
        return;
    }
    let segments: Vec<&str> = url.trim_matches('/').split('/').collect();
    // 对话以外的接口，请求体最多 8 MB（对话的上限在读的时候核）
    let length = request.header("content-length").and_then(|value| value.trim().parse::<usize>().ok()).unwrap_or(0);
    if segments != ["v1", "chat", "completions"] && length > 8 << 20 {
        return reply(request, 413, error("request body too large"));
    }
    match (method.as_str(), segments.as_slice()) {
        ("GET", ["v1", "models"]) => {
            let data: Vec<Value> = model_ids(&engine.options.model_dir)
                .into_iter()
                .map(|id| json!({"id": id, "object": "model", "owned_by": "local"}))
                .collect();
            reply(request, 200, json!({"object": "list", "data": data}))
        }
        ("POST", ["v1", "models", id, "load"]) => {
            let id = names::resolve(&engine.options.model_dir, &percent_decode(id));
            match load(engine, &id) {
                Ok(()) => reply(request, 200, json!({"id": id, "loaded": true})),
                Err((status, message)) => {
                    println!("load model={id} failed status={status}: {}", message.replace('\n', "\\n"));
                    reply(request, status, error(&message))
                }
            }
        }
        ("POST", ["v1", "models", id, "unload"]) => {
            let id = names::resolve(&engine.options.model_dir, &percent_decode(id));
            unload(engine, &id, Some(UNLOAD_REPLY));
            reply(request, 200, json!({"id": id, "loaded": false}))
        }
        ("GET", ["v1", "status"]) => {
            let (models, memory) = status(engine, false);
            reply(
                request,
                200,
                json!({
                    "object": "status", "version": VERSION, "backends": [{"name": "mlx", "version": VERSION}],
                    "models": models, "memory": memory,
                }),
            )
        }
        // 给自家的界面看的数，不在契约里（`metrics.rs`）
        ("GET", ["v1", "metrics"]) => {
            let (since, after) = (metrics::number(&request.query, "since"), metrics::number(&request.query, "after"));
            let mut told = engine.metrics.json(now(), since, after);
            let (models, memory) = status(engine, true);
            told["object"] = json!("metrics");
            told["version"] = json!(VERSION);
            told["models"] = json!(models);
            told["memory"] = memory;
            reply(request, 200, told)
        }
        ("POST", ["v1", "chat", "completions"]) => {
            let text = match request.body(64 << 20) {
                Ok(text) => text,
                Err((status, message)) => return reply(request, status, error(message)),
            };
            chat::serve(engine, request, text)
        }
        ("POST", ["v1", "decisions"]) => {
            let text = match request.body(8 << 20) {
                Ok(text) => text,
                Err((status, message)) => return reply(request, status, error(message)),
            };
            decide::serve(engine, request, text)
        }
        _ => reply(request, 404, error("not found")),
    }
}

/// `/v1/status` 的 `models` 和 `memory`（契约 §9）。`queues` 是 `/v1/metrics` 要的：每个模型多报并批里在算的、
/// 排着的各几条，走了多少步。
fn status(engine: &Engine, queues: bool) -> (Vec<Value>, Value) {
    // 并批每一步都把 MLX 的峰值清掉重记，进程的峰值要问它
    let (models, peak): (Vec<Value>, usize) = {
        let models = engine.models.lock().unwrap();
        let mut list: Vec<&Arc<Loaded>> = models.values().collect();
        list.sort_by(|a, b| a.id.cmp(&b.id));
        let peak = list.iter().map(|m| m.batcher.stats().mlx_peak).max().unwrap_or(0);
        let told = list.iter().map(|m| {
            let mut status = m.status();
            if queues {
                let stats = m.batcher.stats();
                status["running"] = json!(stats.running);
                status["waiting"] = json!(stats.waiting);
                status["steps"] = json!(stats.steps);
            }
            status
        });
        (told.collect(), peak)
    };
    let memory = json!({
        "active_bytes": memory::active().unwrap_or(0), "cache_bytes": memory::cache().unwrap_or(0),
        "peak_bytes": memory::peak().unwrap_or(0).max(peak), "ceiling_bytes": *engine.ceiling.lock().unwrap(),
        "recommended_working_set_bytes": engine.recommended,
    });
    (models, memory)
}

/// 目录下某个后缀的文件加起来多大。
fn bytes_of(dir: &Path, extension: &str) -> u64 {
    fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter(|entry| entry.path().extension().is_some_and(|ext| ext == extension))
        .filter_map(|entry| fs::metadata(entry.path()).ok())
        .map(|meta| meta.len())
        .sum()
}

/// 加载是阻塞的：返回时模型已经能用。
fn load(engine: &Engine, id: &str) -> Result<(), (u16, String)> {
    let _one = engine.loading.lock().unwrap();
    if engine.models.lock().unwrap().contains_key(id) {
        return Ok(());
    }
    let dir = engine.options.model_dir.join(id);
    if id.is_empty() || id.contains('/') || id.starts_with('.') || !dir.join("config.json").is_file() {
        return Err((404, format!("no model {id}")));
    }
    let qwen4 = fs::read_to_string(dir.join("config.json"))
        .ok()
        .and_then(|text| serde_json::from_str::<Value>(&text).ok())
        .is_some_and(|config| config["model_type"].as_str().is_some_and(|kind| qwen4::MODEL_TYPES.contains(&kind)));
    // 一张图最多占几个 token 在加载时定：大了的图读的时候就缩小（模型自己的上限更小时用模型的）
    let limits = engine.options.image_limits;
    // Qwen4 的视觉编码器不在这里读，等第一张图来（契约 §4「图片」）：读图的那一半（解码、缩放、占几个 token）现在就备好。
    // 权重里没有视觉部分的、别的模型是 `None`，照加载器自己的办法（有就在加载时读）
    let later = engine.options.images.then(|| models::reader(&dir, limits.image)).flatten();
    // 放不下（契约 §3）：已加载模型的权重加上这一个的，超过内存上限就不加载。算的是权重文件里加载完在内存里的：
    // Qwen4 留在硬盘上的 n-gram 表、后读的视觉编码器、不用的多 token 预测层不算（`fit`）。
    // 专家映射着用时，专家那些文件不读进内存，算的是留用的上限；文件第一次加载时才写出来，那一次不拦
    let stored = fit::Stored::of(&dir, qwen4);
    let weights = stored.in_memory(
        engine.options.mtp,
        engine.options.images && later.is_none(),
        !engine.options.embedding_in_files,
    );
    // 专家映射着用：加载前把这个模型的专家文件目录备好（`experts::ready`）。照别的权重写的专家文件删了重写，写到一半
    // 留下的删掉；还没写出来的层这一次加载要写，盘上放不下就不加载，不等写到一半（契约 §3）
    if let Some(experts) = engine.options.experts_dir.as_ref().filter(|_| stored.experts > 0) {
        experts::prepare(id, &experts.join(id), &dir).map_err(experts::Unready::status)?;
    }
    let before = memory::active().unwrap_or(0);
    let resident = || match &engine.options.experts_dir {
        Some(experts) => {
            fit::mapped(weights, bytes_of(&experts.join(id), "rows"), (engine.options.experts_gb * GIB) as u64)
        }
        None => Some(weights),
    };
    if let (Some(ceiling), Some(resident)) = (*engine.ceiling.lock().unwrap(), resident()) {
        let held: u64 = engine.models.lock().unwrap().values().map(|m| m.resident_bytes).sum();
        if held + resident > ceiling as u64 {
            return Err((507, format!("model {id} needs {resident} bytes, over the memory ceiling of {ceiling}")));
        }
    }
    let failed = |e: String| (500u16, e);
    let text_dir = dir.clone();
    let text = std::thread::Builder::new()
        .name("tokenizer".into())
        .spawn(move || Text::from_dir(&text_dir).map_err(|e| e.to_string()))
        .map_err(|e| failed(e.to_string()))?;
    let worker = Worker::spawn(id).map_err(|e| failed(e.to_string()))?;
    let experts = engine
        .options
        .experts_dir
        .as_ref()
        .map(|dir| qwen4::ExpertFiles { dir: dir.join(id), limit: (engine.options.experts_gb * GIB) as u64 });
    // 一块提示词不管多长都有一笔固定的花销（专家映射着用时，每层用到的专家各算一次），块大了才摊得开
    let step = ChunkSize::Fixed(engine.options.prefill_step.unwrap_or(PREFILL_STEP));
    // 提示词只在留状态的位置断开，所以一块要到指定的长度，留状态的间隔得跟着放大
    let snapshot_every = (engine.options.prefill_step.unwrap_or(PREFILL_STEP) / 32).max(16) as i32;
    // 专家映射着用时，读提示词的那几步把挑中的专家摆进一摞里一起算：快，占的也少；答复和一个一个算不逐字相同
    let qwen4_options = qwen4::Options::new()
        .mtp(engine.options.mtp)
        .mtp_rows(engine.options.mtp_rows)
        .embedding_in_files(engine.options.embedding_in_files)
        .experts(experts)
        .experts_slots(engine.options.experts_slots)
        .image_tokens(Some(limits.image));
    let qwen4_options = qwen4_options.text_only(!engine.options.images || later.is_some());
    let path = dir.clone();
    let loaded = worker
        .spawn_task(Priority::Normal, move |cx| {
            let (served, vision) = models::load(&path, &qwen4_options)?;
            let proposes = served.proposes() || served.drafts();
            let helps = served.idle_work_helps();
            let vision = vision.map(|vision| (cx.own(vision.encoder), vision.reader));
            Ok(Step::Done((cx.own(served), vision, proposes, helps)))
        })
        .wait();
    let text = text.join().map_err(|_| failed("the tokenizer's thread panicked".into()))?.map_err(failed)?;
    let (model, vision, proposes, helps) = loaded.map_err(|e| failed(e.to_string()))?;
    let vision = match (vision, later) {
        (Some((eyes, reader)), _) => Some((Later::now(eyes), reader)),
        (None, Some(reader)) => Some((Later::unread(), reader)),
        (None, None) => None,
    };
    let vision = vision.map(|(eyes, reader)| Vision {
        eyes,
        tower: Tower {
            dir: dir.clone(),
            budget: engine.budget.clone(),
            account: Mutex::new(None),
            bytes: AtomicU64::new(0),
        },
        reader,
        count: models::count(&dir, limits.image),
        limits,
        cache: MediaCache::new(engine.options.image_cache_mb * MIB)
            .with_budget(&engine.budget, "image features")
            .with_order(RECLAIM_IMAGES),
        told: AtomicU64::new(0),
    });
    // 模型自带的多 token 预测层每一步都猜
    let speculation = proposes.then(|| Speculation {
        proposer: Box::new(ModelProposer::new()) as Box<dyn Proposer>,
        max_tokens: 16,
        step_tokens: 32,
        adaptive: false,
    });
    let constraints = Constraints::new(true, engine.options.draft_tokens);
    if engine.options.grammar_at_load {
        let began = Instant::now();
        let tokens = constraints.prepare(engine.options.json_compact, || text.token_bytes());
        println!(
            "grammar: vocabulary of {tokens} tokens read at load in {:.0} ms",
            began.elapsed().as_secs_f64() * 1e3
        );
    }
    let scores = decide::Scores::default();
    let frequency = FrequencyPenalty::new(FREQUENCY_WINDOW);
    let disk = prefix_disk(&engine.options, id);
    let batcher = Batcher::spawn(
        &worker,
        model,
        BatcherOptions {
            hook: Some(Box::new(decide::Hook::new(constraints.clone(), scores.clone(), frequency.clone()))),
            max_sequences: engine.options.max_concurrent,
            budget: Some(engine.budget.clone()),
            reclaim_order: RECLAIM_PREFIX,
            // 读提示词那一步当中的临时内存也记进预算：设了上限时超出的少一截（见 rt/README.md）；没设上限时不起作用。
            // 上限能在运行中改（契约 §7），所以不看加载时设没设，一直开着。一步要多少由并批自己量，量到之前按 0 算
            step_reserve: Some(0),
            cache_limit: Some(engine.options.prefix_cache_mb * MIB),
            kv_quantization: (engine.options.kv_bits == 8).then_some(Quantization::Affine { group_size: 64, bits: 8 }),
            speculation,
            step,
            snapshot_every: Some(snapshot_every),
            snapshot_limit: snapshot_limit(
                engine.options.prefix_cache_mb,
                engine.options.prefix_snapshot_mb,
                disk.is_some(),
            ),
            // `--mlx-cache-mb` 给了数就照它，并批不去动 MLX 的上限
            fit_mlx_cache: engine.options.mlx_cache_mb == 0,
            prompt_mlx_cache: engine.options.prompt_mlx_cache_mb.map(|mb| mb * MIB),
            // 接缓存和从头读算的是同样的几块，温度 0 时答案一样（契约 §6）
            exact_resume: true,
            point_spacing: point_spacing_blocks(engine.options.prefix_point_spacing),
            disk: disk.clone(),
            in_turn: qwen4 && !engine.options.qwen4_batching,
            // 没有请求时保温（`--keep-alive-s`），默认不做：空闲时 GPU 上什么都不算，和以前一样
            idle: keep_alive(engine.options.keep_alive_s),
            ..Default::default()
        },
    )
    .map_err(|e| failed(e.to_string()))?;
    // 映射着用的专家，留用的那部分（最多 `--qwen4-experts-gb`）是占着的内存（MLX 算在 active 里），并批记的权重不含它：
    // 在预算里单记一笔，按留用的上限算，和加载时算放不放得下（契约 §3）是同一个数
    let experts = engine.options.experts_dir.as_ref().and_then(|experts| {
        let kept = bytes_of(&experts.join(id), "rows").min((engine.options.experts_gb * GIB) as u64) as usize;
        (kept > 0).then(|| {
            let account = engine.budget.account("mapped experts");
            account.set(kept);
            account
        })
    });
    let served = mlx_rt_server::Engine::new(batcher.clone(), text, id)
        .with_constraints(constraints.clone())
        .with_frequency_penalty(frequency.clone())
        .with_num_draft_tokens(u32::from(proposes))
        // 契约 §4：不是数、不在范围里的答 400；`max_tokens` 太大取上限；`n` 不看
        .with_limits(
            mlx_rt_server::Limits::new().default_max_tokens(2048).strict(true).clamp_max_tokens(true).ignore_n(true),
        )
        // 留状态的位置找过的记着：对话的下一轮不用把前面各轮再套一遍模板
        .with_point_memo()
        .with_policy(chat::Contract);
    let loaded = Loaded {
        id: id.to_string(),
        batcher,
        vision,
        constraints,
        scores,
        frequency,
        writing: AtomicUsize::new(0),
        served,
        json_compact: engine.options.json_compact,
        // 状态里报的是这个模型加载后在内存里占的：文件里不读进来的（映射着用的表和专家、视觉部分）不算
        weight_bytes: match memory::active().unwrap_or(0).saturating_sub(before) {
            0 => weights,
            held => held as u64,
        },
        told: (AtomicU64::new(0), AtomicU64::new(0)),
        resident_bytes: resident().unwrap_or(weights),
        _experts: experts,
        disk,
        disk_limit: engine.options.prefix_disk_bytes,
        keep_alive: (engine.options.keep_alive_s > 0 && helps).then_some(engine.options.keep_alive_s),
        worker,
    };
    // 在记完权重占多少以后走：这一步用过的工作缓冲不算进 `weight_bytes`
    if engine.options.warm_at_load {
        let began = Instant::now();
        match warm(&loaded.batcher, loaded.served.text(), proposes) {
            Ok(tokens) => println!(
                "warm: model={id} one step of {tokens} tokens at load in {:.0} ms",
                began.elapsed().as_secs_f64() * 1e3
            ),
            Err(e) => println!("warm: model={id} skipped: {}", e.replace('\n', "\\n")),
        }
    }
    // images=later：看图，视觉编码器等第一张图来时再读
    let images = match &loaded.vision {
        Some(vision) if vision.ready() => "true",
        Some(_) => "later",
        None => "false",
    };
    println!("load model={id} mtp={proposes} images={images} weight_bytes={}", loaded.weight_bytes);
    match (engine.options.keep_alive_s, helps) {
        (0, _) => {}
        (seconds, true) => {
            println!("keep-alive: model={id} reads a token every second until {seconds}s after the last request")
        }
        (_, false) => println!("keep-alive: off for {id}: reading while idle does not bring its first token sooner"),
    }
    engine.models.lock().unwrap().insert(id.to_string(), Arc::new(loaded));
    Ok(())
}

/// `--warm-at-load` 的那一小步：读一段不到一块（32 个 token）的提示词、出两个 token，答复丢掉。返回读了几个 token。
/// 权重和工作缓冲第一次被 GPU 用到时系统里要做的事付在这里，不留给第一条请求。提示词不满一块，前缀缓存里
/// 什么都不留（内存里、磁盘上都是）；不经过对话那一层，日志里没有 `chat` 那一行。
fn warm(batcher: &BatchHandle, text: &Text, proposes: bool) -> Result<usize, String> {
    let mut tokens = text.encode(WARM_TEXT).map_err(|e| e.to_string())?;
    tokens.truncate(WARM_TOKENS);
    if tokens.is_empty() {
        return Err("the tokenizer gave no tokens".into());
    }
    let read = tokens.len();
    let mut request = mlx_rt::serve::Request::new(tokens, 2);
    request.speculate = u32::from(proposes);
    request.cache_salt = Some(*b"warm at load\0\0\0\0");
    let mut generation = batcher.submit(request).map_err(|e| e.to_string())?;
    for token in generation.by_ref() {
        token.map_err(|e| e.to_string())?;
    }
    Ok(read)
}

/// `--warm-at-load` 读的那段字，和最多读它的几个 token：比前缀缓存的一块（32 个）短。
const WARM_TEXT: &str =
    "The quick brown fox jumps over the lazy dog. 螺壳引擎加载完先走一小步，把第一次用到权重时的开销付在这里。";
const WARM_TOKENS: usize = 24;

/// 卸载是同步的：等这个模型手上的请求做完，返回时内存已经还掉（契约 §3）。
///
/// 例外：剩下的请求全都停在写答复上（对端不收）连着 `patience` 那么久，就不再等：先返回，另一个线程等它们
/// 放手了再还内存，日志里各记一行。写答复最多停 30 秒（契约 §2），所以那个线程等得到头。`patience` 是
/// `None` 时一直等。
fn unload(engine: &Arc<Engine>, id: &str, patience: Option<Duration>) {
    let _one = engine.loading.lock().unwrap();
    let Some(mut model) = engine.models.lock().unwrap().remove(id) else { return };
    let (began, mut stall) = (Instant::now(), Stall::default());
    loop {
        match Arc::try_unwrap(model) {
            Ok(loaded) => {
                release(loaded);
                println!("unload model={id}");
                return;
            }
            Err(shared) => model = shared,
        }
        // 这里自己占着一份，别的都是请求占的
        let holders = Arc::strong_count(&model) - 1;
        let stalled = stall.seen(holders, model.writing.load(Ordering::SeqCst), Instant::now());
        if patience.is_some_and(|patience| stalled >= patience) {
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    println!(
        "unload model={id}: requests that cannot write their answers still hold it after {:.1}s; its memory is given back when they let go",
        began.elapsed().as_secs_f64()
    );
    let (engine, name) = (engine.clone(), id.to_string());
    let later = std::thread::Builder::new().name("unload".into()).spawn(move || {
        let loaded = loop {
            match Arc::try_unwrap(model) {
                Ok(loaded) => break loaded,
                Err(shared) => model = shared,
            }
            std::thread::sleep(Duration::from_millis(10));
        };
        // 和加载、别的卸载错开
        let _one = engine.loading.lock().unwrap();
        release(loaded);
        println!("unload model={name}: let go after {:.1}s, memory given back", began.elapsed().as_secs_f64());
    });
    if let Err(e) = later {
        println!("unload model={id}: nothing waits for the requests that hold it: {e}");
    }
}

/// 放掉一个没人用了的模型：落盘那一层写完，MLX 留着的缓冲还给系统。
fn release(mut loaded: Loaded) {
    let (id, disk, limit) = (loaded.id.clone(), loaded.disk.take(), loaded.disk_limit);
    drop(loaded);
    // 并批结束时把缓存里留着的交给落盘那一层：等它写完
    if let Some(disk) = disk {
        disk.flush();
        if disk.write_failures() > 0 {
            println!("prefix disk: save failed on {id}");
        }
        let (count, largest) = disk.too_large();
        if count > 0 {
            println!(
                "prefix disk: not saved on {id}, larger than the limit ({:.1} MB > {} MB)",
                largest as f64 / MIB as f64,
                limit / MIB as u64
            );
        }
    }
    let _ = memory::clear_cache();
}

#[cfg(test)]
mod tests {
    use super::*;

    fn serve_options(more: &[&str]) -> Result<Options, String> {
        let mut args: Vec<String> = ["--base-path", "/b", "--model-dir", "/m"].iter().map(|s| s.to_string()).collect();
        args.extend(more.iter().map(|s| s.to_string()));
        options(&args)
    }

    #[test]
    fn the_snapshot_limit_is_the_flags_or_a_share_of_the_prefix_cache_when_it_spills_to_disk() {
        let limit = |more: &[&str], on_disk: bool| {
            let options = serve_options(&[&["--port", "1"], more].concat()).unwrap();
            snapshot_limit(options.prefix_cache_mb, options.prefix_snapshot_mb, on_disk)
        };
        // 没给：落盘开着是前缀缓存的四分之一、最少 128 MB、不过前缀缓存自己；不落盘不另设
        assert_eq!(limit(&[], true), Some(128 * MIB));
        assert_eq!(limit(&[], false), None);
        assert_eq!(limit(&["--prefix-cache-mb", "2048"], true), Some(512 * MIB));
        assert_eq!(limit(&["--prefix-cache-mb", "256"], true), Some(128 * MIB));
        assert_eq!(limit(&["--prefix-cache-mb", "100"], true), Some(100 * MIB));
        // 给了：照给的，落不落盘都一样；0 是不另设
        for on_disk in [true, false] {
            assert_eq!(limit(&["--prefix-snapshot-mb", "192"], on_disk), Some(192 * MIB));
            assert_eq!(limit(&["--prefix-snapshot-mb", "0"], on_disk), None);
            assert_eq!(limit(&["--prefix-cache-mb", "100", "--prefix-snapshot-mb", "128"], on_disk), Some(100 * MIB));
            assert_eq!(limit(&["--prefix-cache-mb", "0"], on_disk), None);
            assert_eq!(limit(&["--prefix-cache-mb", "0", "--prefix-snapshot-mb", "128"], on_disk), None);
        }
    }

    #[test]
    fn the_port_is_from_1_to_65535() {
        assert_eq!(serve_options(&["--port", "8000"]).map(|o| o.port), Ok(8000));
        assert_eq!(serve_options(&["--port", "65535"]).map(|o| o.port), Ok(65535));
        for bad in [&["--port", "0"][..], &["--port", "65536"], &["--port", "-1"], &["--port", "http"], &[]] {
            assert!(serve_options(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn the_old_flags_the_contract_lists_are_taken_and_change_nothing() {
        // 契约 §1「下列旧开关照旧认、不起作用」那一条和「现在的主控带着它们」那一行列的
        let with_values = [
            "--prefill-slice-tokens",
            "--prefill-slice-ms",
            "--keep-warm-seconds",
            "--grammar-cache-mb",
            "--log-level",
        ];
        let alone = [
            "--calibrate-batch",
            "--calibrate-drafts",
            "--no-calibrate-drafts",
            "--prefix-snapshots",
            "--prefix-evict-ends-first",
            "--force-fused-attention",
            "--copy-conv-state",
            "--reserve-attention-cache",
            "--small-batch-kernel",
            "--no-small-batch-kernel",
            "--gemma-fuse-norm",
            "--ngram-table-in-memory",
            "--no-cache",
            "--no-hf-cache",
        ];
        let mut args = vec!["--port", "1"];
        for flag in with_values {
            args.extend([flag, "7"]);
            // 带值的少了值照样报错
            assert!(serve_options(&["--port", "1", flag]).is_err(), "{flag}");
        }
        args.extend(alone);
        let (old, plain) = (serve_options(&args).unwrap(), serve_options(&["--port", "1"]).unwrap());
        let seen = |o: &Options| {
            (
                o.draft_tokens,
                o.prefix_cache_mb,
                o.prefix_disk_mb,
                o.prefill_step,
                o.max_concurrent,
                o.mtp,
                o.qwen4_batching,
            )
        };
        assert_eq!(seen(&old), seen(&plain));
    }

    #[test]
    fn the_flags_of_the_contract_are_known() {
        let known = serve_options(&[
            "--port",
            "1",
            "--grammar-at-load",
            "--grammar-cache-mb",
            "64",
            "--ngram-table-in-memory",
            "--memory-guard-working-set",
            "0.5",
            "--qwen4-experts-dir",
            "/e",
            "--qwen4-experts-gb",
            "2",
            "--no-qwen4-experts-slots",
        ])
        .unwrap();
        assert!(known.grammar_at_load && !known.experts_slots && !known.warm_at_load);
        // 专家放哪儿后给的算数：映射以后说全读进内存就不映射，反过来就映射
        let experts = |flags: &[&str]| serve_options(&[&["--port", "1"], flags].concat()).unwrap().experts_dir;
        assert_eq!(known.experts_dir.as_deref(), Some(Path::new("/e")));
        assert_eq!(experts(&["--qwen4-experts-dir", "/e", "--qwen4-experts-in-memory"]), None);
        assert_eq!(experts(&["--qwen4-experts-in-memory", "--qwen4-experts-dir", "/e"]), Some(PathBuf::from("/e")));
        assert_eq!(experts(&["--qwen4-experts-in-memory"]), None);
        assert!(serve_options(&["--port", "1", "--warm-at-load"]).unwrap().warm_at_load);
        assert_eq!((known.working_set, known.experts_gb), (0.5, 2.0));
        assert!(serve_options(&["--port", "1", "--memory-guard-working-set", "1.5"]).is_err());
        // 主控照这一行去掉引擎不认的开关再起：全角冒号，后面紧跟开关的名字
        assert_eq!(
            serve_options(&["--port", "1", "--no-such-flag"]).err().as_deref(),
            Some("不认识的参数：--no-such-flag")
        );
        assert_eq!(
            serve_options(&["--port", "1", "--no-such-flag", "7", "--also-unknown"]).err().as_deref(),
            Some("不认识的参数：--no-such-flag")
        );
    }

    #[test]
    fn the_memory_and_decode_options_beside_the_contract_are_off_by_default() {
        let default = serve_options(&["--port", "1"]).unwrap();
        assert!(!default.embedding_in_files);
        assert_eq!((default.prompt_mlx_cache_mb, default.mtp_rows), (None, None));
        let on = serve_options(&[
            "--port",
            "1",
            "--qwen4-embedding-in-files",
            "--prompt-mlx-cache-mb",
            "64",
            "--qwen4-mtp-rows",
            "65536",
        ])
        .unwrap();
        assert!(on.embedding_in_files);
        assert_eq!((on.prompt_mlx_cache_mb, on.mtp_rows), (Some(64), Some(65536)));
        // 0 是读提示词时一点不留；`all` 是整个词表
        assert_eq!(serve_options(&["--port", "1", "--prompt-mlx-cache-mb", "0"]).unwrap().prompt_mlx_cache_mb, Some(0));
        assert_eq!(serve_options(&["--port", "1", "--qwen4-mtp-rows", "all"]).unwrap().mtp_rows, None);
        for bad in [["--qwen4-mtp-rows", "0"], ["--qwen4-mtp-rows", "x"]] {
            assert!(serve_options(&[&["--port", "1"][..], &bad].concat()).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn the_prefix_point_spacing_is_off_by_default_and_rounds_up_to_blocks() {
        assert_eq!(serve_options(&["--port", "1"]).unwrap().prefix_point_spacing, 0);
        assert_eq!(point_spacing_blocks(0), 0);
        assert_eq!(point_spacing_blocks(1), 1);
        assert_eq!(point_spacing_blocks(32), 1);
        assert_eq!(point_spacing_blocks(33), 2);
        assert_eq!(point_spacing_blocks(256), 8);
        assert_eq!(point_spacing_blocks(512), 16);
        assert_eq!(serve_options(&["--port", "1", "--prefix-point-spacing", "512"]).unwrap().prefix_point_spacing, 512);
        assert_eq!(serve_options(&["--port", "1", "--prefix-point-spacing", "0"]).unwrap().prefix_point_spacing, 0);
        for bad in ["-1", "1.5", "x", ""] {
            assert!(serve_options(&["--port", "1", "--prefix-point-spacing", bad]).is_err(), "{bad:?}");
        }
    }

    /// 不给开关是 `KEEP_ALIVE_S`（现在是 0，不保温）；给了秒数是 mlx-rt 默认的那种（隔一秒读一个 token、只在模型说有用时做），
    /// 窗口换成给的秒数
    #[test]
    fn the_keep_alive_lasts_the_seconds_given_and_zero_is_off() {
        assert_eq!(serve_options(&["--port", "1"]).unwrap().keep_alive_s, KEEP_ALIVE_S);
        assert_eq!(serve_options(&["--port", "1", "--keep-alive-s", "0"]).unwrap().keep_alive_s, 0);
        assert!(keep_alive(0).is_none());
        let seconds = serve_options(&["--port", "1", "--keep-alive-s", "60"]).unwrap().keep_alive_s;
        assert_eq!(seconds, 60);
        let idle = keep_alive(seconds).unwrap();
        assert_eq!(idle.window, Some(Duration::from_secs(60)));
        assert_eq!((idle.every, idle.only_where_it_helps), (Duration::from_secs(1), true));
        assert!(matches!(idle.work, mlx_rt::serve::IdleWork::Tokens(ref tokens) if tokens == &[0]));
        assert_eq!(keep_alive(5).unwrap().window, Some(Duration::from_secs(5)));
        for bad in ["-1", "1.5", "x", ""] {
            assert!(serve_options(&["--port", "1", "--keep-alive-s", bad]).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn without_the_flag_the_disk_limit_is_half_of_what_is_available() {
        let gib = 1u64 << 30;
        assert_eq!(serve_options(&["--port", "1"]).map(|o| o.prefix_disk_mb), Ok(None));
        assert_eq!(serve_options(&["--port", "1", "--prefix-disk-mb", "0"]).map(|o| o.prefix_disk_mb), Ok(Some(0)));
        assert_eq!(serve_options(&["--port", "1", "--prefix-disk-mb", "512"]).map(|o| o.prefix_disk_mb), Ok(Some(512)));
        // 一半；缓存已经占的算在可用的里面，重起以后上限不变
        assert_eq!(automatic_disk_limit(100 * gib, 0, 1), Some(50 * gib));
        assert_eq!(automatic_disk_limit(60 * gib, 40 * gib, 1), Some(50 * gib));
        // 几个模型平分这一半；目录里一个模型都没有时按一个算
        assert_eq!(automatic_disk_limit(100 * gib, 0, 4), Some(50 * gib / 4));
        assert_eq!(automatic_disk_limit(100 * gib, 0, 0), Some(50 * gib));
        // 剩下的一半不到 8 GiB：不落盘
        assert_eq!(automatic_disk_limit(16 * gib, 0, 1), Some(8 * gib));
        assert_eq!(automatic_disk_limit(16 * gib - 1, 0, 1), None);
        assert_eq!(automatic_disk_limit(0, 0, 1), None);
    }

    #[test]
    fn the_available_space_and_the_bytes_of_a_tree_are_read() {
        let dir = std::env::temp_dir().join(format!("luoke-engine-rt-test-{}", std::process::id()));
        fs::create_dir_all(dir.join("a/b")).unwrap();
        fs::write(dir.join("a/one"), [0u8; 10]).unwrap();
        fs::write(dir.join("a/b/two"), [0u8; 32]).unwrap();
        std::os::unix::fs::symlink(dir.join("a/one"), dir.join("a/link")).unwrap();
        assert_eq!(tree_bytes(&dir), 42);
        assert_eq!(tree_bytes(&dir.join("none")), 0);
        assert!(available_bytes(&dir).is_some_and(|bytes| bytes > 0));
        assert_eq!(available_bytes(&dir.join("none")), None);
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_command_is_picked_by_the_first_argument() {
        fn ran(args: &[String]) -> Result<(), Failure> {
            Err((7, args.join(" ")))
        }
        fn other(_: &[String]) -> Result<(), Failure> {
            Ok(())
        }
        let table =
            [Command { name: "one", usage: "one <x>", run: ran }, Command { name: "two", usage: "two", run: other }];
        let go = |args: &[&str]| dispatch(&table, &args.iter().map(|s| s.to_string()).collect::<Vec<_>>());
        // 命令拿到的是命令名后面的参数
        assert_eq!(go(&["one", "a", "--b"]), Err((7, "a --b".to_string())));
        assert_eq!(go(&["two"]), Ok(()));
        assert_eq!(go(&["--version"]), Ok(()));
        // 没给命令、不认识的命令：用法，退出码 2
        let help = "Usage: luoke-engine one <x>\n      luoke-engine two\n      luoke-engine --version".to_string();
        assert_eq!(go(&[]), Err((2, help.clone())));
        assert_eq!(go(&["three"]), Err((2, help.clone())));
        assert_eq!(go(&["--version", "x"]), Err((2, help)));
    }

    /// 表里的命令名不重复，用法各以自己的名字开头。
    #[test]
    fn the_commands_are_listed_once_each() {
        let mut names: Vec<&str> = COMMANDS.iter().map(|command| command.name).collect();
        assert!(COMMANDS.iter().all(|command| command.usage.starts_with(command.name)));
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), COMMANDS.len());
        assert!(usage(COMMANDS).contains("luoke-engine serve --base-path B"));
    }

    #[test]
    fn what_the_budget_took_from_a_cache_is_told_once() {
        let told = AtomicU64::new(0);
        assert_eq!(since(&told, 0), None);
        assert_eq!(since(&told, 300), Some(300));
        assert_eq!(since(&told, 300), None);
        assert_eq!(since(&told, 500), Some(200));
        // 另一条请求先看到了更新的数：这一条手上的旧数不再记一遍
        assert_eq!(since(&told, 400), None);
        assert_eq!(told.load(Ordering::SeqCst), 500);
    }

    #[test]
    fn the_ceiling_is_not_above_the_share_of_the_recommended_working_set() {
        let gib = GIB as usize;
        assert_eq!(ceiling(0.0, 0.0, Some(64 * gib)), None);
        assert_eq!(ceiling(8.0, 0.0, Some(64 * gib)), Some(8 * gib));
        assert_eq!(ceiling(0.0, 0.5, Some(64 * gib)), Some(32 * gib));
        assert_eq!(ceiling(48.0, 0.5, Some(64 * gib)), Some(32 * gib));
        assert_eq!(ceiling(8.0, 0.5, Some(64 * gib)), Some(8 * gib));
        // 系统的数读不到：不看
        assert_eq!(ceiling(8.0, 0.5, None), Some(8 * gib));
        assert_eq!(ceiling(0.0, 0.5, None), None);
    }

    #[test]
    fn unloading_counts_the_time_every_request_left_is_writing() {
        let (mut stall, start) = (Stall::default(), Instant::now());
        let after = |seconds: u64| start + Duration::from_secs(seconds);
        // 一条在算：不计
        assert_eq!(stall.seen(2, 1, after(0)), Duration::ZERO);
        assert_eq!(stall.seen(2, 1, after(100)), Duration::ZERO);
        // 都停在写上：从这时起计
        assert_eq!(stall.seen(2, 2, after(101)), Duration::ZERO);
        assert_eq!(stall.seen(2, 2, after(104)), Duration::from_secs(3));
        // 又有一条在算：从头计
        assert_eq!(stall.seen(2, 1, after(105)), Duration::ZERO);
        assert_eq!(stall.seen(1, 1, after(106)), Duration::ZERO);
        assert_eq!(stall.seen(1, 1, after(112)), Duration::from_secs(6));
    }
}
