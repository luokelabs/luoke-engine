//! EmbeddingGemma 2 的文字部分在神经引擎上算（插件 `ane-embeddinggemma2`，适配器 `embeddinggemma2`，`docs/plugins.md`）。
//! 包里的图只有编码器、池化、投影和归一化；图外的事在这里做：
//!
//! - 词表查找用模型自己的权重（乘清单里的 `embed_scale`，在权重自己的类型里乘：和 GPU 那条路同样的舍入）；
//! - 包里的函数都是一批一条、固定长度（档位）。一次调用里把几条文字首尾相接：每条只看自己那一段（块对角的遮罩），
//!   位置每段从 0 数起，池化矩阵每行是一段的 1/n：和每条单独算是一回事；
//! - 挑档位：从长到短装箱，新开的箱子用每个 token 开销最小的档位，最后每个箱子缩到装得下的最小档位。
//!
//! 带声音的一行（[`Adapter::embed_media`]）：声音编码器的插件（[`crate::ane_audio`]）出的表示直接放进 `x` 里占位的那几个
//! 位置，一次调用一行。
//!
//! 输入的名字和形状是适配器和包之间的约定（`adapter_api` 1）：`x` `[1, 宽度, 1, S]`，`mask`、`mask_local` `[1, S, 1, S]`，
//! `pool` `[1, P, 1, S]`，`cos_l`、`sin_l`、`cos_g`、`sin_g` `[1, 维度, 1, S]`，都是 fp16；输出 `embedding` 每段一条向量。
use std::collections::HashMap;
use std::sync::Arc;

use mlx_rt::{Array, Dtype, Owned, Parameters, Priority, Step, Worker, F16};
use mlx_rt_models::embedding_gemma2::{Config, Model};
use serde_json::{Map, Value};

use crate::ane::{self, Function, Input, Manifest, Package};

/// 遮住的位置加这个数：fp16 放得下，softmax 以后是 0
const MASKED: f32 = -1.0e4;
/// 清单里窗口、位置编码维度的上限
const MAXIMUM_WINDOW: i64 = 65536;
const MAXIMUM_ROPE_DIM: i64 = 2048;
/// 词表在检查点里的名字
const TABLE: &str = "language_model.embed_tokens.weight";

/// 一个档位：函数名、一次调用的位置数、最多放几条。
#[derive(Debug, Clone, PartialEq)]
pub struct Bucket {
    pub name: String,
    pub seq: i64,
    pub segments: i64,
}

/// 适配器用不了这个包的原因。
#[derive(Debug, PartialEq)]
pub enum Refused {
    /// 清单不对（`runtime` 里的数、没有 embed 函数）：这个插件不能用，副本该删
    Manifest(String),
    /// 这个模型这条路走不了（词表是量化过的、取不到）：插件留着
    Model(String),
}

/// 清单 `runtime` 里这个适配器用的数。读的时候查范围：它们进数组大小、区间和下标，不对的不能放进来。
#[derive(Debug, Clone, PartialEq)]
pub struct Runtime {
    pub window: usize,
    pub scale: f32,
    /// local、global 两张位置编码表的输入名后缀（`l`、`g`）、底数、维度
    pub rope: Vec<(&'static str, f32, usize)>,
}

impl Runtime {
    /// `hidden`、`dimensions`、`sliding_window` 是模型自己的：宽度和输出向量的宽度要对上，窗口清单没写就用模型的。
    pub fn parse(
        rt: &Map<String, Value>,
        hidden: i64,
        dimensions: i64,
        sliding_window: i64,
    ) -> Result<Runtime, String> {
        // 输出按 dims 个数一条切开，和 GPU 那条路给的向量不一样宽就切错了
        if ane::integer(rt.get("dims"), &(dimensions..=dimensions)).is_none() {
            let what = ane::written(rt.get("dims"));
            return Err(format!("runtime.dims 要和模型输出的向量宽度 {dimensions} 一样（{what}）"));
        }
        if ane::integer(rt.get("hidden"), &(hidden..=hidden)).is_none() {
            return Err(format!("runtime.hidden 要和模型的宽度 {hidden} 一样（{}）", ane::written(rt.get("hidden"))));
        }
        let scale = ane::finite(rt.get("embed_scale")).map(|scale| scale as f32).filter(|scale| scale.is_finite());
        let Some(scale) = scale else {
            return Err(format!("runtime.embed_scale 要是有限的数（{}）", ane::written(rt.get("embed_scale"))));
        };
        let window = match rt.get("sliding_window") {
            None => sliding_window,
            raw => ane::integer(raw, &(0..=MAXIMUM_WINDOW)).ok_or_else(|| {
                format!("runtime.sliding_window 要是 0…{MAXIMUM_WINDOW} 之间的整数（{}）", ane::written(raw))
            })?,
        };
        let mut rope = Vec::new();
        for (key, suffix) in [("local", "l"), ("global", "g")] {
            let path = format!("runtime.rope.{key}");
            let spec = rt.get("rope").and_then(|rope| rope.get(key)).and_then(Value::as_object);
            let Some(spec) = spec else { return Err(format!("没有 {path}")) };
            let Some(theta) = ane::finite(spec.get("theta")).filter(|theta| *theta > 0.0) else {
                return Err(format!("{path}.theta 要是大于 0 的有限的数（{}）", ane::written(spec.get("theta"))));
            };
            // 前后两半用同一组频率，所以维度要是偶数
            let dim = ane::integer(spec.get("dim"), &(2..=MAXIMUM_ROPE_DIM)).filter(|dim| dim % 2 == 0);
            let Some(dim) = dim else {
                let what = ane::written(spec.get("dim"));
                return Err(format!("{path}.dim 要是 2…{MAXIMUM_ROPE_DIM} 之间的偶数（{what}）"));
            };
            rope.push((suffix, theta as f32, dim as usize));
        }
        Ok(Runtime { window: window.max(0) as usize, scale, rope })
    }
}

/// 用哪几档、各档的开销。清单有 `profiles` 时只用选中那一行 `use` 里的 embed 函数（别的长度走 GPU），开销先取那一行的
/// `ms`；没有 `profiles` 时包里的 embed 函数都用。开销再没有就用 `bench.ane_calls` 的实测，再没有用粗估。档位按长度
/// 从短到长排（短的先编）。
pub fn chosen(manifest: &Manifest) -> Result<(Vec<Bucket>, HashMap<String, f64>), String> {
    let names = manifest.wanted(ane::Kind::Embedder)?;
    let buckets: Vec<Bucket> = manifest
        .functions
        .iter()
        .filter(|f| names.contains(&f.name))
        .map(|f| Bucket { name: f.name.clone(), seq: f.seq, segments: f.segments })
        .collect();
    let row = manifest.profile.as_ref().map(|row| &row.milliseconds);
    let cost = buckets
        .iter()
        .map(|b| {
            let measured = row.and_then(|ms| ms.get(&b.name)).or_else(|| manifest.measured.get(&b.name));
            (b.name.clone(), measured.copied().unwrap_or_else(|| default_cost(b.seq)))
        })
        .collect();
    Ok((buckets, cost))
}

/// 没有实测时每次调用的粗估开销（单位大约是 token）
pub fn default_cost(seq: i64) -> f64 {
    seq as f64 + (seq * seq) as f64 / 900.0 + 32.0
}

/// 把各条文字（只看长度）分到几次调用里：返回每次调用用哪个函数、放哪几条。有一条比最长的档位还长（或者档位装不下）
/// 就返回 `None`。`buckets` 按长度从短到长。
pub fn plan(lengths: &[usize], buckets: &[Bucket], cost: &HashMap<String, f64>) -> Option<Vec<(String, Vec<usize>)>> {
    let longest = buckets.last()?.seq;
    if lengths.iter().any(|&n| n as i64 > longest) {
        return None;
    }
    let mut segments: HashMap<i64, i64> = HashMap::new();
    for b in buckets {
        let most = segments.entry(b.seq).or_insert(b.segments);
        *most = (*most).max(b.segments);
    }
    let per_token = |b: &Bucket| cost.get(&b.name).copied().unwrap_or_else(|| default_cost(b.seq)) / b.seq as f64;
    // 箱子：容量、用了多少、放了哪几条
    let mut bins: Vec<(i64, i64, Vec<usize>)> = Vec::new();
    // 长的先放；一样长的按原来的先后
    let mut order: Vec<usize> = (0..lengths.len()).collect();
    order.sort_by(|&a, &b| lengths[b].cmp(&lengths[a]).then(a.cmp(&b)));
    for i in order {
        let n = lengths[i] as i64;
        let mut best: Option<usize> = None;
        for (j, (capacity, used, items)) in bins.iter().enumerate() {
            if capacity - used < n || items.len() as i64 >= segments.get(capacity).copied().unwrap_or(0) {
                continue;
            }
            if best.is_none_or(|best| capacity - used < bins[best].0 - bins[best].1) {
                best = Some(j);
            }
        }
        let best = match best {
            Some(best) => best,
            None => {
                let fit = buckets
                    .iter()
                    .filter(|b| b.seq >= n)
                    .min_by(|a, b| per_token(a).total_cmp(&per_token(b)).then(a.seq.cmp(&b.seq)))?;
                bins.push((fit.seq, 0, Vec::new()));
                bins.len() - 1
            }
        };
        bins[best].1 += n;
        bins[best].2.push(i);
    }
    // 每个箱子缩到装得下的最小档位
    let mut calls = Vec::with_capacity(bins.len());
    for (_, used, items) in bins {
        let fit = buckets.iter().find(|b| b.seq >= used && b.segments >= items.len() as i64)?;
        calls.push((fit.name.clone(), items));
    }
    Some(calls)
}

/// 一次调用里每个位置属于第几条（补位是 −1）、在那一条里排第几。
pub fn layout(rows: &[usize], seq: usize) -> (Vec<i64>, Vec<usize>) {
    let (mut segment, mut position) = (vec![-1i64; seq], vec![0usize; seq]);
    let mut o = 0;
    for (p, &n) in rows.iter().enumerate() {
        for k in 0..n {
            segment[o + k] = p as i64;
            position[o + k] = k;
        }
        o += n;
    }
    (segment, position)
}

/// 一张位置编码表：cos、sin 各 `[维度 × 最长档位]` 按行存。`T` 是存的数：算出来是 float32，交给 Core ML 的是 fp16。
#[derive(Debug, Clone, PartialEq)]
pub struct Table<T = f32> {
    /// 输入名的后缀：`l`（local）、`g`（global）
    pub suffix: &'static str,
    pub dim: usize,
    pub cos: Vec<T>,
    pub sin: Vec<T>,
}

impl Table {
    /// 同一张表，每个数过一遍 `to`。
    pub fn map<T>(&self, to: impl Fn(f32) -> T) -> Table<T> {
        Table {
            suffix: self.suffix,
            dim: self.dim,
            cos: self.cos.iter().map(|&x| to(x)).collect(),
            sin: self.sin.iter().map(|&x| to(x)).collect(),
        }
    }
}

/// 位置 `0..longest` 的 cos、sin：角度用 float32 算，前后两半用同一组频率。
pub fn table(suffix: &'static str, theta: f32, dim: usize, longest: usize) -> Table {
    let frequencies: Vec<f32> =
        (0..dim / 2).map(|pair| (1.0 / f64::from(theta).powf(2.0 * pair as f64 / dim as f64)) as f32).collect();
    let (mut cos, mut sin) = (vec![0f32; dim * longest], vec![0f32; dim * longest]);
    for d in 0..dim {
        for p in 0..longest {
            let angle = p as f32 * frequencies[d % (dim / 2)];
            cos[d * longest + p] = angle.cos();
            sin[d * longest + p] = angle.sin();
        }
    }
    Table { suffix, dim, cos, sin }
}

/// 一个输入（除了 `x`）：名字、形状、按下标顺序的数。
#[derive(Debug, Clone, PartialEq)]
pub struct Feed<T = f32> {
    pub name: String,
    pub shape: [i32; 4],
    pub values: Vec<T>,
}

/// 一次调用除 `x` 以外的输入。`lengths` 是放进这次调用的各条的长度（按放的先后），`longest` 是位置编码表的长度。
/// `to` 把一个数变成要存的类型：适配器直接在主机上拼成 fp16，Core ML 就地读，不用再过一遍 GPU 去转。
pub fn feeds<T: Copy>(
    function: &Function,
    lengths: &[usize],
    window: usize,
    tables: &[Table<T>],
    longest: usize,
    to: impl Fn(f32) -> T,
) -> Result<Vec<Feed<T>>, String> {
    let (s, p) = (function.seq.max(0) as usize, function.segments.max(0) as usize);
    let used: usize = lengths.iter().sum();
    if lengths.len() > p || used > s || s > longest {
        return Err(format!("{} 装不下这 {} 条", function.name, lengths.len()));
    }
    let (segment, position) = layout(lengths, s);
    let wants = |name: &str| function.inputs.iter().any(|input| input == name);
    let mut starts = Vec::with_capacity(lengths.len());
    let mut o = 0;
    for &n in lengths {
        starts.push((o, o + n));
        o += n;
    }
    let (s32, p32) = (s as i32, p as i32);
    let mut out = Vec::new();
    // 同一条里的位置才互相看得见；补的位置谁也不看
    let (masked, zero) = (to(MASKED), to(0.0));
    let mut mask = vec![masked; s * s];
    for &(a, b) in &starts {
        for k in a..b {
            mask[k * s + a..k * s + b].fill(zero);
        }
    }
    out.push(Feed { name: "mask".into(), shape: [1, s32, 1, s32], values: mask });
    if wants("mask_local") {
        let mut local = vec![masked; s * s];
        for &(a, b) in &starts {
            for k in a..b {
                let (first, end) = (a.max(k.saturating_sub(window)), b.min(k + window + 1));
                local[k * s + first..k * s + end].fill(zero);
            }
        }
        out.push(Feed { name: "mask_local".into(), shape: [1, s32, 1, s32], values: local });
    }
    let mut pool = vec![zero; p * s];
    let shares: Vec<T> = lengths.iter().map(|&n| to(1.0 / n.max(1) as f32)).collect();
    for (at, &row) in segment.iter().enumerate() {
        if row >= 0 {
            pool[row as usize * s + at] = shares[row as usize];
        }
    }
    out.push(Feed { name: "pool".into(), shape: [1, p32, 1, s32], values: pool });
    for table in tables {
        for (kind, values) in [("cos", &table.cos), ("sin", &table.sin)] {
            let name = format!("{kind}_{}", table.suffix);
            if !wants(&name) {
                continue;
            }
            let mut turned = vec![zero; table.dim * s];
            for d in 0..table.dim {
                for (at, &place) in position.iter().enumerate() {
                    turned[d * s + at] = values[d * longest + place];
                }
            }
            out.push(Feed { name, shape: [1, table.dim as i32, 1, s32], values: turned });
        }
    }
    Ok(out)
}

/// 嵌入的适配器：一个打开了的包、选中的档位、模型的词表。
pub struct Adapter {
    package: Arc<Package>,
    pub buckets: Vec<Bucket>,
    cost: HashMap<String, f64>,
    runtime: Runtime,
    tables: Vec<Table<F16>>,
    longest: usize,
    /// 词表，留在工作线程上；和 GPU 那条路的模型是同一份权重
    table: Owned<Array>,
    hidden: usize,
    dimensions: usize,
    config: Config,
}

impl Adapter {
    /// 核清单里这个适配器用的数，取模型的词表。函数由调用方加载。
    pub fn new(
        package: Arc<Package>,
        worker: &Worker,
        model: &Owned<Model>,
        config: &Config,
    ) -> Result<Adapter, Refused> {
        let (hidden, dimensions) = (i64::from(config.hidden_size), i64::from(config.embedding_dim));
        let runtime = Runtime::parse(&package.manifest.runtime, hidden, dimensions, i64::from(config.window))
            .map_err(Refused::Manifest)?;
        let (buckets, cost) = chosen(&package.manifest).map_err(Refused::Manifest)?;
        let longest = buckets.last().map_or(0, |b| b.seq.max(0) as usize);
        let tables = runtime
            .rope
            .iter()
            .map(|&(suffix, theta, dim)| table(suffix, theta, dim, longest).map(F16::from_f32))
            .collect();
        let (owned, shape) = (model.clone(), [config.vocab_size, config.hidden_size]);
        let found = worker
            .spawn_task(Priority::Normal, move |cx| {
                let (table, packed) = cx.with(&owned, |model| {
                    let (mut table, mut packed) = (None, false);
                    model.parameters(&mut |name, array| {
                        if name == TABLE {
                            table = Some(array.clone());
                        } else if name.starts_with("language_model.embed_tokens.") {
                            packed = true;
                        }
                    });
                    Ok((table, packed))
                })?;
                let table = table.filter(|table| !packed && table.shape() == shape);
                Ok(Step::Done(table.map(|table| cx.own(table))))
            })
            .wait()
            .map_err(|e| Refused::Model(e.to_string()))?;
        let Some(table) = found else {
            return Err(Refused::Model("这个检查点的词表不是一张没量化的表".into()));
        };
        Ok(Adapter {
            package,
            buckets,
            cost,
            runtime,
            tables,
            longest,
            table,
            hidden: hidden as usize,
            dimensions: dimensions as usize,
            config: config.clone(),
        })
    }

    /// 这一行 GPU 那条路也收：token 都在词表里，没有图片、声音的占位。
    fn plain(&self, row: &[u32]) -> bool {
        let config = &self.config;
        !row.is_empty()
            && row.iter().all(|&token| {
                token < config.vocab_size as u32
                    && config.image_token != Some(token)
                    && !config.other_media_tokens.contains(&token)
            })
    }

    /// 每条文字（token 编号）一条向量。有一条装不下、要用的档位还没编好、或者有一行不是纯文字，返回 `None`
    /// （调用方走 GPU）。
    pub fn embed(&self, worker: &Worker, rows: &[Vec<u32>]) -> Result<Option<Vec<Vec<f32>>>, String> {
        if !rows.iter().all(|row| self.plain(row)) {
            return Ok(None);
        }
        let lengths: Vec<usize> = rows.iter().map(Vec::len).collect();
        let Some(calls) = plan(&lengths, &self.buckets, &self.cost) else { return Ok(None) };
        let mut models = Vec::with_capacity(calls.len());
        for (name, _) in &calls {
            let Some(model) = self.package.model(name) else { return Ok(None) };
            models.push(model);
        }
        let mut out: Vec<Vec<f32>> = vec![Vec::new(); rows.len()];
        for ((name, items), model) in calls.iter().zip(models) {
            let function = self.package.manifest.functions.iter().find(|f| &f.name == name);
            let function = function.ok_or_else(|| format!("包里没有 {name}"))?;
            let lengths: Vec<usize> = items.iter().map(|&i| rows[i].len()).collect();
            let feeds = feeds(function, &lengths, self.runtime.window, &self.tables, self.longest, F16::from_f32)?;
            let seq = function.seq as usize;
            let mut ids = vec![self.config.pad_token as i32; seq];
            for (at, &token) in items.iter().flat_map(|&i| rows[i].iter()).enumerate() {
                ids[at] = token as i32;
            }
            let (table, scale, hidden) = (self.table.clone(), self.runtime.scale, self.hidden as i32);
            let task = worker.spawn_task(Priority::Normal, move |cx| {
                let table: Array = (*cx.borrow(&table)?).clone();
                let dtype = table.dtype().ok_or_else(|| mlx_rt::Error::new("the table has no element type"))?;
                // 词嵌入乘系数，在权重自己的类型里乘（和 GPU 那条路一样的舍入），再排成 [1, 宽度, 1, S]
                let x = table.take(&Array::from_i32(&ids, &[ids.len() as i32])?, 0)?;
                let x = x.mul(&Array::scalar(scale)?.astype(dtype)?)?.astype(Dtype::Float32)?;
                let x = x.transpose()?.reshape(&[1, hidden, 1, ids.len() as i32])?.astype(Dtype::Float16)?;
                let mut arrays = vec![("x".to_string(), x)];
                for feed in &feeds {
                    arrays.push((feed.name.clone(), Array::from_slice(&feed.values, &feed.shape)?));
                }
                let inputs: Vec<(&str, &Array)> = arrays.iter().map(|(name, array)| (name.as_str(), array)).collect();
                let mut outputs = model.predict_now(cx, &inputs)?;
                let vectors: Vec<F16> = outputs.take("embedding")?.to_vec()?;
                Ok(Step::Done(vectors.into_iter().map(F16::to_f32).collect::<Vec<f32>>()))
            });
            let values = task.wait().map_err(|e| format!("{name}：{e}"))?;
            if values.len() < items.len() * self.dimensions {
                return Err(format!("{name} 的输出只有 {} 个数", values.len()));
            }
            for (k, &i) in items.iter().enumerate() {
                out[i] = values[k * self.dimensions..(k + 1) * self.dimensions].to_vec();
            }
        }
        Ok(Some(out))
    }

    /// 一条带声音的输入：`row` 里是 `token` 的那些位置不查词表，按先后换成 `values` 里的各行（每行一个位置，宽度是模型的
    /// 宽度，不乘系数），出一条向量。装不下、要用的档位还没加载好：返回 `None`（调用方走 GPU）。
    pub fn embed_media(
        &self,
        worker: &Worker,
        row: &[u32],
        token: u32,
        values: &[f32],
    ) -> Result<Option<Vec<f32>>, String> {
        if row.is_empty() || row.iter().any(|&id| id >= self.config.vocab_size as u32) {
            return Ok(None);
        }
        let Some(bucket) = self.buckets.iter().find(|b| b.seq >= row.len() as i64) else { return Ok(None) };
        let name = &bucket.name;
        if !self.package.is_loaded(name) {
            return Ok(None);
        }
        let function = self.package.manifest.functions.iter().find(|f| &f.name == name);
        let function = function.ok_or_else(|| format!("包里没有 {name}"))?;
        let feeds = feeds(function, &[row.len()], self.runtime.window, &self.tables, self.longest, F16::from_f32)?;
        let (seq, hidden) = (function.seq as usize, self.hidden);
        let mut ids = vec![self.config.pad_token; seq];
        ids[..row.len()].copy_from_slice(row);
        let (table, scale, looked_up) = (self.table.clone(), self.runtime.scale, ids.clone());
        // 词嵌入乘系数，在权重自己的类型里乘（和 GPU 那条路一样的舍入），拿回主机来换占位的那几行
        let task = worker.spawn_task(Priority::Normal, move |cx| {
            let table: Array = (*cx.borrow(&table)?).clone();
            let dtype = table.dtype().ok_or_else(|| mlx_rt::Error::new("the table has no element type"))?;
            let ids: Vec<i32> = looked_up.iter().map(|&id| id as i32).collect();
            let x = table.take(&Array::from_i32(&ids, &[ids.len() as i32])?, 0)?;
            let x = x.mul(&Array::scalar(scale)?.astype(dtype)?)?.astype(Dtype::Float32)?;
            Ok(Step::Done(x.to_vec_f32()?))
        });
        let mut embedded = task.wait().map_err(|e| format!("{name}：{e}"))?;
        if embedded.len() != seq * hidden {
            return Err(format!("{name}：词嵌入有 {} 个数，要 {}", embedded.len(), seq * hidden));
        }
        let mut next = 0;
        for (at, &id) in ids.iter().enumerate() {
            if id != token {
                continue;
            }
            let Some(given) = values.get(next * hidden..(next + 1) * hidden) else { break };
            embedded[at * hidden..(at + 1) * hidden].copy_from_slice(given);
            next += 1;
        }
        // 排成 [1, 宽度, 1, S]
        let mut x = vec![F16::default(); hidden * seq];
        for at in 0..seq {
            for c in 0..hidden {
                x[c * seq + at] = F16::from_f32(embedded[at * hidden + c]);
            }
        }
        let mut inputs = vec![Input { name: "x".into(), shape: vec![1, hidden as i32, 1, seq as i32], values: x }];
        inputs.extend(feeds.into_iter().map(|feed| Input {
            name: feed.name,
            shape: feed.shape.to_vec(),
            values: feed.values,
        }));
        let Some(out) = self.package.run(worker, name, inputs, "embedding")? else { return Ok(None) };
        if out.len() < self.dimensions {
            return Err(format!("{name} 的输出只有 {} 个数", out.len()));
        }
        Ok(Some(out[..self.dimensions].to_vec()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn buckets() -> Vec<Bucket> {
        [128, 256, 512, 1024, 2048].map(|seq| Bucket { name: format!("s{seq}"), seq, segments: 32 }).to_vec()
    }

    fn bucket(name: &str, seq: i64, segments: i64) -> Bucket {
        Bucket { name: name.into(), seq, segments }
    }

    fn planned(lengths: &[usize]) -> Option<Vec<(String, Vec<usize>)>> {
        plan(lengths, &buckets(), &HashMap::new())
    }

    #[test]
    fn every_text_is_placed_once_and_fits() {
        let lengths = [5, 300, 17, 120, 2048, 64, 64, 9, 700, 1];
        let calls = planned(&lengths).unwrap();
        let mut placed: Vec<usize> = calls.iter().flat_map(|(_, items)| items.iter().copied()).collect();
        placed.sort_unstable();
        assert_eq!(placed, (0..lengths.len()).collect::<Vec<_>>());
        for (name, items) in &calls {
            let buckets = buckets();
            let b = buckets.iter().find(|b| &b.name == name).unwrap();
            let used: usize = items.iter().map(|&i| lengths[i]).sum();
            assert!(used as i64 <= b.seq && items.len() as i64 <= b.segments);
            // 缩到了装得下的最小档位
            assert_eq!(Some(b.seq), buckets.iter().find(|b| b.seq >= used as i64).map(|b| b.seq));
        }
    }

    #[test]
    fn short_texts_share_one_call_longest_first() {
        let calls = planned(&[10, 12, 9, 11]).unwrap();
        assert_eq!(calls, [("s128".to_string(), vec![1, 3, 0, 2])]);
    }

    #[test]
    fn no_more_than_the_segment_limit_in_a_call() {
        let calls = planned(&[2; 70]).unwrap();
        assert!(calls.iter().all(|(_, items)| items.len() <= 32));
        assert_eq!(calls.iter().map(|(_, items)| items.len()).sum::<usize>(), 70);
    }

    #[test]
    fn too_long_or_nothing() {
        assert_eq!(planned(&[10, 2049]), None);
        assert_eq!(planned(&[]), Some(Vec::new()));
        assert_eq!(plan(&[1], &[], &HashMap::new()), None);
    }

    #[test]
    fn a_measured_cost_picks_the_cheaper_bucket_per_token() {
        // 实测 s512 每个 token 最便宜：新开的箱子用它，最后再缩
        let cost: HashMap<String, f64> =
            [("s128", 20.0), ("s256", 30.0), ("s512", 32.0), ("s1024", 200.0), ("s2048", 900.0)]
                .into_iter()
                .map(|(name, ms)| (name.to_string(), ms))
                .collect();
        let calls = plan(&[100, 100, 100, 100], &buckets(), &cost).unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].0, "s512");
    }

    #[test]
    fn odd_buckets_do_not_trap() {
        let twice = [bucket("a", 128, 4), bucket("b", 128, 32), bucket("c", 256, 32)];
        let calls = plan(&[3; 20], &twice, &HashMap::new()).unwrap();
        assert_eq!(calls.iter().map(|(_, items)| items.len()).sum::<usize>(), 20);
        // 没按长度排
        assert_eq!(plan(&[200], &[bucket("big", 256, 32), bucket("small", 128, 32)], &HashMap::new()), None);
        assert_eq!(plan(&[5], &[bucket("none", 128, 0)], &HashMap::new()), None);
        assert_eq!(plan(&[5], &[bucket("minus", -128, 32)], &HashMap::new()), None);
    }

    #[test]
    fn the_layout_numbers_each_segment_from_zero() {
        let (segment, position) = layout(&[3, 2], 8);
        assert_eq!(segment, [0, 0, 0, 1, 1, -1, -1, -1]);
        assert_eq!(position, [0, 1, 2, 0, 1, 0, 0, 0]);
    }

    fn runtime() -> Value {
        json!({"dims": 768, "hidden": 768, "embed_scale": 27.712812921102035, "sliding_window": 512,
               "rope": {"local": {"theta": 10000.0, "dim": 256}, "global": {"theta": 1000000.0, "dim": 256}}})
    }

    fn parsed(runtime: &Value) -> Result<Runtime, String> {
        Runtime::parse(runtime.as_object().unwrap(), 768, 768, 512)
    }

    #[test]
    fn runtime_numbers_must_be_in_range() {
        let good = parsed(&runtime()).unwrap();
        assert_eq!((good.window, good.rope.len()), (512, 2));
        assert_eq!((good.rope[0].0, good.rope[0].2, good.rope[1].0), ("l", 256, "g"));
        assert!((good.scale - 27.712_813).abs() < 1e-5);
        // 窗口没写用模型的
        let mut unsaid = runtime();
        unsaid.as_object_mut().unwrap().remove("sliding_window");
        assert_eq!(Runtime::parse(unsaid.as_object().unwrap(), 768, 768, 300).unwrap().window, 300);
        let bad = |path: &[&str], value: Value, said: &str| {
            let mut changed = runtime();
            let mut at = &mut changed;
            for key in &path[..path.len() - 1] {
                at = at.get_mut(*key).unwrap();
            }
            at.as_object_mut().unwrap().insert(path[path.len() - 1].to_string(), value);
            let why = parsed(&changed).unwrap_err();
            assert!(why.contains(said), "{why}");
        };
        bad(&["dims"], json!(1024), "runtime.dims");
        bad(&["dims"], json!("768"), "runtime.dims");
        bad(&["hidden"], json!(769), "runtime.hidden");
        bad(&["embed_scale"], json!("big"), "runtime.embed_scale");
        bad(&["embed_scale"], json!(true), "runtime.embed_scale");
        bad(&["sliding_window"], json!(-1), "runtime.sliding_window");
        bad(&["sliding_window"], json!(1.5), "runtime.sliding_window");
        bad(&["rope", "local", "dim"], json!(-256), "runtime.rope.local.dim");
        bad(&["rope", "local", "dim"], json!(1), "runtime.rope.local.dim");
        bad(&["rope", "global", "dim"], json!(255), "runtime.rope.global.dim");
        bad(&["rope", "global", "dim"], json!(4096), "runtime.rope.global.dim");
        bad(&["rope", "global", "theta"], json!(0), "runtime.rope.global.theta");
        bad(&["rope", "local"], json!(7), "没有 runtime.rope.local");
        assert!(Runtime::parse(&Map::new(), 768, 768, 512).is_err());
    }

    fn function(seq: i64, segments: i64, inputs: &[&str]) -> Function {
        Function {
            name: format!("embed_s{seq}"),
            op: "embed".into(),
            seq,
            segments,
            inputs: inputs.iter().map(|name| name.to_string()).collect(),
            batch: 1,
            ext: 0,
            is_default: false,
        }
    }

    fn feed<'a>(feeds: &'a [Feed], name: &str) -> &'a Feed {
        feeds.iter().find(|feed| feed.name == name).unwrap_or_else(|| panic!("no {name}"))
    }

    /// 数照原样留着（float32）的输入
    fn plain(function: &Function, lengths: &[usize], tables: &[Table]) -> Result<Vec<Feed>, String> {
        super::feeds(function, lengths, 1, tables, 8, |x| x)
    }

    #[test]
    fn each_text_sees_only_itself_and_is_averaged_over_its_own_length() {
        let tables = [table("l", 10000.0, 4, 8), table("g", 1_000_000.0, 4, 8)];
        let all = ["x", "mask", "mask_local", "pool", "cos_l", "sin_l", "cos_g", "sin_g"];
        let feeds = plain(&function(8, 3, &all), &[3, 2], &tables).unwrap();
        let names: Vec<&str> = feeds.iter().map(|feed| feed.name.as_str()).collect();
        assert_eq!(names, ["mask", "mask_local", "pool", "cos_l", "sin_l", "cos_g", "sin_g"]);
        let mask = feed(&feeds, "mask");
        assert_eq!(mask.shape, [1, 8, 1, 8]);
        let seen = |feed: &Feed, k: usize| -> Vec<usize> { (0..8).filter(|q| feed.values[k * 8 + q] == 0.0).collect() };
        assert_eq!(
            (seen(mask, 0), seen(mask, 2), seen(mask, 3), seen(mask, 4)),
            (vec![0, 1, 2], vec![0, 1, 2], vec![3, 4], vec![3, 4])
        );
        // 补的位置谁也不看，别人也不看它
        assert!(seen(mask, 5).is_empty() && seen(mask, 7).is_empty());
        assert!(mask.values.iter().all(|&x| x == 0.0 || x == -1.0e4));
        // 窗口 1：只看左右各一个，不越过自己那一条
        let local = feed(&feeds, "mask_local");
        assert_eq!(
            (seen(local, 0), seen(local, 1), seen(local, 2), seen(local, 3)),
            (vec![0, 1], vec![0, 1, 2], vec![1, 2], vec![3, 4])
        );
        let pool = feed(&feeds, "pool");
        assert_eq!(pool.shape, [1, 3, 1, 8]);
        let third = 1.0 / 3.0f32;
        assert_eq!(pool.values[..8], [third, third, third, 0.0, 0.0, 0.0, 0.0, 0.0]);
        assert_eq!(pool.values[8..16], [0.0, 0.0, 0.0, 0.5, 0.5, 0.0, 0.0, 0.0]);
        assert!(pool.values[16..].iter().all(|&x| x == 0.0));
        // 位置每条从 0 数起：第二条的头一个位置和第一条的一样；补的位置按 0 算
        let cos = feed(&feeds, "cos_l");
        assert_eq!(cos.shape, [1, 4, 1, 8]);
        for d in 0..4 {
            assert_eq!(cos.values[d * 8], cos.values[d * 8 + 3]);
            assert_eq!(cos.values[d * 8 + 1], cos.values[d * 8 + 4]);
            assert_eq!(cos.values[d * 8 + 5], 1.0);
        }
        let sin = feed(&feeds, "sin_g");
        assert_eq!((sin.values[0], sin.values[8 + 2]), (0.0, tables[1].sin[8 + 2]));
        // 包不要的输入不给
        let few = plain(&function(8, 3, &["x", "mask", "pool", "cos_g", "sin_g"]), &[8], &tables).unwrap();
        assert_eq!(few.iter().map(|feed| feed.name.as_str()).collect::<Vec<_>>(), ["mask", "pool", "cos_g", "sin_g"]);
        // 装不下的不做
        assert!(plain(&function(8, 3, &all), &[5, 4], &tables).is_err());
        assert!(plain(&function(8, 1, &all), &[2, 2], &tables).is_err());
        assert!(plain(&function(16, 3, &all), &[2], &tables).is_err());
    }

    #[test]
    fn the_halves_handed_over_are_the_same_numbers_rounded() {
        let tables = [table("l", 10000.0, 4, 8), table("g", 1_000_000.0, 4, 8)];
        let halved: Vec<Table<F16>> = tables.iter().map(|t| t.map(F16::from_f32)).collect();
        let all = ["x", "mask", "mask_local", "pool", "cos_l", "sin_l", "cos_g", "sin_g"];
        let whole = plain(&function(8, 3, &all), &[3, 2], &tables).unwrap();
        let halves = super::feeds(&function(8, 3, &all), &[3, 2], 1, &halved, 8, F16::from_f32).unwrap();
        assert_eq!(whole.len(), halves.len());
        for (a, b) in whole.iter().zip(&halves) {
            assert_eq!((&a.name, a.shape), (&b.name, b.shape));
            let rounded: Vec<f32> = a.values.iter().map(|&x| F16::from_f32(x).to_f32()).collect();
            assert_eq!(rounded, b.values.iter().map(|x| x.to_f32()).collect::<Vec<_>>());
        }
        assert_eq!(F16::from_f32(MASKED).to_f32(), -1.0e4);
    }

    #[test]
    fn the_two_halves_of_a_table_turn_at_the_same_rates() {
        let t = table("l", 10000.0, 4, 3);
        assert_eq!((t.cos.len(), t.sin.len()), (12, 12));
        for p in 0..3 {
            // 维度 0 和 2 同一个频率（1），1 和 3 同一个（1/100）
            assert_eq!(t.cos[p], (p as f32).cos());
            assert_eq!(t.cos[2 * 3 + p], t.cos[p]);
            assert_eq!(t.sin[3 + p], (p as f32 * 0.01).sin());
            assert_eq!(t.sin[3 * 3 + p], t.sin[3 + p]);
        }
    }

    #[test]
    fn the_buckets_are_the_chosen_rows_and_their_costs() {
        let functions = json!({
            "embed_s128": {"op": "embed", "seq": 128, "segments": 32, "inputs": [{"name": "x", "dtype": "fp16"}]},
            "embed_s256": {"op": "embed", "seq": 256, "segments": 16, "inputs": [{"name": "x", "dtype": "fp16"}]},
            "embed_s512": {"op": "embed", "seq": 512, "segments": 32, "inputs": [{"name": "x", "dtype": "fp16"}]}});
        let manifest = |profiles: Option<Value>| {
            let mut root = json!({"format": 1, "backend": "coreml", "runtime": {}, "functions": functions,
                                  "bench": {"ane_calls": {"embed_s128": {"ms": 4.5}}}});
            if let Some(profiles) = profiles {
                root["profiles"] = profiles;
            }
            Manifest::parse(root.to_string().as_bytes(), "Apple M6").unwrap()
        };
        let (buckets, cost) = chosen(&manifest(None)).unwrap();
        assert_eq!(
            buckets.iter().map(|b| (b.name.as_str(), b.seq, b.segments)).collect::<Vec<_>>(),
            [("embed_s128", 128, 32), ("embed_s256", 256, 16), ("embed_s512", 512, 32)]
        );
        // 实测的先用，没有的用粗估
        assert_eq!((cost["embed_s128"], cost["embed_s256"]), (4.5, default_cost(256)));
        let rows = json!({"default": {"use": ["embed_s128"]},
                          "Apple M6": {"use": ["embed_s512", "embed_s128"], "ms": {"embed_s128": 9.0}}});
        let (buckets, cost) = chosen(&manifest(Some(rows))).unwrap();
        assert_eq!(buckets.iter().map(|b| b.name.as_str()).collect::<Vec<_>>(), ["embed_s128", "embed_s512"]);
        // 选中那一行的 ms 盖过 bench 的
        assert_eq!((cost["embed_s128"], cost["embed_s512"]), (9.0, default_cost(512)));
    }
}
