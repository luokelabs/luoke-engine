//! 插件里的 ANE 包（`docs/plugins.md`）：`ane.json`（清单）加 `model.mlmodelc`（Core ML 编好的模型，里面按档位分成
//! 几个函数）。这里读清单（函数、各个数的范围、按芯片分的 `profiles`），按函数名一个一个加载，只用 CPU 和神经引擎，
//! 记下每个函数加载用了多久；`--compile-only` 那一行也在这里拼。
//!
//! 喂输入、取输出的适配器：嵌入的文字编码器在 [`crate::ane_embed`]，嵌入的声音编码器在 [`crate::ane_audio`]；打分、
//! 转写的声音编码器的还没接，那两个工作进程加载了函数也照旧在 GPU 上算。
use std::collections::{HashMap, HashSet};
use std::ops::RangeInclusive;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use mlx_rt::{coreml, Array, Priority, Step, Worker, F16};
use serde_json::{Map, Value};

use crate::lines::quote;

/// 清单里各个数的上限：比现有的包大几倍，又不至于让一次调用的输入大到分配不出来
const MAXIMUM_SEQ: i64 = 8192;
const MAXIMUM_SEGMENTS: i64 = 1024;
const MAXIMUM_BATCH: i64 = 1024;
const MAXIMUM_EXT: i64 = 8192;
/// 一次调用里 batch × seq 最多这么多个位置
const MAXIMUM_POSITIONS: i64 = 65536;
/// 这几种函数按 seq 个位置喂输入，seq 至少是 1
const SIZED_OPS: [&str; 4] = ["extend", "score", "xscore", "gen"];
/// 没对上芯片时用的那一行
pub const DEFAULT_PROFILE: &str = "default";
/// 行名最长几个字符
const MAXIMUM_PROFILE_NAME: usize = 128;
/// `--compile-timeout` 没给时等多少秒
pub const COMPILE_TIMEOUT: i64 = 1800;
/// 往外说的加载错误最长几个字符
const MAXIMUM_ERROR: usize = 300;
/// 嵌入的声音编码器的函数要的输入，按这个先后
pub const AUDIO_TOWER_INPUTS: [&str; 5] = ["feat", "valid0", "valid1", "valid2", "mask"];

/// 清单里的一个函数。
#[derive(Debug, Clone, PartialEq)]
pub struct Function {
    pub name: String,
    pub op: String,
    pub seq: i64,
    pub segments: i64,
    pub inputs: Vec<String>,
    /// 一次调用里并排算几行（没写就是 1）
    pub batch: i64,
    /// 前文增量那一段留多少个位置（只有 xscore 有）
    pub ext: i64,
    /// 包里只有这一个函数、没有按名字分（清单里 `"default": true`）：加载时不给函数名
    pub is_default: bool,
}

/// 清单 `profiles` 里的一行：这类芯片上加载（编）哪几个函数、各函数一次调用的用时。
#[derive(Debug, Clone, PartialEq)]
pub struct Profile {
    pub name: String,
    /// 要加载的函数，按清单里写的先后
    pub uses: Vec<String>,
    /// 这类芯片上量的每次调用用时（毫秒）；没量的函数不在里面
    pub milliseconds: HashMap<String, f64>,
}

/// 读进来的 `ane.json`。
#[derive(Debug, Clone, PartialEq)]
pub struct Manifest {
    /// 适配器要的参数（原样留着，适配器自己核）
    pub runtime: Map<String, Value>,
    /// 按 seq、名字排
    pub functions: Vec<Function>,
    /// 清单里实测的每次调用用时（毫秒），没有就是空的
    pub measured: HashMap<String, f64>,
    /// 清单里的 `profiles`，按行名；没写是空的
    pub profiles: HashMap<String, Profile>,
    /// 按芯片选中的那一行；清单没写 `profiles` 是 `None`（各函数照旧都用）
    pub profile: Option<Profile>,
}

/// 哪个适配器来用这个包：它决定加载哪几个函数。
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Kind {
    /// 打分：包里的每个函数
    Scorer,
    /// 嵌入：选中的那一行里 op 是 embed 的
    Embedder,
    /// 转写的声音编码器：那一个 op 是 encode 的
    AudioEncoder,
    /// 嵌入的声音编码器：op 是 audio 的各档
    AudioTower,
}

/// 清单不对时往外说的话（`ready`、`ping` 里的 `ane`）。
pub fn manifest_failure(message: &str) -> String {
    format!("ANE 包的清单不对：{message}")
}

/// 清单里的一个整数：范围里的整数才收。字符串、小数、布尔值、放不进去的数都不收，不截断。
pub(crate) fn integer(raw: Option<&Value>, range: &RangeInclusive<i64>) -> Option<i64> {
    let number = raw?.as_number()?;
    let value =
        number.as_i64().or_else(|| number.as_f64().filter(|x| x.fract() == 0.0 && x.abs() < 9e15).map(|x| x as i64))?;
    range.contains(&value).then_some(value)
}

/// 清单里的一个有限的数（布尔值不算）。
pub(crate) fn finite(raw: Option<&Value>) -> Option<f64> {
    raw?.as_number()?.as_f64().filter(|x| x.is_finite())
}

/// `runtime` 里的一个整数：要在范围里，不然是往外说的原因。
pub(crate) fn required(table: &Map<String, Value>, key: &str, range: RangeInclusive<i64>) -> Result<i64, String> {
    integer(table.get(key), &range).ok_or_else(|| {
        let (low, high, what) = (range.start(), range.end(), written(table.get(key)));
        format!("runtime.{key} 要是 {low}…{high} 之间的整数（{what}）")
    })
}

/// 报错里说清单上写的是什么
pub(crate) fn written(raw: Option<&Value>) -> String {
    match raw {
        None => "没写".into(),
        Some(Value::String(text)) => format!("写的是 {}", head(text)),
        Some(other) => format!("写的是 {}", head(&other.to_string())),
    }
}

fn head(text: &str) -> String {
    text.chars().take(40).collect()
}

impl Manifest {
    /// 读 `ane.json`。`chip` 是拿来对 `profiles` 行名的芯片名（Metal 的设备名，`Apple M3 Ultra` 这样的写法）。
    /// 不对时返回原因（不带「ANE 包的清单不对」那一截）。
    pub fn parse(data: &[u8], chip: &str) -> Result<Manifest, String> {
        let root: Value = serde_json::from_slice(data).map_err(|_| "读不了 ane.json")?;
        let root = root.as_object().ok_or("读不了 ane.json")?;
        if integer(root.get("format"), &(1..=1)).is_none() {
            return Err("format 要是 1".into());
        }
        if root.get("backend").and_then(Value::as_str) != Some("coreml") {
            return Err("backend 要是 coreml".into());
        }
        let runtime = root.get("runtime").and_then(Value::as_object).cloned().unwrap_or_default();
        // 不是「名字 → 表」的写法：当成一个函数都没有
        let listed =
            root.get("functions").and_then(Value::as_object).filter(|table| table.values().all(Value::is_object));
        let mut functions = Vec::new();
        for (name, value) in listed.into_iter().flatten() {
            functions.push(function(name, value)?);
        }
        // embed 的档位按 seq 认，不能有两个一样长的
        functions.sort_by(|a, b| a.name.cmp(&b.name));
        let mut by_seq: HashMap<i64, &str> = HashMap::new();
        for f in functions.iter().filter(|f| f.op == "embed") {
            if let Some(other) = by_seq.insert(f.seq, &f.name) {
                return Err(format!("{other} 和 {} 的 seq 都是 {}，embed 函数的 seq 不能重复", f.name, f.seq));
            }
        }
        if functions.iter().any(|f| f.is_default) && functions.len() != 1 {
            return Err("default 的函数只能是包里唯一的一个".into());
        }
        functions.sort_by(|a, b| (a.seq, &a.name).cmp(&(b.seq, &b.name)));
        let mut measured = HashMap::new();
        if let Some(calls) = root.get("bench").and_then(|bench| bench.get("ane_calls")).and_then(Value::as_object) {
            if calls.values().all(Value::is_object) {
                for (name, value) in calls {
                    if let Some(ms) =
                        value.get("ms").and_then(Value::as_number).and_then(|n| n.as_f64()).filter(|ms| *ms > 0.0)
                    {
                        measured.insert(name.clone(), ms);
                    }
                }
            }
        }
        let names: HashSet<&str> = functions.iter().map(|f| f.name.as_str()).collect();
        let profiles = profiles(root.get("profiles"), &names)?;
        let profile = profiles.get(chip).or_else(|| profiles.get(DEFAULT_PROFILE)).cloned();
        Ok(Manifest { runtime, functions, measured, profiles, profile })
    }

    /// 适配器要加载的函数的名字，按包里的顺序（seq、名字）。清单里可以有适配器用不上的函数（别的 op），它们不加载，
    /// `ane_functions.total` 不算它们，也不等它们。
    pub fn wanted(&self, kind: Kind) -> Result<Vec<String>, String> {
        let names = |chosen: Vec<&Function>| chosen.into_iter().map(|f| f.name.clone()).collect::<Vec<_>>();
        match kind {
            Kind::Scorer => Ok(names(self.functions.iter().collect())),
            Kind::Embedder => {
                let uses = self.profile.as_ref().map(|row| &row.uses);
                let chosen: Vec<&Function> = self
                    .functions
                    .iter()
                    .filter(|f| f.op == "embed" && uses.is_none_or(|uses| uses.contains(&f.name)))
                    .collect();
                match (&self.profile, chosen.is_empty()) {
                    (_, false) => Ok(names(chosen)),
                    (Some(row), true) => Err(format!("profiles.{}.use 里没有 embed 函数", row.name)),
                    (None, true) => Err("包里没有 embed 函数".into()),
                }
            }
            Kind::AudioEncoder => {
                let found: Vec<&Function> = self.functions.iter().filter(|f| f.op == "encode").collect();
                let [only] = found.as_slice() else { return Err("要正好一个 op 是 encode 的函数".into()) };
                if only.inputs != ["mel", "mask"] {
                    return Err(format!("{} 的输入要是 mel、mask", only.name));
                }
                Ok(names(found))
            }
            Kind::AudioTower => {
                // 按 seq 排好了的：一样长的挨着
                let found: Vec<&Function> = self.functions.iter().filter(|f| f.op == "audio").collect();
                if found.is_empty() {
                    return Err("包里没有 audio 函数".into());
                }
                for f in &found {
                    if f.seq < 4 || f.seq % 4 != 0 || f.inputs != AUDIO_TOWER_INPUTS {
                        let inputs = AUDIO_TOWER_INPUTS.join("、");
                        return Err(format!("{}：seq 要是 4 的倍数，输入要是 {inputs}", f.name));
                    }
                }
                if found.windows(2).any(|pair| pair[0].seq == pair[1].seq) {
                    return Err("audio 函数的 seq 不能重复".into());
                }
                Ok(names(found))
            }
        }
    }
}

/// 读清单里的一个函数。
fn function(name: &str, value: &Value) -> Result<Function, String> {
    let inputs: Vec<&Value> = match value.get("inputs").and_then(Value::as_array) {
        Some(inputs) if inputs.iter().all(Value::is_object) => inputs.iter().collect(),
        _ => Vec::new(),
    };
    if let Some(other) = inputs.iter().find(|input| input.get("dtype").and_then(Value::as_str) != Some("fp16")) {
        let input = other.get("name").and_then(Value::as_str).unwrap_or("?");
        return Err(format!("{name} 的输入 {input} 不是 fp16"));
    }
    // 没写用默认值；写了的、默认的都要是范围里的整数
    let int = |key: &str, default: i64, range: RangeInclusive<i64>| -> Result<i64, String> {
        let (low, high) = (*range.start(), *range.end());
        match value.get(key) {
            None if range.contains(&default) => Ok(default),
            None => Err(format!("{name} 没写 {key}（要在 {low}…{high} 之间）")),
            raw => integer(raw, &range)
                .ok_or_else(|| format!("{name} 的 {key} 要是 {low}…{high} 之间的整数（{}）", written(raw))),
        }
    };
    let op = value.get("op").and_then(Value::as_str).unwrap_or("");
    let sized = SIZED_OPS.contains(&op);
    let seq = int("seq", 0, i64::from(op == "embed" || sized)..=MAXIMUM_SEQ)?;
    let segments = int("segments", 0, i64::from(op == "embed")..=MAXIMUM_SEGMENTS)?;
    let batch = int("batch", 1, 1..=MAXIMUM_BATCH)?;
    let ext = int("ext", 0, i64::from(op == "xscore")..=MAXIMUM_EXT)?;
    let is_default = match value.get("default") {
        None => false,
        Some(Value::Bool(flag)) => *flag,
        Some(_) => return Err(format!("{name} 的 default 要是 true 或 false")),
    };
    if batch * seq > MAXIMUM_POSITIONS {
        return Err(format!("{name} 的 batch × seq 是 {}，超过 {MAXIMUM_POSITIONS}", batch * seq));
    }
    Ok(Function {
        name: name.to_string(),
        op: op.to_string(),
        seq,
        segments,
        inputs: inputs.iter().filter_map(|input| input.get("name").and_then(Value::as_str)).map(String::from).collect(),
        batch,
        ext,
        is_default,
    })
}

/// 读 `profiles`：没写是空的；写了就要每行都对，还要有 `default`，不然整个包不用（同 functions 里的数）。
/// 每行：`use` 是不重复的函数名、至少一个、都是包里有的；`ms` 可以不写，写了的键是包里的函数、值是大于 0 的有限的数；
/// `measured` 和别的键只给人看，不读。
fn profiles(raw: Option<&Value>, functions: &HashSet<&str>) -> Result<HashMap<String, Profile>, String> {
    let Some(raw) = raw else { return Ok(HashMap::new()) };
    let table = raw.as_object().ok_or_else(|| format!("profiles 要是一张表（{}）", written(Some(raw))))?;
    if !table.contains_key(DEFAULT_PROFILE) {
        return Err(format!("profiles 里要有 {DEFAULT_PROFILE} 这一行（对不上芯片时用）"));
    }
    let mut out = HashMap::new();
    for (name, value) in table {
        let path = format!("profiles.{}", head(name));
        if name.is_empty() || name.chars().count() > MAXIMUM_PROFILE_NAME {
            return Err(format!("{path} 的行名要是 1…{MAXIMUM_PROFILE_NAME} 个字符"));
        }
        let row = value.as_object().ok_or_else(|| format!("{path} 要是一张表（{}）", written(Some(value))))?;
        let uses = match row.get("use").and_then(Value::as_array) {
            Some(uses) if !uses.is_empty() => uses,
            _ => return Err(format!("{path}.use 要是至少有一个函数名的列表（{}）", written(row.get("use")))),
        };
        let mut names: Vec<String> = Vec::new();
        for item in uses {
            let Some(function) = item.as_str().filter(|function| functions.contains(function)) else {
                return Err(format!("{path}.use 里有包里没有的函数（{}）", written(Some(item))));
            };
            if names.iter().any(|have| have == function) {
                return Err(format!("{path}.use 里的 {function} 写了两次"));
            }
            names.push(function.to_string());
        }
        let mut milliseconds = HashMap::new();
        if let Some(given) = row.get("ms") {
            let given =
                given.as_object().ok_or_else(|| format!("{path}.ms 要是一张表（{}）", written(row.get("ms"))))?;
            for (function, value) in given {
                if !functions.contains(function.as_str()) {
                    return Err(format!("{path}.ms 里的 {} 不是包里的函数", head(function)));
                }
                let Some(ms) = finite(Some(value)).filter(|ms| *ms > 0.0) else {
                    let what = written(Some(value));
                    return Err(format!("{path}.ms.{} 要是大于 0 的有限的数（{what}）", head(function)));
                };
                milliseconds.insert(function.clone(), ms);
            }
        }
        out.insert(name.clone(), Profile { name: name.clone(), uses: names, milliseconds });
    }
    Ok(out)
}

/// 这台机器的芯片名：Metal 的设备名（`Apple M3 Ultra` 这样的写法），取不到是空串（只能用 `default`）。
pub fn device_chip() -> String {
    mlx_rt::metal::device_info().map(|info| info.name).unwrap_or_default()
}

/// 加载好的一个函数。留着它，函数就一直在；适配器从这里调（测试的替身背后没有模型）。
pub struct Loaded(Option<coreml::Model>);

#[cfg(test)]
impl Loaded {
    /// 测试的替身：当成加载好了，背后没有模型
    pub fn stand_in() -> Loaded {
        Loaded(None)
    }
}

/// 怎么加载一个函数：`model.mlmodelc` 的路径、函数名（`None` 是不按名字分的那一个）。测试里换成替身。
pub type Loader = Arc<dyn Fn(&Path, Option<&str>) -> Result<Loaded, String> + Send + Sync>;

/// 真的加载：Core ML，只用 CPU 和神经引擎，不占 GPU。头一次系统要为神经引擎编译（几秒到几分钟，系统按路径存着）。
pub fn core_ml() -> Loader {
    Arc::new(|model, function| {
        let units = coreml::ComputeUnits::CpuAndNeuralEngine;
        let loaded = match function {
            Some(name) => coreml::Model::load_function(model, name, units),
            None => coreml::Model::load(model, units),
        };
        loaded.map(|model| Loaded(Some(model))).map_err(|e| e.to_string())
    })
}

/// 一次调用的一个输入：名字、形状、按下标顺序的数（fp16，Core ML 就地读）。
pub struct Input {
    pub name: String,
    pub shape: Vec<i32>,
    pub values: Vec<F16>,
}

impl Input {
    /// `values` 舍到 fp16。
    pub fn new(name: &str, shape: &[i32], values: impl IntoIterator<Item = f32>) -> Input {
        Input { name: name.into(), shape: shape.to_vec(), values: values.into_iter().map(F16::from_f32).collect() }
    }
}

#[cfg(test)]
/// 测试里顶替一个函数：拿到输入，给出要取的那个输出（或者出错）。
pub type StandIn = Arc<dyn Fn(&[Input]) -> Result<Vec<f32>, String> + Send + Sync>;

/// 加载（编译）的记录：正在加载的那个和开始的时间、各个加载完的用时、没加载成的错误。
#[derive(Default)]
struct Progress {
    loaded: HashMap<String, Loaded>,
    loading: Option<(String, Instant)>,
    seconds: HashMap<String, f64>,
    errors: HashMap<String, String>,
    /// 头一个加载错误
    first_error: Option<String>,
}

/// 一个核过的 ANE 包和它各个函数加载到哪儿了。
pub struct Package {
    pub manifest: Manifest,
    model: PathBuf,
    /// 适配器要加载的函数，按包里的顺序
    wanted: Vec<String>,
    loader: Loader,
    progress: Mutex<Progress>,
    /// 一次只加载一个
    one_at_a_time: Mutex<()>,
    #[cfg(test)]
    stand_ins: Mutex<HashMap<String, StandIn>>,
}

fn seconds(x: f64) -> String {
    format!("{x:.1}")
}

impl Package {
    /// 读 `directory` 里的 `ane.json`，定下 `kind` 的适配器要加载哪几个函数。不对时返回往外说的原因。
    pub fn open(directory: &Path, chip: &str, kind: Kind, loader: Loader) -> Result<Package, String> {
        let data = std::fs::read(directory.join("ane.json")).map_err(|_| manifest_failure("读不了 ane.json"))?;
        let manifest = Manifest::parse(&data, chip).map_err(|why| manifest_failure(&why))?;
        let wanted = manifest.wanted(kind).map_err(|why| manifest_failure(&why))?;
        Ok(Package {
            manifest,
            model: directory.join("model.mlmodelc"),
            wanted,
            loader,
            progress: Mutex::default(),
            one_at_a_time: Mutex::default(),
            #[cfg(test)]
            stand_ins: Mutex::default(),
        })
    }

    fn progress(&self) -> MutexGuard<'_, Progress> {
        self.progress.lock().unwrap_or_else(|e| e.into_inner())
    }

    #[cfg(test)]
    /// 适配器要加载的函数，按包里的顺序
    pub fn wanted(&self) -> &[String] {
        &self.wanted
    }

    /// 按芯片选中的那一行的名字；清单没写 `profiles` 是 `None`
    pub fn profile(&self) -> Option<&str> {
        self.manifest.profile.as_ref().map(|row| row.name.as_str())
    }

    /// 加载一个函数。加载过的不再加载；没加载成的记下错误和用时。
    pub fn load(&self, name: &str) -> Result<(), String> {
        let _one = self.one_at_a_time.lock().unwrap_or_else(|e| e.into_inner());
        if self.progress().loaded.contains_key(name) {
            return Ok(());
        }
        let unnamed = self.manifest.functions.iter().any(|f| f.name == name && f.is_default);
        // 记下在编哪个、从什么时候起：系统编译卡住时 ping 里看得出是哪个函数、多久了
        let since = Instant::now();
        self.progress().loading = Some((name.to_string(), since));
        let outcome = (self.loader)(&self.model, (!unnamed).then_some(name));
        let mut progress = self.progress();
        progress.loading = None;
        progress.seconds.insert(name.to_string(), since.elapsed().as_secs_f64());
        match outcome {
            Ok(loaded) => {
                progress.errors.remove(name);
                progress.loaded.insert(name.to_string(), loaded);
                Ok(())
            }
            Err(why) => {
                // 这句话会进答复和日志：副本在哪个目录不往外说
                let why = why.replace(&self.model.display().to_string(), "model.mlmodelc");
                let failure: String = format!("ANE 用不了：加载 {name}：{why}").chars().take(MAXIMUM_ERROR).collect();
                progress.errors.insert(name.to_string(), failure.clone());
                progress.first_error.get_or_insert_with(|| failure.clone());
                Err(failure)
            }
        }
    }

    /// 加载好了的函数（另一个把手，背后是同一个加载好的模型）；还没加载好、没加载成的是 `None`。
    pub fn model(&self, name: &str) -> Option<coreml::Model> {
        self.progress().loaded.get(name).and_then(|loaded| loaded.0.clone())
    }

    /// 这个函数加载好了没有。
    pub fn is_loaded(&self, name: &str) -> bool {
        self.progress().loaded.contains_key(name)
    }

    #[cfg(test)]
    /// 测试里顶替 `name`：当成加载好了，调它时走 `stand_in`。
    pub fn stand_in(&self, name: &str, stand_in: StandIn) {
        self.progress().loaded.entry(name.to_string()).or_insert(Loaded(None));
        self.stand_ins.lock().unwrap().insert(name.to_string(), stand_in);
    }

    /// 调一次 `name`（在工作线程上）：喂 `inputs`，取 `output`（fp16，按下标的顺序）。函数还没加载好是 `None`。
    pub fn run(
        &self,
        worker: &Worker,
        name: &str,
        inputs: Vec<Input>,
        output: &str,
    ) -> Result<Option<Vec<f32>>, String> {
        #[cfg(test)]
        if let Some(stand_in) = self.stand_ins.lock().unwrap().get(name).cloned() {
            return stand_in(&inputs).map(Some).map_err(|e| format!("{name}：{e}"));
        }
        let Some(model) = self.model(name) else { return Ok(None) };
        let output = output.to_string();
        let task = worker.spawn_task(Priority::Normal, move |cx| {
            let mut arrays = Vec::with_capacity(inputs.len());
            for input in &inputs {
                arrays.push(Array::from_slice(&input.values, &input.shape)?);
            }
            let given: Vec<(&str, &Array)> =
                inputs.iter().zip(&arrays).map(|(input, array)| (input.name.as_str(), array)).collect();
            let mut outputs = model.predict_now(cx, &given)?;
            let values: Vec<F16> = outputs.take(&output)?.to_vec()?;
            Ok(Step::Done(values.into_iter().map(F16::to_f32).collect::<Vec<f32>>()))
        });
        task.wait().map(Some).map_err(|e| format!("{name}：{e}"))
    }

    /// 适配器要的函数一个一个加载，一个加载不成接着加载下一个。
    pub fn load_wanted(&self) {
        for name in &self.wanted {
            if let Err(why) = self.load(name) {
                eprintln!("luoke-engine: {why}");
            }
        }
    }

    /// 在后台加载（`load_wanted`）。线程起不来就当成每个函数都没加载成。
    pub fn load_in_background(self: &Arc<Self>) {
        self.load_in_background_after(None);
    }

    /// 在后台加载，给了 `first` 就等它的函数都加载过再开始：一个进程里神经引擎的编译、加载排同一个队，后来的包（嵌入的
    /// 声音编码器）要现编时不挡着先来的（文字）。`first` 要是已经在加载的。
    pub fn load_in_background_after(self: &Arc<Self>, first: Option<Arc<Package>>) {
        let package = self.clone();
        let spawned = std::thread::Builder::new().name("ane-load".into()).spawn(move || {
            while first.as_ref().is_some_and(|first| !first.settled()) {
                std::thread::sleep(Duration::from_millis(50));
            }
            package.load_wanted()
        });
        if let Err(e) = spawned {
            let mut progress = self.progress();
            for name in &self.wanted {
                progress.errors.insert(name.clone(), format!("ANE 用不了：加载 {name}：{e}"));
            }
            progress.first_error.get_or_insert_with(|| format!("ANE 用不了：{e}"));
        }
    }

    /// 适配器要的各个函数都加载过了（成或不成）。
    pub fn settled(&self) -> bool {
        let progress = self.progress();
        self.wanted.iter().all(|name| progress.loaded.contains_key(name) || progress.errors.contains_key(name))
    }

    /// 适配器要的各个函数都加载好了，至少有一个。
    pub fn all_loaded(&self) -> bool {
        let progress = self.progress();
        !self.wanted.is_empty() && self.wanted.iter().all(|name| progress.loaded.contains_key(name))
    }

    /// 正在加载的函数；没有在加载的是 `None`
    pub fn loading(&self) -> Option<String> {
        self.progress().loading.as_ref().map(|(name, _)| name.clone())
    }

    /// 加载的结果：都没出错是 `ok`，出过错是 `load_failed: <头一个错>`。
    pub fn outcome(&self) -> String {
        self.progress().first_error.as_ref().map_or("ok".into(), |first| format!("load_failed: {first}"))
    }

    /// 给 `ping` 和 `--compile-only` 那一行用：`{"loaded": 9, "total": 10, "loading": "extend_t128", "loading_secs": 3100.2,
    /// "failed": {"名字": "错误"}, "load_secs": {"head_b8": 12.6, …}}`。loading、failed 只在有的时候写；load_secs 是加载完
    /// （成或不成）的各个函数的用时。
    pub fn functions_json(&self) -> String {
        let progress = self.progress();
        let mut parts =
            vec![format!("\"loaded\": {}", progress.loaded.len()), format!("\"total\": {}", self.wanted.len())];
        if let Some((name, since)) = &progress.loading {
            parts.push(format!("\"loading\": {}", quote(name)));
            parts.push(format!("\"loading_secs\": {}", seconds(since.elapsed().as_secs_f64())));
        }
        let listed = |table: &dyn Fn(&str) -> Option<String>| -> String {
            let entries: Vec<String> = self
                .manifest
                .functions
                .iter()
                .filter_map(|f| Some(format!("{}: {}", quote(&f.name), table(&f.name)?)))
                .collect();
            format!("{{{}}}", entries.join(", "))
        };
        if !progress.errors.is_empty() {
            parts.push(format!("\"failed\": {}", listed(&|name| progress.errors.get(name).map(|why| quote(why)))));
        }
        parts.push(format!("\"load_secs\": {}", listed(&|name| progress.seconds.get(name).map(|x| seconds(*x)))));
        format!("{{{}}}", parts.join(", "))
    }
}

/// `--compile-only` 那一行里的一个插件：它的包（没用上是 `None`）和没用上的原因。
pub struct Part<'a> {
    pub package: Option<&'a Package>,
    pub reason: &'a str,
}

/// `--compile-only`：插件的各函数在后台一个一个加载（一个编不过接着编下一个），这里等它们都加载过，最多等到
/// `since + timeout`。返回退出码和要打的那一行：
/// `{"compiled": true, "ane": "ok", "ane_functions": {…同 ping…}, "secs": 445.6}`。都编好了退出码 0；没用上神经引擎、
/// 有函数编不过（`ane` 是 `load_failed: …`）、到时间还没编完，退出码 1。到时间时 `ane` 是 `timeout`，`loading` 是正在
/// 编的那个函数。`audio` 是嵌入另给的声音编码器的插件那一段，两个插件都编好才算编好。
/// 调用的地方打完这一行就结束进程，不等还在编的函数：等它编完也存不进缓存，下次照样重编。
pub fn compiled(text: &Part<'_>, audio: Option<&Part<'_>>, since: Instant, timeout: Duration) -> (u8, String) {
    let packages: Vec<&Package> = [Some(text), audio].into_iter().flatten().filter_map(|part| part.package).collect();
    while packages.iter().any(|package| !package.settled()) && since.elapsed() < timeout {
        std::thread::sleep(Duration::from_millis(100));
    }
    let mut stuck: Option<Option<String>> = None;
    let mut part = |p: &Part<'_>| -> (bool, String, String) {
        let Some(package) = p.package else {
            return (false, p.reason.to_string(), "{\"loaded\": 0, \"total\": 0}".into());
        };
        if !package.settled() {
            stuck.get_or_insert_with(|| package.loading());
            return (false, "timeout".into(), package.functions_json());
        }
        (package.all_loaded(), package.outcome(), package.functions_json())
    };
    let first = part(text);
    let sound = audio.map(&mut part);
    let ok = first.0 && sound.as_ref().is_none_or(|sound| sound.0);
    let mut line = format!("{{\"compiled\": {ok}, \"ane\": {}", quote(&first.1));
    if let Some(name) = &stuck {
        line += &format!(", \"loading\": {}", name.as_deref().map_or("null".into(), quote));
    }
    line += &format!(", \"ane_functions\": {}", first.2);
    if let Some(sound) = &sound {
        line += &format!(", \"ane_audio\": {}, \"ane_audio_functions\": {}", quote(&sound.1), sound.2);
    }
    line += &format!(", \"secs\": {}}}", seconds(since.elapsed().as_secs_f64()));
    (if ok { 0 } else { 1 }, line)
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use serde_json::json;
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::sync::mpsc::{channel, Sender};

    /// 一个只有 `ane.json` 的包目录（没有 model.mlmodelc，真去加载每个函数都不成），用完删掉。
    pub struct Directory(pub PathBuf);

    impl Drop for Directory {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    impl Directory {
        pub fn new(manifest: &Value) -> Directory {
            static NEXT: AtomicU32 = AtomicU32::new(0);
            let n = NEXT.fetch_add(1, Ordering::SeqCst);
            let dir = std::env::temp_dir().join(format!("luoke-rt-ane-{}-{n}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join("ane.json"), serde_json::to_vec(manifest).unwrap()).unwrap();
            Directory(dir)
        }
    }

    fn x() -> Value {
        json!([{"name": "x", "dtype": "fp16"}])
    }

    fn embed(seq: i64) -> Value {
        json!({"op": "embed", "seq": seq, "segments": 32, "inputs": x()})
    }

    fn extend(seq: i64) -> Value {
        json!({"op": "extend", "seq": seq, "inputs": x()})
    }

    fn embed_functions() -> Value {
        json!({"embed_s128": embed(128), "embed_s256": embed(256), "embed_s512": embed(512), "embed_s1024": embed(1024),
            "embed_s2048": embed(2048)})
    }

    fn rows() -> Value {
        json!({
            "Apple M3 Ultra": {"use": ["embed_s256", "embed_s128", "embed_s512"], "ms": {"embed_s128": 4.8, "embed_s256": 9.5},
                "measured": "2026-12-03, macOS 26.4.1"},
            "Apple M6": {"use": ["embed_s128", "embed_s256", "embed_s512", "embed_s1024"]},
            "default": {"use": ["embed_s128", "embed_s256"]},
        })
    }

    fn manifest(functions: Value, profiles: Option<Value>) -> Value {
        let mut manifest = json!({"format": 1, "backend": "coreml", "runtime": {}, "functions": functions});
        if let Some(profiles) = profiles {
            manifest["profiles"] = profiles;
        }
        manifest
    }

    fn parse(manifest: &Value, chip: &str) -> Result<Manifest, String> {
        Manifest::parse(&serde_json::to_vec(manifest).unwrap(), chip)
    }

    fn with_rows(chip: &str) -> Manifest {
        parse(&manifest(embed_functions(), Some(rows())), chip).unwrap()
    }

    /// 替身：名字在 `fail` 里的加载不成，别的都成。
    fn stand_in(fail: &[&str]) -> Loader {
        let fail: Vec<String> = fail.iter().map(|name| name.to_string()).collect();
        Arc::new(move |_, function| match function {
            Some(name) if fail.iter().any(|bad| bad == name) => Err(format!("{name} 编不过")),
            _ => Ok(Loaded(None)),
        })
    }

    /// 替身：每次加载都停住，直到往返回的那一头发一个结果（发送端丢了就算不成）。
    fn stalled() -> (Loader, Sender<bool>) {
        let (release, wait) = channel::<bool>();
        let wait = Mutex::new(wait);
        let loader: Loader = Arc::new(move |_, _| match wait.lock().unwrap().recv() {
            Ok(true) => Ok(Loaded(None)),
            _ => Err("放开了".into()),
        });
        (loader, release)
    }

    fn package(names: &[&str], loader: Loader) -> (Directory, Arc<Package>) {
        let functions: Map<String, Value> = names.iter().map(|name| (name.to_string(), extend(8))).collect();
        let directory = Directory::new(&manifest(Value::Object(functions), None));
        let package = Arc::new(Package::open(&directory.0, "", Kind::Scorer, loader).unwrap());
        (directory, package)
    }

    fn loaded(names: &[&str], fail: &[&str]) -> (Directory, Arc<Package>) {
        let (directory, package) = package(names, stand_in(fail));
        package.load_wanted();
        (directory, package)
    }

    /// 打的那一行：`compiled` 和退出码对得上。
    fn line(text: &Part<'_>, audio: Option<&Part<'_>>, timeout: Duration) -> (u8, Value) {
        let (code, line) = compiled(text, audio, Instant::now(), timeout);
        let line: Value = serde_json::from_str(&line).unwrap_or_else(|e| panic!("{line}: {e}"));
        assert_eq!(line["compiled"].as_bool(), Some(code == 0), "{line}");
        assert!(line["secs"].is_number(), "{line}");
        (code, line)
    }

    fn keys(value: &Value) -> Vec<&str> {
        let mut keys: Vec<&str> =
            value.as_object().map(|table| table.keys().map(String::as_str).collect()).unwrap_or_default();
        keys.sort();
        keys
    }

    const SOON: Duration = Duration::from_secs(5);

    // 清单里的数

    #[test]
    fn numbers_of_a_function_must_be_whole_and_in_range() {
        let with = |function: Value| parse(&manifest(json!({"f": function}), None), "");
        let good = with(json!({"op": "xscore", "batch": 8, "seq": 4.0, "ext": 16, "inputs": x()})).unwrap();
        let f = &good.functions[0];
        assert_eq!((f.batch, f.seq, f.ext, f.segments, f.is_default), (8, 4, 16, 0, false));
        assert_eq!(f.inputs, ["x"]);
        // 没写的用默认值；别的 op 可以不写 seq
        let head = with(json!({"op": "head", "inputs": [{"name": "h", "dtype": "fp16"}]})).unwrap();
        assert_eq!((head.functions[0].seq, head.functions[0].batch), (0, 1));
        for (function, expected) in [
            (json!({"op": "extend", "inputs": x()}), "没写 seq"),
            (json!({"op": "extend", "seq": 0, "inputs": x()}), "f 的 seq"),
            (json!({"op": "extend", "seq": "8", "inputs": x()}), "f 的 seq"),
            (json!({"op": "extend", "seq": 8.5, "inputs": x()}), "f 的 seq"),
            (json!({"op": "extend", "seq": true, "inputs": x()}), "f 的 seq"),
            (json!({"op": "extend", "seq": 8193, "inputs": x()}), "f 的 seq"),
            (json!({"op": "embed", "seq": 128, "inputs": x()}), "没写 segments"),
            (json!({"op": "xscore", "seq": 4, "inputs": x()}), "没写 ext"),
            (json!({"op": "extend", "seq": 8, "batch": 0, "inputs": x()}), "f 的 batch"),
            (json!({"op": "extend", "seq": 8192, "batch": 9, "inputs": x()}), "batch × seq"),
            (json!({"op": "extend", "seq": 8, "default": 1, "inputs": x()}), "default 要是 true 或 false"),
            (json!({"op": "extend", "seq": 8, "inputs": [{"name": "x", "dtype": "fp32"}]}), "输入 x 不是 fp16"),
        ] {
            let message = with(function.clone()).expect_err(&function.to_string());
            assert!(message.contains(expected), "{function}：{message}");
        }
        // 文件本身
        assert_eq!(Manifest::parse(b"[1]", ""), Err("读不了 ane.json".into()));
        assert_eq!(parse(&json!({"format": 2, "backend": "coreml"}), ""), Err("format 要是 1".into()));
        assert_eq!(parse(&json!({"format": 1, "backend": "mlx"}), ""), Err("backend 要是 coreml".into()));
        assert!(parse(&json!({"format": 1, "backend": "coreml"}), "").unwrap().functions.is_empty());
        // embed 的档位按 seq 认；default 的函数只能是唯一的一个
        let twice = manifest(json!({"a": embed(128), "b": embed(128)}), None);
        assert!(parse(&twice, "").unwrap_err().contains("a 和 b 的 seq 都是 128"));
        let alone = json!({"op": "extend", "seq": 8, "default": true, "inputs": x()});
        assert!(parse(&manifest(json!({"only": alone.clone()}), None), "").unwrap().functions[0].is_default);
        assert!(parse(&manifest(json!({"only": alone, "other": extend(8)}), None), "").unwrap_err().contains("唯一"));
        // 按 seq、名字排
        let order = parse(&manifest(json!({"b16": extend(16), "z8": extend(8), "a8": extend(8)}), None), "").unwrap();
        assert_eq!(order.functions.iter().map(|f| f.name.as_str()).collect::<Vec<_>>(), ["a8", "z8", "b16"]);
    }

    // 没有 profiles 的旧清单

    #[test]
    fn an_old_manifest_uses_every_embed_function() {
        let mut old = manifest(embed_functions(), None);
        old["bench"] = json!({"ane_calls": {"embed_s128": {"ms": 5}, "embed_s2048": {"ms": 150}}});
        let old = parse(&old, "Apple M3 Ultra").unwrap();
        assert!(old.profile.is_none() && old.profiles.is_empty());
        let all = ["embed_s128", "embed_s256", "embed_s512", "embed_s1024", "embed_s2048"];
        assert_eq!(old.wanted(Kind::Embedder).unwrap(), all);
        assert_eq!((old.measured.get("embed_s128"), old.measured.get("embed_s2048")), (Some(&5.0), Some(&150.0)));
        assert_eq!(old.measured.get("embed_s256"), None);
    }

    // 选哪一行

    #[test]
    fn the_row_named_after_the_chip_is_chosen() {
        let chosen = with_rows("Apple M3 Ultra");
        let row = chosen.profile.as_ref().unwrap();
        assert_eq!(row.name, "Apple M3 Ultra");
        assert_eq!(row.uses, ["embed_s256", "embed_s128", "embed_s512"]);
        assert_eq!(row.milliseconds, HashMap::from([("embed_s128".to_string(), 4.8), ("embed_s256".to_string(), 9.5)]));
        assert_eq!(chosen.profiles.len(), 3);
    }

    #[test]
    fn an_unknown_chip_gets_the_default_row() {
        for chip in ["Apple M2", "apple m3 ultra", "Apple M3 Ultra ", ""] {
            assert_eq!(with_rows(chip).profile.unwrap().name, DEFAULT_PROFILE, "{chip}");
        }
    }

    /// 不给芯片名就用这台机器的：对上就用那一行，不然用 `default`（虚拟机、新芯片、取不到名字都落到这里）。
    #[test]
    fn this_machines_chip_is_metals_device_name() {
        let chip = device_chip();
        let expected = if rows().get(&chip).is_some() { chip.as_str() } else { DEFAULT_PROFILE };
        assert_eq!(with_rows(&chip).profile.unwrap().name, expected, "{chip}");
    }

    // 嵌入只用选中的档位

    #[test]
    fn only_the_chosen_buckets_are_used_shortest_first() {
        assert_eq!(
            with_rows("Apple M3 Ultra").wanted(Kind::Embedder).unwrap(),
            ["embed_s128", "embed_s256", "embed_s512"]
        );
        assert_eq!(with_rows("Apple M2").wanted(Kind::Embedder).unwrap(), ["embed_s128", "embed_s256"]);
        assert_eq!(with_rows("Apple M6").wanted(Kind::Embedder).unwrap().len(), 4);
    }

    /// 选中的那一行里没有 embed 函数（比如只有打分的函数）：嵌入不用这个包。
    #[test]
    fn a_row_without_embed_functions_is_refused_by_the_embedder() {
        let mut functions = embed_functions();
        functions["head_b8"] = json!({"op": "head", "inputs": x()});
        let only_head =
            parse(&manifest(functions.clone(), Some(json!({"default": {"use": ["head_b8"]}}))), "Apple M1").unwrap();
        assert!(only_head.wanted(Kind::Embedder).unwrap_err().contains("profiles.default.use"));
        let none = parse(&manifest(json!({"head_b8": functions["head_b8"]}), None), "").unwrap();
        assert!(none.wanted(Kind::Embedder).unwrap_err().contains("没有 embed 函数"));
        // 打分的适配器加载包里的每个函数，不看 profiles
        assert_eq!(only_head.wanted(Kind::Scorer).unwrap().len(), 6);
    }

    /// 转写只加载那一个 encode 函数。
    #[test]
    fn the_audio_encoder_wants_its_one_encode_function() {
        let encode = json!({"op": "encode", "seq": 104, "inputs": [{"name": "mel", "dtype": "fp16"}, {"name": "mask", "dtype": "fp16"}]});
        let head = json!({"op": "head", "inputs": [{"name": "h", "dtype": "fp16"}]});
        let good = parse(&manifest(json!({"encode": encode.clone(), "head_b1": head.clone()}), None), "").unwrap();
        assert_eq!(good.wanted(Kind::AudioEncoder).unwrap(), ["encode"]);
        let none = parse(&manifest(json!({"head_b1": head}), None), "").unwrap();
        assert!(none.wanted(Kind::AudioEncoder).unwrap_err().contains("正好一个"));
        let two = parse(&manifest(json!({"a": encode.clone(), "b": encode}), None), "").unwrap();
        assert!(two.wanted(Kind::AudioEncoder).unwrap_err().contains("正好一个"));
        let other = json!({"op": "encode", "seq": 104, "inputs": x()});
        let wrong = parse(&manifest(json!({"encode": other}), None), "").unwrap();
        assert!(wrong.wanted(Kind::AudioEncoder).unwrap_err().contains("mel、mask"));
    }

    // 写错的 profiles，整个包不用

    #[test]
    fn bad_profiles_are_refused() {
        let good = r#"{"use": ["embed_s128"]}"#;
        let long = "M".repeat(MAXIMUM_PROFILE_NAME + 1);
        let cases: Vec<(String, &str)> = vec![
            (r#"["embed_s128"]"#.into(), "profiles 要是一张表"),
            (format!(r#"{{"Apple M1": {good}}}"#), "default"),
            (r#"{"default": "embed_s128"}"#.into(), "profiles.default 要是一张表"),
            (r#"{"default": {}}"#.into(), "profiles.default.use"),
            (r#"{"default": {"use": []}}"#.into(), "profiles.default.use"),
            (r#"{"default": {"use": "embed_s128"}}"#.into(), "profiles.default.use"),
            (r#"{"default": {"use": ["embed_s64"]}}"#.into(), "embed_s64"),
            (r#"{"default": {"use": [128]}}"#.into(), "profiles.default.use"),
            (r#"{"default": {"use": ["embed_s128", "embed_s128"]}}"#.into(), "两次"),
            (format!(r#"{{"default": {good}, "": {good}}}"#), "行名"),
            (format!(r#"{{"default": {good}, "{long}": {good}}}"#), "行名"),
            (r#"{"default": {"use": ["embed_s128"], "ms": [1, 2]}}"#.into(), "profiles.default.ms"),
            (r#"{"default": {"use": ["embed_s128"], "ms": {"embed_s64": 3}}}"#.into(), "embed_s64"),
            (
                r#"{"default": {"use": ["embed_s128"], "ms": {"embed_s128": 0}}}"#.into(),
                "profiles.default.ms.embed_s128",
            ),
            (
                r#"{"default": {"use": ["embed_s128"], "ms": {"embed_s128": -1}}}"#.into(),
                "profiles.default.ms.embed_s128",
            ),
            (
                r#"{"default": {"use": ["embed_s128"], "ms": {"embed_s128": "4.8"}}}"#.into(),
                "profiles.default.ms.embed_s128",
            ),
            (
                r#"{"default": {"use": ["embed_s128"], "ms": {"embed_s128": true}}}"#.into(),
                "profiles.default.ms.embed_s128",
            ),
            (
                r#"{"default": {"use": ["embed_s128"], "ms": {"embed_s128": null}}}"#.into(),
                "profiles.default.ms.embed_s128",
            ),
        ];
        let failure = |profiles: &str| {
            parse(&manifest(embed_functions(), Some(serde_json::from_str(profiles).unwrap())), "Apple M3 Ultra").err()
        };
        for (profiles, expected) in &cases {
            let message = failure(profiles).unwrap_or_else(|| panic!("{profiles} 读进来了"));
            assert!(message.contains(expected), "{profiles}：{message}");
        }
        // 只给人看的键、没写 ms 都不碍事
        let notes = r#"{"default": {"use": ["embed_s128"], "measured": "2026-12-03", "gpu_ms": {"embed_s128": 3}}}"#;
        assert_eq!(failure(notes), None);
        let two = format!(
            r#"{{"default": {good}, "Apple M6": {{"use": ["embed_s128"], "ms": {{"embed_s128": 3.5, "embed_s2048": 90}}}}}}"#
        );
        assert_eq!(failure(&two), None);
    }

    // 加载

    /// 一个一个加载，记下用时；一个加载不成接着加载下一个，错误和用时都留着。
    #[test]
    fn functions_load_one_by_one_and_failures_are_kept() {
        let (_directory, package) = package(&["a", "b", "c"], stand_in(&["b"]));
        assert!(!package.settled() && !package.all_loaded());
        assert_eq!(package.functions_json(), r#"{"loaded": 0, "total": 3, "load_secs": {}}"#);
        package.load_wanted();
        assert!(package.settled() && !package.all_loaded());
        assert_eq!(package.loading(), None);
        let progress: Value = serde_json::from_str(&package.functions_json()).unwrap();
        assert_eq!((progress["loaded"].as_i64(), progress["total"].as_i64()), (Some(2), Some(3)));
        assert_eq!(keys(&progress["failed"]), ["b"]);
        assert_eq!(progress["failed"]["b"].as_str(), Some("ANE 用不了：加载 b：b 编不过"));
        assert_eq!(keys(&progress["load_secs"]), ["a", "b", "c"]);
        assert_eq!(package.outcome(), "load_failed: ANE 用不了：加载 b：b 编不过");
        // 加载好的不再加载；没加载成的再试一次还是那个错
        assert_eq!(package.load("a"), Ok(()));
        assert!(package.load("b").is_err());
        let (_directory, good) = loaded(&["a", "b"], &[]);
        assert!(good.settled() && good.all_loaded());
        assert_eq!(good.outcome(), "ok");
        assert_eq!(keys(&serde_json::from_str(&good.functions_json()).unwrap()), ["load_secs", "loaded", "total"]);
    }

    /// 清单里 `"default": true` 的函数加载时不给名字；别的按名字。
    #[test]
    fn the_default_function_is_loaded_without_a_name() {
        type Asked = Vec<(PathBuf, Option<String>)>;
        let asked: Arc<Mutex<Asked>> = Arc::default();
        let seen = asked.clone();
        let loader: Loader = Arc::new(move |model, function| {
            seen.lock().unwrap().push((model.to_path_buf(), function.map(String::from)));
            Ok(Loaded(None))
        });
        let alone = json!({"op": "extend", "seq": 8, "default": true, "inputs": x()});
        let directory = Directory::new(&manifest(json!({"only": alone}), None));
        Package::open(&directory.0, "", Kind::Scorer, loader.clone()).unwrap().load_wanted();
        let named = Directory::new(&manifest(json!({"extend_t8": extend(8)}), None));
        Package::open(&named.0, "", Kind::Scorer, loader).unwrap().load_wanted();
        let asked = asked.lock().unwrap();
        assert_eq!(asked[0], (directory.0.join("model.mlmodelc"), None));
        assert_eq!(asked[1], (named.0.join("model.mlmodelc"), Some("extend_t8".into())));
    }

    /// 读不了、不认的清单：往外说的原因带「ANE 包的清单不对」。
    #[test]
    fn a_package_whose_manifest_is_wrong_is_not_opened() {
        let missing = std::env::temp_dir().join(format!("luoke-rt-ane-missing-{}", std::process::id()));
        let reason = |outcome: Result<Package, String>| outcome.err().unwrap_or_default();
        assert_eq!(
            reason(Package::open(&missing, "", Kind::Scorer, stand_in(&[]))),
            "ANE 包的清单不对：读不了 ane.json"
        );
        let directory = Directory::new(&json!({"format": 1}));
        assert_eq!(
            reason(Package::open(&directory.0, "", Kind::Scorer, stand_in(&[]))),
            "ANE 包的清单不对：backend 要是 coreml"
        );
        let directory = Directory::new(&manifest(json!({"head_b8": {"op": "head", "inputs": x()}}), None));
        assert!(reason(Package::open(&directory.0, "", Kind::Embedder, stand_in(&[]))).contains("没有 embed 函数"));
        assert!(Package::open(&directory.0, "", Kind::Scorer, stand_in(&[])).is_ok());
    }

    /// 真的加载（Core ML）：没有 model.mlmodelc 的包每个函数都加载不成，各自的错误和用时都在。
    #[test]
    fn core_ml_fails_on_a_package_without_a_model() {
        let (_directory, package) = package(&["extend_t8", "xscore_e16_b8_t4"], core_ml());
        package.load_wanted();
        assert!(package.settled() && !package.all_loaded());
        assert!(package.outcome().starts_with("load_failed: ANE 用不了：加载 extend_t8："), "{}", package.outcome());
        let progress: Value = serde_json::from_str(&package.functions_json()).unwrap();
        assert_eq!(progress["loaded"].as_i64(), Some(0));
        assert_eq!(keys(&progress["failed"]), ["extend_t8", "xscore_e16_b8_t4"]);
        assert_eq!(keys(&progress["load_secs"]), ["extend_t8", "xscore_e16_b8_t4"]);
        // 副本在哪个目录不往外说
        let temporary = std::env::temp_dir().display().to_string();
        assert!(!package.functions_json().contains(temporary.trim_end_matches('/')), "{}", package.functions_json());
    }

    /// 真的加载一个有两个函数的模型：`LUOKE_RT_ANE_TEST_MODEL` 是一个编好的 `.mlmodelc`，里面有函数 scale 和 shift
    /// （mlx-rt 的 tools/make_coreml_model.py 出的 functions.mlpackage 用 `xcrun coremlcompiler compile` 编出来的）。
    /// 没设就不测。
    #[test]
    fn core_ml_loads_each_function_of_a_real_model_by_name() {
        let Some(model) = std::env::var_os("LUOKE_RT_ANE_TEST_MODEL").map(PathBuf::from) else {
            eprintln!("没测：没设 LUOKE_RT_ANE_TEST_MODEL");
            return;
        };
        assert!(model.is_dir(), "{} 不在", model.display());
        let functions = json!({"scale": extend(8), "shift": extend(8), "absent": extend(16)});
        let directory = Directory::new(&manifest(functions, None));
        std::os::unix::fs::symlink(&model, directory.0.join("model.mlmodelc")).unwrap();
        let package = Package::open(&directory.0, "", Kind::Scorer, core_ml()).unwrap();
        package.load_wanted();
        let progress: Value = serde_json::from_str(&package.functions_json()).unwrap();
        println!("{progress}");
        assert_eq!((progress["loaded"].as_i64(), progress["total"].as_i64()), (Some(2), Some(3)), "{progress}");
        assert_eq!(keys(&progress["failed"]), ["absent"], "{progress}");
        assert_eq!(keys(&progress["load_secs"]), ["absent", "scale", "shift"]);
    }

    // `--compile-only` 那一行怎么判

    /// 包里每个函数都加载好、给了的每个插件都这样，才算编好（退出码 0）；别的都是 1。
    #[test]
    fn compiled_only_when_every_function_of_every_plugin_is_loaded() {
        fn part(package: &Arc<Package>) -> Part<'_> {
            Part { package: Some(package.as_ref()), reason: "" }
        }
        // 没用上神经引擎：原因照写
        let (code, out) = line(&Part { package: None, reason: "no_package" }, None, SOON);
        assert_eq!((code, out["ane"].as_str()), (1, Some("no_package")));
        assert_eq!(out["ane_functions"], json!({"loaded": 0, "total": 0}));
        // 包里一个函数都没有
        let (_directory, empty) = loaded(&[], &[]);
        assert_eq!(line(&part(&empty), None, SOON).0, 1);
        // 都加载好了
        let (_directory, text) = loaded(&["a", "b"], &[]);
        let (code, out) = line(&part(&text), None, SOON);
        assert_eq!((code, out["ane"].as_str()), (0, Some("ok")));
        assert!(out.get("loading").is_none() && out.get("ane_audio").is_none());
        assert_eq!(out["ane_functions"]["total"].as_i64(), Some(2));
        // 一个加载好、一个加载不成
        let (_directory, half) = loaded(&["a", "b"], &["b"]);
        let (code, out) = line(&part(&half), None, SOON);
        assert_eq!(code, 1);
        assert_eq!(out["ane"].as_str(), Some("load_failed: ANE 用不了：加载 b：b 编不过"));
        assert_eq!(keys(&out["ane_functions"]["failed"]), ["b"]);
        // 两个插件
        let (_directory, sound) = loaded(&["s1", "s2"], &[]);
        let (code, out) = line(&part(&text), Some(&part(&sound)), SOON);
        assert_eq!((code, out["ane_audio"].as_str()), (0, Some("ok")));
        assert_eq!(out["ane_audio_functions"]["total"].as_i64(), Some(2));
        // 声音的有一个加载不成
        let (_directory, bad_sound) = loaded(&["s1", "s2"], &["s2"]);
        let (code, out) = line(&part(&text), Some(&part(&bad_sound)), SOON);
        assert_eq!(code, 1);
        assert_eq!(keys(&out["ane_audio_functions"]["failed"]), ["s2"]);
        // 声音的没用上
        let unused = Part { package: None, reason: "needs_text_plugin_and_media" };
        let (code, out) = line(&part(&text), Some(&unused), SOON);
        assert_eq!((code, out["ane_audio"].as_str()), (1, Some("needs_text_plugin_and_media")));
        // 文字的没编好，声音的编好了
        assert_eq!(line(&part(&half), Some(&part(&sound)), SOON).0, 1);
    }

    /// 包里还有适配器用不上的函数（别的 op）：只等适配器加载的那几个，它们都好了就算编好，`total` 也只数它们。
    #[test]
    fn functions_the_adapter_does_not_load_are_not_waited_for() {
        let head = json!({"op": "head", "inputs": [{"name": "h", "dtype": "fp16"}]});
        let encode = json!({"op": "encode", "seq": 104, "inputs": [{"name": "mel", "dtype": "fp16"}, {"name": "mask", "dtype": "fp16"}]});
        let directory = Directory::new(&manifest(json!({"encode": encode, "head_b1": head.clone()}), None));
        // 用不上的那个要是加载了就不成
        let encoder = Package::open(&directory.0, "", Kind::AudioEncoder, stand_in(&["head_b1"])).unwrap();
        assert_eq!(encoder.wanted(), ["encode"]);
        encoder.load_wanted();
        let (code, out) = line(&Part { package: Some(&encoder), reason: "" }, None, SOON);
        assert_eq!(code, 0, "{out}");
        assert_eq!(out["ane_functions"]["total"].as_i64(), Some(1));
        assert_eq!(keys(&out["ane_functions"]["load_secs"]), ["encode"]);

        let mut functions = embed_functions();
        functions["head_b1"] = head;
        let directory = Directory::new(&manifest(functions, Some(rows())));
        let embedder =
            Package::open(&directory.0, "Apple M2", Kind::Embedder, stand_in(&["embed_s512", "head_b1"])).unwrap();
        assert_eq!(
            (embedder.wanted(), embedder.profile()),
            (["embed_s128".to_string(), "embed_s256".to_string()].as_slice(), Some("default"))
        );
        embedder.load_wanted();
        let (code, out) = line(&Part { package: Some(&embedder), reason: "" }, None, SOON);
        assert_eq!((code, out["ane_functions"]["total"].as_i64()), (0, Some(2)), "{out}");

        // 打分的适配器：包里每个函数都等
        let (_directory, all) = package(&["a", "b"], stand_in(&[]));
        all.load("a").unwrap();
        assert!(!all.settled());
    }

    /// 系统编译卡住：到时间打一行 timeout、带正在编的函数，退出码 1，不一直等。
    #[test]
    fn compile_only_gives_up_at_the_timeout() {
        let (loader, release) = stalled();
        let (_directory, stuck) = package(&["extend_t8", "xscore_e16_b8_t4"], loader);
        stuck.load_in_background();
        let began = Instant::now();
        let (code, out) = line(&Part { package: Some(&stuck), reason: "" }, None, Duration::from_secs(1));
        let waited = began.elapsed();
        assert!(waited >= Duration::from_secs(1) && waited < Duration::from_secs(10), "{waited:?}");
        assert_eq!((code, out["ane"].as_str(), out["loading"].as_str()), (1, Some("timeout"), Some("extend_t8")));
        assert_eq!(out["ane_functions"]["loading"].as_str(), Some("extend_t8"));
        assert_eq!(out["ane_functions"]["loaded"].as_i64(), Some(0));
        assert!(out["ane_functions"]["loading_secs"].is_number());
        // 那一行打出来时那个函数还在编：没等它
        assert_eq!(stuck.loading().as_deref(), Some("extend_t8"));
        // 放开以后后台的加载都返回
        drop(release);
        let deadline = Instant::now() + Duration::from_secs(30);
        while !stuck.settled() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(stuck.settled(), "放开以后加载没返回");
        let progress: Value = serde_json::from_str(&stuck.functions_json()).unwrap();
        assert_eq!(keys(&progress["failed"]), ["extend_t8", "xscore_e16_b8_t4"]);
    }

    /// 排在后面的包（嵌入的声音编码器）等前一个包的函数都加载过才开始加载。
    #[test]
    fn a_package_loads_after_the_one_before_it() {
        let (loader, release) = stalled();
        let (_directory, text) = package(&["embed_s128", "embed_s256"], loader);
        text.load_in_background();
        let (_directory, sound) = package(&["audio_f128", "audio_f512"], stand_in(&["audio_f512"]));
        sound.load_in_background_after(Some(text.clone()));
        let deadline = Instant::now() + Duration::from_secs(10);
        while text.loading().is_none() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(20));
        }
        assert_eq!(text.loading().as_deref(), Some("embed_s128"), "文字的函数该卡在加载里");
        std::thread::sleep(Duration::from_millis(500));
        assert_eq!(sound.functions_json(), r#"{"loaded": 0, "total": 2, "load_secs": {}}"#, "文字的还没加载完");
        // 文字的一个成、一个不成：都加载过了，声音的才开始
        release.send(true).unwrap();
        drop(release);
        let deadline = Instant::now() + Duration::from_secs(30);
        while !sound.settled() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(text.settled() && sound.settled(), "放开以后加载没返回");
        assert_eq!(sound.outcome(), "load_failed: ANE 用不了：加载 audio_f512：audio_f512 编不过");
        // 前面没有包的：直接加载
        let (_directory, alone) = package(&["a"], stand_in(&[]));
        alone.load_in_background_after(None);
        let deadline = Instant::now() + Duration::from_secs(30);
        while !alone.all_loaded() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(alone.all_loaded());
    }

    /// 文字的编好了、到时间时声音的函数正编到一半：那一行里文字的是 ok，声音的是 timeout。
    #[test]
    fn compile_only_reports_an_audio_function_still_compiling() {
        let (_directory, text) = loaded(&["embed_s128", "embed_s256"], &[]);
        let (loader, release) = stalled();
        let (_directory, sound) = package(&["audio_f100", "audio_f200"], loader);
        sound.load_in_background();
        let began = Instant::now();
        let text_part = Part { package: Some(&text), reason: "" };
        let (code, out) = line(&text_part, Some(&Part { package: Some(&sound), reason: "" }), Duration::from_secs(1));
        assert!(began.elapsed() < Duration::from_secs(10));
        assert_eq!((code, out["ane"].as_str(), out["ane_audio"].as_str()), (1, Some("ok"), Some("timeout")));
        assert_eq!(out["loading"].as_str(), Some("audio_f100"));
        assert_eq!(keys(&out["ane_functions"]), ["load_secs", "loaded", "total"], "文字的不在编");
        assert_eq!(out["ane_audio_functions"]["loading"].as_str(), Some("audio_f100"));
        release.send(true).unwrap();
        release.send(true).unwrap();
        let deadline = Instant::now() + Duration::from_secs(30);
        while !sound.all_loaded() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(sound.all_loaded(), "放开以后加载没返回");
    }
}
