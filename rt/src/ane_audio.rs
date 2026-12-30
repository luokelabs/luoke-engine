//! EmbeddingGemma 2 的声音编码器在神经引擎上算（插件的适配器 `embeddinggemma2_audio`，`docs/plugins.md`）；出来的表示交给
//! 文字的那个插件（[`crate::ane_embed`]）接着算成向量。
//!
//! 包里按帧数分档，每档一个 `op` 是 `audio` 的函数（`seq` 是这一档的帧数，4 的倍数；出来 `seq ÷ 4` 个位置）。输入的名字
//! 和形状是适配器和包之间的约定（`adapter_api` 1），都是 fp16：
//!
//! - `feat` `[1, 1, 帧数, mel 的维数]`：特征，不够的补 0；
//! - `valid0` `[1, 1, 帧数, 1]`、`valid1` `[1, 1, 帧数 ÷ 2, 1]`、`valid2` `[1, 1, 1, 帧数 ÷ 4]`：各级哪些位置是真的（1 或 0）；
//! - `mask` `[1, T, 1, T]`，T = 帧数 ÷ 4：第 k 行第 q 列，q − k 在 0…past−1 之间、k 是真的位置才看得见；
//! - 输出 `features` `[1, 文字模型的宽度, 1, T]`：只有真的那几个位置算数。
use std::sync::Arc;

use mlx_rt::Worker;
use mlx_rt_models::embedding_gemma2::features::Features;
use serde_json::{Map, Value};

use crate::ane::{self, Input, Package};

/// 遮住的位置加这个数：fp16 放得下，softmax 以后是 0
const MASKED: f32 = -1.0e4;

/// 模型这一头的数：清单里的要和它们对上。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Model {
    /// 声音特征的 mel 维数
    pub mels: i64,
    /// 文字模型的宽度（声音编码器最后投影出来的）
    pub width: i64,
    /// 一个位置看自己和前面几个（`attention_context_left − 1`）
    pub past: i64,
    /// 看后面几个（`attention_context_right`）：不是 0 的模型这个包做不了
    pub future: i64,
}

/// 清单 `runtime` 里这个适配器用的数。读的时候查范围：它们进数组大小、区间和下标，不对的不能放进来。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Runtime {
    pub mels: usize,
    pub width: usize,
    pub past: usize,
}

impl Runtime {
    pub fn parse(rt: &Map<String, Value>, model: &Model) -> Result<Runtime, String> {
        let mels = ane::required(rt, "mels", 1..=1024)?;
        let width = ane::required(rt, "width", 1..=65536)?;
        let past = ane::required(rt, "past", 1..=1024)?;
        if mels != model.mels || width != model.width || past != model.past || model.future != 0 {
            return Err("runtime 里的数和这个模型的声音编码器对不上".into());
        }
        Ok(Runtime { mels: mels as usize, width: width as usize, past: past as usize })
    }
}

/// 一条声音补到一档以后的各个输入。
#[derive(Debug, Clone, PartialEq)]
pub struct Prepared {
    /// `[帧数 × mel 的维数]`，一行一帧
    pub feat: Vec<f32>,
    pub valid0: Vec<bool>,
    pub valid1: Vec<bool>,
    pub valid2: Vec<bool>,
    /// `mask` 里看得见的位置（行 × T + 列）
    pub visible: Vec<usize>,
    /// 真的位置数
    pub count: usize,
}

/// 特征 `[帧数 × mel 的维数]`、各帧是不是真的 → 补到 `frames` 帧的各个输入。
pub fn prepare(values: &[f32], valid: &[bool], mels: usize, frames: usize, past: usize) -> Prepared {
    let n = valid.len().min(frames);
    let mut feat = vec![0f32; frames * mels];
    let kept = (n * mels).min(values.len());
    feat[..kept].copy_from_slice(&values[..kept]);
    let mut valid0 = vec![false; frames];
    valid0[..n].copy_from_slice(&valid[..n]);
    // 每过一层卷积，隔一个取一个
    let valid1: Vec<bool> = (0..frames / 2).map(|i| valid0[i * 2]).collect();
    let valid2: Vec<bool> = (0..frames / 4).map(|i| valid1[i * 2]).collect();
    let size = frames / 4;
    let mut visible = Vec::new();
    for k in (0..size).filter(|&k| valid2[k]) {
        visible.extend((k..size.min(k + past)).map(|q| k * size + q));
    }
    let count = valid2.iter().filter(|&&real| real).count();
    Prepared { feat, valid0, valid1, valid2, visible, count }
}

/// 声音编码器的适配器：一个打开了的包和它的各档。
pub struct Tower {
    package: Arc<Package>,
    /// 各档的函数名和帧数，从小到大
    pub buckets: Vec<(String, usize)>,
    runtime: Runtime,
}

impl Tower {
    /// 核清单里这个适配器用的数。不对时返回原因（不带「ANE 包的清单不对」那一截）。函数由调用方加载。
    pub fn new(package: Arc<Package>, model: &Model) -> Result<Tower, String> {
        let names = package.manifest.wanted(ane::Kind::AudioTower)?;
        let runtime = Runtime::parse(&package.manifest.runtime, model)?;
        let buckets = package
            .manifest
            .functions
            .iter()
            .filter(|f| names.contains(&f.name))
            .map(|f| (f.name.clone(), f.seq.max(0) as usize))
            .collect();
        Ok(Tower { package, buckets, runtime })
    }

    /// 文字模型的宽度
    #[cfg(test)]
    pub fn width(&self) -> usize {
        self.runtime.width
    }

    /// 一条声音的特征 → 声音的表示 `[位置数 × 宽度]`（一行一个位置）和位置数。比最长的档位还长、要用的档位还没加载好：
    /// 返回 `None`（调用方走 GPU）。
    pub fn encode(&self, worker: &Worker, sound: &Features) -> Result<Option<(Vec<f32>, usize)>, String> {
        let Runtime { mels, width, past } = self.runtime;
        if sound.mel_bins != mels || sound.values.len() != sound.frames * mels {
            return Err(format!("特征是 {} 帧 × {} 维，包要 {mels} 维", sound.frames, sound.mel_bins));
        }
        let Some((name, frames)) = self.buckets.iter().find(|(_, frames)| *frames >= sound.frames) else {
            return Ok(None);
        };
        if !self.package.is_loaded(name) {
            return Ok(None);
        }
        let (frames, size) = (*frames, *frames / 4);
        let p = prepare(&sound.values, &vec![true; sound.frames], mels, frames, past);
        let ones = |flags: &[bool]| -> Vec<f32> { flags.iter().map(|&real| f32::from(u8::from(real))).collect() };
        let mut mask = vec![MASKED; size * size];
        for &at in &p.visible {
            mask[at] = 0.0;
        }
        let (f, t, m) = (frames as i32, size as i32, mels as i32);
        let inputs = vec![
            Input::new("feat", &[1, 1, f, m], p.feat),
            Input::new("valid0", &[1, 1, f, 1], ones(&p.valid0)),
            Input::new("valid1", &[1, 1, f / 2, 1], ones(&p.valid1)),
            Input::new("valid2", &[1, 1, 1, t], ones(&p.valid2)),
            Input::new("mask", &[1, t, 1, t], mask),
        ];
        let Some(out) = self.package.run(worker, name, inputs, "features")? else { return Ok(None) };
        if out.len() != width * size {
            return Err(format!("{name} 的输出大小不对"));
        }
        // [宽度, 位置] 转成一行一个位置
        let mut rows = vec![0f32; p.count * width];
        for s in 0..p.count {
            for w in 0..width {
                rows[s * width + w] = out[w * size + s];
            }
        }
        Ok(Some((rows, p.count)))
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use crate::ane::tests::Directory;
    use crate::ane::{Kind, Loaded};
    use serde_json::json;

    const MODEL: Model = Model { mels: 128, width: 512, past: 12, future: 0 };

    fn inputs(names: &[&str]) -> Value {
        Value::Array(names.iter().map(|name| json!({"name": name, "dtype": "fp16"})).collect())
    }

    /// 两档（128、512 帧）的清单，`runtime`、`functions` 可以换。
    pub fn manifest(runtime: Value, functions: Option<Value>) -> Value {
        let mut rt = json!({"mels": 128, "width": 512, "past": 12});
        for (key, value) in runtime.as_object().unwrap() {
            rt[key] = value.clone();
        }
        let all = inputs(&ane::AUDIO_TOWER_INPUTS);
        let functions = functions.unwrap_or_else(|| {
            json!({"audio_f128": {"op": "audio", "seq": 128, "inputs": all}, "audio_f512": {"op": "audio", "seq": 512, "inputs": all}})
        });
        json!({"format": 1, "backend": "coreml", "runtime": rt, "functions": functions})
    }

    fn tower(manifest: &Value, model: &Model) -> Result<Tower, String> {
        let directory = Directory::new(manifest);
        let loader: ane::Loader = Arc::new(|_, _| Ok(Loaded::stand_in()));
        let package = Package::open(&directory.0, "", Kind::AudioTower, loader)?;
        Tower::new(Arc::new(package), model)
    }

    /// 清单怎么认：各档按帧数从小到大；数和模型对不上的、函数不对的都不用。
    #[test]
    fn the_manifest_must_match_the_model() {
        let good = tower(&manifest(json!({}), None), &MODEL).ok().unwrap();
        assert_eq!(good.buckets, [("audio_f128".to_string(), 128), ("audio_f512".to_string(), 512)]);
        assert_eq!(good.width(), 512);
        let refused = |manifest: Value, model: Model, said: &str| {
            let why = tower(&manifest, &model).err().unwrap_or_else(|| panic!("{said}：读进来了"));
            assert!(why.contains(said), "{why}");
        };
        let mismatch = "runtime 里的数和这个模型的声音编码器对不上";
        refused(manifest(json!({"past": 8}), None), MODEL, mismatch);
        refused(manifest(json!({"mels": 80}), None), MODEL, mismatch);
        refused(manifest(json!({}), None), Model { width: 768, ..MODEL }, mismatch);
        // 模型要看后面的位置
        refused(manifest(json!({}), None), Model { future: 2, ..MODEL }, mismatch);
        refused(manifest(json!({"past": 0}), None), MODEL, "runtime.past 要是 1…1024 之间的整数（写的是 0）");
        refused(manifest(json!({"mels": "128"}), None), MODEL, "runtime.mels");
        refused(manifest(json!({"width": 70000}), None), MODEL, "runtime.width");
        let all = inputs(&ane::AUDIO_TOWER_INPUTS);
        let one = |function: Value| manifest(json!({}), Some(json!({"a": function})));
        refused(one(json!({"op": "audio", "seq": 130, "inputs": all})), MODEL, "seq 要是 4 的倍数");
        refused(one(json!({"op": "audio", "seq": 128, "inputs": inputs(&["feat"])})), MODEL, "输入要是 feat、valid0");
        refused(one(json!({"op": "embed", "seq": 128, "segments": 1, "inputs": []})), MODEL, "包里没有 audio 函数");
        let twice =
            json!({"a": {"op": "audio", "seq": 128, "inputs": all}, "b": {"op": "audio", "seq": 128, "inputs": all}});
        refused(manifest(json!({}), Some(twice)), MODEL, "audio 函数的 seq 不能重复");
    }

    /// 包里别的函数（比如文字的 embed）不加载、不等。
    #[test]
    fn only_the_audio_functions_are_loaded() {
        let all = inputs(&ane::AUDIO_TOWER_INPUTS);
        let functions = json!({"audio_f512": {"op": "audio", "seq": 512, "inputs": all}, "audio_f128": {"op": "audio", "seq": 128, "inputs": all},
            "embed_s128": {"op": "embed", "seq": 128, "segments": 32, "inputs": inputs(&["x"])}});
        let directory = Directory::new(&manifest(json!({}), Some(functions)));
        let loader: ane::Loader = Arc::new(|_, function| match function {
            Some("embed_s128") => Err("不该加载".into()),
            _ => Ok(Loaded::stand_in()),
        });
        let package = Package::open(&directory.0, "", Kind::AudioTower, loader).unwrap();
        assert_eq!(package.wanted(), ["audio_f128", "audio_f512"]);
        package.load_wanted();
        assert!(package.all_loaded(), "{}", package.outcome());
    }

    #[test]
    fn a_sound_is_padded_to_its_bucket() {
        // 10 帧真的（后 2 帧是补的），放进 16 帧的档
        let (mels, frames) = (2, 16);
        let values: Vec<f32> = (0..12 * mels).map(|i| (i + 1) as f32).collect();
        let mut valid = vec![true; 10];
        valid.extend([false, false]);
        let p = prepare(&values, &valid, mels, frames, 3);
        assert_eq!(p.feat.len(), frames * mels);
        assert_eq!(p.feat[..24], values[..]);
        assert!(p.feat[24..].iter().all(|&x| x == 0.0));
        let ones = |flags: &[bool]| -> Vec<u8> { flags.iter().map(|&real| u8::from(real)).collect() };
        assert_eq!(ones(&p.valid0), [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0]);
        assert_eq!(ones(&p.valid1), [1, 1, 1, 1, 1, 0, 0, 0]);
        assert_eq!(ones(&p.valid2), [1, 1, 1, 0]);
        assert_eq!(p.count, 3);
        // T = 4：第 k 行看得见第 k…k+2 列（不出界），第 3 行不是真的位置，整行看不见
        assert_eq!(p.visible, [0, 1, 2, 5, 6, 7, 10, 11]);
        // 每帧都是真的：位置数是帧数除以 4 往上取整，和 GPU 那条路数的一样
        for frames in [1usize, 3, 4, 5, 99, 100, 128] {
            let all = prepare(&vec![0.5; frames * mels], &vec![true; frames], mels, 128, 12);
            assert_eq!(all.count, mlx_rt_models::embedding_gemma2::features::soft_tokens(frames), "{frames}");
        }
    }

    fn sound(frames: usize, mels: usize) -> Features {
        Features { mel_bins: mels, frames, values: (0..frames * mels).map(|i| i as f32 * 0.01).collect() }
    }

    /// 喂给函数的输入：名字、形状照约定，补的帧是 0；输出 [宽度, 位置] 转成一行一个位置，只留真的那几个。
    #[test]
    fn the_feeds_follow_the_contract_and_the_rows_are_turned() {
        let all = inputs(&ane::AUDIO_TOWER_INPUTS);
        let functions = json!({"audio_f8": {"op": "audio", "seq": 8, "inputs": all}, "audio_f16": {"op": "audio", "seq": 16, "inputs": all}});
        let directory = Directory::new(&manifest(json!({"mels": 2, "width": 3, "past": 2}), Some(functions)));
        let loader: ane::Loader = Arc::new(|_, _| Ok(Loaded::stand_in()));
        let package = Arc::new(Package::open(&directory.0, "", Kind::AudioTower, loader).unwrap());
        let tower = Tower::new(package.clone(), &Model { mels: 2, width: 3, past: 2, future: 0 }).ok().unwrap();
        let worker = Worker::spawn("ane-audio-test").unwrap();
        // 还没加载好：走 GPU
        assert_eq!(tower.encode(&worker, &sound(10, 2)), Ok(None));
        type Seen = Vec<(String, Vec<i32>, Vec<f32>)>;
        let seen: Arc<std::sync::Mutex<Seen>> = Arc::default();
        let keep = seen.clone();
        package.stand_in(
            "audio_f16",
            Arc::new(move |inputs| {
                let mut seen = keep.lock().unwrap();
                seen.clear();
                for input in inputs {
                    let values = input.values.iter().map(|x| x.to_f32()).collect();
                    seen.push((input.name.clone(), input.shape.clone(), values));
                }
                // [1, 3, 1, 4]：第 w 行第 s 列是 10w + s
                Ok((0..3).flat_map(|w| (0..4).map(move |s| (10 * w + s) as f32)).collect())
            }),
        );
        // 8 帧的那一档没加载好：正好 8 帧的走 GPU，不换到长的那一档
        assert_eq!(tower.encode(&worker, &sound(8, 2)), Ok(None));
        let (rows, count) = tower.encode(&worker, &sound(10, 2)).unwrap().unwrap();
        // 10 帧 → 3 个位置
        assert_eq!(count, 3);
        assert_eq!(rows, [0.0, 10.0, 20.0, 1.0, 11.0, 21.0, 2.0, 12.0, 22.0]);
        let seen = seen.lock().unwrap();
        let names: Vec<&str> = seen.iter().map(|(name, _, _)| name.as_str()).collect();
        assert_eq!(names, ane::AUDIO_TOWER_INPUTS);
        let shapes: Vec<&[i32]> = seen.iter().map(|(_, shape, _)| shape.as_slice()).collect();
        assert_eq!(shapes, [&[1, 1, 16, 2][..], &[1, 1, 16, 1], &[1, 1, 8, 1], &[1, 1, 1, 4], &[1, 4, 1, 4]]);
        assert_eq!(seen[0].2[19], mlx_rt::F16::from_f32(0.19).to_f32());
        assert!(seen[0].2[20..].iter().all(|&x| x == 0.0));
        assert_eq!(seen[3].2, [1.0, 1.0, 1.0, 0.0]);
        // 第 k 行看得见第 k、k+1 列；第 3 行整行看不见
        let open: Vec<usize> = (0..16).filter(|&at| seen[4].2[at] == 0.0).collect();
        assert_eq!(open, [0, 1, 5, 6, 10, 11]);
        assert!(seen[4].2.iter().all(|&x| x == 0.0 || x == -1.0e4));
        drop(seen);
        // 比最长的档位还长：走 GPU
        assert_eq!(tower.encode(&worker, &sound(17, 2)), Ok(None));
        // 输出大小不对、函数出错：是错（调用方记一次、走 GPU）
        package.stand_in("audio_f16", Arc::new(|_| Ok(vec![0.0; 11])));
        assert!(tower.encode(&worker, &sound(10, 2)).unwrap_err().contains("输出大小不对"));
        package.stand_in("audio_f16", Arc::new(|_| Err("坏了".into())));
        assert_eq!(tower.encode(&worker, &sound(10, 2)), Err("audio_f16：坏了".into()));
        // 特征的维数不是包要的
        assert!(tower.encode(&worker, &sound(10, 3)).is_err());
    }
}
