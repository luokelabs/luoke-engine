//! 转写工作进程（`docs/workers.md`）：按行协议把一段声音写成文字。模型是 Qwen3-ASR，在 mlx-rt 里
//! （`mlx_rt_models::qwen3_asr`）：log-mel 特征在这个线程上算，声音编码器在工作线程上，文字解码器在并批里贪心地出。
//!
//! ```text
//! 入：{"op": "transcribe", "audio": "<base64，PCM16LE 16 kHz 单声道>", "context": "…", "language": "Chinese" | "", "max_tokens": 512}
//! 出：{"text": "…", "audio_secs": 秒数, "ms", "path"}
//! 入：{"op": "ping"}        出：{"ok": true, …内存}
//! ```
//!
//! `context` 当系统提示（模型靠它偏向专名），里面的分词器记号先中和；`language` 给了就不让模型自己判断。
//! 没有状态，每次整段送来。声音不落盘、不进日志；出错只回错误的类别。
use std::path::Path;
use std::time::{Duration, Instant};

use mlx_rt::serve::{BatchHandle, Batcher, BatcherOptions, Media, Request};
use mlx_rt::{memory, Owned, Priority, Step, Worker};
use mlx_rt_chat::qwen3_asr::{prompt, Options, ASR_TEXT};
use mlx_rt_chat::{markers, Text};
use mlx_rt_models::qwen3_asr::{self, features, AudioConfig, Encoder, Extractor};
use serde_json::Value;

use crate::lines::{self, base64, int, quote, Replies};
use crate::plugin::Chosen;
use crate::Failure;

const RATE: usize = 16_000;
/// 一次最多听这么长，再长就在附近 5 秒里最安静的地方切开
const LONGEST: usize = 1200 * RATE;
const SEARCH: usize = 5 * RATE;
const DEFAULT_MAX_TOKENS: i64 = 512;
/// 并批的 KV 池子起来时备几块（一块 32 个位置）；默认的 256 块在这个模型上是 0.9 GB
const POOL_BLOCKS: u32 = 64;
/// 并批的前缀缓存最多留这么多字节
const CACHE_BYTES: usize = 256 << 20;
const USAGE: &str =
    "Usage: luoke-engine transcribe-worker <model directory> [--cache-mb 512] [--backend mlx] [--revocations <file>]";

/// 字段的先后就是放掉的先后：并批先放，工作线程最后。
pub struct Transcriber {
    batcher: BatchHandle,
    encoder: Owned<Encoder>,
    extractor: Extractor,
    audio: AudioConfig,
    /// 检查点点了名的语言
    languages: Vec<String>,
    text: Text,
    markers: Vec<String>,
    stop: Vec<u32>,
    /// 命令行要了神经引擎：没用上的原因（`ready`、`ping` 里写）和打开了的插件（`ping` 里写它的函数加载到哪儿了）
    ane: Option<Chosen>,
    worker: Worker,
}

/// 声音的采样点：base64 的 PCM16LE。
#[derive(Debug, PartialEq, Eq)]
pub enum AudioError {
    Base64,
    OddByteCount,
}

pub fn samples(text: &str) -> Result<Vec<i16>, AudioError> {
    let raw = base64(text, true).ok_or(AudioError::Base64)?;
    if raw.len() % 2 != 0 {
        return Err(AudioError::OddByteCount);
    }
    Ok(raw.chunks_exact(2).map(|pair| i16::from_le_bytes([pair[0], pair[1]])).collect())
}

/// 采样点的哈希，并批的前缀缓存拿它认这段声音（FNV-1a，两遍）。
fn hash(samples: &[i16]) -> [u8; 16] {
    let (mut a, mut b) = (0xcbf2_9ce4_8422_2325u64, 0x8422_2325_cbf2_9ce4u64 ^ samples.len() as u64);
    for &sample in samples {
        for byte in sample.to_le_bytes() {
            a = (a ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3);
            b = (b.rotate_left(5) ^ u64::from(byte)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        }
    }
    let mut out = [0u8; 16];
    out[..8].copy_from_slice(&a.to_le_bytes());
    out[8..].copy_from_slice(&b.to_le_bytes());
    out
}

/// 太长的切成几段，不到 1 秒的补到 1 秒。
fn pieces(samples: &[i16]) -> Vec<Vec<i16>> {
    let mut ranges = Vec::new();
    if samples.len() > LONGEST {
        let floats: Vec<f32> = samples.iter().map(|&sample| f32::from(sample) / 32768.0).collect();
        ranges = features::cut(&floats, RATE, LONGEST, SEARCH);
    } else {
        ranges.push(0..samples.len());
    }
    ranges
        .into_iter()
        .map(|range| {
            let mut piece = samples[range].to_vec();
            piece.resize(piece.len().max(RATE), 0);
            piece
        })
        .collect()
}

/// 模型自己判断语言时的答复：`language 某某<asr_text>正文` 拆成（语言，正文）；不是这个样子的当英语、全是正文。
fn named_language(answer: &str) -> (String, &str) {
    match answer.find(ASR_TEXT).filter(|_| answer.starts_with("language ")) {
        Some(at) => (answer["language ".len()..at].trim().to_string(), &answer[at + ASR_TEXT.len()..]),
        None => ("English".to_string(), answer),
    }
}

impl Transcriber {
    /// 加载 `dir` 里的模型。
    pub fn load(dir: &Path, ane: Option<Chosen>) -> Result<Transcriber, String> {
        // 权重文件里不能有头没说到的字节（契约 §3）
        crate::weights::check_dir(dir)?;
        let text = Text::from_dir(dir).map_err(|e| e.to_string())?;
        let worker = Worker::spawn("transcribe").map_err(|e| e.to_string())?;
        let path = dir.to_path_buf();
        let (decoder, encoder, extractor, languages, audio) = worker
            .spawn_task(Priority::Normal, move |cx| {
                let speech = qwen3_asr::open(&path)?;
                let extractor = speech.extractor()?;
                let (languages, audio) = (speech.decoder.model.config.languages.clone(), speech.encoder.config.clone());
                Ok(Step::Done((cx.own(speech.decoder), cx.own(speech.encoder), extractor, languages, audio)))
            })
            .wait()
            .map_err(|e| e.to_string())?;
        let options = BatcherOptions {
            // 一次只做一条：KV 的池子先只备 2048 个位置（不够时并批自己加），先后交的请求不互相等
            blocks: POOL_BLOCKS,
            together: Duration::ZERO,
            // 同一段声音换个说法再问（给不给语言）接得上；别的不留
            cache_limit: Some(CACHE_BYTES),
            // 没有请求时什么都不算（mlx-rt 默认空闲时隔一秒读一个 token 保温）
            idle: None,
            ..Default::default()
        };
        let batcher = Batcher::spawn(&worker, decoder, options).map_err(|e| e.to_string())?;
        let mut stop = text.stop_ids.clone();
        for token in ["<|im_end|>", "<|endoftext|>"] {
            if let Ok([id]) = text.encode(token).as_deref() {
                if !stop.contains(id) {
                    stop.push(*id);
                }
            }
        }
        Ok(Transcriber {
            batcher,
            encoder,
            extractor,
            audio,
            languages,
            text,
            markers: markers::markers(dir),
            stop,
            ane,
            worker,
        })
    }

    /// 一段声音（不超过 20 分钟）一条请求：出的 token（不带结束的那个）。
    fn piece(
        &self,
        samples: &[i16],
        context: &str,
        language: Option<&str>,
        max_tokens: u32,
    ) -> mlx_rt::Result<Vec<u32>> {
        let features = self.extractor.log_mel_pcm16(samples)?;
        let placeholders = self.audio.placeholders(features.frames);
        let encoder = self.encoder.clone();
        let embeddings = self
            .worker
            .spawn_task(Priority::Normal, move |cx| {
                let rows = cx.with(&encoder, |encoder| encoder.encode(&features))?;
                Ok(Step::Done(cx.own(rows)))
            })
            .wait()?;
        let prompt = prompt(&self.text, placeholders, &Options { context, language })
            .map_err(|e| mlx_rt::Error::new(e.to_string()))?;
        let mut request = Request::new(prompt.tokens, max_tokens);
        request.stop = self.stop.iter().map(|&id| vec![id]).collect();
        request.media = vec![Media {
            hash: hash(samples),
            start: prompt.audio_start as u32,
            len: prompt.placeholders as u32,
            embeddings,
            bidirectional: false,
            places: None,
        }];
        let mut tokens = self.batcher.submit(request)?.collect::<mlx_rt::Result<Vec<u32>>>()?;
        if tokens.last().is_some_and(|last| self.stop.contains(last)) {
            tokens.pop();
        }
        Ok(tokens)
    }

    /// 一段声音 → 文字。`language` 是 `None` 就让模型自己判断，它写在前面的「language …」去掉；后面各段照头一段判断的语言。
    pub fn transcribe(
        &self,
        samples: &[i16],
        context: &str,
        language: Option<&str>,
        max_tokens: i64,
    ) -> mlx_rt::Result<String> {
        // 系统提示：中和过的 context 加一个换行；没有就是空的
        let system = match context {
            "" => String::new(),
            context => format!("{}\n", markers::neutralize(context, &self.markers)),
        };
        let mut language: Option<String> = language.map(|given| {
            let known = self.languages.iter().find(|name| name.to_lowercase() == given.to_lowercase());
            known.cloned().unwrap_or_else(|| markers::neutralize(given, &self.markers))
        });
        let (mut texts, mut remaining) = (Vec::new(), max_tokens);
        for piece in pieces(samples) {
            if remaining <= 0 {
                break;
            }
            let budget = u32::try_from(remaining).unwrap_or(u32::MAX);
            let tokens = self.piece(&piece, &system, language.as_deref(), budget)?;
            let answer = self.text.decode(&tokens).map_err(|e| mlx_rt::Error::new(e.to_string()))?;
            match language {
                Some(_) => texts.push(answer),
                None => {
                    let (named, text) = named_language(&answer);
                    texts.push(text.to_string());
                    language = Some(named);
                }
            }
            remaining -= tokens.len() as i64;
        }
        Ok(texts.join(" ").trim().to_string())
    }

    fn ane_field(&self) -> String {
        lines::ane_field(self.ane.as_ref())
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
        if request.get("op").and_then(Value::as_str) == Some("ping") {
            return Ok(format!(
                "{{\"ok\": true, \"backend\": \"mlx\", {}{}{}}}",
                self.ane_field(),
                lines::ane_progress(self.ane.as_ref()),
                lines::memory_fields(false)
            ));
        }
        let began = Instant::now();
        let field = |key: &str| request.get(key).and_then(Value::as_str).unwrap_or("");
        let samples = match samples(field("audio")) {
            Ok(samples) => samples,
            Err(AudioError::OddByteCount) => return Ok("{\"error\": \"ValueError\"}".into()),
            Err(AudioError::Base64) => return Ok("{\"error\": \"Error\"}".into()),
        };
        let seconds = (samples.len() as f64 / RATE as f64 * 100.0).round() / 100.0;
        let text = match samples.is_empty() || seconds <= 0.0 {
            true => String::new(),
            false => {
                let max_tokens = Some(int(&request, "max_tokens", 0)).filter(|&n| n != 0).unwrap_or(DEFAULT_MAX_TOKENS);
                let language = Some(field("language")).filter(|language| !language.is_empty());
                self.transcribe(&samples, field("context"), language, max_tokens)?
            }
        };
        Ok(format!(
            "{{\"text\": {}, \"audio_secs\": {seconds:?}, \"ms\": {:.2}, \"path\": \"builtin\"}}",
            quote(&text),
            began.elapsed().as_secs_f64() * 1e3
        ))
    }
}

/// 命令行入口：`luoke-engine transcribe-worker <模型目录> [--cache-mb 512]`。读到标准输入结束才返回。
pub fn run(args: &[String]) -> Result<(), Failure> {
    let started = Instant::now();
    // 别的代码往标准输出打的东西进日志，标准输出只出协议的那几行
    let mut replies = Replies::reserve_stdout();
    let usage = |e: String| (2u8, format!("{e}\n{USAGE}"));
    let integers: Vec<&str> = ["--cache-mb"].into_iter().chain(lines::BACKEND_INTEGERS.iter().copied()).collect();
    let parsed = lines::parse(args, &integers, lines::BACKEND_TEXTS, lines::BACKEND_FLAGS).map_err(usage)?;
    lines::enforce_revocations(&parsed)?;
    let (only, ane) = lines::choose_backend(&parsed, &crate::plugin::AUDIO_ENCODER, USAGE)?;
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
    // 插件的函数在后台加载（头一次系统要编译），不挡着起来；算还在 GPU 上
    lines::load_plugin(ane.as_ref());
    let cache_mb = parsed.values.get("--cache-mb").copied().unwrap_or(512);
    if let Err(e) = memory::set_cache_limit((cache_mb.max(64) as usize) << 20) {
        return replies.not_ready(&e.to_string());
    }
    let loaded = Transcriber::load(Path::new(&parsed.model_dir), ane).and_then(|transcriber| {
        // 预热：头一次要编译内核，起来时先付掉
        transcriber.transcribe(&[0i16; RATE], "", None, 8).map_err(|e| e.to_string())?;
        Ok(transcriber)
    });
    let transcriber = match loaded {
        Ok(transcriber) => transcriber,
        Err(e) => return replies.not_ready(&e),
    };
    let ready = format!(
        "{{\"ready\": true, \"backend\": \"mlx\", {}\"cache_limit_mb\": {cache_mb}, {}}}",
        transcriber.ane_field(),
        lines::memory_fields(false)
    );
    lines::run(replies, &ready, None, lines::stdin_line, |line| transcriber.handle(line))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn samples_are_little_endian_pairs() {
        // 0x0001, 0xffff（-1）, 0x8000（-32768）
        assert_eq!(samples("AQD//wCA"), Ok(vec![1, -1, -32768]));
        assert_eq!(samples(""), Ok(Vec::new()));
        assert_eq!(samples("AQD/"), Err(AudioError::OddByteCount));
        assert_eq!(samples("不是 base64"), Err(AudioError::Base64));
        assert_eq!(samples("AQD//w"), Err(AudioError::Base64));
    }

    #[test]
    fn a_short_sound_is_padded_to_a_second_and_a_long_one_is_cut() {
        assert_eq!(pieces(&[5i16; 100]).iter().map(Vec::len).collect::<Vec<_>>(), [RATE]);
        assert_eq!(pieces(&[5i16; 100])[0][99..101], [5, 0]);
        assert_eq!(pieces(&vec![5i16; 3 * RATE]).iter().map(Vec::len).collect::<Vec<_>>(), [3 * RATE]);
        // 比 20 分钟长：切成几段，合起来不比原来短（不到 1 秒的那段补到 1 秒）
        let long = vec![5i16; LONGEST + 20 * RATE];
        let cut = pieces(&long);
        assert!(cut.len() >= 2);
        assert!(cut.iter().map(Vec::len).sum::<usize>() >= long.len());
        assert!(cut.iter().all(|piece| piece.len() >= RATE && piece.len() <= LONGEST + SEARCH));
    }

    #[test]
    fn the_language_the_model_names_is_split_from_the_text() {
        assert_eq!(named_language("language Chinese<asr_text>你好。"), ("Chinese".to_string(), "你好。"));
        assert_eq!(named_language("language None<asr_text>"), ("None".to_string(), ""));
        assert_eq!(named_language("Hello there."), ("English".to_string(), "Hello there."));
        assert_eq!(named_language("it said <asr_text> aloud"), ("English".to_string(), "it said <asr_text> aloud"));
    }

    /// 要真的模型（`LUOKE_ENGINE_ASR_MODEL_DIR`，Qwen3-ASR）；没设就不跑。
    #[test]
    fn requests_are_answered_line_by_line() {
        let Some(dir) = std::env::var("LUOKE_ENGINE_ASR_MODEL_DIR").ok() else { return };
        let w = Transcriber::load(Path::new(&dir), None).unwrap();
        let reply =
            |line: &str| -> Value { serde_json::from_str(&w.handle(line)).unwrap_or_else(|e| panic!("{e}: {line}")) };
        // 两秒的安静：答得出来（文字是什么由模型定），秒数照采样点算
        let quiet = "AAAA".repeat(16_000 * 2 * 2 / 3 + 1);
        let answer = reply(&format!(
            "{{\"op\": \"transcribe\", \"audio\": \"{quiet}\", \"language\": \"English\", \"max_tokens\": 8}}"
        ));
        assert!(answer["text"].is_string());
        assert_eq!(answer["path"], Value::from("builtin"));
        assert!((answer["audio_secs"].as_f64().unwrap() - 2.0).abs() < 0.01);
        // 空的、不到百分之一秒的：不算
        assert_eq!(reply("{\"op\": \"transcribe\", \"audio\": \"\"}")["audio_secs"].as_f64(), Some(0.0));
        assert_eq!(reply("{\"op\": \"transcribe\"}")["text"], Value::from(""));
        assert_eq!(reply("{\"op\": \"transcribe\", \"audio\": \"AAAA\"}"), serde_json::json!({"error": "ValueError"}));
        assert_eq!(reply("{\"op\": \"transcribe\", \"audio\": \"***\"}"), serde_json::json!({"error": "Error"}));
        assert_eq!(reply("[]"), serde_json::json!({"error": "bad json"}));
        assert_eq!(reply("{\"op\": \"ping\"}")["ok"], Value::from(true));
    }

    #[test]
    fn sounds_are_told_apart_by_their_samples() {
        assert_ne!(hash(&[1, 2, 3]), hash(&[1, 2, 4]));
        assert_ne!(hash(&[0, 0]), hash(&[0, 0, 0]));
        assert_eq!(hash(&[7; 9]), hash(&[7; 9]));
    }
}
