//! `luoke-engine generate`：加载一个模型，贪心生成一段，文字写到标准输出，用时和内存写到标准错误（一行 JSON）。
use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

use mlx_rt::memory;
use mlx_rt::serve::Finish;
use mlx_rt_chat::{Detokenizer, Json};
use serde_json::json;

use crate::local::Local;

pub const USAGE: &str =
    "Usage: luoke-engine generate --model-dir <model directory> (--prompt <text> | --user <text> | --messages-file <JSON file>)
         [--max-tokens 200] [--prefill-step-size 1024] [--thinking] [--quiet] [--mlx-cache-mb N]
  --prompt          continue this text as it is, without the chat template
  --user            one user message, through the chat template
  --messages-file   a JSON array of {\"role\", \"content\"}, through the chat template
  --thinking        let the model think first (off by default)
  --quiet           do not print the generated text, only the last line of JSON
  --mlx-cache-mb    the most MLX keeps in buffers for reuse, in MB (as for serve; not set by default)";

#[derive(Debug, PartialEq)]
enum Source {
    Prompt(String),
    User(String),
    Messages(PathBuf),
}

#[derive(Debug, PartialEq)]
struct Arguments {
    model_dir: PathBuf,
    source: Source,
    max_tokens: u32,
    prefill_step: usize,
    thinking: bool,
    quiet: bool,
    mlx_cache_mb: usize,
}

fn arguments(args: &[String]) -> Result<Arguments, String> {
    let (mut model_dir, mut sources) = (None, Vec::new());
    let (mut max_tokens, mut prefill_step, mut thinking, mut quiet, mut mlx_cache_mb) =
        (200u32, crate::PREFILL_STEP, false, false, 0usize);
    let mut args = args.iter();
    while let Some(flag) = args.next() {
        let mut value = || args.next().cloned().ok_or(format!("{flag} needs a value"));
        let number = |value: String| value.parse::<u32>().map_err(|_| format!("{value} is not a value for {flag}"));
        match flag.as_str() {
            "--model-dir" => model_dir = Some(PathBuf::from(value()?)),
            "--prompt" => sources.push(Source::Prompt(value()?)),
            "--user" => sources.push(Source::User(value()?)),
            "--messages-file" => sources.push(Source::Messages(PathBuf::from(value()?))),
            "--max-tokens" => max_tokens = number(value()?)?,
            "--prefill-step-size" => prefill_step = number(value()?)?.max(1) as usize,
            "--thinking" => thinking = true,
            "--quiet" => quiet = true,
            "--mlx-cache-mb" => mlx_cache_mb = number(value()?)? as usize,
            other => return Err(format!("unknown option: {other}")),
        }
    }
    let model_dir = model_dir.ok_or("--model-dir is required")?;
    if sources.len() != 1 {
        return Err("give one of --prompt, --user and --messages-file".into());
    }
    Ok(Arguments { model_dir, source: sources.remove(0), max_tokens, prefill_step, thinking, quiet, mlx_cache_mb })
}

/// 提示词的 token。
fn prompt(local: &Local, source: &Source, thinking: bool) -> Result<Vec<u32>, String> {
    let messages = match source {
        Source::Prompt(text) => return local.text.encode(text).map_err(|e| e.to_string()),
        Source::User(text) => json!([{"role": "user", "content": text}]),
        Source::Messages(path) => {
            let text = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
            let list: serde_json::Value =
                serde_json::from_str(&text).map_err(|_| "--messages-file must be a JSON array")?;
            let whole = list
                .as_array()
                .is_some_and(|list| list.iter().all(|m| m["role"].is_string() && m["content"].is_string()));
            if !whole {
                return Err(
                    "--messages-file must be a JSON array of messages, each with a string role and content".into()
                );
            }
            list
        }
    };
    let messages = Json::parse(&messages.to_string()).map_err(|e| e.to_string())?;
    let extra = Json::parse(&json!({"enable_thinking": thinking}).to_string()).map_err(|e| e.to_string())?;
    local.text.chat_tokens(&messages, None, Some(&extra)).map_err(|e| e.to_string())
}

fn round(value: f64, places: i32) -> f64 {
    let scale = 10f64.powi(places);
    if value.is_finite() {
        (value * scale).round() / scale
    } else {
        0.0
    }
}

pub fn run(args: &[String]) -> Result<(), (u8, String)> {
    let a = arguments(args).map_err(|e| (2, format!("{e}\n{USAGE}")))?;
    let failed = |e: String| (1u8, e);
    let began = Instant::now();
    let local = Local::load(&a.model_dir, a.prefill_step, None).map_err(failed)?;
    let tokens = prompt(&local, &a.source, a.thinking).map_err(failed)?;
    if tokens.is_empty() {
        return Err(failed("the prompt is empty".into()));
    }
    // 先短短地生成一下：把权重读进内存、把要用的核编出来，这些不算在后面的用时里
    local.run(tokens[..tokens.len().min(2)].to_vec(), 2, &[], 0, |_| {}).map_err(failed)?;
    let load_seconds = began.elapsed().as_secs_f64();
    if a.mlx_cache_mb > 0 {
        memory::set_cache_limit(a.mlx_cache_mb << 20).map_err(|e| failed(e.to_string()))?;
    }
    local.on_worker(memory::reset_peak).map_err(failed)?;

    let stop = local.text.stop_ids.clone();
    let (mut detok, mut out) = (Detokenizer::new(Vec::new()), std::io::stdout());
    let mut write = |piece: Result<String, mlx_rt_chat::Failure>| {
        if let (false, Ok(piece)) = (a.quiet, piece) {
            let _ = out.write_all(piece.as_bytes()).and_then(|()| out.flush());
        }
    };
    let prompt_tokens = tokens.len();
    let result =
        local.run(tokens, a.max_tokens, &stop, 1, |token| write(detok.push(&local.text, token))).map_err(failed)?;
    write(detok.finish(&local.text).map(|tail| tail + "\n"));
    let generated = result.tokens.iter().filter(|token| !stop.contains(token)).count();
    let peak = local.on_worker(memory::peak).map_err(failed)?;
    let stats = json!({
        "prompt_tokens": prompt_tokens,
        "prompt_tps": round(result.prompt_rate(prompt_tokens), 1),
        "generation_tokens": generated,
        "generation_tps": round(result.decode_rate(), 1),
        "peak_memory_gb": round(peak as f64 / 1e9, 3),
        "prompt_seconds": round(result.first.as_secs_f64(), 3),
        "load_seconds": round(load_seconds, 2),
        "finish": if result.finish == Some(Finish::Stop) { "stop" } else { "length" },
    });
    eprintln!("{stats}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(args: &[&str]) -> Result<Arguments, String> {
        arguments(&args.iter().map(|s| s.to_string()).collect::<Vec<_>>())
    }

    #[test]
    fn one_source_of_the_prompt_is_required() {
        let a = parse(&["--model-dir", "/m", "--user", "你好", "--max-tokens", "8", "--thinking", "--quiet"]).unwrap();
        assert_eq!(
            (a.source, a.max_tokens, a.thinking, a.quiet, a.prefill_step),
            (Source::User("你好".into()), 8, true, true, crate::PREFILL_STEP)
        );
        assert_eq!(parse(&["--model-dir", "/m", "--prompt", "a"]).unwrap().source, Source::Prompt("a".into()));
        assert!(parse(&["--model-dir", "/m"]).unwrap_err().contains("give one of --prompt"));
        assert!(parse(&["--model-dir", "/m", "--prompt", "a", "--user", "b"])
            .unwrap_err()
            .contains("give one of --prompt"));
        assert!(parse(&["--user", "b"]).unwrap_err().contains("--model-dir"));
        assert!(parse(&["--model-dir", "/m", "--user", "b", "--max-tokens", "-1"]).is_err());
        assert!(parse(&["--model-dir", "/m", "--user", "b", "--leaves-fp16"]).unwrap_err().contains("unknown option"));
        assert!(parse(&["--model-dir"]).unwrap_err().contains("needs a value"));
    }
}
