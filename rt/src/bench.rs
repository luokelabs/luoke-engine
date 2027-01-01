//! `luoke-engine bench`：在这台机器上量一遍，给一份能直接贴回来的结果（`tools/device_bench.sh` 跑的就是它）。
//!
//! 量三样：
//!   1. 内存带宽：CPU 一侧是多线程顺序读一大块内存，GPU 一侧是让 GPU 把一块数组从头读到尾，各是每秒读多少字节（实测）。
//!   2. 带了模型时：读提示的速度、首字时间、出字的速度（贪心、单条、固定长度的合成提示词），各取几遍的中位数。
//!      模型和并批是 `serve` 加载的那一套（带多 token 预测层的模型照样每一步都猜），不加载视觉部分，不留前缀缓存。
//!   3. 由 GPU 一侧的带宽推出来的上限：出一个 token 要把各层和输出层的权重读一遍，所以单条出字的上限约等于
//!      「GPU 带宽 ÷ 每个 token 读到的字节数」（推算）。只查一行的输入词表不算在里面。
//!
//! 结果里没有机器名、用户名、路径，模型只写目录名。提示词是程序里写死的一段话重复出来的，不读任何用户数据。
use std::ffi::{c_char, c_int, c_void, CString};
use std::path::{Path, PathBuf};
use std::time::Instant;

use mlx_rt::{memory, Array, Dtype, Worker};
use serde_json::{json, Map, Value};

use crate::local::Local;
use crate::{weights, PREFILL_STEP, VERSION};

pub const USAGE: &str =
    "Usage: luoke-engine bench [--model-dir <model directory>] [--prompt-tokens 1024] [--output-tokens 128] [--runs 3] [--json]
  without --model-dir   only the memory bandwidth, read from the CPU and from the GPU. Decode speed and its ceiling need a model
  --prompt-tokens       length of the synthetic prompt, in tokens
  --output-tokens       tokens generated in each run (at least 32)
  --runs                how many runs; the median is reported
  --json                print one line of JSON only (by default a table, with the JSON on the last line)";

const PASSAGE: &str = "仓库三号门今天的温度记录是十七度，值班的人写了正常。下午四点有一批货要进来，清单上写着二十箱，实际到了十九箱，少的那一箱明天补。";

#[derive(Debug, PartialEq)]
struct Arguments {
    model_dir: Option<PathBuf>,
    prompt_tokens: usize,
    output_tokens: usize,
    runs: usize,
    json: bool,
}

fn arguments(args: &[String]) -> Result<Arguments, String> {
    let mut parsed = Arguments { model_dir: None, prompt_tokens: 1024, output_tokens: 128, runs: 3, json: false };
    let mut args = args.iter();
    while let Some(flag) = args.next() {
        let mut value = || args.next().cloned().ok_or(format!("{flag} needs a value"));
        let within = |value: String, low: usize, high: usize| {
            value
                .parse::<usize>()
                .ok()
                .filter(|n| (low..=high).contains(n))
                .ok_or(format!("{value} is not a value for {flag}"))
        };
        match flag.as_str() {
            "--model-dir" => parsed.model_dir = Some(PathBuf::from(value()?)),
            "--prompt-tokens" => parsed.prompt_tokens = within(value()?, 2, 65536)?,
            "--output-tokens" => parsed.output_tokens = within(value()?, 32, 4096)?,
            "--runs" => parsed.runs = within(value()?, 1, 20)?,
            "--json" => parsed.json = true,
            other => return Err(format!("unknown option: {other}")),
        }
    }
    Ok(parsed)
}

// ---- 机器 ----

extern "C" {
    fn sysctlbyname(
        name: *const c_char,
        old: *mut c_void,
        old_len: *mut usize,
        new: *mut c_void,
        new_len: usize,
    ) -> c_int;
    fn mmap(addr: *mut c_void, len: usize, prot: c_int, flags: c_int, fd: c_int, offset: i64) -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> c_int;
    fn notify_register_check(name: *const c_char, token: *mut c_int) -> u32;
    fn notify_get_state(token: c_int, state: *mut u64) -> u32;
    fn notify_cancel(token: c_int) -> u32;
}

fn sysctl_bytes(name: &str) -> Option<Vec<u8>> {
    let name = CString::new(name).ok()?;
    let mut size = 0usize;
    // SAFETY: 先问长度，再照长度给缓冲
    unsafe {
        if sysctlbyname(name.as_ptr(), std::ptr::null_mut(), &mut size, std::ptr::null_mut(), 0) != 0 || size == 0 {
            return None;
        }
        let mut buffer = vec![0u8; size];
        if sysctlbyname(name.as_ptr(), buffer.as_mut_ptr().cast(), &mut size, std::ptr::null_mut(), 0) != 0 {
            return None;
        }
        buffer.truncate(size);
        Some(buffer)
    }
}

fn sysctl_string(name: &str) -> Option<String> {
    let bytes = sysctl_bytes(name)?;
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    Some(String::from_utf8_lossy(&bytes[..end]).into_owned())
}

pub(crate) fn sysctl_int(name: &str) -> Option<u64> {
    let bytes = sysctl_bytes(name)?;
    match bytes.len() {
        4 => Some(u32::from_le_bytes(bytes.try_into().ok()?) as u64),
        8 => Some(u64::from_le_bytes(bytes.try_into().ok()?)),
        _ => None,
    }
}

/// 系统报的温度压力，写成 `NSProcessInfo.thermalState` 的四档。读不到是 `unknown`。
fn thermal_state() -> &'static str {
    let (mut token, mut level) = (0 as c_int, 0u64);
    // SAFETY: 名字是带结尾的 C 字符串，两个出参都在栈上
    let read = unsafe {
        if notify_register_check(c"com.apple.system.thermalpressurelevel".as_ptr(), &mut token) != 0 {
            return "unknown";
        }
        let status = notify_get_state(token, &mut level);
        notify_cancel(token);
        status == 0
    };
    match (read, level) {
        (false, _) => "unknown",
        (true, 0) => "nominal",
        (true, 1) => "fair",
        (true, 2) => "serious",
        (true, _) => "critical",
    }
}

struct Machine {
    chip: String,
    model: String,
    memory_bytes: u64,
    performance_cores: usize,
    cores: usize,
    macos: String,
    thermal: &'static str,
}

fn machine() -> Machine {
    let cores = sysctl_int("hw.activecpu").unwrap_or(1) as usize;
    Machine {
        chip: sysctl_string("machdep.cpu.brand_string").unwrap_or_else(|| "unknown".into()),
        model: sysctl_string("hw.model").unwrap_or_else(|| "unknown".into()),
        memory_bytes: sysctl_int("hw.memsize").unwrap_or(0),
        performance_cores: sysctl_int("hw.perflevel0.physicalcpu").map_or(cores, |n| n as usize),
        cores,
        macos: sysctl_string("kern.osproductversion").unwrap_or_else(|| "unknown".into()),
        thermal: thermal_state(),
    }
}

// ---- 内存带宽 ----

/// 多线程顺序读一块 `bytes` 大的内存，返回每秒读多少字节（几遍里最快的一遍）。
/// 块要比各级缓存大得多，读到的才是内存的带宽；线程数用性能核的个数。
fn memory_bandwidth(bytes: usize, threads: usize) -> f64 {
    const PASSES: usize = 5;
    const PROT_READ_WRITE: c_int = 0x1 | 0x2;
    const MAP_PRIVATE_ANON: c_int = 0x0002 | 0x1000;
    let (words, threads) = (bytes / 8, threads.max(1));
    if words == 0 {
        return 0.0;
    }
    // 用 mmap 要、munmap 还：量完这一块就真的还给系统，接着量 GPU 那一块时进程不同时占着两块
    // SAFETY: 匿名映射，长度就是下面切片的长度；用完 munmap
    let raw = unsafe { mmap(std::ptr::null_mut(), words * 8, PROT_READ_WRITE, MAP_PRIVATE_ANON, -1, 0) };
    if raw.is_null() || raw as isize == -1 {
        return 0.0;
    }
    // SAFETY: 这一块刚映射出来，页对齐，没有别人用
    let block = unsafe { std::slice::from_raw_parts_mut(raw.cast::<u64>(), words) };
    let chunk = words.div_ceil(threads);
    // 先写一遍：每一页都真的分到内存（不然读到的是同一张零页）
    std::thread::scope(|scope| {
        for (t, part) in block.chunks_mut(chunk).enumerate() {
            scope.spawn(move || part.iter_mut().enumerate().for_each(|(i, word)| *word = (t * chunk + i) as u64));
        }
    });
    let mut best = 0.0f64;
    for _ in 0..PASSES {
        let start = Instant::now();
        let total = std::thread::scope(|scope| {
            let sums: Vec<_> = block
                .chunks(chunk)
                .map(|part| scope.spawn(move || part.iter().fold(0u64, |sum, &word| sum.wrapping_add(word))))
                .collect();
            sums.into_iter().fold(0u64, |total, sum| total.wrapping_add(sum.join().unwrap_or(0)))
        });
        let seconds = start.elapsed().as_secs_f64();
        // 和要用上，不然编译器可以把读省掉
        if std::hint::black_box(total) != 0 && seconds > 0.0 {
            best = best.max((words * 8) as f64 / seconds);
        }
    }
    // SAFETY: 上面映射的那一块，之后不再用
    unsafe { munmap(raw, words * 8) };
    best
}

/// GPU 一侧的带宽：让 GPU 把一块 `bytes` 大的数组从头读到尾（求和），每秒读多少字节（几遍里最快的一遍）。
/// 模型的权重是 GPU 在读，所以出字的上限拿这个数算，不拿 CPU 那个。在工作线程上调；量完把那一块放掉。
fn gpu_bandwidth(bytes: usize) -> mlx_rt::Result<f64> {
    const PASSES: usize = 5;
    let count = bytes / 4;
    let block = Array::ones(&[count as i32], Dtype::Float32)?;
    block.eval()?;
    // 第一遍连编核带分配，不算
    block.sum(None, false)?.eval()?;
    let mut best = 0.0f64;
    for _ in 0..PASSES {
        let start = Instant::now();
        block.sum(None, false)?.eval()?;
        let seconds = start.elapsed().as_secs_f64();
        if seconds > 0.0 {
            best = best.max((count * 4) as f64 / seconds);
        }
    }
    drop(block);
    memory::clear_cache()?;
    Ok(best)
}

// ---- 模型 ----

fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    match sorted.len() {
        0 => 0.0,
        n if n % 2 == 1 => sorted[n / 2],
        n => (sorted[n / 2 - 1] + sorted[n / 2]) / 2.0,
    }
}

fn round(value: f64, places: i32) -> f64 {
    let scale = 10f64.powi(places);
    if value.is_finite() {
        (value * scale).round() / scale
    } else {
        0.0
    }
}

/// 专家混合（MoE）的模型每个 token 只走选中的几个专家，不读全部权重。返回（每次选几个，一共几个）；不是这种结构返回 `None`。
fn experts(config: &Value) -> Option<(u64, u64)> {
    let config = config.get("text_config").filter(|text| text.is_object()).unwrap_or(config);
    let total = config.get("num_experts").and_then(Value::as_u64)?;
    let active = match config.get("enable_moe_block") {
        Some(on) => on.as_bool().filter(|&on| on).and(config.get("top_k_experts"))?.as_u64()?,
        None => config.get("num_experts_per_tok")?.as_u64()?,
    };
    (active > 0 && total > active).then_some((active, total))
}

/// 出字时每个 token 读到多少字节：加载进内存的权重，去掉只查一行的输入词表。
/// 输入输出共用一张词表的模型（权重里没有单独的输出层）那张表就是输出层，每个 token 整个读一遍，要算。
fn read_bytes(loaded: usize, entries: &[weights::Entry]) -> usize {
    if !entries.iter().any(|entry| entry.name.contains("lm_head")) {
        return loaded;
    }
    let table: u64 =
        entries.iter().filter(|entry| entry.name.contains("embed_tokens")).map(|entry| entry.end - entry.begin).sum();
    loaded.saturating_sub(table as usize)
}

#[derive(Debug, PartialEq)]
enum Ceiling {
    /// 每秒最多出几个 token
    TokensPerSecond(f64),
    /// 这个式子不适用，为什么
    NotApplicable(String),
}

/// 单条出字的上限：GPU 一侧的带宽 ÷ 每个 token 读到的字节数。专家混合的模型每个 token 只读一部分，不适用。
fn ceiling(gpu_bandwidth: f64, read_bytes: usize, experts: Option<(u64, u64)>) -> Ceiling {
    if let Some((active, total)) = experts {
        return Ceiling::NotApplicable(format!(
            "mixture of experts: {active} of {total} experts per token, not all weights are read"
        ));
    }
    if gpu_bandwidth <= 0.0 || read_bytes == 0 {
        return Ceiling::NotApplicable("no bandwidth or weight size".into());
    }
    Ceiling::TokensPerSecond(gpu_bandwidth / read_bytes as f64)
}

/// 实测占上限多少，该怎么说。
fn verdict(fraction: f64) -> &'static str {
    if fraction > 1.0 {
        "Measured above the estimated ceiling: the ceiling is too low (the bandwidth was measured low, or a token reads less than assumed). Do not draw conclusions from it."
    } else if fraction >= 0.85 {
        "Already at the bandwidth: a single request gets faster only by reading less per token (smaller weights, fewer steps, several requests at once)."
    } else if fraction >= 0.5 {
        "Mostly bandwidth, but not at the ceiling: there is room in both reading the weights and the fixed cost of a step."
    } else {
        "Far from the bandwidth: the time goes to the fixed cost of each step, not to reading the weights."
    }
}

struct Measured {
    name: String,
    file_bytes: u64,
    read_bytes: usize,
    load_seconds: f64,
    prompt_tokens: usize,
    output_tokens: usize,
    runs: usize,
    /// 多 token 预测层在猜
    proposes: bool,
    prefill: Vec<f64>,
    first: Vec<f64>,
    decode: Vec<f64>,
    peak_bytes: usize,
    gpu_bandwidth: f64,
    experts: Option<(u64, u64)>,
}

/// 带模型那一段的结果：写进 JSON 的几项，和给人看的几行。
fn model_section(m: &Measured) -> (Map<String, Value>, Vec<String>) {
    let speed = median(&m.decode);
    let decoding = if m.proposes { "greedy, one request, multi-token prediction" } else { "greedy, one request" };
    let runs: Vec<f64> = m.decode.iter().map(|&rate| round(rate, 1)).collect();
    let mut report = Map::new();
    report.insert(
        "model".into(),
        json!({"name": m.name, "weights_gb": round(m.file_bytes as f64 / 1e9, 2), "read_per_token_gb": round(m.read_bytes as f64 / 1e9, 2),
               "load_seconds": round(m.load_seconds, 1)}),
    );
    report.insert(
        "run".into(),
        json!({"prompt_tokens": m.prompt_tokens, "output_tokens": m.output_tokens, "runs": m.runs, "decoding": decoding}),
    );
    report.insert(
        "result".into(),
        json!({"prefill_tokens_per_second": round(median(&m.prefill), 1), "first_token_seconds": round(median(&m.first), 3),
               "decode_tokens_per_second": round(speed, 1), "decode_tokens_per_second_runs": runs,
               "peak_memory_gb": round(m.peak_bytes as f64 / 1e9, 2)}),
    );
    let each: Vec<String> = m.decode.iter().map(|rate| format!("{rate:.1}")).collect();
    let mut lines = vec![
        format!(
            "Model: {}, weight files {:.2} GB, {:.2} GB read per decoded token, loaded in {:.1} s",
            m.name,
            m.file_bytes as f64 / 1e9,
            m.read_bytes as f64 / 1e9,
            m.load_seconds
        ),
        format!(
            "Prompt of {} tokens, {} tokens out, greedy, one request{}, median of {} runs:",
            m.prompt_tokens,
            m.output_tokens,
            if m.proposes { ", with multi-token prediction" } else { "" },
            m.runs
        ),
        format!("  prefill      {:.0} tokens/s", median(&m.prefill)),
        format!("  first token  {:.2} s", median(&m.first)),
        format!("  decode       {speed:.1} tokens/s (runs: {})", each.join(", ")),
        format!("  peak memory  {:.2} GB (as counted by MLX)", m.peak_bytes as f64 / 1e9),
    ];
    match ceiling(m.gpu_bandwidth, m.read_bytes, m.experts) {
        Ceiling::NotApplicable(why) => {
            report.insert("ceiling".into(), json!({"applies": false, "why": why}));
            lines.push(match m.experts {
                Some((active, total)) => {
                    format!("Decode ceiling: does not apply. This is a mixture-of-experts model: a token goes through {active} of {total} experts and does not read all the weights.")
                }
                None => "Decode ceiling: cannot be worked out.".into(),
            });
        }
        Ceiling::TokensPerSecond(top) => {
            let fraction = speed / top;
            report.insert(
                "ceiling".into(),
                json!({"applies": true, "decode_tokens_per_second": round(top, 1), "used_fraction": round(fraction, 2),
                       "how": "estimated: GPU bandwidth divided by bytes read per token (layers and output head; not the input embedding table, not unloaded weights)"}),
            );
            lines.push(format!(
                "Decode ceiling (estimate: GPU bandwidth / bytes read per token): {top:.1} tokens/s; measured is {:.0}% of it",
                fraction * 100.0
            ));
            lines.push(format!("  {}", verdict(fraction)));
        }
    }
    (report, lines)
}

/// 带模型的那一段：加载、预热、量 GPU 带宽、跑几遍。
fn measure_model(a: &Arguments, dir: &Path, block: usize) -> Result<Measured, String> {
    let began = Instant::now();
    let entries = weights::check_dir(dir)?;
    let config = std::fs::read_to_string(dir.join("config.json"))
        .ok()
        .and_then(|text| serde_json::from_str::<Value>(&text).ok());
    let local = Local::load(dir, PREFILL_STEP, None)?;
    let piece = local.text.encode(PASSAGE).map_err(|e| e.to_string())?;
    if piece.is_empty() {
        return Err("the tokenizer cannot encode the prompt".into());
    }
    local.run(piece[..piece.len().min(2)].to_vec(), 2, &[], 0, |_| {})?;
    let load_seconds = began.elapsed().as_secs_f64();
    // 在模型加载、预热以后量（和出字时的状态一样），在清内存峰值以前量：那一大块不算进后面的峰值
    let gpu_bandwidth = local.on_worker(move || gpu_bandwidth(block))?;
    let prompt: Vec<u32> = piece.iter().copied().cycle().take(a.prompt_tokens).collect();
    local.on_worker(memory::reset_peak)?;
    let mut measured = Measured {
        name: dir.file_name().map(|name| name.to_string_lossy().into_owned()).unwrap_or_default(),
        file_bytes: weights::total_bytes(dir),
        read_bytes: read_bytes(local.weight_bytes, &entries),
        load_seconds,
        prompt_tokens: a.prompt_tokens,
        output_tokens: a.output_tokens,
        runs: a.runs,
        proposes: local.proposes,
        prefill: Vec::new(),
        first: Vec::new(),
        decode: Vec::new(),
        peak_bytes: 0,
        gpu_bandwidth,
        experts: config.as_ref().and_then(experts),
    };
    for run in 0..a.runs {
        let result = local.run(prompt.clone(), a.output_tokens as u32, &[], 1 + run as u64, |_| {})?;
        if result.tokens.len() != a.output_tokens {
            return Err(format!("asked for {} tokens, got {}", a.output_tokens, result.tokens.len()));
        }
        measured.prefill.push(result.prompt_rate(a.prompt_tokens));
        measured.first.push(result.first.as_secs_f64());
        measured.decode.push(result.decode_rate());
        local.on_worker(memory::clear_cache)?;
    }
    measured.peak_bytes = local.on_worker(memory::peak)?;
    Ok(measured)
}

pub fn run(args: &[String]) -> Result<(), (u8, String)> {
    let a = arguments(args).map_err(|e| (2, format!("{e}\n{USAGE}")))?;
    let failed = |e: String| (1u8, e);
    let m = machine();
    let memory_gb = (m.memory_bytes as f64 / (1u64 << 30) as f64).round() as u64;
    let mut report = Map::new();
    report.insert("engine".into(), json!(format!("{VERSION} (mlx-rt)")));
    report.insert(
        "machine".into(),
        json!({"chip": m.chip, "model": m.model, "memory_gb": memory_gb, "performance_cores": m.performance_cores,
               "cores": m.cores, "macos": m.macos, "thermal_state": m.thermal}),
    );
    let mut lines = vec![
        format!("Luoke Engine {VERSION} (mlx-rt)"),
        format!(
            "Machine: {}, {memory_gb} GB, macOS {}{}",
            m.chip,
            m.macos,
            if m.thermal == "nominal" { String::new() } else { format!(", thermal state {}", m.thermal) }
        ),
    ];
    // 块取 2 GB，内存小的机器取物理内存的 1/16：不把机器逼到换页。CPU 那一块量完就还，再量 GPU 那一块，两块不同时占着
    let block = (2usize << 30).min((m.memory_bytes / 16) as usize);
    let threads = m.performance_cores.max(1);
    let bandwidth = memory_bandwidth(block, threads);
    report.insert(
        "memory_bandwidth".into(),
        json!({"gb_per_second": round(bandwidth / 1e9, 1), "block_gb": round(block as f64 / 1e9, 2), "threads": threads,
               "how": "measured: sequential read, performance cores"}),
    );
    lines.push(format!(
        "Memory bandwidth from the CPU (measured, {threads} threads reading {:.1} GB in order): {:.0} GB/s",
        block as f64 / 1e9,
        bandwidth / 1e9
    ));
    let (gpu, measured) = match &a.model_dir {
        None => {
            let worker = Worker::spawn("bench").map_err(|e| failed(e.to_string()))?;
            (worker.run(move || gpu_bandwidth(block)).map_err(|e| failed(e.to_string()))?, None)
        }
        Some(dir) => {
            let measured = measure_model(&a, dir, block).map_err(failed)?;
            (measured.gpu_bandwidth, Some(measured))
        }
    };
    report.insert(
        "gpu_bandwidth".into(),
        json!({"gb_per_second": round(gpu / 1e9, 1), "block_gb": round(block as f64 / 1e9, 2), "how": "measured: GPU sums one array"}),
    );
    lines.push(format!(
        "Memory bandwidth from the GPU (measured, summing an array of {:.1} GB): {:.0} GB/s",
        block as f64 / 1e9,
        gpu / 1e9
    ));
    if let Some(measured) = &measured {
        let (section, more) = model_section(measured);
        report.extend(section);
        lines.extend(more);
    }
    if !a.json {
        lines.iter().for_each(|line| println!("{line}"));
        println!("\nPaste the line below when reporting:");
    }
    println!("{}", Value::Object(report));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(args: &[&str]) -> Result<Arguments, String> {
        arguments(&args.iter().map(|s| s.to_string()).collect::<Vec<_>>())
    }

    #[test]
    fn the_arguments_have_defaults_and_ranges() {
        assert_eq!(
            parse(&[]).unwrap(),
            Arguments { model_dir: None, prompt_tokens: 1024, output_tokens: 128, runs: 3, json: false }
        );
        let a =
            parse(&["--model-dir", "/m", "--prompt-tokens", "128", "--output-tokens", "32", "--runs", "1", "--json"])
                .unwrap();
        assert_eq!(
            a,
            Arguments { model_dir: Some("/m".into()), prompt_tokens: 128, output_tokens: 32, runs: 1, json: true }
        );
        for bad in [
            &["--output-tokens", "31"][..],
            &["--prompt-tokens", "1"],
            &["--runs", "0"],
            &["--runs", "21"],
            &["--runs"],
            &["--nope"],
        ] {
            assert!(parse(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn the_median_and_rounding() {
        assert_eq!(median(&[]), 0.0);
        assert_eq!(median(&[3.0, 1.0, 2.0]), 2.0);
        assert_eq!(median(&[4.0, 1.0, 2.0, 3.0]), 2.5);
        assert_eq!(round(2.26, 1).to_string(), "2.3");
        assert_eq!(round(f64::NAN, 1), 0.0);
    }

    #[test]
    fn mixtures_of_experts_are_recognized_by_their_configuration() {
        let gemma = json!({"text_config": {"enable_moe_block": true, "num_experts": 128, "top_k_experts": 8}});
        assert_eq!(experts(&gemma), Some((8, 128)));
        let off = json!({"text_config": {"enable_moe_block": false, "num_experts": 128, "top_k_experts": 8}});
        assert_eq!(experts(&off), None);
        let qwen4 = json!({"text_config": {"num_experts": 256, "num_experts_per_tok": 8}});
        assert_eq!(experts(&qwen4), Some((8, 256)));
        assert_eq!(experts(&json!({"num_experts": 4, "num_experts_per_tok": 4})), None);
        assert_eq!(experts(&json!({"hidden_size": 1024})), None);
    }

    fn entry(name: &str, bytes: u64) -> weights::Entry {
        weights::Entry { name: name.into(), dtype: "U32".into(), shape: vec![bytes], begin: 0, end: bytes }
    }

    /// 输入词表只查一行，不算；输入输出共用一张表时那张表就是输出层，要算。
    #[test]
    fn the_input_table_is_not_read_per_token_unless_it_is_the_output_head() {
        let tied = [entry("model.embed_tokens.weight", 100), entry("model.layers.0.w", 50)];
        assert_eq!(read_bytes(150, &tied), 150);
        let separate = [
            entry("model.embed_tokens.weight", 100),
            entry("model.embed_tokens.scales", 10),
            entry("lm_head.weight", 100),
            entry("model.layers.0.w", 50),
        ];
        assert_eq!(read_bytes(260, &separate), 150);
        assert_eq!(read_bytes(50, &separate), 0);
    }

    #[test]
    fn the_ceiling_is_bandwidth_over_bytes_read_per_token() {
        assert_eq!(ceiling(100e9, 5_000_000_000, None), Ceiling::TokensPerSecond(20.0));
        assert!(
            matches!(ceiling(100e9, 5_000_000_000, Some((8, 128))), Ceiling::NotApplicable(why) if why.contains("8 of 128"))
        );
        assert!(matches!(ceiling(0.0, 5, None), Ceiling::NotApplicable(_)));
        assert!(matches!(ceiling(1.0, 0, None), Ceiling::NotApplicable(_)));
        assert!(verdict(1.2).contains("the ceiling is too low"));
        assert!(verdict(0.9).contains("Already at the bandwidth"));
        assert!(verdict(0.6).contains("not at the ceiling"));
        assert!(verdict(0.2).contains("Far from the bandwidth"));
    }

    fn measured(experts: Option<(u64, u64)>, proposes: bool) -> Measured {
        Measured {
            name: "m".into(),
            file_bytes: 6_000_000_000,
            read_bytes: 5_000_000_000,
            load_seconds: 1.23,
            prompt_tokens: 1024,
            output_tokens: 128,
            runs: 3,
            proposes,
            prefill: vec![900.0, 1000.0, 1100.0],
            first: vec![1.1, 1.0, 0.9],
            decode: vec![11.0, 10.0, 12.0],
            peak_bytes: 7_000_000_000,
            gpu_bandwidth: 100e9,
            experts,
        }
    }

    /// 量到的数各接到了结果里的哪一项。
    #[test]
    fn the_model_section_reports_medians_and_the_ceiling() {
        let (report, lines) = model_section(&measured(None, false));
        assert_eq!(
            report["model"],
            json!({"name": "m", "weights_gb": 6.0, "read_per_token_gb": 5.0, "load_seconds": 1.2})
        );
        assert_eq!(
            report["run"],
            json!({"prompt_tokens": 1024, "output_tokens": 128, "runs": 3, "decoding": "greedy, one request"})
        );
        assert_eq!(report["result"]["prefill_tokens_per_second"], json!(1000.0));
        assert_eq!(report["result"]["first_token_seconds"], json!(1.0));
        assert_eq!(report["result"]["decode_tokens_per_second"], json!(11.0));
        assert_eq!(report["result"]["decode_tokens_per_second_runs"], json!([11.0, 10.0, 12.0]));
        assert_eq!(report["result"]["peak_memory_gb"], json!(7.0));
        assert_eq!(report["ceiling"]["applies"], json!(true));
        assert_eq!(report["ceiling"]["decode_tokens_per_second"], json!(20.0));
        assert_eq!(report["ceiling"]["used_fraction"], json!(0.55));
        assert!(lines.iter().any(|line| line.contains("20.0 tokens/s; measured is 55% of it")));
        assert!(lines.iter().any(|line| line.contains("decode       11.0 tokens/s (runs: 11.0, 10.0, 12.0)")));

        let (report, lines) = model_section(&measured(Some((8, 128)), true));
        assert_eq!(report["ceiling"]["applies"], json!(false));
        assert_eq!(report["run"]["decoding"], json!("greedy, one request, multi-token prediction"));
        assert!(lines.iter().any(|line| line.contains("8 of 128 experts")));
    }

    /// 机器那几项读得到（芯片、内存、核数、系统版本）；温度状态是四档里的一档或者读不到。
    #[test]
    fn the_machine_is_read_from_the_system() {
        let m = machine();
        assert!(m.memory_bytes > 1 << 30 && m.cores >= 1 && m.performance_cores >= 1 && m.performance_cores <= m.cores);
        assert!(m.chip != "unknown" && m.model != "unknown");
        assert!(m.macos.split('.').count() >= 2, "{}", m.macos);
        assert!(["nominal", "fair", "serious", "critical", "unknown"].contains(&m.thermal));
    }

    #[test]
    fn the_memory_bandwidth_of_a_small_block_is_measured() {
        assert!(memory_bandwidth(64 << 20, 2) > 0.0);
        assert_eq!(memory_bandwidth(0, 2), 0.0);
    }
}
