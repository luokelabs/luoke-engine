//! 下载清单里的模型：从 Hugging Face 取、核 SHA-256、放进模型目录。带 `--tray` 的看护进程做，引擎自己不联网。
//!
//! 能下载的只有 [`CATALOG`] 里的：每个模型定在仓库的一个提交上，每个文件的大小和 SHA-256 都写在这里。文件由系统的
//! `/usr/bin/curl` 取，先放在 `<模型目录>/.downloads/<名字>/`（引擎不认这个目录），一个文件取完、大小和 SHA-256 都对上才去掉
//! `.partial` 的后缀；全部对上以后整个目录改名成 `<模型目录>/<名字>`，引擎看不到取了一半的模型。断了、取消了、退出了，取到的
//! 留着，下次接着取。

use std::collections::HashMap;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use crate::images::Sha256;
use crate::tray::l;

/// 清单里的一个文件
pub struct File {
    pub name: &'static str,
    pub size: u64,
    /// 十六进制小写
    pub sha256: &'static str,
}

/// 清单里的一个模型：Hugging Face 上一个仓库的一个提交
pub struct Model {
    /// 模型目录里的名字
    pub id: &'static str,
    pub repo: &'static str,
    pub revision: &'static str,
    pub license: &'static str,
    pub files: &'static [File],
}

impl Model {
    pub fn bytes(&self) -> u64 {
        self.files.iter().map(|file| file.size).sum()
    }
}

pub const HUB: &str = "https://huggingface.co";
/// 换一个取文件的地址（镜像）：这个环境变量，或者 `B/tray.json` 的 `hf_endpoint`。要 `https://` 开头，不是就不认
pub const HUB_ENV: &str = "HF_ENDPOINT";
/// 还没取完的模型放在模型目录下的这个目录里
pub const STAGING: &str = ".downloads";
const PARTIAL: &str = ".partial";
const CURL: &str = "/usr/bin/curl";
/// 一个文件最多连着试几次都没有多取到一个字节
const TRIES: usize = 5;
const PAUSE: Duration = Duration::from_secs(3);
const LOOK: Duration = Duration::from_millis(250);
/// 取完以后盘上至少还要剩这么多
const SPARE: u64 = 2 << 30;

/// 从哪儿取：环境变量和配置里写的 `https://` 地址，都没有就是 [`HUB`]。
pub fn hub(env: Option<&str>, configured: Option<&str>) -> String {
    let given = [env, configured].into_iter().flatten().map(|given| given.trim().trim_end_matches('/'));
    let mut given = given;
    given.find(|given| given.starts_with("https://") && given.len() > 8).unwrap_or(HUB).to_string()
}

/// 一个模型取到哪一步了
#[derive(Clone, Debug, PartialEq)]
pub enum Stage {
    /// 在取：已经有这么多字节；`checking` 是正在核一个文件的 SHA-256
    Fetching { done: u64, checking: bool },
    /// 没取成，为什么
    Failed(String),
}

#[derive(Default)]
struct Job {
    stage: Option<Stage>,
    child: Option<Child>,
    cancelled: bool,
    running: bool,
}

/// 各个模型的下载：界面的线程和取文件的线程都看
#[derive(Default)]
pub struct Downloads {
    jobs: Mutex<HashMap<String, Job>>,
}

impl Downloads {
    /// 各个模型现在的样子（没在取、也没失败过的不在里面）
    pub fn stages(&self) -> HashMap<String, Stage> {
        let jobs = self.jobs.lock().unwrap();
        jobs.iter().filter_map(|(id, job)| Some((id.clone(), job.stage.clone()?))).collect()
    }

    /// 取消一个：停掉它的 curl，取到的留着。
    pub fn cancel(&self, id: &str) {
        if let Some(job) = self.jobs.lock().unwrap().get_mut(id) {
            job.cancelled = true;
            if let Some(child) = job.child.as_mut() {
                let _ = child.kill();
            }
        }
    }

    /// 进程要结束了：全部取消。
    pub fn cancel_all(&self) {
        let ids: Vec<String> = self.jobs.lock().unwrap().keys().cloned().collect();
        for id in ids {
            self.cancel(&id);
        }
    }

    fn cancelled(&self, id: &str) -> bool {
        self.jobs.lock().unwrap().get(id).is_some_and(|job| job.cancelled)
    }

    fn set(&self, id: &str, stage: Stage) {
        if let Some(job) = self.jobs.lock().unwrap().get_mut(id) {
            job.stage = Some(stage);
        }
    }

    /// 占上这个模型：已经在取的占不上。
    fn claim(&self, id: &str) -> bool {
        let mut jobs = self.jobs.lock().unwrap();
        let job = jobs.entry(id.to_string()).or_default();
        if job.running {
            return false;
        }
        *job = Job { stage: Some(Stage::Fetching { done: 0, checking: false }), running: true, ..Job::default() };
        true
    }
}

/// 为什么停下
enum Stop {
    Cancelled,
    Failed(String),
}

fn failed(zh: &str, en: &str, detail: impl std::fmt::Display) -> Stop {
    Stop::Failed(format!("{}{detail}", l(zh, en)))
}

/// `<模型目录>/.downloads/<名字>`
pub fn staging(model_dir: &Path, id: &str) -> PathBuf {
    model_dir.join(STAGING).join(id)
}

/// 这个模型已经取到盘上多少字节（核过的文件算整个，取了一半的算取到的）。
pub fn staged(model: &Model, model_dir: &Path) -> u64 {
    let dir = staging(model_dir, model.id);
    let len = |name: String| fs::metadata(dir.join(name)).map_or(0, |found| found.len());
    model
        .files
        .iter()
        .map(|file| match len(file.name.to_string()) {
            0 => len(format!("{}{PARTIAL}", file.name)).min(file.size),
            _ => file.size,
        })
        .sum()
}

/// 一个文件的 SHA-256，十六进制小写。`go_on` 说不用再算时是 None。
fn digest(path: &Path, go_on: &dyn Fn() -> bool) -> std::io::Result<Option<String>> {
    let mut file = fs::File::open(path)?;
    let mut hash = Sha256::default();
    let mut buffer = vec![0u8; 1 << 20];
    loop {
        if !go_on() {
            return Ok(None);
        }
        match file.read(&mut buffer)? {
            0 => break,
            read => hash.update(&buffer[..read]),
        }
    }
    Ok(Some(hash.finish().iter().map(|byte| format!("{byte:02x}")).collect()))
}

/// 文件在 `hub` 上的地址
pub fn url(hub: &str, model: &Model, file: &File) -> String {
    format!("{hub}/{}/resolve/{}/{}", model.repo, model.revision, file.name)
}

/// 起一个 curl 接着取一个文件，等它结束；这当中照盘上的大小报进度。返回它退出时说的话（成了是 None）。
fn curl(downloads: &Downloads, id: &str, from: &str, to: &Path, before: u64) -> Result<Option<String>, Stop> {
    // 只走 HTTPS（测试里取本机的文件）；不读用户的 ~/.curlrc
    let protocols = if cfg!(test) { "=file" } else { "=https" };
    let mut command = Command::new(CURL);
    command.args(["--disable", "--fail", "--location", "--silent", "--show-error"]);
    command.args(["--proto", protocols, "--proto-redir", protocols]);
    command.args(["--connect-timeout", "30", "--speed-limit", "1024", "--speed-time", "60"]);
    command.args(["--continue-at", "-", "--output"]).arg(to).arg(from);
    command.stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::piped());
    let child = command.spawn().map_err(|why| failed("起不了 curl：", "cannot start curl: ", why))?;
    {
        let mut jobs = downloads.jobs.lock().unwrap();
        let job = jobs.get_mut(id).expect("占上了的");
        job.child = Some(child);
        if job.cancelled {
            // 起之前刚好取消了：`cancel` 没赶上停它
            let _ = job.child.as_mut().map(Child::kill);
        }
    }
    let ended = loop {
        thread::sleep(LOOK);
        let got = fs::metadata(to).map_or(0, |found| found.len());
        let mut jobs = downloads.jobs.lock().unwrap();
        let job = jobs.get_mut(id).expect("占上了的");
        job.stage = Some(Stage::Fetching { done: before + got, checking: false });
        match job.child.as_mut().expect("刚放进去的").try_wait() {
            Ok(None) => {}
            ended => break (ended, job.child.take().expect("刚放进去的")),
        }
    };
    let (status, mut child) = ended;
    let mut said = String::new();
    if let Some(mut errors) = child.stderr.take() {
        let _ = errors.read_to_string(&mut said);
    }
    if downloads.cancelled(id) {
        return Err(Stop::Cancelled);
    }
    match status {
        Ok(Some(status)) if status.success() => Ok(None),
        _ => Ok(Some(said.lines().last().unwrap_or("curl").trim().to_string())),
    }
}

/// 取一个模型，从头到尾。`free` 是模型目录所在的卷上还能用多少字节。
fn fetch(
    downloads: &Downloads,
    model: &Model,
    model_dir: &Path,
    hub: &str,
    free: &dyn Fn(&Path) -> Option<u64>,
) -> Result<(), Stop> {
    let placed = model_dir.join(model.id);
    if placed.exists() {
        return Err(failed("模型目录里已经有 ", "the model folder already has ", model.id));
    }
    let dir = staging(model_dir, model.id);
    fs::create_dir_all(&dir).map_err(|why| failed("建不了目录：", "cannot create the folder: ", why))?;
    let missing = model.bytes() - staged(model, model_dir);
    if let Some(short) = free(model_dir).and_then(|free| (missing + SPARE).checked_sub(free)).filter(|short| *short > 0)
    {
        let gib = short as f64 / (1u64 << 30) as f64;
        return Err(Stop::Failed(format!(
            "{}{gib:.1} GB",
            l("磁盘空间不够，还差 ", "not enough disk space, short by ")
        )));
    }
    let mut before = 0;
    for file in model.files {
        let whole = dir.join(file.name);
        let partial = dir.join(format!("{}{PARTIAL}", file.name));
        if fs::metadata(&whole).is_ok_and(|found| found.len() == file.size) {
            before += file.size;
            continue;
        }
        let have = || fs::metadata(&partial).map_or(0, |found| found.len());
        if have() > file.size {
            let _ = fs::remove_file(&partial);
        }
        let mut idle = 0;
        while have() < file.size {
            let had = have();
            let said = curl(downloads, model.id, &url(hub, model, file), &partial, before)?;
            idle = if have() > had { 0 } else { idle + 1 };
            // 没取够：多取到了就接着取；连着几次一个字节都没多，照 curl 说的停下
            if have() < file.size && idle >= TRIES {
                let said = said.unwrap_or_else(|| l("文件比清单里的短", "the file is shorter than listed").to_string());
                return Err(failed("", "", format!("{}: {said}", file.name)));
            }
            if have() < file.size {
                thread::sleep(if cfg!(test) { Duration::ZERO } else { PAUSE });
            }
            if downloads.cancelled(model.id) {
                return Err(Stop::Cancelled);
            }
        }
        downloads.set(model.id, Stage::Fetching { done: before + file.size, checking: true });
        let found = digest(&partial, &|| !downloads.cancelled(model.id));
        let found = found.map_err(|why| failed("读不了取到的文件：", "cannot read the fetched file: ", why))?;
        let Some(found) = found else { return Err(Stop::Cancelled) };
        if have() != file.size || found != file.sha256 {
            // 对不上的不留：下次从头取这一个
            let _ = fs::remove_file(&partial);
            return Err(failed("校验没有通过：", "verification failed: ", file.name));
        }
        fs::rename(&partial, &whole).map_err(|why| failed("放不进目录：", "cannot place the file: ", why))?;
        before += file.size;
    }
    fs::rename(&dir, &placed).map_err(|why| failed("放不进模型目录：", "cannot place the model: ", why))?;
    // 空了才拿得掉；里面还有别的模型在取就留着
    let _ = fs::remove_dir(model_dir.join(STAGING));
    Ok(())
}

/// [`fetch`]，结果记进 `downloads`：成了、取消了都把这个模型的记录拿掉，没成留下原因。已经在取的不再起。
pub fn run(downloads: &Downloads, model: &Model, model_dir: &Path, hub: &str, free: &dyn Fn(&Path) -> Option<u64>) {
    if !downloads.claim(model.id) {
        return;
    }
    let ended = fetch(downloads, model, model_dir, hub, free);
    let mut jobs = downloads.jobs.lock().unwrap();
    match ended {
        Ok(()) | Err(Stop::Cancelled) => {
            jobs.remove(model.id);
        }
        Err(Stop::Failed(why)) => {
            eprintln!("luoke-engine: download {}: {why}", model.id);
            jobs.insert(model.id.to_string(), Job { stage: Some(Stage::Failed(why)), ..Job::default() });
        }
    }
}

/// 另起一个线程做 [`run`]：界面不等它。
pub fn start(downloads: Arc<Downloads>, model: &'static Model, model_dir: PathBuf, hub: String) {
    thread::spawn(move || run(&downloads, model, &model_dir, &hub, &crate::available_bytes));
}

/// 在取的模型一共取到百分之几；没有在取的是 None。
pub fn percent(catalog: &[Model], stages: &HashMap<String, Stage>) -> Option<u64> {
    let fetching = catalog.iter().filter_map(|model| match stages.get(model.id) {
        Some(Stage::Fetching { done, .. }) => Some((*done, model.bytes())),
        _ => None,
    });
    let (done, total) = fetching.fold((0, 0), |sum, one| (sum.0 + one.0, sum.1 + one.1));
    (total > 0).then(|| done * 100 / total)
}

/// 清单里叫这个名字的模型
pub fn listed(id: &str) -> Option<&'static Model> {
    CATALOG.iter().find(|model| model.id == id)
}

/// 能下载的模型：引擎完整支持的 Qwen4 量化版。大小和 SHA-256 是仓库在 `revision` 那个提交上的。
pub const CATALOG: &[Model] = &[
    Model {
        id: "Qwen4-35B-A3B-oQ3e-mtp",
        repo: "mlx-community/Qwen4-35B-A3B-oQ3e-mtp",
        revision: "95e250a45e26d247056b33964ccea908bc3ac1cf",
        license: "Apache-2.0",
        files: &[
            File {
                name: "README.md",
                size: 3417,
                sha256: "885ee8ab9c56050c335f0d19e825cf362ae6dbd2977f53da24a1a443b36b52f8",
            },
            File {
                name: "config.json",
                size: 220766,
                sha256: "8bba34b6e1de72d0c1f3bf350d4e24379e9443bf75c03e3ffcc641d2d8973fc4",
            },
            File {
                name: "encoding_qwen4.py",
                size: 32745,
                sha256: "65b904c1196040fce39387469b9c94a80d005a031eef441fdcdc282f2ee50ad7",
            },
            File {
                name: "generation_config.json",
                size: 201,
                sha256: "fd7aeda4b1c5c23c80381ab32a06bde66a1da9a0266a3ae75eff7395c83a09fc",
            },
            File {
                name: "model-00001-of-00007.safetensors",
                size: 5000135784,
                sha256: "d749c002f404a445dbd02fcdd0de66b3511291c625665106d76769b2c1ed881a",
            },
            File {
                name: "model-00002-of-00007.safetensors",
                size: 5000135846,
                sha256: "9c2b2d23c48f885b2bb222a4fffdb5ccd239e52582b7fd2ec815a3d6c2d545ec",
            },
            File {
                name: "model-00003-of-00007.safetensors",
                size: 5006826041,
                sha256: "07ee530fda53dc4b268f68005438b9f1ce0aec0d898bc1c8c740fa2cf30183e9",
            },
            File {
                name: "model-00004-of-00007.safetensors",
                size: 5060956511,
                sha256: "4896be157f17f4fd25e886c1ef2ccc72a20774af39c73ed513b3c6538d14ddd0",
            },
            File {
                name: "model-00005-of-00007.safetensors",
                size: 5049960244,
                sha256: "5f405d27b1cb60e5f8ea4dfa2602331280ff482914a81055f9768f88418bcb19",
            },
            File {
                name: "model-00006-of-00007.safetensors",
                size: 5049960230,
                sha256: "243e774c42931307641a87ca906c925d1d3da675649bdded8c06fbf79788e8b1",
            },
            File {
                name: "model-00007-of-00007.safetensors",
                size: 687867807,
                sha256: "8fa835e4d000d8df348720243982364a7fc80685bfecbe3da9e80e975bf4191d",
            },
            File {
                name: "model.safetensors.index.json",
                size: 351614,
                sha256: "f9ee3f3968bc95d3b30fe86ea11dc5434c5214643f1c67db0cdbe386751df7fe",
            },
            File {
                name: "oq_imatrix_report.json",
                size: 57825,
                sha256: "4748cb6ff2c81aef1193450b2c9c216b89086adcb97fc4a7611b7342d2000cf7",
            },
            File {
                name: "preprocessor_config.json",
                size: 476,
                sha256: "87f21cf5bc2c54d3932ae6f9c1a7a7bae4fa08f622a78b92242ff291f1aaad3b",
            },
            File {
                name: "processing_qwen4.py",
                size: 31336,
                sha256: "8dc71255f89c3011b1b5ff58fc273b924c758a7cc08b80655a319d41b582bef8",
            },
            File {
                name: "processor_config.json",
                size: 132,
                sha256: "7d9a7834fe6f1b1510142f99002d51cef1654761976925642f08997b4dc276af",
            },
            File {
                name: "qwen4_detector.py",
                size: 7781,
                sha256: "c2d6667ed07497bda43030ad7e5b971d5248dd36a1e95f85fa2d80c8f42c3e05",
            },
            File {
                name: "tiktoken.model",
                size: 4827458,
                sha256: "0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315",
            },
            File {
                name: "tokenization_qwen4.py",
                size: 14766,
                sha256: "ce4252e2cbc736892abbb28b20270c3aa72246c42699367d926de1128e6eaa18",
            },
            File {
                name: "tokenizer_config.json",
                size: 7334,
                sha256: "905ca410d792e6ac350c8b3047f49ea51ab5e9a2e83f054226a68cf458112d15",
            },
            File {
                name: "video_preprocessor_config.json",
                size: 471,
                sha256: "c84e9c5e79d3d05b7cdd19362a03d9b41cc1cc1af4c41b7ddabe399c1628a85a",
            },
        ],
    },
    Model {
        id: "Qwen4-35B-A3B-oQ4e-mtp",
        repo: "mlx-community/Qwen4-35B-A3B-oQ4e-mtp",
        revision: "b2ba2a33a33b9885ec2795ad418bcf54735499d1",
        license: "Apache-2.0",
        files: &[
            File {
                name: "README.md",
                size: 3289,
                sha256: "669e0723c9d9442d5c0bbebcd984819373ea58015104c531161176523eb65d67",
            },
            File {
                name: "config.json",
                size: 220062,
                sha256: "bdbe3b2d72d1a5b32b0b11a5a71ab9330631c150ce9cdf7b1cbd3731efed9066",
            },
            File {
                name: "encoding_qwen4.py",
                size: 32745,
                sha256: "65b904c1196040fce39387469b9c94a80d005a031eef441fdcdc282f2ee50ad7",
            },
            File {
                name: "generation_config.json",
                size: 201,
                sha256: "fd7aeda4b1c5c23c80381ab32a06bde66a1da9a0266a3ae75eff7395c83a09fc",
            },
            File {
                name: "model-00001-of-00007.safetensors",
                size: 5000135784,
                sha256: "d749c002f404a445dbd02fcdd0de66b3511291c625665106d76769b2c1ed881a",
            },
            File {
                name: "model-00002-of-00007.safetensors",
                size: 5000135846,
                sha256: "9c2b2d23c48f885b2bb222a4fffdb5ccd239e52582b7fd2ec815a3d6c2d545ec",
            },
            File {
                name: "model-00003-of-00007.safetensors",
                size: 5014005763,
                sha256: "0fda9faa3bcf485eb7c676294b5b88cf83dd4e8a2385f293c377e870e6d0d001",
            },
            File {
                name: "model-00004-of-00007.safetensors",
                size: 5101663561,
                sha256: "6463c22d60f71386efdaefb2d4619db59d13aba891c55fa20a0ea5863f9c86e2",
            },
            File {
                name: "model-00005-of-00007.safetensors",
                size: 5133842457,
                sha256: "398b835c63e2382fc350f63aa31cfd74da78064909a8f0e9187ea293cffae585",
            },
            File {
                name: "model-00006-of-00007.safetensors",
                size: 5133842480,
                sha256: "cb1198bca2c9e9448fcef45f9d5b4efd3fc17fad81783276f65d007679830ed2",
            },
            File {
                name: "model-00007-of-00007.safetensors",
                size: 4831851600,
                sha256: "29afb6d6f9b8b9bef04a12fd10824026c6adbbc14014b224c8fe2f6365de112d",
            },
            File {
                name: "model.safetensors.index.json",
                size: 351614,
                sha256: "5ace46422784a7c05e4b43015ebf009035139efcc2fdd12793c74dfff4ece333",
            },
            File {
                name: "oq_imatrix_report.json",
                size: 57825,
                sha256: "d61d80bde24c284fa029944dcc637e34ca60126537476193c47c960e35dfc21c",
            },
            File {
                name: "preprocessor_config.json",
                size: 476,
                sha256: "87f21cf5bc2c54d3932ae6f9c1a7a7bae4fa08f622a78b92242ff291f1aaad3b",
            },
            File {
                name: "processing_qwen4.py",
                size: 31336,
                sha256: "8dc71255f89c3011b1b5ff58fc273b924c758a7cc08b80655a319d41b582bef8",
            },
            File {
                name: "processor_config.json",
                size: 132,
                sha256: "7d9a7834fe6f1b1510142f99002d51cef1654761976925642f08997b4dc276af",
            },
            File {
                name: "qwen4_detector.py",
                size: 7781,
                sha256: "c2d6667ed07497bda43030ad7e5b971d5248dd36a1e95f85fa2d80c8f42c3e05",
            },
            File {
                name: "tiktoken.model",
                size: 4827458,
                sha256: "0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315",
            },
            File {
                name: "tokenization_qwen4.py",
                size: 14766,
                sha256: "ce4252e2cbc736892abbb28b20270c3aa72246c42699367d926de1128e6eaa18",
            },
            File {
                name: "tokenizer_config.json",
                size: 7334,
                sha256: "905ca410d792e6ac350c8b3047f49ea51ab5e9a2e83f054226a68cf458112d15",
            },
            File {
                name: "video_preprocessor_config.json",
                size: 471,
                sha256: "c84e9c5e79d3d05b7cdd19362a03d9b41cc1cc1af4c41b7ddabe399c1628a85a",
            },
        ],
    },
];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::images::sha256;

    fn hex(data: &[u8]) -> &'static str {
        Box::leak(sha256(data).iter().map(|byte| format!("{byte:02x}")).collect::<String>().into_boxed_str())
    }

    /// 清单本身：名字不带路径，SHA-256 是 64 位十六进制小写，每个模型有 config.json，提交号是完整的
    #[test]
    fn the_catalog_is_well_formed() {
        assert_eq!(CATALOG.len(), 2);
        for model in CATALOG {
            assert!(model.repo.ends_with(model.id) && model.revision.len() == 40, "{}", model.id);
            assert!(model.files.iter().any(|file| file.name == "config.json"));
            for file in model.files {
                assert!(!file.name.contains(['/', '\\']) && !file.name.starts_with('.'), "{}", file.name);
                assert!(file.size > 0 && file.sha256.len() == 64, "{}", file.name);
                assert!(file.sha256.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)), "{}", file.name);
            }
        }
        let first = &CATALOG[0];
        assert_eq!(
            url(HUB, first, &first.files[0]),
            format!(
                "https://huggingface.co/mlx-community/{}/resolve/{}/{}",
                first.id, first.revision, first.files[0].name
            )
        );
        assert_eq!(listed(first.id).map(|model| model.id), Some(first.id));
        assert!(listed("nothing").is_none());
        assert_eq!(hub(None, None), HUB);
        assert_eq!(hub(Some("https://mirror.example/"), Some("https://other.example")), "https://mirror.example");
        assert_eq!(hub(Some("http://plain.example"), Some(" https://other.example ")), "https://other.example");
        assert_eq!(hub(Some("https://"), None), HUB);
    }

    /// 用系统的 curl 从本机的目录取一个两个文件的模型：取完放进模型目录；取了一半的接着取；内容对不上的不放进去；
    /// 盘不够不开始；取消了记录拿掉、取到的留着
    #[test]
    fn a_model_is_fetched_checked_and_placed() {
        crate::tray::speak_here(crate::tray::Lang::En);
        let root = std::env::temp_dir().join(format!("luoke-engine-fetch-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let (source, models) = (root.join("hub/org/tiny/resolve/abc"), root.join("models"));
        fs::create_dir_all(&source).unwrap();
        fs::create_dir_all(&models).unwrap();
        let weights: Vec<u8> = (0..300_000u32).flat_map(|n| n.to_le_bytes()).collect();
        fs::write(source.join("config.json"), b"{}").unwrap();
        fs::write(source.join("model.safetensors"), &weights).unwrap();
        let files: &'static [File] = Box::leak(Box::new([
            File { name: "config.json", size: 2, sha256: hex(b"{}") },
            File { name: "model.safetensors", size: weights.len() as u64, sha256: hex(&weights) },
        ]));
        let tiny = Model { id: "tiny", repo: "org/tiny", revision: "abc", license: "MIT", files };
        let from = format!("file://{}", root.join("hub").display());
        let plenty = |_: &Path| Some(u64::MAX);
        let downloads = Downloads::default();
        let total = tiny.bytes();

        // 盘不够：不开始，说差多少
        run(&downloads, &tiny, &models, &from, &|_| Some(SPARE));
        let stages = downloads.stages();
        assert!(
            matches!(&stages["tiny"], Stage::Failed(why) if why.starts_with("not enough disk space")),
            "{stages:?}"
        );

        // 前一次取了一半：接着取，取完整个放进模型目录，暂放的目录拿掉
        let dir = staging(&models, "tiny");
        fs::write(dir.join("model.safetensors.partial"), &weights[..500_000]).unwrap();
        assert_eq!(staged(&tiny, &models), 500_000);
        run(&downloads, &tiny, &models, &from, &plenty);
        assert!(downloads.stages().is_empty());
        assert_eq!(fs::read(models.join("tiny/model.safetensors")).unwrap(), weights);
        assert_eq!(fs::read(models.join("tiny/config.json")).unwrap(), b"{}");
        assert!(!models.join(STAGING).exists());

        // 已经有了：不再取
        run(&downloads, &tiny, &models, &from, &plenty);
        assert!(matches!(&downloads.stages()["tiny"], Stage::Failed(why) if why.contains("already has")));
        fs::remove_dir_all(models.join("tiny")).unwrap();

        // 取到的内容和清单对不上：不放进模型目录，那个文件不留
        let mut wrong = weights.clone();
        wrong[7] ^= 1;
        fs::write(source.join("model.safetensors"), &wrong).unwrap();
        run(&downloads, &tiny, &models, &from, &plenty);
        assert_eq!(downloads.stages()["tiny"], Stage::Failed("verification failed: model.safetensors".into()));
        assert!(!models.join("tiny").exists() && !dir.join("model.safetensors.partial").exists());
        assert!(dir.join("config.json").is_file());
        assert_eq!(staged(&tiny, &models), 2);

        // 那边没有这个文件：试几次以后照 curl 说的停下
        fs::remove_file(source.join("model.safetensors")).unwrap();
        run(&downloads, &tiny, &models, &from, &plenty);
        assert!(
            matches!(&downloads.stages()["tiny"], Stage::Failed(why) if why.starts_with("model.safetensors: curl:"))
        );

        // 取消：记录拿掉，取到的留着
        fs::write(source.join("model.safetensors"), &weights).unwrap();
        assert!(downloads.claim("tiny"));
        downloads.cancel("tiny");
        let ended = fetch(&downloads, &tiny, &models, &from, &plenty);
        assert!(matches!(ended, Err(Stop::Cancelled)));
        assert!(dir.join("config.json").is_file() && !models.join("tiny").exists());

        // 在取的一共取到百分之几
        let catalog = std::slice::from_ref(&tiny);
        let mut stages = HashMap::new();
        assert_eq!(percent(catalog, &stages), None);
        stages.insert("tiny".to_string(), Stage::Fetching { done: total / 2, checking: false });
        assert_eq!(percent(catalog, &stages), Some(50));
        fs::remove_dir_all(&root).unwrap();
    }
}
