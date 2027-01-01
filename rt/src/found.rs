//! 本机别处已有的模型：Hugging Face 的缓存、oMLX 的模型目录、螺壳.app 的模型目录里引擎用得了的，在模型目录里各放一个
//! 指过去的软链接，之后它和自己下载的一样用。命令行和不带 `--base-path` 起的 `serve` 做；带 `--base-path` 起的不做。
//!
//! 别处的目录只读：不写、不删、不改名。认不认得用的是加载器自己的办法（[`check`]），不另记一张表。服务进程照旧只认
//! `--model-dir`（契约 §1），这里放的链接就是它看到的全部。
//!
//! 只认对话的模型：引擎单独跑的时候只做这一样。嵌入、转写的模型是工作进程用的，起它们的程序自己给目录，这里不放链接。
use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use mlx_rt_models::{embedding_gemma2, gemma4, qwen35, qwen3_asr, qwen4, LoadOptions, Registry};
use serde_json::Value;

use crate::images::Sha256;
use crate::{fetch, names, weights};

/// 模型放在哪一家的目录里
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    HuggingFace,
    Omlx,
    Luoke,
}

impl Source {
    /// 这一家叫什么：中文、英文
    pub fn names(self) -> (&'static str, &'static str) {
        match self {
            Source::HuggingFace => ("Hugging Face 缓存", "Hugging Face cache"),
            Source::Omlx => ("oMLX", "oMLX"),
            Source::Luoke => ("螺壳", "Luoke"),
        }
    }

    /// 命令行的状态里写的那几个字
    pub fn label(self) -> &'static str {
        self.names().1
    }

    /// 说「它放在哪儿」时的写法
    pub fn place(self) -> &'static str {
        match self {
            Source::HuggingFace => "the Hugging Face cache",
            Source::Omlx => "oMLX's model folder",
            Source::Luoke => "Luoke's model folder",
        }
    }
}

/// 一个模型拿来做什么
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Chat,
    Embedding,
    Transcription,
}

impl Kind {
    /// `inspect` 里写的那个字
    pub fn name(self) -> &'static str {
        match self {
            Kind::Chat => "chat",
            Kind::Embedding => "embedding",
            Kind::Transcription => "transcription",
        }
    }
}

/// `model_type` 是哪一类；没有加载器的是 None
pub fn kind(model_type: &str) -> Option<Kind> {
    let among = |types: &[&str]| types.contains(&model_type);
    if among(qwen4::MODEL_TYPES) || among(qwen35::MODEL_TYPES) || among(gemma4::MODEL_TYPES) {
        Some(Kind::Chat)
    } else if among(embedding_gemma2::MODEL_TYPES) {
        Some(Kind::Embedding)
    } else if among(qwen3_asr::MODEL_TYPES) {
        Some(Kind::Transcription)
    } else {
        None
    }
}

fn json(path: &Path) -> Option<Value> {
    serde_json::from_str(&fs::read_to_string(path).ok()?).ok()
}

/// 路径里开头的 `~` 换成家目录；换完不是绝对路径的不认
fn expand(home: &Path, text: &str) -> Option<PathBuf> {
    let path = match text.strip_prefix('~') {
        Some("") => home.to_path_buf(),
        Some(rest) if rest.starts_with('/') => home.join(rest.trim_start_matches('/')),
        _ => PathBuf::from(text),
    };
    path.is_absolute().then_some(path)
}

/// oMLX 的 `settings.json` 里写的模型目录。只看 `model` 一项：这个文件里还有它的密钥，别的不碰。
fn omlx_dirs(base: &Path, home: &Path) -> Vec<PathBuf> {
    let settings = json(&base.join("settings.json")).unwrap_or(Value::Null);
    let model = &settings["model"];
    let listed = model["model_dirs"].as_array().into_iter().flatten().filter_map(Value::as_str);
    let mut dirs: Vec<PathBuf> = listed.filter_map(|dir| expand(home, dir.trim())).collect();
    if dirs.is_empty() {
        dirs.extend(model["model_dir"].as_str().and_then(|dir| expand(home, dir.trim())));
    }
    if dirs.is_empty() {
        dirs.push(base.join("models"));
    }
    dirs
}

/// 到哪些目录里找：各家照自己的规矩定的模型目录，先后就是找的先后，同一个目录只留头一个。`var` 读环境变量。
pub fn roots(home: &Path, var: &dyn Fn(&str) -> Option<String>) -> Vec<(Source, PathBuf)> {
    let set = |name: &str| var(name).map(|value| value.trim().to_string()).filter(|value| !value.is_empty());
    let place = |text: String| expand(home, &text);
    let hub = set("HF_HUB_CACHE")
        .and_then(place)
        .or_else(|| set("HUGGINGFACE_HUB_CACHE").and_then(place))
        .or_else(|| set("HF_HOME").and_then(place).map(|hf| hf.join("hub")))
        .or_else(|| set("XDG_CACHE_HOME").and_then(place).map(|cache| cache.join("huggingface/hub")))
        .unwrap_or_else(|| home.join(".cache/huggingface/hub"));
    let pointed = fs::read_to_string(home.join("Library/Application Support/oMLX/base-path")).ok();
    let omlx = set("OMLX_BASE_PATH")
        .and_then(place)
        .or_else(|| pointed.and_then(|text| expand(home, text.trim())))
        .unwrap_or_else(|| home.join(".omlx"));
    let mut omlx_at: Vec<PathBuf> = match set("OMLX_MODEL_DIR") {
        Some(list) => list.split(',').filter_map(|dir| expand(home, dir.trim())).collect(),
        None => omlx_dirs(&omlx, home),
    };
    // 它的设置指到别处时，数据目录下的 `models` 也顺带看一眼：手放进去的模型在那里
    omlx_at.push(omlx.join("models"));
    let omlx = omlx_at;
    let mut all = vec![(Source::HuggingFace, hub)];
    all.extend(omlx.into_iter().map(|dir| (Source::Omlx, dir)));
    all.push((Source::Luoke, home.join("Library/Application Support/luoke-core/models")));
    let mut kept: Vec<(Source, PathBuf)> = Vec::new();
    for (source, dir) in all {
        if !kept.iter().any(|(_, other)| *other == dir) {
            kept.push((source, dir));
        }
    }
    kept
}

/// 找到的一个模型目录，还没核过用不用得了
#[derive(Debug, PartialEq)]
pub struct Candidate {
    /// 带 `config.json` 的那个目录；Hugging Face 缓存里是一个提交的快照
    pub dir: PathBuf,
    pub name: String,
    /// 仓库的组织，或者上一层目录的名字
    pub org: Option<String>,
    /// Hugging Face 缓存里这个仓库的目录（`models--组织--名字`）
    pub repo: Option<PathBuf>,
}

/// 一个来源最多看这么多个目录
const MOST: usize = 4096;

/// 带 `config.json` 的目录；只是附加权重（LoRA）的不算
fn is_model(dir: &Path) -> bool {
    dir.join("config.json").is_file() && !dir.join("adapter_config.json").exists()
}

/// 下面一层的目录，按名字排：软链接不跟着走，`.` 开头的不看。看过的个数记在 `seen` 里，到了 [`MOST`] 就不再往下列。
fn dirs_in(dir: &Path, seen: &mut usize) -> Vec<(String, PathBuf)> {
    let mut found: Vec<(String, PathBuf)> = fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter(|entry| entry.file_type().is_ok_and(|kind| kind.is_dir()))
        .filter_map(|entry| entry.file_name().into_string().ok().map(|name| (name, entry.path())))
        .filter(|(name, _)| !name.starts_with('.'))
        .collect();
    found.sort();
    found.truncate(MOST.saturating_sub(*seen));
    *seen += found.len();
    found
}

/// Hugging Face 缓存里一个仓库现在用的快照：`refs/main`（没有就 `refs/master`）写的那个提交，没有就取最新的一个。
fn snapshot(repo: &Path) -> Option<PathBuf> {
    let snapshots = repo.join("snapshots");
    for branch in ["main", "master"] {
        let Ok(commit) = fs::read_to_string(repo.join("refs").join(branch)) else { continue };
        let commit = commit.trim();
        let plain = !commit.is_empty() && commit.bytes().all(|byte| byte.is_ascii_alphanumeric());
        if plain && snapshots.join(commit).is_dir() {
            return Some(snapshots.join(commit));
        }
    }
    let modified = |dir: &PathBuf| fs::metadata(dir).and_then(|meta| meta.modified()).ok();
    dirs_in(&snapshots, &mut 0).into_iter().map(|(_, dir)| dir).max_by_key(modified)
}

/// 一个来源的目录下的模型。每一项照它自己的样子认：带 `config.json` 的是模型；`models--组织--名字` 是 Hugging Face
/// 缓存里的仓库；别的当组织的目录，再往下看一层。
pub fn candidates(root: &Path) -> Vec<Candidate> {
    let (mut seen, mut found) = (0, Vec::new());
    for (name, path) in dirs_in(root, &mut seen) {
        if is_model(&path) {
            found.push(Candidate { dir: path, name, org: None, repo: None });
        } else if let Some(repo) = name.strip_prefix("models--").filter(|_| path.join("snapshots").is_dir()) {
            let (org, name) = match repo.rsplit_once("--") {
                Some((org, name)) => (Some(org.to_string()), name.to_string()),
                None => (None, repo.to_string()),
            };
            let current = snapshot(&path).filter(|dir| is_model(dir));
            found.extend(current.map(|dir| Candidate { dir, name, org, repo: Some(path) }));
        } else if !name.starts_with("datasets--") && !name.starts_with("spaces--") {
            let inside = dirs_in(&path, &mut seen).into_iter().filter(|(_, dir)| is_model(dir));
            found.extend(inside.map(|(child, dir)| Candidate {
                dir,
                name: child,
                org: Some(name.clone()),
                repo: None,
            }));
        }
    }
    found
}

/// `<前半>-00001-of-00003.safetensors` 这样的名字：前半、编号写几位、一共几个（原样的字）
fn shard(name: &str) -> Option<(&str, usize, &str)> {
    let (left, total) = name.strip_suffix(".safetensors")?.rsplit_once("-of-")?;
    let (stem, index) = left.rsplit_once('-')?;
    let digits = |text: &str| !text.is_empty() && text.len() <= 6 && text.bytes().all(|byte| byte.is_ascii_digit());
    (digits(index) && digits(total)).then_some((stem, index.len(), total))
}

/// 文件齐不齐：链接都指得到文件，`model.safetensors.index.json` 列的、分片编号里的文件都在。
fn complete(dir: &Path) -> Result<(), String> {
    let names: Vec<String> = fs::read_dir(dir)
        .map_err(|e| format!("{}: {e}", dir.display()))?
        .flatten()
        .filter_map(|entry| entry.file_name().into_string().ok())
        .collect();
    if let Some(name) = names.iter().find(|name| fs::metadata(dir.join(name)).is_err()) {
        return Err(format!("{name} points to a file that is not there"));
    }
    let has = |name: &str| dir.join(name).is_file();
    let index = json(&dir.join("model.safetensors.index.json")).unwrap_or(Value::Null);
    let mapped = index["weight_map"].as_object().into_iter().flat_map(|map| map.values()).filter_map(Value::as_str);
    if let Some(file) = mapped.into_iter().find(|file| !has(file)) {
        return Err(format!("{file} is missing (the download did not finish)"));
    }
    for (stem, width, total) in names.iter().filter_map(|name| shard(name)) {
        let count: u32 = total.parse().unwrap_or(0);
        if let Some(n) = (1..=count).find(|n| !has(&format!("{stem}-{n:0width$}-of-{total}.safetensors"))) {
            return Err(format!("part {n} of {count} of {stem} is missing (the download did not finish)"));
        }
    }
    Ok(())
}

/// 对话的模型要带的两样：分词器和对话模板。Qwen4 的目录里本来就没有模板：它的对话格式在加载器里，分词器是
/// `tiktoken.model`、`tokenizer_config.json` 写着 `Qwen4Tokenizer` 时用的就是那一套。
fn speaks(dir: &Path) -> Result<(), String> {
    let has = |name: &str| dir.join(name).is_file();
    if !(has("tokenizer.json") || has("tiktoken.model") || (has("vocab.json") && has("merges.txt"))) {
        return Err("there is no tokenizer".into());
    }
    let tokenizer = json(&dir.join("tokenizer_config.json")).unwrap_or(Value::Null);
    let built_in = !has("tokenizer.json") && has("tiktoken.model") && tokenizer["tokenizer_class"] == "Qwen4Tokenizer";
    if !(built_in || has("chat_template.jinja") || tokenizer["chat_template"].is_string()) {
        return Err("there is no chat template".into());
    }
    Ok(())
}

/// 这个目录引擎用不用得了，用得了的是哪一类。只读 `config.json` 和各个权重文件的头：文件齐、布局对（契约 §3）、加载器
/// 的预估不报错（它会拒绝、会读错的在这里就报），对话的模型还要有分词器和对话模板（[`speaks`]）。
/// 用不了的给出原因（英文，权重文件布局那一条是契约里的写法）。
pub fn check(dir: &Path) -> Result<Kind, String> {
    let config = json(&dir.join("config.json")).ok_or("config.json cannot be read")?;
    let model_type = config["model_type"].as_str().ok_or("config.json has no model_type")?;
    let kind = kind(model_type).ok_or_else(|| format!("model_type {model_type} is not one the engine reads"))?;
    complete(dir)?;
    weights::check_dir(dir)?;
    Registry::builtin().estimate(dir, &LoadOptions { adapters: Vec::new() }).map_err(|e| e.to_string())?;
    if kind == Kind::Chat {
        speaks(dir)?;
    }
    Ok(kind)
}

/// 不超过这么大的文件现算 SHA-256
const HASHED: u64 = 16 << 20;

fn sha256(path: &Path) -> Option<String> {
    let mut hash = Sha256::default();
    hash.update(&fs::read(path).ok()?);
    Some(hash.finish().iter().map(|byte| format!("{byte:02x}")).collect())
}

/// 这个目录是不是清单里这个模型的那一份：清单里的每个文件都在、大小一样，不超过 [`HASHED`] 的 SHA-256 也一样（配置、
/// 分词器都在这里面）。大的权重文件只比大小，不在这里读几十 GB。说明文件（`*.md`、`.` 开头的）不比：仓库改一次
/// 模型说明，权重还是那一份。
pub fn same(dir: &Path, model: &fetch::Model) -> bool {
    let readme = |name: &str| name.ends_with(".md") || name.starts_with('.');
    model.files.iter().filter(|file| !readme(file.name)).all(|file| {
        let path = dir.join(file.name);
        fs::metadata(&path).is_ok_and(|meta| {
            meta.is_file()
                && meta.len() == file.size
                && (file.size > HASHED || sha256(&path).is_some_and(|hex| hex == file.sha256))
        })
    })
}

/// 能当模型名字的：服务进程认的那一种（`load` 里同样的三条）
fn plain(id: &str) -> bool {
    !id.is_empty() && !id.starts_with('.') && !id.contains('/')
}

/// 链接叫什么：目录或仓库的名字，被占了用 `组织--名字`，都被占了就不放。短名不用；清单里的名字只给和清单对得上的那一份。
fn name_for(models: &Path, candidate: &Candidate, catalog: &[fetch::Model]) -> Option<String> {
    let taken = |id: &str| models.join(id).symlink_metadata().is_ok();
    let kept = |id: &str| {
        names::named(id).is_some() || catalog.iter().any(|model| model.id == id && !same(&candidate.dir, model))
    };
    let wide = candidate.org.as_ref().map(|org| format!("{org}--{}", candidate.name));
    [Some(candidate.name.clone()), wide].into_iter().flatten().find(|id| plain(id) && !taken(id) && !kept(id))
}

/// 模型目录里这个名字是链到哪一家的；不是链接、指到别处的是 None
pub fn source(models: &Path, id: &str, roots: &[(Source, PathBuf)]) -> Option<Source> {
    let target = fs::read_link(models.join(id)).ok()?;
    roots.iter().find(|(_, root)| target.starts_with(root)).map(|(source, _)| *source)
}

/// 一个目录里的文件加起来多大：文件是链接的算它指着的那个（Hugging Face 的快照这样摆），目录是链接的不进去。
pub fn bytes(dir: &Path) -> u64 {
    let entries = fs::read_dir(dir).into_iter().flatten().flatten();
    let size = |entry: fs::DirEntry| match fs::metadata(entry.path()) {
        Ok(meta) if meta.is_file() => meta.len(),
        Ok(meta) if meta.is_dir() && entry.file_type().is_ok_and(|kind| kind.is_dir()) => bytes(&entry.path()),
        _ => 0,
    };
    entries.map(size).sum()
}

/// 一遍 [`sync_with`] 动了哪些名字
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Synced {
    /// 新放了链接的、改指了新快照的
    pub added: Vec<String>,
    /// 原来指着的那份权重不再用的：链接删了的、改指了新快照的
    pub gone: Vec<String>,
}

/// 扫一遍 `roots`，让模型目录里的链接和找到的对上，返回这一遍动了的名字：
/// - 指进 `roots`、现在指不到模型的链接删掉（那边删了、挪了）；别的链接、真的目录不动；
/// - Hugging Face 缓存里的仓库换了提交，原来指着它的链接改指新的快照，名字不变；
/// - `usable` 说用得了、模型目录里还没有的，放一个链接。
///
/// 名字名下落盘的前缀缓存不用管：存下的状态带着权重的指纹，换了一份权重的接不上（mlx-rt 的 `serve::disk`）。
pub fn sync_with(
    models: &Path,
    roots: &[(Source, PathBuf)],
    catalog: &[fetch::Model],
    usable: &dyn Fn(&Path) -> bool,
) -> Synced {
    let ours = |target: &Path| roots.iter().any(|(_, root)| target.starts_with(root));
    let mut gone = Vec::new();
    // 名字、指着哪儿：只有指进 `roots` 的链接
    let mut links: Vec<(String, PathBuf)> = Vec::new();
    // 模型目录里已经有的（真的目录、各种链接）实际在哪儿
    let mut held: HashSet<PathBuf> = HashSet::new();
    for entry in fs::read_dir(models).into_iter().flatten().flatten() {
        let (path, name) = (entry.path(), entry.file_name().into_string());
        if let (Ok(target), Ok(name)) = (fs::read_link(&path), name) {
            if ours(&target) && is_model(&path) {
                links.push((name, target));
            } else if ours(&target) {
                let _ = fs::remove_file(&path);
                gone.push(name);
            }
        }
        held.extend(fs::canonicalize(&path));
    }
    let inside = fs::canonicalize(models).unwrap_or_else(|_| models.to_path_buf());
    let mut added = Vec::new();
    for (_, root) in roots {
        for candidate in candidates(root) {
            let Ok(real) = fs::canonicalize(&candidate.dir) else { continue };
            if real.starts_with(&inside) || held.contains(&real) || !usable(&candidate.dir) {
                continue;
            }
            let moved =
                candidate.repo.as_ref().and_then(|repo| links.iter().find(|(_, target)| target.starts_with(repo)));
            let id = match moved {
                Some((id, _)) => {
                    let _ = fs::remove_file(models.join(id));
                    gone.push(id.clone());
                    id.clone()
                }
                None => match name_for(models, &candidate, catalog) {
                    Some(id) => id,
                    None => continue,
                },
            };
            if std::os::unix::fs::symlink(&candidate.dir, models.join(&id)).is_ok() {
                held.insert(real);
                added.push(id);
            }
        }
    }
    Synced { added, gone }
}

/// 这台机器上的来源目录
pub fn here() -> Vec<(Source, PathBuf)> {
    crate::app::home().map(|home| roots(&home, &|name| std::env::var(name).ok())).unwrap_or_default()
}

/// 上一遍 [`sync`] 看的那些目录
static LAST: Mutex<Vec<(Source, PathBuf)>> = Mutex::new(Vec::new());

/// `gone` 这些名字的专家文件删掉。`models` 是 `B/models`，专家文件在它旁边的 `B/experts/<名字>`。
fn forget(models: &Path, gone: &[String]) {
    if let Some(base) = models.parent() {
        gone.iter().for_each(|id| crate::experts::forget(base, id));
    }
}

/// 照这台机器的环境扫一遍（[`sync_with`]），对话的模型才放链接。返回来源的目录（列模型时写「在哪」要用）。
/// 不再用的那份权重写出来的专家文件（`B/experts/<名字>`，`models` 是 `B/models`）跟着删：十几 GB，留着没有用。
pub fn sync(models: &Path) -> Vec<(Source, PathBuf)> {
    let roots = here();
    let synced = sync_with(models, &roots, fetch::CATALOG, &|dir| check(dir) == Ok(Kind::Chat));
    forget(models, &synced.gone);
    LAST.lock().unwrap().clone_from(&roots);
    roots
}

/// 上一遍 [`sync`] 看的那些目录（菜单栏应用每秒画一遍「模型」页，不每次重新定）；还没扫过是空的
pub fn last() -> Vec<(Source, PathBuf)> {
    LAST.lock().unwrap().clone()
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;
    use crate::weights::tests::{Scratch, TWO};

    fn model(dir: &Path) {
        fs::create_dir_all(dir).unwrap();
        fs::write(dir.join("config.json"), r#"{"model_type":"qwen4_moe"}"#).unwrap();
    }

    fn vars(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> {
        let map: HashMap<String, String> = pairs.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
        move |name| map.get(name).cloned()
    }

    fn hub(home: &Path, pairs: &[(&str, &str)]) -> PathBuf {
        roots(home, &vars(pairs)).remove(0).1
    }

    #[test]
    fn the_hugging_face_cache_is_where_its_own_library_looks() {
        let home = Path::new("/h");
        assert_eq!(hub(home, &[]), Path::new("/h/.cache/huggingface/hub"));
        assert_eq!(hub(home, &[("XDG_CACHE_HOME", "/x")]), Path::new("/x/huggingface/hub"));
        assert_eq!(hub(home, &[("XDG_CACHE_HOME", "/x"), ("HF_HOME", "~/hf")]), Path::new("/h/hf/hub"));
        assert_eq!(hub(home, &[("HF_HOME", "/hf"), ("HUGGINGFACE_HUB_CACHE", "/old")]), Path::new("/old"));
        assert_eq!(hub(home, &[("HUGGINGFACE_HUB_CACHE", "/old"), ("HF_HUB_CACHE", "/new")]), Path::new("/new"));
        // 空的、不是绝对路径的当没设
        assert_eq!(
            hub(home, &[("HF_HUB_CACHE", " "), ("HF_HOME", "relative")]),
            Path::new("/h/.cache/huggingface/hub")
        );
    }

    #[test]
    fn omlx_folders_come_from_its_settings_and_only_the_model_part_is_read() {
        let home = Scratch::new("found-omlx");
        let places = |pairs: &[(&str, &str)]| -> Vec<PathBuf> {
            let all = roots(&home.0, &vars(pairs));
            all.into_iter().filter(|(source, _)| *source == Source::Omlx).map(|(_, dir)| dir).collect()
        };
        assert_eq!(places(&[]), [home.0.join(".omlx/models")]);
        fs::create_dir_all(home.0.join(".omlx")).unwrap();
        let settings = home.0.join(".omlx/settings.json");
        fs::write(&settings, r#"{"auth":{"api_key":"k"},"model":{"model_dir":"/old","model_dirs":[]}}"#).unwrap();
        let own = home.0.join(".omlx/models");
        assert_eq!(places(&[]), [PathBuf::from("/old"), own.clone()]);
        fs::write(&settings, r#"{"model":{"model_dir":"/old","model_dirs":["/a","~/b","rel"]}}"#).unwrap();
        assert_eq!(places(&[]), [PathBuf::from("/a"), home.0.join("b"), own.clone()]);
        assert_eq!(places(&[("OMLX_MODEL_DIR", "/c, /d")]), [PathBuf::from("/c"), PathBuf::from("/d"), own.clone()]);
        // 数据目录：环境变量，然后是应用写的那个一行的文件
        let app = home.0.join("Library/Application Support/oMLX");
        fs::create_dir_all(&app).unwrap();
        fs::write(app.join("base-path"), "/elsewhere\n").unwrap();
        assert_eq!(places(&[]), [PathBuf::from("/elsewhere/models")]);
        assert_eq!(places(&[("OMLX_BASE_PATH", "/env")]), [PathBuf::from("/env/models")]);
        // oMLX 指到 Hugging Face 的缓存上时只留头一个，它数据目录下的 `models` 照样看
        fs::remove_file(app.join("base-path")).unwrap();
        let cache = home.0.join(".cache/huggingface/hub");
        fs::write(&settings, format!(r#"{{"model":{{"model_dirs":["{}"]}}}}"#, cache.display())).unwrap();
        let all = roots(&home.0, &vars(&[]));
        let luoke = home.0.join("Library/Application Support/luoke-core/models");
        assert_eq!(all, [(Source::HuggingFace, cache), (Source::Omlx, own), (Source::Luoke, luoke)]);
    }

    #[test]
    fn each_entry_is_read_as_what_it_looks_like() {
        let root = Scratch::new("found-walk");
        let at = |path: &str| root.0.join(path);
        model(&at("flat"));
        model(&at("org/inner"));
        fs::create_dir_all(at("org/not-a-model")).unwrap();
        model(&at("adapter"));
        fs::write(at("adapter/adapter_config.json"), "{}").unwrap();
        model(&at(".hidden"));
        model(&at("datasets--a--b/c"));
        // 缓存里的仓库：refs/main 写的提交；没有 refs 的取最新的；快照里没有 config.json 的不算
        model(&at("models--mlx-community--Some-Model/snapshots/aaa"));
        model(&at("models--mlx-community--Some-Model/snapshots/bbb"));
        fs::create_dir_all(at("models--mlx-community--Some-Model/refs")).unwrap();
        fs::write(at("models--mlx-community--Some-Model/refs/main"), "aaa").unwrap();
        model(&at("models--plain/snapshots/ccc"));
        fs::create_dir_all(at("models--x--empty/snapshots/ddd")).unwrap();
        // 目录是链接的不跟着走
        std::os::unix::fs::symlink(at("flat"), at("linked")).unwrap();
        let found = candidates(&root.0);
        let brief: Vec<(&str, Option<&str>, PathBuf)> =
            found.iter().map(|c| (c.name.as_str(), c.org.as_deref(), c.dir.clone())).collect();
        assert_eq!(
            brief,
            [
                ("flat", None, at("flat")),
                ("Some-Model", Some("mlx-community"), at("models--mlx-community--Some-Model/snapshots/aaa")),
                ("plain", None, at("models--plain/snapshots/ccc")),
                ("inner", Some("org"), at("org/inner")),
            ]
        );
        assert_eq!(found[1].repo, Some(at("models--mlx-community--Some-Model")));
        assert_eq!(candidates(&at("nowhere")), []);
    }

    #[test]
    fn a_model_with_parts_missing_is_not_complete() {
        assert_eq!(shard("model-00002-of-00005.safetensors"), Some(("model", 5, "00005")));
        assert_eq!(
            (shard("model.safetensors"), shard("a-b-of-c.safetensors"), shard("model-1-of-2.bin")),
            (None, None, None)
        );
        let dir = Scratch::new("found-complete");
        model(&dir.0);
        dir.write("model-00001-of-00002.safetensors", TWO, 16, b"", None);
        assert_eq!(complete(&dir.0).unwrap_err(), "part 2 of 2 of model is missing (the download did not finish)");
        dir.write("model-00002-of-00002.safetensors", TWO, 16, b"", None);
        assert_eq!(complete(&dir.0), Ok(()));
        fs::write(dir.0.join("model.safetensors.index.json"), r#"{"weight_map":{"a":"extra.safetensors"}}"#).unwrap();
        assert_eq!(complete(&dir.0).unwrap_err(), "extra.safetensors is missing (the download did not finish)");
        fs::remove_file(dir.0.join("model.safetensors.index.json")).unwrap();
        std::os::unix::fs::symlink(dir.0.join("gone"), dir.0.join("tokenizer.json")).unwrap();
        assert_eq!(complete(&dir.0).unwrap_err(), "tokenizer.json points to a file that is not there");
    }

    #[test]
    fn a_folder_the_engine_cannot_read_says_why() {
        let dir = Scratch::new("found-check");
        assert_eq!(check(&dir.0).unwrap_err(), "config.json cannot be read");
        fs::write(dir.0.join("config.json"), "{}").unwrap();
        assert_eq!(check(&dir.0).unwrap_err(), "config.json has no model_type");
        fs::write(dir.0.join("config.json"), r#"{"model_type":"llama"}"#).unwrap();
        assert_eq!(check(&dir.0).unwrap_err(), "model_type llama is not one the engine reads");
        // 认得的结构：没有权重文件、权重对不上配置的过不了
        model(&dir.0);
        assert!(check(&dir.0).unwrap_err().ends_with("下没有 .safetensors 文件"));
        dir.write("model.safetensors", TWO, 16, b"", None);
        assert!(check(&dir.0).is_err());
        assert_eq!(
            (kind("qwen4_moe"), kind("gemma4"), kind("qwen3_asr"), kind("embedding_gemma2"), kind("x")),
            (Some(Kind::Chat), Some(Kind::Chat), Some(Kind::Transcription), Some(Kind::Embedding), None)
        );
    }

    #[test]
    fn a_chat_model_needs_a_tokenizer_and_a_template_except_qwen4_which_has_its_own_format() {
        let dir = Scratch::new("found-speaks");
        let put = |name: &str, text: &str| fs::write(dir.0.join(name), text).unwrap();
        assert_eq!(speaks(&dir.0).unwrap_err(), "there is no tokenizer");
        put("tokenizer.json", "{}");
        assert_eq!(speaks(&dir.0).unwrap_err(), "there is no chat template");
        put("tokenizer_config.json", r#"{"chat_template":"{{ messages }}"}"#);
        assert_eq!(speaks(&dir.0), Ok(()));
        put("tokenizer_config.json", "{}");
        put("chat_template.jinja", "{{ messages }}");
        assert_eq!(speaks(&dir.0), Ok(()));
        // Qwen4：`tiktoken.model` 加 `Qwen4Tokenizer`，没有模板也行；别的分词器类、旁边还有 `tokenizer.json` 的不算
        let qwen4 = Scratch::new("found-speaks-qwen4");
        let put = |name: &str, text: &str| fs::write(qwen4.0.join(name), text).unwrap();
        put("tiktoken.model", "");
        assert_eq!(speaks(&qwen4.0).unwrap_err(), "there is no chat template");
        put("tokenizer_config.json", r#"{"tokenizer_class":"Other"}"#);
        assert_eq!(speaks(&qwen4.0).unwrap_err(), "there is no chat template");
        put("tokenizer_config.json", r#"{"tokenizer_class":"Qwen4Tokenizer"}"#);
        assert_eq!(speaks(&qwen4.0), Ok(()));
        put("tokenizer.json", "{}");
        assert_eq!(speaks(&qwen4.0).unwrap_err(), "there is no chat template");
    }

    fn listed(files: &'static [fetch::File]) -> fetch::Model {
        fetch::Model { id: "Listed", repo: "org/Listed", revision: "1", license: "MIT", files }
    }

    #[test]
    fn a_folder_is_the_listed_model_when_every_file_matches() {
        // "{}" 的 SHA-256
        const EMPTY_OBJECT: &str = "44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a";
        static FILES: &[fetch::File] = &[
            fetch::File { name: "config.json", size: 2, sha256: EMPTY_OBJECT },
            fetch::File { name: "README.md", size: 9, sha256: "" },
            fetch::File { name: "model.safetensors", size: (16 << 20) + 1, sha256: "" },
        ];
        let model = listed(FILES);
        let dir = Scratch::new("found-same");
        fs::write(dir.0.join("config.json"), "{}").unwrap();
        assert!(!same(&dir.0, &model), "权重文件不在");
        let weights = fs::File::create(dir.0.join("model.safetensors")).unwrap();
        weights.set_len((16 << 20) + 1).unwrap();
        assert!(same(&dir.0, &model), "说明文件可以没有，大文件只比大小");
        fs::write(dir.0.join("README.md"), "different size").unwrap();
        assert!(same(&dir.0, &model), "说明文件不比");
        fs::write(dir.0.join("config.json"), "[]").unwrap();
        assert!(!same(&dir.0, &model), "小文件比内容");
    }

    #[test]
    fn found_models_are_linked_into_the_model_folder_and_stale_links_go() {
        let home = Scratch::new("found-sync");
        let at = |path: &str| home.0.join(path);
        let models = at("base/models");
        fs::create_dir_all(&models).unwrap();
        let repo = "hub/models--mlx-community--Qwen";
        model(&at(&format!("{repo}/snapshots/aaa")));
        fs::create_dir_all(at(&format!("{repo}/refs"))).unwrap();
        fs::write(at(&format!("{repo}/refs/main")), "aaa").unwrap();
        model(&at("omlx/other/Qwen"));
        model(&at("omlx/unusable"));
        model(&at("omlx/qwen4-3bit"));
        model(&at("omlx/Listed"));
        model(&models.join("mine"));
        // 自己放的链接：指到别处的不动，哪怕指不到东西
        std::os::unix::fs::symlink(at("elsewhere"), models.join("own")).unwrap();
        // 以前放的、那边已经删了的
        std::os::unix::fs::symlink(at("omlx/deleted"), models.join("deleted")).unwrap();
        let roots = [(Source::HuggingFace, at("hub")), (Source::Omlx, at("omlx")), (Source::Luoke, models.clone())];
        static FILES: &[fetch::File] = &[fetch::File { name: "config.json", size: 1, sha256: "" }];
        let catalog = [listed(FILES)];
        let usable = |dir: &Path| !dir.ends_with("unusable");
        let run = || {
            let Synced { added, gone } = sync_with(&models, &roots, &catalog, &usable);
            (added, gone)
        };
        let names = |list: &[&str]| list.iter().map(|name| name.to_string()).collect::<Vec<_>>();
        // 重名的用「组织--名字」；短名、和清单对不上的清单里的名字不占；模型目录自己不当来源
        assert_eq!(run(), (names(&["Qwen", "other--Qwen"]), names(&["deleted"])));
        // 不再用的那份权重的专家文件删掉，别的名字的不动
        let experts = |id: &str| models.parent().unwrap().join(crate::experts::DIR).join(id).join("layer-0.rows");
        for id in ["deleted", "own", "Qwen"] {
            fs::create_dir_all(experts(id).parent().unwrap()).unwrap();
            fs::write(experts(id), b"rows").unwrap();
        }
        forget(&models, &names(&["deleted"]));
        assert_eq!(
            (experts("deleted").exists(), experts("own").is_file(), experts("Qwen").is_file()),
            (false, true, true)
        );
        let link = |id: &str| fs::read_link(models.join(id)).ok();
        assert_eq!(link("Qwen"), Some(at(&format!("{repo}/snapshots/aaa"))));
        assert_eq!(link("other--Qwen"), Some(at("omlx/other/Qwen")));
        assert_eq!((link("deleted"), link("own")), (None, Some(at("elsewhere"))));
        assert_eq!(source(&models, "Qwen", &roots), Some(Source::HuggingFace));
        assert_eq!(source(&models, "other--Qwen", &roots), Some(Source::Omlx));
        assert_eq!((source(&models, "mine", &roots), source(&models, "own", &roots)), (None, None));
        // 再扫一遍什么都不变
        assert_eq!(run(), (names(&[]), names(&[])));
        // 仓库换了提交：链接改指新的快照，名字不变
        model(&at(&format!("{repo}/snapshots/bbb")));
        fs::write(at(&format!("{repo}/refs/main")), "bbb").unwrap();
        assert_eq!(run(), (names(&["Qwen"]), names(&["Qwen"])));
        assert_eq!(link("Qwen"), Some(at(&format!("{repo}/snapshots/bbb"))));
        // 那边删了：链接跟着没
        fs::remove_dir_all(at("omlx/other")).unwrap();
        assert_eq!(run(), (names(&[]), names(&["other--Qwen"])));
        assert_eq!(link("other--Qwen"), None);
        // 快照里的文件是链接：大小算指着的那个
        fs::write(at("blob"), [0u8; 40]).unwrap();
        std::os::unix::fs::symlink(at("blob"), at(&format!("{repo}/snapshots/bbb/model.safetensors"))).unwrap();
        assert_eq!(bytes(&models.join("Qwen")), 40 + r#"{"model_type":"qwen4_moe"}"#.len() as u64);
    }
}
