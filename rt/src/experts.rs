//! Qwen4 的专家留多少在内存里、其余留在文件里映射着用：「内存」页的滑块、不带 `--base-path` 的 `serve`、`run`
//! 共用的那一份（契约 §1）。
//!
//! 记在 `B/tray.json` 的 `engine.qwen4_experts_gb`：几 GB；0 是全部常驻（不映射）；没记过照这台机器的内存定（[`default`]）。
//! 专家的文件在 `B/experts/<模型>/`，引擎第一次这样加载那个模型时写出来。自己给了 `--base-path` 起的 `serve` 不看这些：
//! 命令行上写了什么就是什么。
//!
//! 专家文件是照某一份权重写的，目录里记着那份权重的指纹（[`STAMP`]）。每次映射着加载之前（[`prepare`]）：指纹对不上的
//! 文件删了重写，写到一半留下的删掉，还缺的层照大小看盘上放不放得下。
// 滑块和删模型的那几个只有带菜单栏图标的构建用
#![cfg_attr(not(feature = "tray"), allow(dead_code))]
use std::path::{Path, PathBuf};

/// 记的那个文件（`src/tray.rs` 的设置也在里面）和里面的键
pub const PREFS: &str = "tray.json";
pub const KEY: &str = "qwen4_experts_gb";

/// 专家留在这个目录的文件里映射着用
pub const DIR_FLAG: &str = "--qwen4-experts-dir";
/// 映射着用时留用的专家最多几 GB
pub const GB_FLAG: &str = "--qwen4-experts-gb";
/// 专家全读进内存：前面给过的 [`DIR_FLAG`] 不算数
pub const MEMORY_FLAG: &str = "--qwen4-experts-in-memory";
/// `B` 下面放专家文件的目录
pub const DIR: &str = "experts";
/// 照默认映射着用时留用几 GB
pub const KEPT_GB: u64 = 4;
/// 内存不超过这么多 GB 的机器默认映射着用：Qwen4-35B-A3B 全读进内存常驻 17 GB 上下，这样的机器上别的程序一多就被挤进
/// 压缩区和 swap（M6 32 GB 上量到的，`bench/2026-12-31-m6-startup/`）
pub const MAPPED_UP_TO_GB: u64 = 32;
/// 滑块从 1 GB 到这么多 GB，一档 1 GB；再往右一档是全部常驻
pub const MOST_GB: u64 = 16;
/// 把专家写进文件时，写完以后盘上至少还空着这么多
pub const SPARE: u64 = 1 << 30;
/// 一个模型的专家文件目录里记权重指纹的那个文件
pub const STAMP: &str = "weights";

/// 专家留多少在内存里。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kept {
    /// 全读进内存，不映射
    All,
    /// 留在文件里映射着用，留用的最多这么多 GB
    Gb(u64),
}

/// 这台机器的内存有几 GB；读不到是 0。
pub fn machine_gb() -> u64 {
    crate::bench::sysctl_int("hw.memsize").unwrap_or(0) >> 30
}

/// 没记过时照机器的内存定：不超过 [`MAPPED_UP_TO_GB`] 的映射着用、留 [`KEPT_GB`]，更大的、读不到的全读进内存。
pub fn default(machine_gb: u64) -> Kept {
    match machine_gb {
        1..=MAPPED_UP_TO_GB => Kept::Gb(KEPT_GB),
        _ => Kept::All,
    }
}

/// `recorded` 是 `tray.json` 里记的那个数：0 是全部常驻，没记过照 [`default`]。
pub fn kept(recorded: Option<u64>, machine_gb: u64) -> Kept {
    match recorded {
        Some(0) => Kept::All,
        // 滑块最大到 [`MOST_GB`]：手改的文件里记得更大的照最大的那一档
        Some(gb) => Kept::Gb(gb.min(MOST_GB)),
        None => default(machine_gb),
    }
}

/// `B/tray.json` 里记的那个数；没记过、读不了的是 `None`。
pub fn read(base: &Path) -> Option<u64> {
    let text = std::fs::read_to_string(base.join(PREFS)).ok()?;
    serde_json::from_str::<serde_json::Value>(&text).ok()?.get("engine")?.get(KEY)?.as_u64()
}

/// `B` 里记的，或者这台机器的默认。
pub fn chosen(base: &Path, machine_gb: u64) -> Kept {
    kept(read(base), machine_gb)
}

/// 专家的文件放在 `B` 下面的哪儿
pub fn dir(base: &Path) -> PathBuf {
    base.join(DIR)
}

/// 命令行上已经说了专家怎么放：这时什么都不补。
pub fn said(args: &[String]) -> bool {
    args.iter().any(|arg| arg == DIR_FLAG || arg == MEMORY_FLAG)
}

/// 照 `kept` 补在 `serve` 的参数后面的那几个。命令行上说过专家怎么放的不补；只给了 [`GB_FLAG`] 的留着它的数。
pub fn defaults(args: &[String], base: &Path, kept: Kept) -> Vec<String> {
    match kept {
        Kept::Gb(gb) if !said(args) => {
            let mut flags = vec![DIR_FLAG.to_string(), dir(base).to_string_lossy().into_owned()];
            if !args.iter().any(|arg| arg == GB_FLAG) {
                flags.extend([GB_FLAG.to_string(), gb.to_string()]);
            }
            flags
        }
        _ => Vec::new(),
    }
}

/// 设置窗口里记了的，接在命令行后面（后给的算数）：没记过的不带，0 是 [`MEMORY_FLAG`]，别的是目录和几 GB。
pub fn recorded(recorded: Option<u64>, base: &Path) -> Vec<String> {
    match recorded {
        None => Vec::new(),
        Some(0) => vec![MEMORY_FLAG.to_string()],
        Some(gb) => {
            let gb = gb.min(MOST_GB).to_string();
            vec![DIR_FLAG.to_string(), dir(base).to_string_lossy().into_owned(), GB_FLAG.to_string(), gb]
        }
    }
}

/// 专家文件还没写全的那一次加载要往 `files` 写 `needed` 字节；`available` 是那个卷上空着的（读不到是 `None`，不拦）。
/// 写完剩不下 [`SPARE`] 的不加载，返回要说的话：写到一半才发现放不下的话会把盘写满。
pub fn room(id: &str, files: &Path, needed: u64, available: Option<u64>) -> Result<(), String> {
    let gb = |bytes: u64| bytes as f64 / 1e9;
    match available {
        // 「模型」页那一行只放得下开头三十个字：要多少、空着多少写在最前面
        Some(available) if available < needed.saturating_add(SPARE) => Err(format!(
            "Low disk: {:.1} GB needed, {:.1} GB free. Loading {id} with its experts in files writes them to {} first. \
             Free some space, or keep the experts in memory ({MEMORY_FLAG}; in the app, Experts in Memory set to All)",
            gb(needed),
            gb(available),
            files.display()
        )),
        _ => Ok(()),
    }
}

/// 映射着加载之前拦下来的：盘上放不下（契约 §3 的 `507`），或者旧的专家文件删不掉。
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Unready {
    Disk(String),
    Files(String),
}

impl Unready {
    /// 回给 `POST /v1/models/load` 的状态码和说明
    pub fn status(self) -> (u16, String) {
        match self {
            Unready::Disk(why) => (507, why),
            Unready::Files(why) => (500, why),
        }
    }

    pub fn said(self) -> String {
        self.status().1
    }
}

/// 一份权重的指纹，十六进制：文件的大小、文件头和每个数组的几段字节（mlx-rt 的 `weights_fingerprint`，不通读权重，
/// 前缀缓存落盘时认权重用的也是它）。读不了的是 `None`：加载时自己会报。
pub fn fingerprint(model: &Path) -> Option<String> {
    let bytes = mlx_rt::weights_fingerprint(model).ok()?;
    Some(bytes.iter().map(|byte| format!("{byte:02x}")).collect())
}

/// 映射着加载 `id` 之前把它的专家文件目录 `files` 备好。`weights` 是这份权重的指纹，`layers` 是各层的专家各多少字节
/// （[`crate::fit::experts_layers`]），`available` 问一个目录所在的卷上空着多少。
///
/// - 目录里的专家文件不是照这份权重写的（记的指纹对不上，或者没记过、核不了）：都删掉，这一次加载重写。mlx-rt 打开
///   专家文件时只核行数和数组的名字，同名的模型换了一份权重（Hugging Face 缓存里的仓库换了提交）它看不出来；
/// - 写到一半留下的 `.partial` 删掉；
/// - 还没有文件的那几层要写多少，盘上写完剩不下 [`SPARE`] 就不加载（[`room`]）。一层的文件是写完才改成正式的名字的，
///   所以有文件的层是写全了的：都写全了就不查。
///
/// 过了以后把指纹记进目录：先记，文件由加载的那一步写。指纹读不出来（`None`）时不核、不记。
pub fn ready(
    id: &str,
    files: &Path,
    weights: Option<&str>,
    layers: &[(usize, u64)],
    available: &dyn Fn(&Path) -> Option<u64>,
) -> Result<(), Unready> {
    let with = |extension: &str| -> Vec<PathBuf> {
        let entries = std::fs::read_dir(files).into_iter().flatten().flatten().map(|entry| entry.path());
        entries.filter(|path| path.extension().is_some_and(|ext| ext == extension)).collect()
    };
    let stamp = files.join(STAMP);
    let recorded = std::fs::read_to_string(&stamp).ok().map(|text| text.trim().to_string());
    let same = weights.is_none() || recorded.as_deref() == weights;
    let mut leftovers = with("partial");
    if !same {
        leftovers.extend(with("rows"));
    }
    for path in leftovers {
        // 删不掉的旧文件不能留着用
        std::fs::remove_file(&path).map_err(|why| Unready::Files(format!("{}: {why}", path.display())))?;
    }
    let missing: u64 =
        layers.iter().filter(|(layer, _)| !files.join(format!("layer-{layer}.rows")).is_file()).map(|(_, b)| b).sum();
    if missing > 0 {
        let free = files.ancestors().find(|dir| dir.is_dir()).and_then(available);
        room(id, files, missing, free).map_err(Unready::Disk)?;
    }
    if let Some(weights) = weights.filter(|_| !same) {
        let written = std::fs::create_dir_all(files).and_then(|()| std::fs::write(&stamp, format!("{weights}\n")));
        written.map_err(|why| Unready::Files(format!("{}: {why}", stamp.display())))?;
    }
    Ok(())
}

/// [`ready`]，指纹和各层的大小从模型目录 `model` 读。`serve` 的加载和 `run` 自己加载时都走这里。
pub fn prepare(id: &str, files: &Path, model: &Path) -> Result<(), Unready> {
    ready(id, files, fingerprint(model).as_deref(), &crate::fit::experts_layers_of(model), &crate::available_bytes)
}

/// 一个模型的专家文件：模型删掉时一起删（从权重文件再写得出来，不进废纸篓）。没有就什么都不做。
pub fn forget(base: &Path, id: &str) {
    let files = dir(base).join(id);
    // 只删这个目录底下以模型的名字命名的那一个；名字里带路径分隔的不认
    if !id.is_empty() && !id.contains('/') && id != "." && id != ".." {
        let _ = std::fs::remove_dir_all(files);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(list: &[&str]) -> Vec<String> {
        list.iter().map(|arg| arg.to_string()).collect()
    }

    /// 32 GB 及以下的机器默认映射着用、留 4 GB；更大的、读不到内存的全读进内存；记了的照记的，0 是全部常驻
    #[test]
    fn small_machines_map_by_default_and_a_recorded_choice_wins() {
        assert_eq!((default(8), default(16), default(32)), (Kept::Gb(4), Kept::Gb(4), Kept::Gb(4)));
        assert_eq!((default(36), default(64), default(256), default(0)), (Kept::All, Kept::All, Kept::All, Kept::All));
        assert_eq!((kept(None, 32), kept(None, 64)), (Kept::Gb(4), Kept::All));
        assert_eq!((kept(Some(0), 32), kept(Some(8), 32), kept(Some(2), 64)), (Kept::All, Kept::Gb(8), Kept::Gb(2)));
        // 手改的文件里记得比滑块最大的一档还大：照最大的那一档，传给引擎的也是
        assert_eq!(
            (kept(Some(16), 32), kept(Some(17), 32), kept(Some(u64::MAX), 64)),
            (Kept::Gb(16), Kept::Gb(16), Kept::Gb(16))
        );
        assert_eq!(recorded(Some(4096), Path::new("/b")).last().map(String::as_str), Some("16"));
    }

    /// 补的参数：映射着用时是目录和几 GB；命令行上说过专家怎么放的不补；只给了几 GB 的留着它的数
    #[test]
    fn the_defaults_are_added_unless_the_command_line_says_where_the_experts_go() {
        let base = Path::new("/b");
        assert_eq!(defaults(&[], base, Kept::All), Vec::<String>::new());
        assert_eq!(defaults(&[], base, Kept::Gb(4)), args(&[DIR_FLAG, "/b/experts", GB_FLAG, "4"]));
        assert_eq!(defaults(&args(&[GB_FLAG, "2"]), base, Kept::Gb(4)), args(&[DIR_FLAG, "/b/experts"]));
        for given in [&[DIR_FLAG, "/e"][..], &[MEMORY_FLAG], &[MEMORY_FLAG, GB_FLAG, "2"]] {
            assert_eq!(defaults(&args(given), base, Kept::Gb(4)), Vec::<String>::new(), "{given:?}");
        }
        assert_eq!(recorded(None, base), Vec::<String>::new());
        assert_eq!(recorded(Some(0), base), args(&[MEMORY_FLAG]));
        assert_eq!(recorded(Some(6), base), args(&[DIR_FLAG, "/b/experts", GB_FLAG, "6"]));
    }

    /// 头一次写专家文件：盘上写完还剩得下 1 GiB 才加载；空着多少读不到时不拦
    #[test]
    fn a_first_load_needs_room_for_the_files() {
        let files = Path::new("/b/experts/m");
        let needed = 14_092_861_440;
        assert!(room("m", files, needed, None).is_ok());
        assert!(room("m", files, needed, Some(needed + SPARE)).is_ok());
        let short = room("m", files, needed, Some(needed + SPARE - 1)).unwrap_err();
        assert!(short.starts_with("Low disk: 14.1 GB needed, 15.2 GB free. Loading m with"), "{short}");
        assert!(short.contains("/b/experts/m") && short.contains(MEMORY_FLAG), "{short}");
        assert!(room("m", files, u64::MAX, Some(u64::MAX - 1)).is_err());
    }

    /// 记的数从 `B/tray.json` 读；没有文件、没有这一项、不是数的都当没记过
    #[test]
    fn the_recorded_choice_is_read_from_the_preferences() {
        let base = std::env::temp_dir().join(format!("luoke-engine-experts-read-{}", std::process::id()));
        std::fs::create_dir_all(&base).unwrap();
        assert_eq!((read(&base), chosen(&base, 32), chosen(&base, 64)), (None, Kept::Gb(4), Kept::All));
        for (text, recorded) in [
            (r#"{"engine": {"qwen4_experts_gb": 0}}"#, Some(0)),
            (r#"{"engine": {"qwen4_experts_gb": 6}, "lang": "en"}"#, Some(6)),
            (r#"{"engine": {"qwen4_experts_gb": "6"}}"#, None),
            (r#"{"engine": {"port": 9000}}"#, None),
            ("{", None),
        ] {
            std::fs::write(base.join(PREFS), text).unwrap();
            assert_eq!(read(&base), recorded, "{text}");
        }
        std::fs::write(base.join(PREFS), r#"{"engine": {"qwen4_experts_gb": 0}}"#).unwrap();
        assert_eq!(chosen(&base, 32), Kept::All);
        std::fs::remove_dir_all(&base).unwrap();
    }

    /// 删模型时只删 `B/experts/<模型>`，名字不像模型目录的不动
    #[test]
    fn forgetting_a_model_removes_only_its_own_files() {
        let base = std::env::temp_dir().join(format!("luoke-engine-experts-{}", std::process::id()));
        for model in ["one", "two"] {
            std::fs::create_dir_all(dir(&base).join(model)).unwrap();
            std::fs::write(dir(&base).join(model).join("layer-0.rows"), b"x").unwrap();
        }
        for odd in ["", ".", "..", "one/../two"] {
            forget(&base, odd);
        }
        assert!(dir(&base).join("one").is_dir() && dir(&base).join("two").is_dir());
        forget(&base, "one");
        forget(&base, "never-there");
        assert!(!dir(&base).join("one").exists() && dir(&base).join("two/layer-0.rows").is_file());
        std::fs::remove_dir_all(&base).unwrap();
    }

    /// 测试用的专家文件目录：`layers` 是已经写好的层，`extra` 是另放的文件
    fn files(label: &str, stamp: Option<&str>, layers: &[usize], extra: &[&str]) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("luoke-engine-experts-{label}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let files = dir.join("experts").join("m");
        std::fs::create_dir_all(&files).unwrap();
        for layer in layers {
            std::fs::write(files.join(format!("layer-{layer}.rows")), b"rows").unwrap();
        }
        for name in extra {
            std::fs::write(files.join(name), b"x").unwrap();
        }
        if let Some(stamp) = stamp {
            std::fs::write(files.join(STAMP), stamp).unwrap();
        }
        files
    }

    fn there(files: &Path) -> Vec<String> {
        let mut names: Vec<String> = std::fs::read_dir(files)
            .into_iter()
            .flatten()
            .flatten()
            .map(|entry| entry.file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        names
    }

    const LAYERS: &[(usize, u64)] = &[(0, 100), (1, 100), (2, 100)];

    /// 专家文件是照别的权重写的（指纹对不上、没记过指纹）：删了，这一次重写，记上现在的指纹。对得上的不动
    #[test]
    fn files_written_from_other_weights_are_written_again() {
        let plenty = |_: &Path| Some(u64::MAX);
        // 对得上、都写全了：不动，也不问盘
        let same = files("same", Some("aa\n"), &[0, 1, 2], &[]);
        ready("m", &same, Some("aa"), LAYERS, &|_| panic!("写全了的不查盘")).unwrap();
        assert_eq!(there(&same), ["layer-0.rows", "layer-1.rows", "layer-2.rows", STAMP]);
        // 换了一份权重：专家文件都删，记的指纹改成新的；目录里别的文件不动
        let other = files("other", Some("aa\n"), &[0, 1, 2], &["notes.txt"]);
        ready("m", &other, Some("bb"), LAYERS, &plenty).unwrap();
        assert_eq!(there(&other), ["notes.txt", STAMP]);
        assert_eq!(std::fs::read_to_string(other.join(STAMP)).unwrap(), "bb\n");
        // 没记过指纹的（以前的版本写的）核不了：也重写
        let unknown = files("unknown", None, &[0, 1, 2], &[]);
        ready("m", &unknown, Some("bb"), LAYERS, &plenty).unwrap();
        assert_eq!(there(&unknown), [STAMP]);
        // 指纹读不出来：不核、不记，文件留着
        let unread = files("unread", Some("aa\n"), &[0, 1, 2], &[]);
        ready("m", &unread, None, LAYERS, &plenty).unwrap();
        assert_eq!(there(&unread), ["layer-0.rows", "layer-1.rows", "layer-2.rows", STAMP]);
        // 还没有目录：建出来记上指纹
        let fresh = files("fresh", None, &[], &[]);
        std::fs::remove_dir_all(&fresh).unwrap();
        ready("m", &fresh, Some("cc"), LAYERS, &plenty).unwrap();
        assert_eq!(there(&fresh), [STAMP]);
        // 别的模型的专家文件不动
        let ours = files("neighbours", Some("aa\n"), &[0], &[]);
        let theirs = ours.parent().unwrap().join("n");
        std::fs::create_dir_all(&theirs).unwrap();
        std::fs::write(theirs.join("layer-0.rows"), b"rows").unwrap();
        ready("m", &ours, Some("bb"), LAYERS, &plenty).unwrap();
        assert_eq!((there(&ours), there(&theirs)), (vec![STAMP.to_string()], vec!["layer-0.rows".to_string()]));
        for dir in [same, other, unknown, unread, fresh, ours] {
            std::fs::remove_dir_all(dir.parent().unwrap().parent().unwrap()).unwrap();
        }
    }

    /// 头一次写到一半被打断过：留下的 `.partial` 删掉；还缺的层照大小查盘，不够就不加载；写全了的不查
    #[test]
    fn an_interrupted_write_is_cleaned_up_and_the_rest_needs_room() {
        // 三层里写好了一层，第二层写到一半
        let cut = files("cut", Some("aa\n"), &[0], &["layer-1.partial"]);
        let asked = std::cell::Cell::new(None);
        let short = |dir: &Path| {
            asked.set(Some(dir.to_path_buf()));
            Some(200 + SPARE - 1)
        };
        let refused = ready("m", &cut, Some("aa"), LAYERS, &short).unwrap_err();
        let Unready::Disk(why) = &refused else { panic!("{refused:?}") };
        assert!(why.starts_with("Low disk: 0.0 GB needed"), "{why}");
        assert_eq!(refused.clone().status().0, 507);
        // 问的是专家目录所在的卷；半截的已经删了，写好的那一层留着
        assert_eq!(
            (asked.take(), there(&cut)),
            (Some(cut.clone()), vec!["layer-0.rows".to_string(), STAMP.to_string()])
        );
        // 刚好够缺的两层再剩 1 GiB：过
        ready("m", &cut, Some("aa"), LAYERS, &|_| Some(200 + SPARE)).unwrap();
        // 空着多少读不到：不拦
        ready("m", &cut, Some("aa"), LAYERS, &|_| None).unwrap();
        // 目录还没有：问的是往上第一个在的目录
        let none = cut.parent().unwrap().join("later");
        ready("later", &none, None, LAYERS, &short).unwrap_err();
        assert_eq!(asked.take(), Some(cut.parent().unwrap().to_path_buf()));
        // 换了权重、盘又不够：旧文件删了（腾出来的也算进空着的），这一次不加载，指纹不记
        let stale = files("stale", Some("aa\n"), &[0, 1, 2], &[]);
        assert!(matches!(ready("m", &stale, Some("bb"), LAYERS, &short), Err(Unready::Disk(_))));
        assert_eq!(there(&stale), [STAMP]);
        assert_eq!(std::fs::read_to_string(stale.join(STAMP)).unwrap(), "aa\n");
        for dir in [cut, stale] {
            std::fs::remove_dir_all(dir.parent().unwrap().parent().unwrap()).unwrap();
        }
    }

    /// 从模型目录读指纹和各层的大小：同名的模型换了一份权重，照旧权重写的专家文件不留；权重没变的不动
    #[test]
    fn a_model_whose_weights_changed_gets_new_files() {
        let home = std::env::temp_dir().join(format!("luoke-engine-experts-weights-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&home);
        let weights = |name: &str, values: [u8; 16]| {
            let dir = home.join(name);
            std::fs::create_dir_all(&dir).unwrap();
            let header = concat!(
                r#"{"model.layers.0.mlp.switch_mlp.up_proj.weight":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"#,
                r#""model.layers.1.mlp.switch_mlp.up_proj.weight":{"dtype":"F32","shape":[2],"data_offsets":[8,16]}}"#
            );
            let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
            bytes.extend_from_slice(header.as_bytes());
            bytes.extend_from_slice(&values);
            std::fs::write(dir.join("model.safetensors"), bytes).unwrap();
            dir
        };
        let (first, again, second) = (weights("first", [1; 16]), weights("again", [1; 16]), weights("second", [2; 16]));
        // 同样的文件放在哪儿指纹都一样，换了内容的不一样；不是权重的读不出来
        assert_eq!(fingerprint(&first), fingerprint(&again));
        assert_ne!(fingerprint(&first), fingerprint(&second));
        assert_eq!((fingerprint(&first).unwrap().len(), fingerprint(&home.join("missing"))), (32, None));
        let files = home.join("experts").join("m");
        let written = |files: &Path| {
            for layer in 0..2 {
                std::fs::write(files.join(format!("layer-{layer}.rows")), b"rows").unwrap();
            }
        };
        prepare("m", &files, &first).unwrap();
        assert_eq!(there(&files), [STAMP]);
        written(&files);
        // 同一份权重（哪怕换了地方，Hugging Face 的仓库多一个只改说明的提交就是这样）：不动
        prepare("m", &files, &again).unwrap();
        assert_eq!(there(&files), ["layer-0.rows", "layer-1.rows", STAMP]);
        // 换了一份：旧的专家文件删掉
        prepare("m", &files, &second).unwrap();
        assert_eq!(there(&files), [STAMP]);
        assert_eq!(std::fs::read_to_string(files.join(STAMP)).unwrap().trim(), fingerprint(&second).unwrap());
        std::fs::remove_dir_all(&home).unwrap();
    }
}
