//! 设置窗口：每一页画什么（[`Item`]，不碰 AppKit，测试核的是这一层）和怎么画（[`draw`]）。
//!
//! 一页是几块：顶上一个大数字（[`Item::Hero`]），下面几组行（[`Item::Group`]）。一行是前面的图标或圆点、名字、后面的几个控件。
//! 每秒照最新的数重新描述一遍：只有字和进度变了（[`shape`] 一样）就原位改，控件不动；别的变了才整页重画。

use std::collections::HashMap;

use crate::experts::{self, Kept};
use crate::fetch::{self, Stage};
use crate::found::Source;
use crate::tray::{l, Choice, Doing, Engine, Lang, Prefs, Pulse};

const GIB: f64 = (1u64 << 30) as f64;

fn gib(bytes: u64) -> String {
    format!("{:.1}", bytes as f64 / GIB)
}

/// 按了一个控件做什么
#[derive(Clone, Debug, PartialEq)]
pub enum Press {
    Load(String),
    Unload(String),
    Download(String),
    Cancel(String),
    /// 启动时加载这个模型：开或者关
    Pin(String, bool),
    Trash(String),
    Reveal,
    /// 在访达里显示一个模型实际在哪（别的工具目录里的那些）
    RevealModel(String),
    CopyAddress,
    CopyKey,
    /// 选的是第几段由控件自己说
    Language,
    ShowSpeed(bool),
    Autoload(bool),
    ConfirmQuit(bool),
    Licenses,
    /// 让引擎停下再起来，用上改过的参数
    Restart,
    RevealLog,
    /// 把诊断信息放到剪贴板上
    CopyReport,
    /// 填的端口由输入框自己说
    Port,
    /// 下面几个：选的第几段、滑到第几档由控件自己说
    Lanes,
    Experts,
    PrefixCache,
    DiskCache,
    Context,
    Images(bool),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Tint {
    Plain,
    Accent,
    Danger,
}

/// 一行后面的一个控件
#[derive(Clone, Debug, PartialEq)]
pub enum Control {
    Text(String),
    /// 进度，0 到 1
    Bar(f64),
    /// 圆点：亮着的是在运行
    Dot(bool),
    /// 只有图标的按钮；`tip` 是鼠标停上去的提示，也是读屏读的名字
    Icon {
        symbol: &'static str,
        tip: &'static str,
        tint: Tint,
        press: Press,
    },
    Switch {
        on: bool,
        press: Press,
    },
    Choice {
        options: Vec<&'static str>,
        selected: usize,
        press: Press,
    },
    Button {
        title: &'static str,
        press: Press,
    },
    /// 滑杆：`stops` 档，现在在第 `at` 档（从 0 数）；`ticks` 是画不画刻度
    Slider {
        stops: usize,
        at: usize,
        ticks: bool,
        press: Press,
    },
    /// 能填的框，回车算数
    Field {
        value: String,
        press: Press,
    },
}

/// 一行最前面的
#[derive(Clone, Debug, PartialEq)]
pub enum Lead {
    Symbol(&'static str),
    Dot(bool),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Row {
    pub lead: Lead,
    pub name: String,
    /// 名字下面的一行小字
    pub note: Option<String>,
    pub trail: Vec<Control>,
}

/// 一页里的一块
#[derive(Clone, Debug, PartialEq)]
pub enum Item {
    /// 大数字、它的单位、右边的控件
    Hero {
        big: String,
        unit: String,
        trail: Vec<Control>,
    },
    Group(Vec<Row>),
    /// 「关于」：图标、版本、下面的控件
    Badge {
        version: String,
        trail: Vec<Control>,
    },
    /// 一条曲线：每秒一个数，旧的在前
    Chart(Vec<f64>),
    /// 并排的三个数，各自下面是它的名字
    Trio([(String, &'static str); 3]),
}

fn controls(items: &[Item]) -> impl Iterator<Item = &Control> {
    items.iter().flat_map(|item| -> Box<dyn Iterator<Item = &Control> + '_> {
        match item {
            Item::Hero { trail, .. } | Item::Badge { trail, .. } => Box::new(trail.iter()),
            Item::Group(rows) => Box::new(rows.iter().flat_map(|row| row.trail.iter())),
            Item::Chart(_) | Item::Trio(_) => Box::new(std::iter::empty()),
        }
    })
}

/// 一页里能按的控件各自做什么，照画的次序：控件的 `tag` 是它在这里的第几个。
pub fn presses(items: &[Item]) -> Vec<Press> {
    let pressed = controls(items).filter_map(|control| match control {
        Control::Icon { press, .. }
        | Control::Switch { press, .. }
        | Control::Choice { press, .. }
        | Control::Button { press, .. }
        | Control::Slider { press, .. }
        | Control::Field { press, .. } => Some(press.clone()),
        Control::Text(_) | Control::Bar(_) | Control::Dot(_) => None,
    });
    pressed.collect()
}

/// 一页里会跟着数变的字，照画的次序：每一块先是它自己的大字（大数字和单位，或者版本），再是控件里的字。
pub fn texts(items: &[Item]) -> Vec<String> {
    let mut found = Vec::new();
    for item in items {
        match item {
            Item::Hero { big, unit, .. } => found.extend([big.clone(), unit.clone()]),
            Item::Badge { version, .. } => found.push(version.clone()),
            Item::Trio(cells) => found.extend(cells.iter().map(|(value, _)| value.clone())),
            Item::Group(_) | Item::Chart(_) => {}
        }
        found.extend(controls(std::slice::from_ref(item)).filter_map(|control| match control {
            Control::Text(text) => Some(text.clone()),
            _ => None,
        }));
    }
    found
}

/// 一页里的进度条各自到哪儿，照画的次序。
pub fn levels(items: &[Item]) -> Vec<f64> {
    let bars = controls(items).filter_map(|control| match control {
        Control::Bar(level) => Some(*level),
        _ => None,
    });
    bars.collect()
}

/// 一页里的曲线各自是哪些数，照画的次序。
pub fn charts(items: &[Item]) -> Vec<&[f64]> {
    let found = items.iter().filter_map(|item| match item {
        Item::Chart(series) => Some(series.as_slice()),
        _ => None,
    });
    found.collect()
}

/// 一条曲线画成 SVG：`width`×`height`，线和线下面淡淡的一片都是珊瑚红；最高的那个数顶到上边（都是 0 时线贴着下边）。
pub fn chart_svg(series: &[f64], width: f64, height: f64) -> String {
    let top = series.iter().copied().fold(1.0, f64::max);
    let step = width / (series.len().max(2) - 1) as f64;
    let y = |value: f64| height - 1.5 - value.max(0.0) / top * (height - 8.0);
    let points: Vec<String> = series
        .iter()
        .enumerate()
        .map(|(index, value)| format!("{:.1},{:.1}", index as f64 * step, y(*value)))
        .collect();
    let line = points.join(" ");
    format!(
        concat!(
            r##"<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">"##,
            r##"<polygon points="0,{h} {line} {w},{h}" fill="#E8556B" fill-opacity="0.16"/>"##,
            r##"<polyline points="{line}" fill="none" stroke="#E8556B" stroke-width="1.5" stroke-linejoin="round"/>"##,
            "</svg>"
        ),
        w = width,
        h = height,
        line = line
    )
}

/// 把会跟着数变的字和进度抹掉：两次描述抹完一样，就只用原位改字，不用重画。
pub fn shape(items: &[Item]) -> Vec<Item> {
    let plain = |trail: &[Control]| -> Vec<Control> {
        let blank = trail.iter().map(|control| match control {
            Control::Text(_) => Control::Text(String::new()),
            Control::Bar(_) => Control::Bar(0.0),
            other => other.clone(),
        });
        blank.collect()
    };
    let blank = items.iter().map(|item| match item {
        Item::Hero { trail, .. } => Item::Hero { big: String::new(), unit: String::new(), trail: plain(trail) },
        Item::Badge { trail, .. } => Item::Badge { version: String::new(), trail: plain(trail) },
        Item::Chart(_) => Item::Chart(Vec::new()),
        Item::Trio(cells) => Item::Trio(cells.clone().map(|(_, name)| (String::new(), name))),
        Item::Group(rows) => {
            let rows = rows.iter().map(|row| Row { trail: plain(&row.trail), ..row.clone() });
            Item::Group(rows.collect())
        }
    });
    blank.collect()
}

/// 有几页
pub const TABS: usize = 6;
/// 各页在工具栏上的图标（SF Symbols）
pub const TAB_SYMBOLS: [&str; TABS] =
    ["gearshape", "shippingbox", "server.rack", "memorychip", "waveform.path.ecg", "info.circle"];

pub fn tab_names() -> [&'static str; TABS] {
    [
        l("常规", "General"),
        l("模型", "Models"),
        l("服务", "Server"),
        l("内存", "Memory"),
        l("诊断", "Diagnostics"),
        l("关于", "About"),
    ]
}

/// 「同时处理」的几段；没记过是引擎的默认 8
pub const LANES: [u64; 4] = [1, 2, 4, 8];
/// 「前缀缓存」的几档（MB）；没记过是引擎的默认 512
pub const PREFIX_MB: [u64; 7] = [0, 256, 512, 1024, 2048, 4096, 8192];
/// 「磁盘缓存」的几档（MB），0 是不落盘；再往右一档是引擎自己照磁盘上空着的地方定
pub const DISK_MB: [u64; 7] = [0, 1024, 2048, 4096, 8192, 16384, 32768];
/// 「最大上下文」第一段是照模型的，后面几段是这么多 token
pub const CONTEXT: [u64; 3] = [32768, 65536, 131072];

/// 离 `value` 最近的那一档是第几个
fn nearest(stops: &[u64], value: u64) -> usize {
    let far = |stop: &u64| stop.abs_diff(value);
    stops.iter().enumerate().min_by_key(|(_, stop)| far(stop)).map_or(0, |(index, _)| index)
}

/// 多少 MB，写成人看的
fn megabytes(mb: u64) -> String {
    match mb {
        0 => l("关", "Off").to_string(),
        mb if mb >= 1024 => format!("{} GB", mb / 1024),
        mb => format!("{mb} MB"),
    }
}

/// 「重启引擎」：改了还没用上时是珊瑚红的
fn restart(unapplied: bool) -> Control {
    let tint = if unapplied { Tint::Accent } else { Tint::Plain };
    icon("arrow.clockwise", l("重启引擎", "Restart Engine"), tint, Press::Restart)
}

fn row(symbol: &'static str, name: &str, trail: Vec<Control>) -> Row {
    Row { lead: Lead::Symbol(symbol), name: name.to_string(), note: None, trail }
}

/// 「常规」
pub fn general(choice: Choice, prefs: Prefs) -> Vec<Item> {
    let selected = match choice {
        Choice::System => 0,
        Choice::Fixed(Lang::Zh) => 1,
        Choice::Fixed(Lang::En) => 2,
    };
    let options = vec![l("跟随系统", "System"), "中文", "English"];
    let switch = |on: bool, press: Press| vec![Control::Switch { on, press }];
    vec![
        Item::Group(vec![
            row("globe", l("语言", "Language"), vec![Control::Choice { options, selected, press: Press::Language }]),
            row(
                "speedometer",
                l("图标旁显示速度", "Show Speed in Menu Bar"),
                switch(prefs.show_speed, Press::ShowSpeed(!prefs.show_speed)),
            ),
        ]),
        Item::Group(vec![
            row(
                "power",
                l("启动时加载模型", "Load Models at Launch"),
                switch(prefs.autoload, Press::Autoload(!prefs.autoload)),
            ),
            row(
                "rectangle.portrait.and.arrow.right",
                l("生成中退出先确认", "Confirm Quit While Generating"),
                switch(prefs.confirm_quit, Press::ConfirmQuit(!prefs.confirm_quit)),
            ),
        ]),
    ]
}

/// 本机的模型现在什么样：画「模型」那一页要的
pub struct Local<'a> {
    /// 模型目录里有的
    pub there: &'a [String],
    /// 加载着的，和各自权重的字节数
    pub loaded: &'a [(String, u64)],
    /// 引擎现在答不答
    pub up: bool,
    pub pending: &'a HashMap<String, Doing>,
    /// 启动时加载的
    pub pinned: &'a [String],
    /// 一个模型在盘上占多少字节
    pub size: &'a dyn Fn(&str) -> u64,
    /// 模型的文件在别的工具的目录里时是哪一家（`src/found.rs`）
    pub source: &'a dyn Fn(&str) -> Option<Source>,
}

/// 引擎说的原因放进一行里：太长的截掉
fn brief(why: &str) -> String {
    const MOST: usize = 30;
    match why.char_indices().nth(MOST) {
        Some((cut, _)) => format!("{}…", &why[..cut]),
        None => why.to_string(),
    }
}

/// 别家目录里的模型，「在访达中显示」那个按钮的提示
fn elsewhere(source: Source) -> &'static str {
    match source {
        Source::HuggingFace => l(
            "在访达中显示（这个模型在 Hugging Face 的缓存里，要删到那边删）",
            "Show in Finder (this model is in the Hugging Face cache; delete it there)",
        ),
        Source::Omlx => l(
            "在访达中显示（这个模型在 oMLX 的模型目录里，要删到那边删）",
            "Show in Finder (this model is in oMLX's model folder; delete it there)",
        ),
        Source::Luoke => l(
            "在访达中显示（这个模型在螺壳的模型目录里，要删到那边删）",
            "Show in Finder (this model is in Luoke's model folder; delete it there)",
        ),
    }
}

fn icon(symbol: &'static str, tip: &'static str, tint: Tint, press: Press) -> Control {
    Control::Icon { symbol, tip, tint, press }
}

/// 「模型」：顶上是本机的模型一共占多少、有几个；本机的每个一行；清单里还没有的每个一行。
/// 文件在别的工具目录里的模型（`src/found.rs`）也算本机的：名字下面写是哪一家，最后一个按钮不是废纸篓，是在访达里显示它在哪。
pub fn models(
    local: &Local,
    catalog: &[fetch::Model],
    stages: &HashMap<String, Stage>,
    staged: &dyn Fn(&fetch::Model) -> u64,
) -> Vec<Item> {
    let total: u64 = local.there.iter().map(|id| (local.size)(id)).sum();
    let count = local.there.len();
    let unit = if count == 1 {
        l("GB · 1 个模型", "GB · 1 model").to_string()
    } else {
        format!("GB · {count} {}", l("个模型", "models"))
    };
    let reveal = icon("folder", l("在访达中显示模型目录", "Show Model Folder in Finder"), Tint::Plain, Press::Reveal);
    let mut items = vec![Item::Hero { big: gib(total), unit, trail: vec![reveal] }];

    let weight = |id: &str| local.loaded.iter().find(|(loaded, _)| loaded == id).map(|(_, bytes)| *bytes);
    // 加载着的在前，和菜单里一样
    let ordered = local.there.iter().filter(|id| weight(id).is_some());
    let ordered = ordered.chain(local.there.iter().filter(|id| weight(id).is_none()));
    let mut rows = Vec::new();
    for id in ordered {
        let loaded = weight(id).is_some();
        let pinned = local.pinned.contains(id);
        let pin = icon(
            if pinned { "pin.fill" } else { "pin" },
            if pinned {
                l("启动时加载：开", "Load at Launch: On")
            } else {
                l("启动时加载：关", "Load at Launch: Off")
            },
            if pinned { Tint::Accent } else { Tint::Plain },
            Press::Pin(id.clone(), !pinned),
        );
        let size = Control::Text(format!("{} GB", gib((local.size)(id))));
        let act = |load: bool| match load {
            true => icon("play.fill", l("加载", "Load"), Tint::Plain, Press::Load(id.clone())),
            false => icon("eject.fill", l("卸载", "Unload"), Tint::Plain, Press::Unload(id.clone())),
        };
        let source = (local.source)(id);
        // 别家的文件不归这里删：最后一个按钮是在访达里显示它在哪
        let last = match source {
            Some(source) => icon("magnifyingglass", elsewhere(source), Tint::Plain, Press::RevealModel(id.clone())),
            None => icon("trash", l("移到废纸篓", "Move to Trash"), Tint::Danger, Press::Trash(id.clone())),
        };
        let mut trail = Vec::new();
        match (loaded, local.pending.get(id)) {
            (true, Some(Doing::Unloading)) => trail.push(Control::Text(l("卸载中…", "Unloading…").into())),
            (false, Some(Doing::Loading)) => trail.push(Control::Text(l("加载中…", "Loading…").into())),
            (true, failed) => {
                if let Some(Doing::Failed(why)) = failed {
                    trail.push(Control::Text(brief(why)));
                }
                trail.extend([size, pin, act(false)]);
                if source.is_some() {
                    trail.push(last);
                }
            }
            (false, failed) => {
                if let Some(Doing::Failed(why)) = failed {
                    trail.push(Control::Text(brief(why)));
                }
                trail.extend([size, pin]);
                if local.up {
                    trail.push(act(true));
                }
                trail.push(last);
            }
        }
        let note = source.map(|source| l(source.names().0, source.names().1).to_string());
        rows.push(Row { lead: Lead::Dot(loaded), name: id.clone(), note, trail });
    }
    if rows.is_empty() {
        let none = l("还没有模型", "No models yet");
        rows.push(Row { lead: Lead::Dot(false), name: none.to_string(), note: None, trail: Vec::new() });
    }
    items.push(Item::Group(rows));

    let get =
        |tip: &'static str, id: &str| icon("arrow.down.circle", tip, Tint::Accent, Press::Download(id.to_string()));
    let mut offered = Vec::new();
    for model in catalog.iter().filter(|model| !local.there.iter().any(|id| id == model.id)) {
        let whole = model.bytes().max(1);
        let part = |done: u64| {
            vec![Control::Bar(done as f64 / whole as f64), Control::Text(format!("{}%", done * 100 / whole))]
        };
        let trail = match stages.get(model.id) {
            Some(Stage::Fetching { done, .. }) => {
                let mut trail = part(*done);
                let cancel = Press::Cancel(model.id.to_string());
                trail.push(icon("stop.fill", l("取消下载", "Cancel Download"), Tint::Plain, cancel));
                trail
            }
            Some(Stage::Failed(why)) => vec![Control::Text(brief(why)), get(l("重试", "Retry"), model.id)],
            None => match staged(model) {
                0 => {
                    let size = Control::Text(format!("{} GB · {}", gib(model.bytes()), model.license));
                    vec![size, get(l("下载", "Download"), model.id)]
                }
                have => {
                    let mut trail = part(have);
                    trail.push(get(l("继续下载", "Resume Download"), model.id));
                    trail
                }
            },
        };
        let name = model.id.to_string();
        offered.push(Row { lead: Lead::Symbol("icloud.and.arrow.down"), name, note: None, trail });
    }
    if !offered.is_empty() {
        items.push(Item::Group(offered));
    }
    items
}

/// 「服务」：顶上是现在的端口和地址、重启引擎；下面是端口和同时处理几条（重启引擎后用上）、密钥（不显示，只能复制）。
pub fn server(host: &str, port: u16, up: bool, engine: &Engine, unapplied: bool) -> Vec<Item> {
    let copy = |tip: &'static str, press: Press| icon("doc.on.doc", tip, Tint::Plain, press);
    let lanes = Control::Choice {
        options: vec!["1", "2", "4", "8"],
        selected: nearest(&LANES, engine.lanes.unwrap_or(8)),
        press: Press::Lanes,
    };
    let field = Control::Field { value: engine.port.unwrap_or(port).to_string(), press: Press::Port };
    vec![
        Item::Hero {
            big: format!(":{port}"),
            unit: host.to_string(),
            trail: vec![Control::Dot(up), copy(l("复制地址", "Copy Address"), Press::CopyAddress), restart(unapplied)],
        },
        Item::Group(vec![
            row("number", l("端口", "Port"), vec![field]),
            row("arrow.triangle.branch", l("同时处理", "Concurrent Requests"), vec![lanes]),
        ]),
        Item::Group(vec![row(
            "key",
            l("密钥", "API Key"),
            vec![Control::Text("••••••••".into()), copy(l("复制密钥", "Copy API Key"), Press::CopyKey)],
        )]),
    ]
}

/// 「内存」：顶上是引擎现在用了多少、上限多少（起引擎时给了上限才有）；下面是 Qwen4 的专家留几 GB 在内存里、两层前缀缓存、
/// 最大上下文、接受不接受图片（重启引擎后用上）。`total_gb` 是这台机器的内存：没动过滑块时专家留多少照它定（`src/experts.rs`）。
pub fn memory(active: u64, ceiling: Option<u64>, total_gb: u64, engine: &Engine, unapplied: bool) -> Vec<Item> {
    let whole = ceiling.unwrap_or(total_gb.max(1) << 30).max(1);
    let unit = match ceiling {
        Some(ceiling) => format!("/ {:.0} GB", ceiling as f64 / GIB),
        None => "GB".to_string(),
    };
    let mut trail = vec![Control::Bar((active as f64 / whole as f64).min(1.0))];
    if unapplied {
        trail.push(restart(true));
    }
    // 常驻专家：1 GB 到 [`experts::MOST_GB`]，一档 1 GB，超出的专家留在文件里映射着用；最右一档是全部常驻、不映射
    let stops = experts::MOST_GB as usize + 1;
    let (at, kept) = match experts::kept(engine.experts_gb, total_gb) {
        Kept::Gb(gb) => {
            let gb = gb.clamp(1, experts::MOST_GB);
            (gb as usize - 1, format!("{gb} GB"))
        }
        Kept::All => (stops - 1, l("全部", "All").to_string()),
    };
    let prefix = nearest(&PREFIX_MB, engine.prefix_mb.unwrap_or(512));
    let disk = engine.disk_mb.map(|mb| nearest(&DISK_MB, mb));
    let slider = |stops: usize, at: usize, ticks: bool, press: Press| Control::Slider { stops, at, ticks, press };
    let context = Control::Choice {
        options: vec!["∞", "32K", "64K", "128K"],
        selected: engine.context.map_or(0, |tokens| nearest(&CONTEXT, tokens) + 1),
        press: Press::Context,
    };
    let images = engine.images.unwrap_or(true);
    vec![
        Item::Hero { big: gib(active), unit, trail },
        Item::Group(vec![row(
            "memorychip",
            l("常驻专家", "Experts in Memory"),
            vec![Control::Text(kept), slider(stops, at, false, Press::Experts)],
        )]),
        Item::Group(vec![
            row(
                "square.stack.3d.up",
                l("前缀缓存", "Prefix Cache"),
                vec![
                    Control::Text(megabytes(PREFIX_MB[prefix])),
                    slider(PREFIX_MB.len(), prefix, true, Press::PrefixCache),
                ],
            ),
            row(
                "internaldrive",
                l("磁盘缓存", "Disk Cache"),
                vec![
                    Control::Text(disk.map_or(l("自动", "Auto").to_string(), |at| megabytes(DISK_MB[at]))),
                    slider(DISK_MB.len() + 1, disk.unwrap_or(DISK_MB.len()), true, Press::DiskCache),
                ],
            ),
        ]),
        Item::Group(vec![
            row("text.alignleft", l("最大上下文", "Max Context"), vec![context]),
            row(
                "photo",
                l("接受图片", "Accept Images"),
                vec![Control::Switch { on: images, press: Press::Images(!images) }],
            ),
        ]),
    ]
}

/// 多少字节，写成人看的
fn size(bytes: u64) -> String {
    match bytes {
        bytes if bytes >= 1 << 30 => format!("{:.1} GB", bytes as f64 / GIB),
        bytes if bytes >= 1 << 20 => format!("{:.1} MB", bytes as f64 / (1u64 << 20) as f64),
        bytes => format!("{} KB", bytes.div_ceil(1024)),
    }
}

/// 「诊断」：顶上是现在的速度，下面是最近两分钟的曲线；起来以后的请求数、近 5 分钟首字用时的中位数（秒）、没成的请求数；
/// 日志（`log_bytes` 是它多大，没有这个文件就没有这一行）、复制诊断信息。
pub fn diagnostics(pulse: &Pulse, log_bytes: Option<u64>) -> Vec<Item> {
    let first = pulse.first_ms.map_or("—".to_string(), |ms| format!("{:.2}", ms / 1000.0));
    let mut rows = Vec::new();
    if let Some(bytes) = log_bytes {
        let reveal = icon("folder", l("在访达中显示日志", "Show Log in Finder"), Tint::Plain, Press::RevealLog);
        rows.push(row("doc.text", l("日志", "Log"), vec![Control::Text(size(bytes)), reveal]));
    }
    let copy = icon("doc.on.doc", l("复制诊断信息", "Copy Diagnostics"), Tint::Plain, Press::CopyReport);
    rows.push(row("stethoscope", l("诊断信息", "Diagnostics"), vec![copy]));
    vec![
        Item::Hero { big: pulse.rate.to_string(), unit: "token/s".to_string(), trail: Vec::new() },
        Item::Chart(pulse.series.clone()),
        Item::Trio([
            (pulse.requests.to_string(), l("请求", "Requests")),
            (first, l("首字 秒", "First Token, s")),
            (pulse.failed.to_string(), l("失败", "Failed")),
        ]),
        Item::Group(rows),
    ]
}

/// 「关于」
pub fn about(version: &str) -> Vec<Item> {
    let licenses = Control::Button { title: l("许可", "Licenses"), press: Press::Licenses };
    vec![Item::Badge { version: version.to_string(), trail: vec![licenses] }]
}

/// 各页画一遍用的样例（`tray-shot` 截图用，测试也用）：不问引擎、不读盘。
pub fn samples() -> [(&'static str, Vec<Item>); TABS] {
    let there =
        ["Qwen4-35B-A3B-oQ3e-mtp".to_string(), "Qwen3.5-0.8B-Base-4bit".to_string(), "Qwen3.5-9B-MLX-4bit".to_string()];
    let loaded = [(there[0].clone(), 14_066_220_441u64)];
    let pinned = [there[0].clone()];
    let pending = HashMap::new();
    let size = |id: &str| match id {
        "Qwen4-35B-A3B-oQ3e-mtp" => 30_861_398_785,
        "Qwen3.5-9B-MLX-4bit" => 5_990_000_000,
        _ => 455_000_000,
    };
    // 第三个是在 Hugging Face 的缓存里找到的
    let source = |id: &str| (id == "Qwen3.5-9B-MLX-4bit").then_some(Source::HuggingFace);
    let local = Local {
        there: &there,
        loaded: &loaded,
        up: true,
        pending: &pending,
        pinned: &pinned,
        size: &size,
        source: &source,
    };
    let mut stages = HashMap::new();
    let second = &fetch::CATALOG[1];
    stages.insert(second.id.to_string(), Stage::Fetching { done: second.bytes() * 37 / 100, checking: false });
    let prefs = Prefs { show_speed: true, autoload: true, confirm_quit: false };
    // 两段生成，中间歇了一阵
    let wave = |second: usize| match second {
        20..=58 => 96.0 + 22.0 * ((second as f64) * 0.9).sin(),
        80..=119 => 112.0 + 14.0 * ((second as f64) * 0.7).sin(),
        _ => 0.0,
    };
    let beat = Pulse {
        rate: 118,
        series: (0..crate::tray::CHART_S as usize).map(wave).collect(),
        requests: 42,
        failed: 2,
        first_ms: Some(310.0),
    };
    [
        ("general", general(Choice::System, prefs)),
        ("models", models(&local, fetch::CATALOG, &stages, &|_| 0)),
        ("server", server("127.0.0.1", 8000, true, &Engine::default(), false)),
        ("memory", memory(4_509_715_660, None, 32, &Engine { experts_gb: Some(4), ..Engine::default() }, true)),
        ("diagnostics", diagnostics(&beat, Some(3_355_443))),
        ("about", about(env!("CARGO_PKG_VERSION"))),
    ]
}

/// AppKit 的那一层：把 [`Item`] 画成视图。
#[allow(non_snake_case)]
pub mod draw {
    use std::path::Path;

    use objc2::rc::Retained;
    use objc2::runtime::AnyObject;
    use objc2::{msg_send, sel, AnyThread, MainThreadMarker, Message};
    use objc2_app_kit::{
        NSAppearance, NSAppearanceNameAqua, NSAppearanceNameDarkAqua, NSApplication, NSApplicationActivationPolicy,
        NSBackingStoreType, NSBitmapImageFileType, NSBitmapImageRep, NSBox, NSBoxType, NSButton, NSColor, NSControl,
        NSFont, NSImage, NSImageSymbolConfiguration, NSImageView, NSLayoutAttribute, NSProgressIndicator,
        NSSegmentSwitchTracking, NSSegmentedControl, NSSlider, NSStackView, NSStackViewDistribution,
        NSStackViewGravity, NSSwitch, NSTabViewController, NSTabViewControllerTabStyle, NSTabViewItem, NSTextAlignment,
        NSTextField, NSTitlePosition, NSUserInterfaceLayoutOrientation, NSView, NSViewController, NSWindow,
        NSWindowStyleMask,
    };
    use objc2_foundation::{
        ns_string, NSArray, NSData, NSDate, NSDictionary, NSEdgeInsets, NSPoint, NSRect, NSSize, NSString, NSURL,
    };

    use objc2_app_kit::NSEventMask;
    use objc2_foundation::NSDefaultRunLoopMode;

    use super::{chart_svg, samples, Control, Item, Lead, Row, Tint};

    /// 一页里每一块的宽度
    pub const WIDTH: f64 = 520.0;
    const ROW: f64 = 42.0;
    const BAR: f64 = 130.0;
    const SLIDER: f64 = 170.0;
    const FIELD: f64 = 76.0;
    const CHART: f64 = 96.0;

    /// 画好的一页里会原位改的：字和进度条，照 [`super::texts`]、[`super::levels`] 的次序
    #[derive(Default)]
    pub struct Live {
        pub texts: Vec<Retained<NSTextField>>,
        pub bars: Vec<Retained<NSProgressIndicator>>,
        /// 曲线，照 [`super::charts`] 的次序；数变了用 [`chart`] 再画一张换上
        pub charts: Vec<Retained<NSImageView>>,
    }

    /// 一条曲线画成图。系统读不了这份 SVG 时没有。
    pub fn chart(series: &[f64]) -> Option<Retained<NSImage>> {
        let svg = chart_svg(series, WIDTH, CHART);
        let image = NSImage::initWithData(NSImage::alloc(), &NSData::with_bytes(svg.as_bytes()))?;
        image.setSize(NSSize::new(WIDTH, CHART));
        Some(image)
    }

    /// 品牌的珊瑚红（#E8556B）
    pub fn coral() -> Retained<NSColor> {
        NSColor::colorWithSRGBRed_green_blue_alpha(0.910, 0.333, 0.420, 1.0)
    }

    fn text(
        mtm: MainThreadMarker,
        content: &str,
        font: Option<&NSFont>,
        color: Option<&NSColor>,
    ) -> Retained<NSTextField> {
        let label = NSTextField::labelWithString(&NSString::from_str(content), mtm);
        if font.is_some() {
            label.setFont(font);
        }
        if color.is_some() {
            label.setTextColor(color);
        }
        label
    }

    fn symbol(name: &str, tip: Option<&str>) -> Option<Retained<NSImage>> {
        let tip = tip.map(NSString::from_str);
        NSImage::imageWithSystemSymbolName_accessibilityDescription(&NSString::from_str(name), tip.as_deref())
    }

    /// 应用的图标：套成 .app 时 Resources/ 下的那一份。单个可执行文件没有，「关于」就不画图标。
    fn logo() -> Option<Retained<NSImage>> {
        let exe = std::env::current_exe().ok()?;
        let icon = exe.parent()?.join("../Resources/AppIcon.icns");
        NSImage::initWithContentsOfFile(NSImage::alloc(), &NSString::from_str(icon.to_str()?))
    }

    fn dot(mtm: MainThreadMarker, on: bool) -> Retained<NSTextField> {
        let color = if on { coral() } else { NSColor::tertiaryLabelColor() };
        text(mtm, "●", Some(&NSFont::systemFontOfSize(10.0)), Some(&color))
    }

    /// 当成普通的视图拿着
    fn up(view: &NSView) -> Retained<NSView> {
        view.retain()
    }

    fn wide(view: &NSView, width: f64) {
        view.widthAnchor().constraintEqualToConstant(width).setActive(true);
    }

    struct Builder<'a> {
        mtm: MainThreadMarker,
        /// 控件按了给谁发 `press:`；截图时没有
        target: Option<&'a AnyObject>,
        /// 下一个能按的控件的 `tag`
        tag: isize,
        live: Live,
    }

    impl Builder<'_> {
        /// 接上目标和动作，记下是第几个
        fn wire(&mut self, control: &NSControl) {
            // SAFETY: 目标是弱引用，Handler 活到进程结束；`press:` 是它的方法
            unsafe {
                control.setTarget(self.target);
                control.setAction(Some(sel!(press:)));
            }
            control.setTag(self.tag);
            self.tag += 1;
        }

        fn control(&mut self, control: &Control) -> Retained<NSView> {
            let mtm = self.mtm;
            match control {
                Control::Text(content) => {
                    let label = text(mtm, content, None, Some(&NSColor::secondaryLabelColor()));
                    self.live.texts.push(label.clone());
                    up(&label)
                }
                Control::Bar(level) => {
                    let bar = NSProgressIndicator::new(mtm);
                    bar.setIndeterminate(false);
                    bar.setMaxValue(1.0);
                    bar.setDoubleValue(*level);
                    wide(&bar, BAR);
                    self.live.bars.push(bar.clone());
                    up(&bar)
                }
                Control::Dot(on) => up(&dot(mtm, *on)),
                Control::Icon { symbol: name, tip, tint, .. } => {
                    let title = NSString::from_str(tip);
                    // 带边框的按钮不照 `contentTintColor` 染图标：颜色直接配在图标上
                    let color = match tint {
                        Tint::Plain => None,
                        Tint::Accent => Some(coral()),
                        Tint::Danger => Some(NSColor::systemRedColor()),
                    };
                    let image = symbol(name, Some(tip)).map(|image| match &color {
                        Some(color) => {
                            let tinted = NSImageSymbolConfiguration::configurationWithHierarchicalColor(color);
                            image.imageWithSymbolConfiguration(&tinted).unwrap_or(image)
                        }
                        None => image,
                    });
                    // SAFETY: 目标和动作在 `wire` 里设
                    let button = unsafe {
                        match image {
                            Some(image) => NSButton::buttonWithImage_target_action(&image, None, None, mtm),
                            None => NSButton::buttonWithTitle_target_action(&title, None, None, mtm),
                        }
                    };
                    button.setToolTip(Some(&title));
                    self.wire(&button);
                    up(&button)
                }
                Control::Switch { on, .. } => {
                    let switch = NSSwitch::new(mtm);
                    switch.setState(isize::from(*on));
                    self.wire(&switch);
                    up(&switch)
                }
                Control::Choice { options, selected, .. } => {
                    let labels: Vec<Retained<NSString>> =
                        options.iter().map(|option| NSString::from_str(option)).collect();
                    // SAFETY: 目标和动作在 `wire` 里设
                    let choice = unsafe {
                        NSSegmentedControl::segmentedControlWithLabels_trackingMode_target_action(
                            &NSArray::from_retained_slice(&labels),
                            NSSegmentSwitchTracking::SelectOne,
                            None,
                            None,
                            mtm,
                        )
                    };
                    choice.setSelectedSegment(*selected as isize);
                    self.wire(&choice);
                    up(&choice)
                }
                Control::Button { title, .. } => {
                    // SAFETY: 目标和动作在 `wire` 里设
                    let button =
                        unsafe { NSButton::buttonWithTitle_target_action(&NSString::from_str(title), None, None, mtm) };
                    self.wire(&button);
                    up(&button)
                }
                Control::Slider { stops, at, ticks, .. } => {
                    let last = stops.saturating_sub(1) as f64;
                    // SAFETY: 目标和动作在 `wire` 里设
                    let slider = unsafe {
                        NSSlider::sliderWithValue_minValue_maxValue_target_action(
                            *at as f64, 0.0, last, None, None, mtm,
                        )
                    };
                    // 松手才算数：拖的当中不记、不重画
                    slider.setContinuous(false);
                    if *ticks {
                        slider.setNumberOfTickMarks(*stops as isize);
                        slider.setAllowsTickMarkValuesOnly(true);
                    }
                    wide(&slider, SLIDER);
                    self.wire(&slider);
                    up(&slider)
                }
                Control::Field { value, .. } => {
                    let field = NSTextField::textFieldWithString(&NSString::from_str(value), mtm);
                    field.setAlignment(NSTextAlignment::Right);
                    wide(&field, FIELD);
                    self.wire(&field);
                    up(&field)
                }
            }
        }

        fn trail(&mut self, line: &NSStackView, controls: &[Control]) {
            for control in controls {
                line.addView_inGravity(&self.control(control), NSStackViewGravity::Trailing);
            }
        }

        fn row(&mut self, row: &Row) -> Retained<NSStackView> {
            let mtm = self.mtm;
            let line = NSStackView::new(mtm);
            line.setSpacing(10.0);
            line.setEdgeInsets(NSEdgeInsets { top: 0.0, left: 14.0, bottom: 0.0, right: 12.0 });
            wide(&line, WIDTH - 2.0);
            line.heightAnchor().constraintGreaterThanOrEqualToConstant(ROW).setActive(true);
            match &row.lead {
                Lead::Symbol(name) => {
                    if let Some(image) = symbol(name, None) {
                        let picture = NSImageView::imageViewWithImage(&image, mtm);
                        picture.setContentTintColor(Some(&NSColor::secondaryLabelColor()));
                        wide(&picture, 20.0);
                        line.addView_inGravity(&picture, NSStackViewGravity::Leading);
                    }
                }
                Lead::Dot(on) => line.addView_inGravity(&dot(mtm, *on), NSStackViewGravity::Leading),
            }
            let name = text(mtm, &row.name, None, None);
            match &row.note {
                Some(note) => {
                    let small = NSFont::systemFontOfSize(11.0);
                    let note = text(mtm, note, Some(&small), Some(&NSColor::secondaryLabelColor()));
                    let both = NSStackView::new(mtm);
                    both.setOrientation(NSUserInterfaceLayoutOrientation::Vertical);
                    both.setAlignment(NSLayoutAttribute::Leading);
                    both.setSpacing(1.0);
                    both.addArrangedSubview(&name);
                    both.addArrangedSubview(&note);
                    line.addView_inGravity(&both, NSStackViewGravity::Leading);
                }
                None => line.addView_inGravity(&name, NSStackViewGravity::Leading),
            }
            self.trail(&line, &row.trail);
            line
        }

        fn item(&mut self, item: &Item) -> Retained<NSView> {
            let mtm = self.mtm;
            match item {
                Item::Hero { big, unit, trail } => {
                    let line = NSStackView::new(mtm);
                    line.setSpacing(10.0);
                    line.setAlignment(NSLayoutAttribute::LastBaseline);
                    wide(&line, WIDTH);
                    let big = text(mtm, big, Some(&NSFont::boldSystemFontOfSize(56.0)), None);
                    let unit = text(
                        mtm,
                        unit,
                        Some(&NSFont::boldSystemFontOfSize(17.0)),
                        Some(&NSColor::secondaryLabelColor()),
                    );
                    line.addView_inGravity(&big, NSStackViewGravity::Leading);
                    line.addView_inGravity(&unit, NSStackViewGravity::Leading);
                    self.live.texts.extend([big, unit]);
                    self.trail(&line, trail);
                    up(&line)
                }
                Item::Group(rows) => {
                    let inner = NSStackView::new(mtm);
                    inner.setOrientation(NSUserInterfaceLayoutOrientation::Vertical);
                    inner.setAlignment(NSLayoutAttribute::Leading);
                    inner.setSpacing(0.0);
                    for (index, row) in rows.iter().enumerate() {
                        if index > 0 {
                            let rule = NSBox::new(mtm);
                            rule.setBoxType(NSBoxType::Separator);
                            wide(&rule, WIDTH - 2.0);
                            inner.addArrangedSubview(&rule);
                        }
                        inner.addArrangedSubview(&self.row(row));
                    }
                    let group = NSBox::new(mtm);
                    group.setBoxType(NSBoxType::Custom);
                    group.setTitlePosition(NSTitlePosition::NoTitle);
                    group.setCornerRadius(10.0);
                    group.setBorderWidth(1.0);
                    group.setBorderColor(&NSColor::separatorColor());
                    group.setFillColor(&NSColor::controlBackgroundColor());
                    group.setContentViewMargins(NSSize::new(0.0, 0.0));
                    wide(&group, WIDTH);
                    if let Some(content) = group.contentView() {
                        inner.setTranslatesAutoresizingMaskIntoConstraints(false);
                        content.addSubview(&inner);
                        inner.topAnchor().constraintEqualToAnchor(&content.topAnchor()).setActive(true);
                        inner.leadingAnchor().constraintEqualToAnchor(&content.leadingAnchor()).setActive(true);
                    }
                    // 框跟着里面的行一样高（上下各留 1 点的边）
                    group.heightAnchor().constraintEqualToAnchor_constant(&inner.heightAnchor(), 2.0).setActive(true);
                    up(&group)
                }
                Item::Chart(series) => {
                    let picture = NSImageView::new(mtm);
                    picture.setImage(chart(series).as_deref());
                    wide(&picture, WIDTH);
                    picture.heightAnchor().constraintEqualToConstant(CHART).setActive(true);
                    self.live.charts.push(picture.clone());
                    up(&picture)
                }
                Item::Trio(cells) => {
                    let line = NSStackView::new(mtm);
                    line.setDistribution(NSStackViewDistribution::FillEqually);
                    line.setSpacing(0.0);
                    wide(&line, WIDTH);
                    for (value, name) in cells {
                        let cell = NSStackView::new(mtm);
                        cell.setOrientation(NSUserInterfaceLayoutOrientation::Vertical);
                        cell.setAlignment(NSLayoutAttribute::CenterX);
                        cell.setSpacing(2.0);
                        let value = text(mtm, value, Some(&NSFont::boldSystemFontOfSize(26.0)), None);
                        let name = text(
                            mtm,
                            name,
                            Some(&NSFont::systemFontOfSize(11.0)),
                            Some(&NSColor::secondaryLabelColor()),
                        );
                        cell.addArrangedSubview(&value);
                        cell.addArrangedSubview(&name);
                        self.live.texts.push(value);
                        line.addArrangedSubview(&cell);
                    }
                    up(&line)
                }
                Item::Badge { version, trail } => {
                    let column = NSStackView::new(mtm);
                    column.setOrientation(NSUserInterfaceLayoutOrientation::Vertical);
                    column.setAlignment(NSLayoutAttribute::CenterX);
                    column.setSpacing(12.0);
                    column.setEdgeInsets(NSEdgeInsets { top: 18.0, left: 0.0, bottom: 6.0, right: 0.0 });
                    wide(&column, WIDTH);
                    if let Some(image) = logo() {
                        let picture = NSImageView::imageViewWithImage(&image, mtm);
                        wide(&picture, 104.0);
                        picture.heightAnchor().constraintEqualToConstant(104.0).setActive(true);
                        column.addArrangedSubview(&picture);
                    }
                    let version = text(mtm, version, Some(&NSFont::boldSystemFontOfSize(46.0)), None);
                    column.addArrangedSubview(&version);
                    self.live.texts.push(version);
                    for control in trail {
                        column.addArrangedSubview(&self.control(control));
                    }
                    up(&column)
                }
            }
        }
    }

    /// 把一页画出来：各块的视图，和里面会原位改的字、进度条。
    pub fn build(mtm: MainThreadMarker, items: &[Item], target: Option<&AnyObject>) -> (Vec<Retained<NSView>>, Live) {
        let mut builder = Builder { mtm, target, tag: 0, live: Live::default() };
        let views = items.iter().map(|item| builder.item(item)).collect();
        (views, builder.live)
    }

    /// 一页的底：一列，四周留边。画好的各块用 [`fill`] 放进去。
    pub fn page(mtm: MainThreadMarker) -> Retained<NSStackView> {
        let page = NSStackView::new(mtm);
        page.setOrientation(NSUserInterfaceLayoutOrientation::Vertical);
        page.setAlignment(NSLayoutAttribute::Leading);
        page.setSpacing(14.0);
        page.setEdgeInsets(NSEdgeInsets { top: 20.0, left: 26.0, bottom: 24.0, right: 26.0 });
        page
    }

    /// 把一页的内容换成 `views`。
    pub fn fill(page: &NSStackView, views: &[Retained<NSView>]) {
        page.setViews_inGravity(&NSArray::from_retained_slice(views), NSStackViewGravity::Top);
    }

    /// 一张每点 2×2 个像素的空位图，画出来的图放大了看不糊。
    fn sharp(size: NSSize) -> Option<Retained<NSBitmapImageRep>> {
        let (wide, high) = ((size.width * 2.0).ceil() as isize, (size.height * 2.0).ceil() as isize);
        // SAFETY: 不给现成的缓冲（空指针），让它自己分配；别的参数是一张 8 位 RGBA 的图
        let drawn: Option<Retained<NSBitmapImageRep>> = unsafe {
            msg_send![
                NSBitmapImageRep::alloc(),
                initWithBitmapDataPlanes: std::ptr::null_mut::<*mut u8>(),
                pixelsWide: wide,
                pixelsHigh: high,
                bitsPerSample: 8isize,
                samplesPerPixel: 4isize,
                hasAlpha: true,
                isPlanar: false,
                colorSpaceName: ns_string!("NSDeviceRGBColorSpace"),
                bytesPerRow: 0isize,
                bitsPerPixel: 0isize,
            ]
        };
        let drawn = drawn?;
        drawn.setSize(size);
        Some(drawn)
    }

    /// 把一个视图照它现在的大小画成 PNG。
    fn snapshot(view: &NSView, path: &Path) -> Result<(), String> {
        view.layoutSubtreeIfNeeded();
        let rect = view.bounds();
        let drawn =
            sharp(rect.size).or_else(|| view.bitmapImageRepForCachingDisplayInRect(rect)).ok_or("画不出位图")?;
        view.cacheDisplayInRect_toBitmapImageRep(rect, &drawn);
        // SAFETY: 不带属性，存成 PNG
        let png = unsafe { drawn.representationUsingType_properties(NSBitmapImageFileType::PNG, &NSDictionary::new()) };
        let png = png.ok_or("存不成 PNG")?;
        std::fs::write(path, png.to_vec()).map_err(|why| format!("写不了 {}：{why}", path.display()))
    }

    /// 把自己的一个窗口照屏幕上的样子（带阴影）存成 PNG：问窗口服务器要的图，所以毛玻璃、选着的那一页都和看到的一样。
    /// 进程要自己窗口的图不用录屏权限。没有图形会话、窗口没显示时拿不到，返回 false。
    fn capture(window: &NSWindow, path: &Path) -> bool {
        use std::ffi::c_void;
        #[link(name = "CoreGraphics", kind = "framework")]
        extern "C" {
            fn CGWindowListCreateImage(bounds: NSRect, list: u32, window: u32, image: u32) -> *mut c_void;
            fn CGImageRelease(image: *mut c_void);
        }
        #[link(name = "ImageIO", kind = "framework")]
        extern "C" {
            fn CGImageDestinationCreateWithURL(
                url: *const c_void,
                kind: *const c_void,
                count: usize,
                options: *const c_void,
            ) -> *mut c_void;
            fn CGImageDestinationAddImage(to: *mut c_void, image: *mut c_void, properties: *const c_void);
            fn CGImageDestinationFinalize(to: *mut c_void) -> bool;
        }
        #[link(name = "CoreFoundation", kind = "framework")]
        extern "C" {
            fn CFRelease(object: *const c_void);
        }
        /// 只要这一个窗口
        const ONLY_THIS: u32 = 1 << 3;
        /// 照屏幕的清晰度（视网膜屏是每点 2×2 个像素）
        const SHARPEST: u32 = 1 << 3;
        let Some(place) = path.to_str() else { return false };
        let url = NSURL::fileURLWithPath(&NSString::from_str(place));
        // `CGRectNull`：范围照窗口自己的（带阴影）
        let whole = NSRect::new(NSPoint::new(f64::INFINITY, f64::INFINITY), NSSize::new(0.0, 0.0));
        // SAFETY: 窗口号是这个进程自己的窗口；拿到的图和写图的对象用完都还掉。NSURL、NSString 可以当 CFURL、CFString 用
        unsafe {
            let image = CGWindowListCreateImage(whole, ONLY_THIS, window.windowNumber() as u32, SHARPEST);
            if image.is_null() {
                return false;
            }
            let kind: *const NSString = ns_string!("public.png");
            let to = CGImageDestinationCreateWithURL(Retained::as_ptr(&url).cast(), kind.cast(), 1, std::ptr::null());
            let written = !to.is_null() && {
                CGImageDestinationAddImage(to, image, std::ptr::null());
                CGImageDestinationFinalize(to)
            };
            if !to.is_null() {
                CFRelease(to);
            }
            CGImageRelease(image);
            written
        }
    }

    /// `tray-shot`：把各页照 [`samples`] 各画两张 PNG 放进 `dir`（看排版、给文档配图用，不起引擎、不显示窗口）：
    /// `<页>.png` 只有那一页的内容，`window-<页>.png` 是整个设置窗口（标题栏、工具栏都在）。`dark` 是画深色的。
    pub fn shot(dir: &Path, dark: bool) -> Result<(), String> {
        let mtm = MainThreadMarker::new().ok_or("要在主线程上画")?;
        let app = NSApplication::sharedApplication(mtm);
        // SAFETY: 系统给的常量，进程活着它就在
        let name = unsafe {
            if dark {
                NSAppearanceNameDarkAqua
            } else {
                NSAppearanceNameAqua
            }
        };
        app.setAppearance(NSAppearance::appearanceNamed(name).as_deref());
        std::fs::create_dir_all(dir).map_err(|why| format!("建不了 {}：{why}", dir.display()))?;
        let style = NSWindowStyleMask::Titled | NSWindowStyleMask::Closable | NSWindowStyleMask::Miniaturizable;
        let frame = NSRect::new(NSPoint::new(0.0, 0.0), NSSize::new(WIDTH + 52.0, 300.0));
        // SAFETY: 在主线程上建一个普通的窗口，不显示；关掉时不释放
        let window = unsafe {
            let window = NSWindow::initWithContentRect_styleMask_backing_defer(
                mtm.alloc(),
                frame,
                style,
                NSBackingStoreType::Buffered,
                true,
            );
            window.setReleasedWhenClosed(false);
            window
        };
        let tabs = NSTabViewController::new(mtm);
        tabs.setTabStyle(NSTabViewControllerTabStyle::Toolbar);
        let mut sheets = Vec::new();
        for (index, (name, items)) in samples().into_iter().enumerate() {
            let (views, _) = build(mtm, &items, None);
            let alone = page(mtm);
            fill(&alone, &views);
            alone.setFrameSize(alone.fittingSize());
            snapshot(&alone, &dir.join(format!("{name}.png")))?;
            // 窗口里的那一份另画：一个视图只能在一处
            let (views, _) = build(mtm, &items, None);
            let sheet = page(mtm);
            fill(&sheet, &views);
            let controller = NSViewController::new(mtm);
            controller.setView(&sheet);
            controller.setPreferredContentSize(sheet.fittingSize());
            let tab = NSTabViewItem::tabViewItemWithViewController(&controller);
            tab.setImage(symbol(super::TAB_SYMBOLS[index], None).as_deref());
            tab.setLabel(&NSString::from_str(super::tab_names()[index]));
            tabs.addTabViewItem(&tab);
            sheets.push((name, sheet));
        }
        window.setContentViewController(Some(&tabs));
        // 有图形会话时把窗口显示出来、当上当前窗口再截（标题栏的三个圆点、强调色才是用着时的样子）：屏幕上会看到它闪过几秒，
        // 程序坞里也多一个图标。屏幕锁着时当不上当前窗口，截到的是没在用的样子。
        // 没有图形会话（经 ssh 起的）时这几步不起作用，画出来的是没在用的窗口的样子。
        // 等一阵，当中把应用的事件照常处理（当上当前应用、换页都是经事件来的）
        let wait = |seconds: f64| {
            let until = NSDate::dateWithTimeIntervalSinceNow(seconds);
            // SAFETY: 系统给的常量，进程活着它就在
            let mode = unsafe { NSDefaultRunLoopMode };
            while let Some(event) =
                app.nextEventMatchingMask_untilDate_inMode_dequeue(NSEventMask::Any, Some(&until), mode, true)
            {
                app.sendEvent(&event);
            }
        };
        app.setActivationPolicy(NSApplicationActivationPolicy::Regular);
        app.finishLaunching();
        window.center();
        window.makeKeyAndOrderFront(None);
        #[allow(deprecated)]
        app.activateIgnoringOtherApps(true);
        wait(1.5);
        for (index, (name, sheet)) in sheets.iter().enumerate() {
            tabs.setSelectedTabViewItemIndex(index as isize);
            window.setContentSize(sheet.fittingSize());
            wait(0.4);
            window.displayIfNeeded();
            let to = dir.join(format!("window-{name}.png"));
            if capture(&window, &to) {
                continue;
            }
            // SAFETY: 窗口的内容视图的上一层是窗口的外框，窗口活着它就在
            let whole = window.contentView().and_then(|content| unsafe { content.superview() });
            let whole = whole.ok_or("窗口没有外框")?;
            snapshot(&whole, &to)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn group(item: &Item) -> &[Row] {
        match item {
            Item::Group(rows) => rows,
            other => panic!("不是一组行：{other:?}"),
        }
    }

    /// 「模型」那一页：加载着的在前；各种状态下一行里有什么、按了做什么
    #[test]
    fn the_models_page() {
        crate::tray::speak_here(Lang::En);
        let there = ["a".to_string(), "b".to_string(), "c".to_string()];
        let loaded = [("b".to_string(), 3u64 << 30)];
        let pinned = ["b".to_string()];
        let mut pending = HashMap::new();
        pending.insert("c".to_string(), Doing::Loading);
        let size = |_: &str| 1u64 << 30;
        let nowhere = |_: &str| None;
        let local = Local {
            there: &there,
            loaded: &loaded,
            up: true,
            pending: &pending,
            pinned: &pinned,
            size: &size,
            source: &nowhere,
        };
        let catalog = &fetch::CATALOG[..1];
        let none = HashMap::new();
        let items = models(&local, catalog, &none, &|_| 0);
        assert_eq!(items.len(), 3);
        assert!(matches!(&items[0], Item::Hero { big, unit, .. } if big == "3.0" && unit == "GB · 3 models"));
        let rows = group(&items[1]);
        assert_eq!(
            rows.iter().map(|row| (row.name.as_str(), &row.lead)).collect::<Vec<_>>(),
            [("b", &Lead::Dot(true)), ("a", &Lead::Dot(false)), ("c", &Lead::Dot(false))]
        );
        assert_eq!(rows[2].trail, [Control::Text("Loading…".into())]);
        assert_eq!(
            presses(&items),
            [
                Press::Reveal,
                Press::Pin("b".into(), false),
                Press::Unload("b".into()),
                Press::Pin("a".into(), true),
                Press::Load("a".into()),
                Press::Trash("a".into()),
                Press::Download(catalog[0].id.into()),
            ]
        );
        // 引擎不答：没加载的不能加载，别的照旧
        let down = models(&Local { up: false, ..local }, catalog, &none, &|_| 0);
        assert!(!presses(&down).contains(&Press::Load("a".into())));
        assert!(presses(&down).contains(&Press::Trash("a".into())));

        // 在下载：进度和百分比会变，别的不变，所以只用原位改
        let id = catalog[0].id.to_string();
        let at = |done: u64| {
            let mut stages = HashMap::new();
            stages.insert(id.clone(), Stage::Fetching { done, checking: false });
            models(&local, catalog, &stages, &|_| 0)
        };
        let (early, late) = (at(catalog[0].bytes() / 4), at(catalog[0].bytes() / 2));
        assert_eq!(shape(&early), shape(&late));
        assert_ne!(shape(&early), shape(&items));
        let near =
            |items: &[Item]| levels(items).iter().map(|level| (level * 100.0).round() as u32).collect::<Vec<_>>();
        assert_eq!((near(&early), near(&late)), (vec![25], vec![50]));
        assert_eq!(texts(&late), ["3.0", "GB · 3 models", "1.0 GB", "1.0 GB", "Loading…", "49%"]);
        assert_eq!(presses(&late).last(), Some(&Press::Cancel(id.clone())));
        // 取过一半、现在没在取：接着取；没取成：写原因、可以再试
        let half = models(&local, catalog, &none, &|model| model.bytes() / 2);
        assert_eq!((near(&half), presses(&half).last()), (vec![50], Some(&Press::Download(id.clone()))));
        let mut stages = HashMap::new();
        stages.insert(id.clone(), Stage::Failed("x".repeat(40)));
        let failed = models(&local, catalog, &stages, &|_| 0);
        assert_eq!(texts(&failed).last().map(|text| text.chars().count()), Some(31));
        // 一个模型都没有
        let empty = Local { there: &[], loaded: &[], ..local };
        let items = models(&empty, &[], &none, &|_| 0);
        assert_eq!(group(&items[1])[0].name, "No models yet");
        assert_eq!((items.len(), presses(&items)), (2, vec![Press::Reveal]));

        // 别的工具目录里的模型：名字下面写是哪一家；不给废纸篓，给「在访达中显示」，加载着的也有
        let theirs = |id: &str| match id {
            "a" => Some(Source::HuggingFace),
            "b" => Some(Source::Omlx),
            _ => None,
        };
        let none_pending = HashMap::new();
        let found = Local { source: &theirs, pending: &none_pending, ..local };
        let items = models(&found, &[], &none, &|_| 0);
        let rows = group(&items[1]);
        assert_eq!(
            rows.iter().map(|row| (row.name.as_str(), row.note.as_deref())).collect::<Vec<_>>(),
            [("b", Some("oMLX")), ("a", Some("Hugging Face cache")), ("c", None)]
        );
        assert!(matches!(&items[0], Item::Hero { big, unit, .. } if big == "3.0" && unit == "GB · 3 models"));
        assert_eq!(
            presses(&items),
            [
                Press::Reveal,
                Press::Pin("b".into(), false),
                Press::Unload("b".into()),
                Press::RevealModel("b".into()),
                Press::Pin("a".into(), true),
                Press::Load("a".into()),
                Press::RevealModel("a".into()),
                Press::Pin("c".into(), true),
                Press::Load("c".into()),
                Press::Trash("c".into()),
            ]
        );
    }

    /// 别的几页：开关按下去是换成另一边；密钥不写出来；样例四页都画得出描述
    #[test]
    fn the_other_pages() {
        crate::tray::speak_here(Lang::En);
        let prefs = Prefs { show_speed: true, autoload: false, confirm_quit: true };
        let items = general(Choice::Fixed(Lang::En), prefs);
        assert_eq!(
            presses(&items),
            [Press::Language, Press::ShowSpeed(false), Press::Autoload(true), Press::ConfirmQuit(false)]
        );
        assert!(matches!(&group(&items[0])[0].trail[0], Control::Choice { selected: 2, .. }));
        let items = server("127.0.0.1", 8000, true, &Engine::default(), false);
        assert_eq!(texts(&items), [":8000", "127.0.0.1", "••••••••"]);
        assert_eq!(presses(&items), [Press::CopyAddress, Press::Restart, Press::Port, Press::Lanes, Press::CopyKey]);
        // 没记过：框里是现在的端口，同时处理是引擎的默认 8；记了的照记的，改了还没用上时重启是珊瑚红的
        let rows = group(&items[1]);
        assert_eq!(rows[0].trail, [Control::Field { value: "8000".into(), press: Press::Port }]);
        assert!(matches!(&rows[1].trail[0], Control::Choice { selected: 3, .. }));
        let kept = Engine { port: Some(9000), lanes: Some(2), ..Engine::default() };
        let items = server("127.0.0.1", 8000, true, &kept, true);
        assert_eq!(texts(&items)[0], ":8000");
        let rows = group(&items[1]);
        assert_eq!(rows[0].trail, [Control::Field { value: "9000".into(), press: Press::Port }]);
        assert!(matches!(&rows[1].trail[0], Control::Choice { selected: 1, .. }));
        let tinted = |items: &[Item]| match &items[0] {
            Item::Hero { trail, .. } => trail
                .iter()
                .any(|control| matches!(control, Control::Icon { tint: Tint::Accent, press: Press::Restart, .. })),
            _ => false,
        };
        assert!(tinted(&items) && !tinted(&server("127.0.0.1", 8000, true, &kept, false)));
        assert_eq!(texts(&about("1.2.3")), ["1.2.3"]);
        assert_eq!(
            samples().map(|(name, items)| (name, items.len())),
            [("general", 2), ("models", 3), ("server", 3), ("memory", 4), ("diagnostics", 4), ("about", 1)]
        );
        assert_eq!(tab_names().len(), TAB_SYMBOLS.len());
    }

    /// 「内存」那一页：没记过时各项在默认上（专家留多少照机器的内存）；记了的照记的；滑杆最右一档是全部常驻、自动
    #[test]
    fn the_memory_page() {
        crate::tray::speak_here(Lang::En);
        let fresh = memory(0, None, 64, &Engine::default(), false);
        assert_eq!(texts(&fresh), ["0.0", "GB", "All", "512 MB", "Auto"]);
        assert_eq!(
            presses(&fresh),
            [Press::Experts, Press::PrefixCache, Press::DiskCache, Press::Context, Press::Images(false)]
        );
        let sliders = |items: &[Item]| -> Vec<(usize, usize)> {
            let found = controls(items).filter_map(|control| match control {
                Control::Slider { stops, at, .. } => Some((*stops, *at)),
                _ => None,
            });
            found.collect()
        };
        // 常驻专家 1 到 16 GB 加最右的全部常驻共 17 档，64 GB 的机器没记过时在最右；前缀缓存在 512 MB 那一档；
        // 磁盘缓存在最右的自动
        assert_eq!(sliders(&fresh), [(17, 16), (7, 2), (8, 7)]);
        // 32 GB 及以下的机器没记过时留 4 GB、其余映射；记成 0 是全部常驻
        let small = memory(0, None, 32, &Engine::default(), false);
        assert_eq!((texts(&small)[2].as_str(), sliders(&small)[0]), ("4 GB", (17, 3)));
        let all = memory(0, None, 32, &Engine { experts_gb: Some(0), ..Engine::default() }, false);
        assert_eq!((texts(&all)[2].as_str(), sliders(&all)[0]), ("All", (17, 16)));
        let kept = Engine {
            experts_gb: Some(8),
            prefix_mb: Some(2048),
            disk_mb: Some(0),
            context: Some(65536),
            images: Some(false),
            ..Engine::default()
        };
        let items = memory(12 << 30, Some(48 << 30), 64, &kept, true);
        assert_eq!(texts(&items), ["12.0", "/ 48 GB", "8 GB", "2 GB", "Off"]);
        assert_eq!(sliders(&items), [(17, 7), (7, 4), (8, 0)]);
        assert_eq!(levels(&items), [0.25]);
        assert_eq!(presses(&items)[0], Press::Restart);
        assert_eq!(presses(&items).last(), Some(&Press::Images(true)));
        assert!(matches!(&group(&items[3])[0].trail[0], Control::Choice { selected: 2, .. }));
        // 用的内存在变：只有字和进度变，不用重画
        assert_eq!(shape(&items), shape(&memory(13 << 30, Some(48 << 30), 64, &kept, true)));
        // 记的数比滑杆最大的一档还大（手改的文件）：画在最大的那一档上
        let over = Engine { experts_gb: Some(512), ..Engine::default() };
        let items = memory(0, None, 64, &over, false);
        assert_eq!((texts(&items)[2].as_str(), sliders(&items)[0]), ("16 GB", (17, 15)));
        // 机器的内存读不到（0）：进度条不除以零，专家全部常驻
        assert_eq!(sliders(&memory(1 << 30, None, 0, &Engine::default(), false))[0], (17, 16));
    }

    /// 「诊断」那一页：数在变时只原位改；没有日志文件就没有那一行；曲线最高的数顶到上边
    #[test]
    fn the_diagnostics_page() {
        crate::tray::speak_here(Lang::En);
        let pulse = Pulse { rate: 118, series: vec![0.0, 50.0, 100.0], requests: 42, failed: 2, first_ms: Some(310.0) };
        let items = diagnostics(&pulse, Some(3 << 20));
        assert_eq!(texts(&items), ["118", "token/s", "42", "0.31", "2", "3.0 MB"]);
        assert_eq!(presses(&items), [Press::RevealLog, Press::CopyReport]);
        assert_eq!(charts(&items), [[0.0, 50.0, 100.0].as_slice()]);
        let later = Pulse { rate: 0, series: vec![50.0, 100.0, 0.0], requests: 43, ..pulse.clone() };
        assert_eq!(shape(&items), shape(&diagnostics(&later, Some(4 << 20))));
        let bare = diagnostics(&Pulse { first_ms: None, ..pulse }, None);
        assert_eq!((texts(&bare)[3].as_str(), presses(&bare)), ("—", vec![Press::CopyReport]));
        assert_eq!((size(900), size(5 << 30)), ("1 KB".to_string(), "5.0 GB".to_string()));
        let svg = chart_svg(&[0.0, 50.0, 100.0], 200.0, 100.0);
        assert!(svg.contains(r#"<polyline points="0.0,98.5 100.0,52.5 200.0,6.5""#), "{svg}");
        // 都是 0：一条贴着下边的线；一个数都没有也画得出
        assert!(chart_svg(&[0.0, 0.0], 200.0, 100.0).contains(r#"points="0.0,98.5 200.0,98.5""#));
        assert!(chart_svg(&[], 200.0, 100.0).starts_with("<svg"));
    }
}
