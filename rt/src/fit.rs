//! 加载前算放不放得下（契约 §3）：一个模型的权重文件里，加载完在内存里的有多少。
//!
//! Qwen4 的权重文件里有几部分加载时不读进内存，不算：
//! - n-gram 表：一直留在硬盘上，用到哪几行读哪几行；
//! - 视觉编码器：等第一张图来了才读（`--no-images` 时一直不读），读进来时在内存预算里另记一笔；
//! - 多 token 预测层：`--no-qwen4-mtp` 时不读；
//! - 输入的词向量表：`--qwen4-embedding-in-files` 时留在文件里，用到哪几行读哪几行。
//!
//! 专家映射着用（`--qwen4-experts-dir`）时在自己的文件里，占的是留用的上限（`--qwen4-experts-gb`）。
//! 别的模型整个读进内存，按权重文件的大小算。
use std::path::Path;

use crate::weights;

/// n-gram 表的数组名里都有的一段（两种布局：`….ngram_embedding.shards.<i>`、`….ngram_embedding.<头>`）。
const TABLE: &str = "ple_embedding.ngram_embedding.";
/// 加载器读的视觉编码器。
const VISION: &str = "vision_tower.";
/// 多 token 预测层在几种布局里的位置。
const MTP: &[&str] = &["mtp.", "language_model.mtp.", "model.mtp."];
/// 文件里有、加载器从来不读的。
const UNREAD: &[&str] = &["model.vision_tower.", "model.visual."];
/// 输入的词向量表在两种布局里的位置（mlx-rt 的 `embedding_in_files` 留在文件里的就是它）。
const EMBEDDING: &[&str] = &["language_model.model.embed_tokens.", "model.embed_tokens."];
/// 各层专家的数组名里都有的一段（mlx-rt 映射着用时写进专家文件的就是它们）。
const EXPERTS: &str = ".switch_mlp.";

/// 一个模型的权重文件：一共多大，其中加载时不一定读进内存的几部分各多大。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stored {
    /// 各个 `.safetensors` 加起来的大小
    pub files: u64,
    /// 从来不读进内存的：n-gram 表，和加载器不读的数组
    pub on_disk: u64,
    pub vision: u64,
    pub mtp: u64,
    /// 输入的词向量表
    pub embedding: u64,
    /// 各层的专家（多 token 预测层自己的不算在这里，算在 `mtp` 里）：映射着用时第一次加载要往盘上写这么多
    pub experts: u64,
}

/// 一个数组算在哪一部分里。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Part {
    OnDisk,
    Mtp,
    Vision,
    Embedding,
    Experts,
    Rest,
}

fn part(name: &str) -> Part {
    // 表先分：它在哪一层底下都留在硬盘上
    if name.contains(TABLE) || UNREAD.iter().any(|prefix| name.starts_with(prefix)) {
        Part::OnDisk
    } else if MTP.iter().any(|prefix| name.starts_with(prefix)) {
        Part::Mtp
    } else if name.starts_with(VISION) {
        Part::Vision
    } else if EMBEDDING.iter().any(|prefix| name.starts_with(prefix)) {
        Part::Embedding
    } else if name.contains(EXPERTS) {
        Part::Experts
    } else {
        Part::Rest
    }
}

/// 各层的专家各多少字节，照层号排（[`Stored::experts`] 是它们的和）。映射着用时一层的专家写成一个文件
/// （mlx-rt 的 `layer-<层号>.rows`）：哪几层的文件还没有，头一次加载就要写哪几层这么多。
/// 名字里读不出层号的记在 `usize::MAX` 名下。
pub fn experts_layers<'a>(arrays: impl Iterator<Item = (&'a str, u64)>) -> Vec<(usize, u64)> {
    let mut layers = std::collections::BTreeMap::new();
    for (name, bytes) in arrays.filter(|(name, _)| part(name) == Part::Experts) {
        // `….layers.<层号>.mlp.switch_mlp.…`
        let head = &name[..name.find(EXPERTS).unwrap_or(0)];
        let layer = head.rfind("layers.").and_then(|at| head[at + "layers.".len()..].split('.').next()?.parse().ok());
        *layers.entry(layer.unwrap_or(usize::MAX)).or_insert(0) += bytes;
    }
    layers.into_iter().collect()
}

/// 一个模型目录里各层的专家各多少字节（[`experts_layers`]），只读文件头；头读不了的是空的。
pub fn experts_layers_of(dir: &Path) -> Vec<(usize, u64)> {
    match weights::check_dir(dir) {
        Ok(entries) => experts_layers(entries.iter().map(|entry| (entry.name.as_str(), entry.end - entry.begin))),
        Err(_) => Vec::new(),
    }
}

impl Stored {
    /// 量一个模型目录，只读文件头。不是 Qwen4 的、头读不了的（加载时自己会报）整个按文件大小算。
    pub fn of(dir: &Path, qwen4: bool) -> Stored {
        let files = weights::total_bytes(dir);
        match weights::check_dir(dir) {
            Ok(entries) if qwen4 => {
                Stored::sized(files, entries.iter().map(|entry| (entry.name.as_str(), entry.end - entry.begin)))
            }
            _ => Stored { files, ..Stored::default() },
        }
    }

    /// 照数组的名字和字节数分。
    pub fn sized<'a>(files: u64, arrays: impl Iterator<Item = (&'a str, u64)>) -> Stored {
        let mut stored = Stored { files, ..Stored::default() };
        for (name, bytes) in arrays {
            match part(name) {
                Part::OnDisk => stored.on_disk += bytes,
                Part::Mtp => stored.mtp += bytes,
                Part::Vision => stored.vision += bytes,
                Part::Embedding => stored.embedding += bytes,
                Part::Experts => stored.experts += bytes,
                Part::Rest => {}
            }
        }
        stored
    }

    /// 专家全读进内存时，加载完在内存里的字节数。`mtp`：读多 token 预测层；`vision`：加载时就读视觉编码器；
    /// `embedding`：输入的词向量表读进内存（默认），不读的留在文件里。
    pub fn in_memory(&self, mtp: bool, vision: bool, embedding: bool) -> u64 {
        let left = self.on_disk
            + if mtp { 0 } else { self.mtp }
            + if vision { 0 } else { self.vision }
            + if embedding { 0 } else { self.embedding };
        self.files.saturating_sub(left)
    }
}

/// 专家映射着用时算多少：`in_memory` 里专家那些文件（`rows` 字节）不按整个大小算，按留用的上限 `limit` 算。
/// 文件还没写出来（`rows` 是 0）的那一次是 `None`：不拦。
pub fn mapped(in_memory: u64, rows: u64, limit: u64) -> Option<u64> {
    (rows > 0).then(|| in_memory.saturating_sub(rows) + rows.min(limit))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::weights::tests::Scratch;

    const GIB: u64 = 1 << 30;

    /// Qwen4-35B-A3B-oQ3e-mtp 的各部分（字节数是这个模型文件头里的）。
    fn qwen4() -> Stored {
        Stored::sized(
            30_855_842_463,
            [
                ("language_model.model.layers.3.ple.ple_embedding.ngram_embedding.shards.0", 12_800_286_722),
                ("language_model.model.layers.0.mlp.switch_mlp.gate_proj.weight", 14_092_861_440),
                // 主干里别的数组，合成一个
                ("language_model.model.layers.0.self_attn.q_proj.weight", 2_043_493_912),
                // 词向量表（8 位）
                ("language_model.model.embed_tokens.weight", 508_559_360),
                ("language_model.model.embed_tokens.scales", 15_892_480),
                ("language_model.model.embed_tokens.biases", 15_892_480),
                ("vision_tower.blocks.0.attn.qkv.weight", 893_142_496),
                ("mtp.layers.0.mlp.switch_mlp.gate_proj.weight", 485_256_832),
            ]
            .into_iter(),
        )
    }

    #[test]
    fn arrays_are_told_apart_by_name() {
        let stored = Stored::sized(
            1000,
            [
                ("language_model.model.layers.3.ple.ple_embedding.ngram_embedding.shards.0", 100),
                ("model.layers.3.ple.ple_embedding.ngram_embedding.7", 50),
                ("language_model.model.layers.3.ple.ple_embedding.layer_multipliers", 1),
                ("model.visual.blocks.0.weight", 20),
                ("model.vision_tower.blocks.0.weight", 10),
                ("vision_tower.patch_embed.proj.weight", 30),
                ("vision_tower.merger.linear_fc1.weight", 5),
                ("mtp.fc_hidden.weight", 7),
                ("language_model.mtp.fc_hidden.scales", 3),
                ("model.mtp.layers.0.mlp.switch_mlp.up_proj.weight", 2),
                ("language_model.model.layers.0.mlp.switch_mlp.up_proj.weight", 400),
                ("language_model.lm_head.weight", 200),
                ("language_model.model.embed_tokens.weight", 40),
                ("language_model.model.embed_tokens.scales", 8),
                ("model.embed_tokens.biases", 16),
            ]
            .into_iter(),
        );
        assert_eq!(stored, Stored { files: 1000, on_disk: 180, vision: 35, mtp: 12, embedding: 64, experts: 400 });
        assert_eq!(qwen4().experts, 14_092_861_440);
        // 都读：只有留在硬盘上的不算
        assert_eq!(stored.in_memory(true, true, true), 820);
        assert_eq!(stored.in_memory(true, false, true), 785);
        assert_eq!(stored.in_memory(false, true, true), 808);
        assert_eq!(stored.in_memory(false, false, true), 773);
        // 词向量表留在文件里
        assert_eq!(stored.in_memory(true, true, false), 756);
        assert_eq!(stored.in_memory(false, false, false), 709);
    }

    #[test]
    fn qwen4_counts_what_load_reads() {
        let stored = qwen4();
        // 默认：表在硬盘上，视觉编码器后读，多 token 预测层读
        let default = stored.in_memory(true, false, true);
        assert_eq!(default, 17_162_413_245);
        assert_eq!(format!("{:.2}", default as f64 / GIB as f64), "15.98");
        // `--no-qwen4-mtp` 少那一层
        assert_eq!(default - stored.in_memory(false, false, true), 485_256_832);
        // 加载时就读视觉编码器的多它
        assert_eq!(stored.in_memory(true, true, true) - default, 893_142_496);
        // `--qwen4-embedding-in-files` 少词向量表
        assert_eq!(default - stored.in_memory(true, false, false), 540_344_320);
    }

    #[test]
    fn mapped_experts_count_as_what_is_kept() {
        let default = qwen4().in_memory(true, false, true);
        let rows = 14_093_516_800;
        // 留用 4 GB、8 GB
        assert_eq!(mapped(default, rows, 4 * GIB), Some(default - rows + 4 * GIB));
        assert_eq!(format!("{:.2}", mapped(default, rows, 4 * GIB).unwrap() as f64 / GIB as f64), "6.86");
        assert_eq!(format!("{:.2}", mapped(default, rows, 8 * GIB).unwrap() as f64 / GIB as f64), "10.86");
        // 上限比专家还大：就是专家那么多
        assert_eq!(mapped(default, rows, 20 * GIB), Some(default));
        // 文件还没写出来：不拦
        assert_eq!(mapped(default, 0, 4 * GIB), None);
        // 专家的文件比算出来的还大也不会减成负的
        assert_eq!(mapped(100, 500, 40), Some(40));
    }

    /// 一个只有文件头里这些数组的权重文件；每个数组 8 字节。
    fn write(dir: &Scratch, names: &[&str]) -> u64 {
        let arrays: Vec<String> = names
            .iter()
            .enumerate()
            .map(|(i, name)| {
                format!(r#""{name}":{{"dtype":"F32","shape":[2],"data_offsets":[{},{}]}}"#, i * 8, i * 8 + 8)
            })
            .collect();
        let header = format!("{{{}}}", arrays.join(","));
        dir.write("model.safetensors", &header, names.len() * 8, b"", None);
        8 + header.len() as u64 + names.len() as u64 * 8
    }

    /// 专家照层号分开数：多 token 预测层自己的、n-gram 表不算；层号读不出来的单放
    #[test]
    fn experts_are_counted_layer_by_layer() {
        let arrays = [
            ("language_model.model.layers.0.mlp.switch_mlp.up_proj.weight", 400),
            ("language_model.model.layers.0.mlp.switch_mlp.up_proj.scales", 20),
            ("model.layers.11.mlp.switch_mlp.down_proj.weight", 300),
            ("language_model.model.layers.2.mlp.switch_mlp.gate_proj.biases", 7),
            ("model.mtp.layers.0.mlp.switch_mlp.up_proj.weight", 2),
            ("language_model.model.layers.3.ple.ple_embedding.ngram_embedding.shards.0", 100),
            ("language_model.model.layers.3.self_attn.q_proj.weight", 50),
            ("odd.switch_mlp.up_proj.weight", 5),
        ];
        let layers = experts_layers(arrays.into_iter());
        assert_eq!(layers, [(0, 420), (2, 7), (11, 300), (usize::MAX, 5)]);
        assert_eq!(layers.iter().map(|(_, bytes)| bytes).sum::<u64>(), Stored::sized(0, arrays.into_iter()).experts);
        // 从目录读：只读文件头；读不了的是空的
        let dir = Scratch::new("fit-layers");
        write(&dir, &["model.layers.1.mlp.switch_mlp.up_proj.weight", "model.layers.1.mlp.switch_mlp.up_proj.scales"]);
        assert_eq!(experts_layers_of(&dir.0), [(1, 16)]);
        std::fs::write(dir.0.join("model.safetensors"), b"not a safetensors file").unwrap();
        assert_eq!(experts_layers_of(&dir.0), []);
    }

    #[test]
    fn a_directory_is_measured_from_the_headers() {
        let names = [
            "language_model.model.embed_tokens.weight",
            "language_model.model.layers.3.ple.ple_embedding.ngram_embedding.shards.0",
            "language_model.model.layers.3.ple.ple_embedding.ngram_embedding.shards.1",
            "vision_tower.patch_embed.proj.weight",
            "mtp.fc_hidden.weight",
        ];
        let dir = Scratch::new("fit-qwen4");
        let files = write(&dir, &names);
        let stored = Stored::of(&dir.0, true);
        assert_eq!(stored, Stored { files, on_disk: 16, vision: 8, mtp: 8, embedding: 8, experts: 0 });
        assert_eq!(stored.in_memory(true, false, true), files - 24);
        assert_eq!(stored.in_memory(true, false, false), files - 32);
        // 别的模型：同样的名字也整个算
        let other = Stored::of(&dir.0, false);
        assert_eq!(other, Stored { files, ..Stored::default() });
        assert_eq!(other.in_memory(false, false, false), files);
    }

    #[test]
    fn files_that_cannot_be_read_count_whole() {
        let dir = Scratch::new("fit-broken");
        std::fs::write(dir.0.join("model.safetensors"), b"not a safetensors file").unwrap();
        let stored = Stored::of(&dir.0, true);
        assert_eq!(stored, Stored { files: 22, ..Stored::default() });
        assert_eq!(stored.in_memory(true, false, false), 22);
    }
}
