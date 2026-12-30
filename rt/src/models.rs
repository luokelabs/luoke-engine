//! 按模型目录里 `config.json` 的 `model_type` 挑架构、读权重。
use std::path::Path;
use std::sync::Arc;

use mlx_rt::{Parameters, Result};
use mlx_rt_models::qwen4::image::ImageOptions;
use mlx_rt_models::qwen4::vision::VisionConfig;
use mlx_rt_models::{qwen4, AnyModel, Checkpoint, ImageEncoder, ImageReader, LoadOptions, Registry, Vision};
use serde_json::Value;

/// 读一个模型目录：模型，和它的视觉部分（权重里没有的就没有）。在工作线程上调。
/// 先核各个权重文件的布局（[`crate::weights::check_dir`]），不对的不读。
/// Qwen4 照 `qwen4` 给的选项读（多 token 预测层、n-gram 表怎么读、一张图最多占几个 token）。
pub fn load(path: &Path, qwen4: &qwen4::Options) -> Result<(AnyModel, Option<Vision>)> {
    // 权重文件里不能有头没说到的字节（契约 §3）：读之前逐个文件核一遍
    crate::weights::check_dir(path).map_err(mlx_rt::Error::new)?;
    let mut registry = Registry::builtin();
    for model_type in qwen4::MODEL_TYPES {
        let qwen4 = qwen4.clone();
        registry.register(*model_type, move |checkpoint, options: &LoadOptions| {
            qwen4::load_with(checkpoint, options, &qwen4)
        });
    }
    let loaded = registry.load(path, &LoadOptions { adapters: Vec::new() })?;
    Ok((loaded.model, loaded.vision))
}

/// Qwen4 读图的设置：`config.json` 的视觉部分、`preprocessor_config.json`、一张图的上限，和 mlx-rt 的加载器
/// 读图用的是同一套。不是 Qwen4、没有视觉部分、设置读不了的是 `None`。
fn qwen4_images(dir: &Path, image_tokens: usize) -> Option<(VisionConfig, ImageOptions)> {
    let config = std::fs::read_to_string(dir.join("config.json")).ok()?;
    let kind = serde_json::from_str::<Value>(&config).ok()?["model_type"].as_str()?.to_string();
    if !qwen4::MODEL_TYPES.contains(&kind.as_str()) {
        return None;
    }
    let vision = VisionConfig::from_json(&config).ok()??;
    let mut options =
        ImageOptions::new(vision.patch_size as usize, vision.merge as usize, vision.temporal_patch_size as usize);
    if let Ok(text) = std::fs::read_to_string(dir.join("preprocessor_config.json")) {
        options = options.with_preprocessor_config(&text).ok()?;
    }
    Some((vision, options.with_soft_token_cap(image_tokens)))
}

/// 权重里视觉编码器的第一个数组：有它才算有视觉部分（和 mlx-rt 的加载器看的是同一个）
const TOWER_ARRAY: &str = "vision_tower.patch_embed.proj.weight";

/// 不读视觉编码器，只给出读图的那一半（解码、缩放、图片在提示词里占的 token）：编码器留到第一张图来时再读
/// （[`tower`]）。只有 Qwen4 的；权重里没有视觉部分的、别的模型是 `None`。
pub fn reader(dir: &Path, image_tokens: usize) -> Option<Arc<dyn ImageReader>> {
    let (vision, options) = qwen4_images(dir, image_tokens)?;
    let stored = crate::weights::check_dir(dir).ok()?;
    if !stored.iter().any(|entry| entry.name == TOWER_ARRAY) {
        return None;
    }
    Some(qwen4::image::Reader::new(options, vision.tokens()))
}

/// 读 Qwen4 的视觉编码器，算出来（权重读进内存）：编码器，和它占的字节数。在工作线程上调。
/// 模型的别的数组只是打开，不读。
pub fn tower(dir: &Path) -> Result<(Box<dyn ImageEncoder>, usize)> {
    let checkpoint = Checkpoint::open(dir)?;
    let config = VisionConfig::from_json(&checkpoint.config)?
        .ok_or_else(|| mlx_rt::Error::new("the model has no vision tower"))?;
    let tower = qwen4::vision::Vision::new(&config, &checkpoint.params)?;
    tower.eval()?;
    let bytes = mlx_rt::memory::held(&tower)?;
    Ok((Box::new(tower), bytes))
}

/// 这么大的图（高、宽）缩放以后占几个 token；切不出块（太小太扁）的是 `Err`。
pub type Count = Box<dyn Fn(usize, usize) -> Result<usize> + Send + Sync>;

/// 不解码就算一张图占几个 token（契约 §4：超了上限的请求不解码）。只有 Qwen4 的：照它的加载器读图的同一套
/// 设置（`config.json` 的视觉部分、`preprocessor_config.json`、一张图的上限）算缩放以后的大小。
/// 别的模型、设置读不了的是 `None`，那就解了再数。
pub fn count(dir: &Path, image_tokens: usize) -> Option<Count> {
    let (_, options) = qwen4_images(dir, image_tokens)?;
    let block = options.patch * options.merge;
    Some(Box::new(move |height, width| {
        let (height, width) = options.target_size(height, width)?;
        Ok((height / block) * (width / block))
    }))
}
