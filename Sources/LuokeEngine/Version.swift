/// 引擎的版本。打包脚本（tools/package.sh）从这里读，写进 Info.plist。
public let engineVersion = "0.1.7"

/// `--version` 打的名字：实验室包带 `-lab`。
public var engineBuildName: String { Lab.enabled ? engineVersion + "-lab" : engineVersion }
