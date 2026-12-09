/// 命令行怎么分派（`Sources/luoke-engine/main.swift` 用）。
///
/// 表里的命令一律先调 `prepare`（接上嵌着的着色器库，见 `EmbeddedMetallib`）再跑：新加的命令放进表里就接上了，
/// 不用记着另调，漏不掉。只有 `--version` 和用法提示（没给命令、不认识的命令）不调：它们不碰 MLX，
/// 没有 Metal 设备的机器上也要能用。
public enum CommandDispatch {
    /// `args` 是去掉程序名以后的参数；表里的命令拿到的是命令名后面的那些。
    public static func run(_ args: [String], commands: [String: ([String]) -> Void],
                           prepare: () -> Void, version: () -> Void, usage: () -> Void) {
        guard let name = args.first else { return usage() }
        if name == "--version" { return version() }
        guard let command = commands[name] else { return usage() }
        prepare()
        command(Array(args.dropFirst()))
    }
}
