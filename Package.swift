// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "luoke-engine",
    platforms: [.macOS(.v14)],
    products: [
        .executable(name: "luoke-engine", targets: ["luoke-engine"]),
        .library(name: "LuokeEngine", targets: ["LuokeEngine"]),
    ],
    dependencies: [
        .package(url: "https://github.com/ml-explore/mlx-swift", exact: "0.33.0"),
        .package(url: "https://github.com/huggingface/swift-transformers", exact: "1.4.0"),
        .package(url: "https://github.com/mlc-ai/xgrammar", exact: "0.2.9"),
        // 下面两个本来就由 swift-transformers 带进来；这里直接用到，所以写明
        .package(url: "https://github.com/huggingface/swift-jinja.git", exact: "3.3.0"),
        .package(url: "https://github.com/apple/swift-collections.git", exact: "1.7.7"),
    ],
    targets: [
        // xgrammar 是 C++ 的，这里包一层 C 接口给 Swift 用
        .target(
            name: "CXGrammarShim",
            dependencies: [.product(name: "XGrammar", package: "xgrammar")],
            cxxSettings: [.headerSearchPath("vendor")]
        ),
        .target(
            name: "LuokeEngine",
            dependencies: [
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXLinalg", package: "mlx-swift"),
                .product(name: "Tokenizers", package: "swift-transformers"),
                .product(name: "Hub", package: "swift-transformers"),
                "CXGrammarShim",
                .product(name: "Jinja", package: "swift-jinja"),
                .product(name: "OrderedCollections", package: "swift-collections"),
            ],
            swiftSettings: [.swiftLanguageMode(.v5)]
        ),
        .executableTarget(
            name: "luoke-engine",
            dependencies: ["LuokeEngine"],
            swiftSettings: [.swiftLanguageMode(.v5)]
        ),
        .testTarget(
            name: "LuokeEngineTests",
            dependencies: ["LuokeEngine"],
            swiftSettings: [.swiftLanguageMode(.v5)]
        ),
    ],
    cxxLanguageStandard: .cxx17
)
