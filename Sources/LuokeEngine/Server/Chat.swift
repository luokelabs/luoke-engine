import Foundation
import Jinja

/// 一条 `/v1/chat/completions`：整理请求、交给调度线程、把出来的 token 变成答复。
struct Chat {
    let engine: Engine
    let connection: HTTPConnection

    struct Cancelled: Error {}

    /// 对话里一张图片最多这么多像素（头里写的宽 × 高），再大不解：解出来每个像素 3 个字节，6400 万像素是 192 MB。
    static let maxImagePixels = 64_000_000

    /// 提示词切段的位置：系统提示（到第一条用户消息的正文前）、最后一条用户消息之前的几轮、其余、末尾不超过 11 个 token 的思考尾巴。
    /// 返回前三段的结尾。最后一条不是用户消息时不切。
    ///
    /// 系统提示和思考尾巴两处同 mlx-lm。中间那一处是给「系统提示后面跟着几轮固定示例」的任务加的（输入法的整理）：
    /// 示例每次都一样，只有最后一条用户消息在变；Qwen3.5 的状态截不短，不在这里存一份，示例就每条请求都重读。
    /// 最后一条用户消息前面没有别的轮次时这一处和系统提示的结尾重合，不多切。
    /// render：怎么把几条消息套成 token（带图片的请求要把图片占的位置展开）；不给就是直接套对话模板。
    ///
    /// everyTurn（`--prefix-snapshots`）：最后一条是工具结果的提示词也切（系统提示、思考尾巴两处；「前几轮」那一处只对
    /// 最后一条是用户消息的切）。工具调用一轮一轮地来时，下一轮就能从这一轮的提示词结束处接上。
    static func checkpoints(prompt: [Int], messages: [[String: any Sendable]], context: [String: any Sendable],
                            model: LoadedModel, everyTurn: Bool = false,
                            render: (([[String: any Sendable]]) throws -> [Int])? = nil) -> [(position: Int, kind: PrefixCache.Kind)] {
        let lastRole = messages.last?["role"] as? String
        guard lastRole == "user" || (everyTurn && lastRole == "tool") else { return [] }
        let render = render ?? { try model.tokenizer.applyChatTemplate(messages: $0, addGenerationPrompt: false, context: context) }
        var points: [(position: Int, kind: PrefixCache.Kind)] = []
        let systemCount = messages.prefix { $0["role"] as? String == "system" }.count
        if systemCount > 0 {
            // 只留系统消息、后面跟一条空的用户消息，套出来的 token 和提示词从哪里开始不一样，系统提示就到哪里
            let probe = Array(messages.prefix(systemCount)) + [["role": "user", "content": ""]]
            if let head = try? render(probe),
               let end = zip(head, prompt).enumerated().first(where: { $0.element.0 != $0.element.1 })?.offset,
               end > 0, end < prompt.count {
                points.append((end, .system))
            }
        }
        if lastRole == "user", messages.count > systemCount + 1 {
            // 同样的办法：去掉最后一条用户消息、换成一条空的，套出来的 token 和提示词从哪里开始不一样，前面几轮就到哪里
            let probe = Array(messages.dropLast()) + [["role": "user", "content": ""]]
            if let head = try? render(probe),
               let end = zip(head, prompt).enumerated().first(where: { $0.element.0 != $0.element.1 })?.offset,
               end > (points.last?.position ?? 0), end < prompt.count {
                points.append((end, .history))
            }
        }
        var tail = prompt.count
        if let i = model.thinking?.tail(of: prompt) { tail = i }
        if tail > (points.last?.position ?? 0), tail < prompt.count { points.append((tail, .user)) }
        return points
    }

    /// `--prefix-snapshots`：预填充另外要停的位置——系统提示结束处（`after`）以后每一轮的开头，就是轮的头（`<|im_start|>user\n`
    /// 这样：开一轮的那个特殊 token 到它后面第一个带换行的 token）后面那个位置。只由这个位置前面的 token 决定，
    /// 所以一段对话往后加了几轮、换了最后一个问题，前面这些位置都不变，从头算时停的位置也就都一样：上一轮存下的状态，
    /// 下一轮照样能逐位相同地接上（`PrefixCache.fetch` 的 `planned`）。系统提示结束处、最后一条用户消息之前、
    /// 思考尾巴之前这几处一般就是其中的几个（Qwen3.5 的模板把消息去掉了首尾空白，轮的头后面紧跟正文）。
    /// 模型没有开一轮的特殊 token（`LoadedModel.turnOpen`）就没有。
    static func turnBreaks(prompt: [Int], after start: Int, model: LoadedModel) -> [Int] {
        guard let open = model.turnOpen else { return [] }
        var out: [Int] = []
        var i = 0
        while i < prompt.count {
            guard prompt[i] == open else { i += 1; continue }
            // 轮的头最多 8 个 token；找不到换行就不算
            let limit = min(prompt.count, i + 8)
            guard let line = (i + 1 ..< limit).first(where: { model.endsLine(prompt[$0]) }) else { i += 1; continue }
            let end = line + 1
            if end > start, end < prompt.count { out.append(end) }
            i = end
        }
        return out
    }

    /// `--prefix-snapshots`：job 的 `checkpoints` 定好以后，定另外要停的位置（`breaks`）、从头算时在哪些位置停（`planned`）、
    /// 最后一条消息里要不要再存一处（`stepPoint`）。
    static func planSnapshots(_ job: ChatJob, lastRole: String?, model m: LoadedModel, step: Int) {
        // 每一轮的开头也停一下（不存）：系统提示以后的（系统提示前面的分段和不开时一样，落盘的那份照样接得上）
        let points = Set(job.checkpoints.map { $0.position })
        let system = job.checkpoints.first { $0.kind == .system }?.position ?? 0
        job.breaks = turnBreaks(prompt: job.prompt, after: system, model: m).filter { !points.contains($0) }
        let stops = job.stops
        let planned = Generation.plan(count: job.prompt.count, breaks: stops, step: step,
                                      unbroken: job.images.map { $0.start ..< $0.start + $0.count })
        job.planned = planned
        // 最后一条是用户消息、它一段装不下时，它里面最后一个整段的边界也存一份：同一篇长文、末尾换个问题，从这里接
        if lastRole == "user", let tail = job.checkpoints.last(where: { $0.kind == .user })?.position {
            let start = stops.last { $0 < tail } ?? 0
            job.stepPoint = planned.last { $0 > start && $0 < tail }
        }
    }

    /// 答完以后那份状态（提示词加回答）存不存：下一轮的提示词里，这一轮的回答是照对话模板重新套出来的，模板把这一轮的生成提示
    ///（提示词最后的「助手开头」和思考的开头、空的思考块）原样留在历史里，这份状态才可能是下一轮提示词的开头。不留就谁也接不上：
    /// Qwen3.5 的模板只在最后一条用户消息之后的助手那一轮写思考块，gemma-4 关着思考时生成提示末尾多一个空的思考频道、历史里去掉。
    /// 这两个模型上下一轮接上的都是「提示词结束处」（思考尾巴之前）那一份，答完以后那份白占地方，缓存小时还会把接得上的挤掉。
    ///
    /// 拿一段很短的对话试套（和这条请求同样的系统消息、模板参数）：「问」套上生成提示，和「问、答、再问」比，前者是后者的开头才存。
    /// 只看模板怎么套历史，和这条请求的内容无关；试套不成（模板报错）照旧存。
    static func answerIsReusable(system: [[String: any Sendable]],
                                 render: (_ messages: [[String: any Sendable]], _ addGenerationPrompt: Bool) throws -> [Int]) -> Bool {
        let ask: [[String: any Sendable]] = system + [["role": "user", "content": "1"]]
        guard let asked = try? render(ask, true),
              let next = try? render(ask + [["role": "assistant", "content": "2"], ["role": "user", "content": "3"]], true)
        else { return true }
        return next.starts(with: asked)
    }

    /// 请求里的采样参数（契约 §4）。和 Python 版一样：temperature 没给是 1，给了 null 是 0；top_p 没给、给了 null 或 0 是 1。
    /// 明显不对的值答 400，不悄悄换成别的：不是数（字符串、布尔值）、不是有限数，temperature 小于 0（分布会倒过来），
    /// top_p、min_p 不在 0 到 1 之间（min_p 大于 1 会把所有 token 都遮掉），top_k 不是整数或小于 -1（-1 和 0 都是不限），
    /// repetition_penalty 小于 0。
    static func sampling(_ b: [String: Any]) throws -> SamplingOptions {
        // 没给、给了 null 是 nil；给了别的就要是有限的数（换成 Float 也是有限的）
        func number(_ key: String) throws -> Double? {
            guard let raw = b[key], !(raw is NSNull) else { return nil }
            guard let n = raw as? NSNumber, CFGetTypeID(n) != CFBooleanGetTypeID(), n.doubleValue.isFinite, Float(n.doubleValue).isFinite
            else { throw RequestError(400, "\(key) 要是一个数") }
            return n.doubleValue
        }
        func bad(_ key: String, _ rule: String) -> RequestError { RequestError(400, "\(key) \(rule)") }
        var s = SamplingOptions()
        let temperature = try number("temperature")
        if let t = temperature, t < 0 { throw bad("temperature", "不能小于 0") }
        s.temperature = b["temperature"] == nil ? 1 : Float(temperature ?? 0)
        let topP = try number("top_p")
        if let p = topP, p < 0 || p > 1 { throw bad("top_p", "要在 0 到 1 之间（0 和 1 都是不限）") }
        s.topP = topP.flatMap { $0 == 0 ? nil : Float($0) } ?? 1
        if let k = try number("top_k") {
            guard let n = Int(exactly: k), n >= -1 else { throw bad("top_k", "要是不小于 -1 的整数（-1 和 0 都是不限）") }
            s.topK = max(0, n)
        }
        let minP = try number("min_p")
        if let p = minP, p < 0 || p > 1 { throw bad("min_p", "要在 0 到 1 之间（0 是不限）") }
        s.minP = Float(minP ?? 0)
        let repetition = try number("repetition_penalty")
        if let p = repetition, p < 0 { throw bad("repetition_penalty", "不能小于 0（0 是不用）") }
        s.repetitionPenalty = repetition.map { Float($0) }
        s.presencePenalty = try number("presence_penalty").map { Float($0) }
        s.frequencyPenalty = try number("frequency_penalty").map { Float($0) }
        return s
    }

    /// 模板参数 `enable_thinking` 是不是开着（照 Jinja 的真假：没给、null、false、0、空串是关）。
    static func thinkingOn(_ value: (any Sendable)?) -> Bool {
        switch value {
        case let b as Bool: return b
        case let v as Jinja.Value:
            switch v {
            case .null: return false
            case .boolean(let b): return b
            case .int(let n): return n != 0
            case .double(let d): return d != 0
            case .string(let s): return !s.isEmpty
            default: return true
            }
        default: return false
        }
    }

    /// 一个 token 出的字是不是只有空白（空格、换行、制表符）。带 JSON 约束时数这种 token，
    /// 看缩进、换行占了答复的多少（日志里的 `blank=`）。什么字都没出的不算。
    static func isBlank(_ piece: String) -> Bool {
        !piece.isEmpty && piece.unicodeScalars.allSatisfy { CharacterSet.whitespacesAndNewlines.contains($0) }
    }

    /// 停止词：正文 content 后面接上新出的 piece 以后，最早在哪里出现一个停止词（只看结尾落在 piece 里的，
    /// 别的前面早就查过了）。有的话返回 piece 里要出的那一段：到停止词结尾为止，停止词本身留着；没有返回 nil。
    /// 按 Unicode 标量比，不按字符：一个字符可以是好几个标量，正文结尾的「\r\n」按字符比对不上停止词「\n」。
    static func stopCut(content: String, piece: String, stops: [String]) -> String? {
        let longest = stops.map { $0.unicodeScalars.count }.max() ?? 0
        guard longest > 0, !piece.isEmpty else { return nil }
        // 停止词可能从正文结尾开始、到 piece 里结束：带上正文最后 longest - 1 个标量
        let head = Array(content.unicodeScalars.suffix(longest - 1))
        let added = Array(piece.unicodeScalars)
        let text = head + added
        var best: Int?          // 最早结束的停止词在 text 里结束的位置
        for stop in stops {
            let s = Array(stop.unicodeScalars)
            guard !s.isEmpty, s.count <= text.count else { continue }
            for start in 0 ... text.count - s.count {
                let end = start + s.count
                if end <= head.count { continue }          // 整个在原来的正文里
                if let b = best, end >= b { break }
                if text[start ..< end].elementsEqual(s) {
                    best = end
                    break
                }
            }
        }
        guard let best else { return nil }
        var kept = String.UnicodeScalarView()
        kept.append(contentsOf: added[..<(best - head.count)])
        return String(kept)
    }

    /// b 是解出来的请求体，raw 是它的原文。
    func run(_ b: [String: Any], raw: Data) throws {
        let modelID = b["model"] as? String ?? ""
        let stream = (b["stream"] as? NSNumber)?.boolValue ?? false
        let usageWanted = ((b["stream_options"] as? [String: Any])?["include_usage"] as? NSNumber)?.boolValue ?? false
        let id = "chatcmpl-" + Engine.randomHex(12)
        let created = Int(Date().timeIntervalSince1970)
        let t0 = Date()
        guard let m = engine.model(modelID) else { throw RequestError(400, "模型 \(modelID) 没加载") }

        // 消息、工具定义和模板参数要保住键的顺序，从原文另解一遍
        let ordered = OrderedJSON.parse(raw)
        var context: [String: any Sendable] = [:]
        if case .object(let pairs)? = ordered?["chat_template_kwargs"] {
            for (k, v) in pairs { context[k] = v.jinja }
        }
        var tools: [OrderedJSON] = []
        if b["tool_choice"] as? String != "none", let list = ordered?["tools"]?.arrayValue, !list.isEmpty {
            guard m.toolFormat != nil else { throw RequestError(400, "模型 \(modelID) 不支持工具调用") }
            tools = list
            context["tools"] = OrderedJSON.array(list).jinja
        }
        // 没给 enable_thinking 时照 mlx-lm：模型会思考就开（gemma 的模板没给就不思考，Qwen 的没给就思考，这样两种一致）
        if context["enable_thinking"] == nil { context["enable_thinking"] = m.thinking != nil }
        var tooling = tools.isEmpty ? nil : m.toolFormat.map { ToolText(start: $0.start, end: $0.end) }
        let parsed = try Messages.parse(ordered?["messages"], images: true)
        var messages = parsed.messages
        // 系统消息带图片的先拒掉：这时一个文件头都还没读
        try Messages.refuseSystemImages(roles: messages.map { $0["role"] as? String }, images: parsed.images.map { $0.count })
        // 图片：在这里（不碰 GPU）解码、缩放、切块，知道每张占几个 token；视觉编码器到调度线程里才跑
        var prepared: [[PreparedImage]] = parsed.images.map { _ in [] }
        let imageModel = m.model as? any ImageLanguageModel
        if parsed.images.contains(where: { !$0.isEmpty }) {
            guard let imageModel, imageModel.imagePlaceholderToken >= 0 else {
                throw RequestError(400, "模型 \(modelID) 不支持图片", code: "images_not_supported")
            }
            let unreadable = RequestError(400, "有一张图片读不了（只收完整的 PNG、JPEG；太大、太小太扁的也不行）", code: "invalid_image")
            // 先看是什么格式（不收的格式连头都不读），再只读头里的宽高。照模型的缩放规则算出每张、整条请求要占多少 token，超了就拒，一个像素都不解
            var total = 0
            for data in parsed.images.joined() {
                guard let head = ImageDecoder.probe(data, types: ImageDecoder.chatTypes),
                      head.width <= Self.maxImagePixels / head.height,
                      let tokens = imageModel.imageTokenCount(width: head.width, height: head.height, maxTokens: engine.maxImageTokens)
                else { throw unreadable }
                total += tokens
            }
            guard total <= engine.maxRequestImageTokens else {
                throw RequestError(400, "这条请求的图片一共要占 \(total) 个 token，超过了上限 \(engine.maxRequestImageTokens)", code: "too_many_image_tokens")
            }
            // 读图占内存（解出来的像素、切好的块），同时只让一两条请求做
            engine.imageReading.wait()
            defer { engine.imageReading.signal() }
            for (i, list) in parsed.images.enumerated() {
                prepared[i] = try list.map { data in
                    do {
                        return try imageModel.prepare(try ImageDecoder.decode(data, types: ImageDecoder.chatTypes), maxTokens: engine.maxImageTokens)
                    } catch {
                        throw unreadable
                    }
                }
            }
        }
        // 套对话模板；模板给每张图留一个占位的 token，展开成这张图占的那么多个位置
        var spans: [ImageSpan] = []
        func expand(_ tokens: [Int], _ images: [PreparedImage], addGenerationPrompt: Bool) throws -> [Int] {
            spans = []
            guard let imageModel, !images.isEmpty else { return tokens }
            let placeholder = imageModel.imagePlaceholderToken
            var out: [Int] = []
            out.reserveCapacity(tokens.count + images.reduce(0) { $0 + $1.tokens })
            var next = 0
            for t in tokens {
                guard t == placeholder, next < images.count else { out.append(t); continue }
                let image = images[next]
                let around = imageModel.imageTokens(count: image.tokens)
                out += around.before
                spans.append(ImageSpan(start: out.count, image: image))
                out += image.keyTokens()
                out += around.after
                next += 1
            }
            // 整条提示词里占位的个数要和图片一样多（消息的正文里写了占位的那个记号就会对不上）
            if addGenerationPrompt, next != images.count || out.contains(placeholder) {
                throw RequestError(400, "图片和对话模板留的位置对不上", code: "invalid_image")
            }
            return out
        }
        /// 这几条消息（和它们各自的图片）套出来的提示词
        func render(_ kept: [[String: any Sendable]], _ images: [PreparedImage], addGenerationPrompt: Bool = true) throws -> [Int] {
            try expand(try m.tokenizer.applyChatTemplate(messages: kept, addGenerationPrompt: addGenerationPrompt, context: context), images, addGenerationPrompt: addGenerationPrompt)
        }
        var prompt: [Int]
        do {
            prompt = try render(messages, prepared.flatMap { $0 })
        } catch let e as RequestError {
            throw e
        } catch {
            throw RequestError(400, String("对话模板套不上：\(error)".prefix(300)))
        }
        guard !prompt.isEmpty else { throw RequestError(400, "提示词是空的") }
        // 上下文的上限：启动时定的；请求里的只能往小里改（取两个里小的，0 等于没给）。两边都是 0 才不限。
        // 超了：让裁就丢最老的几轮，没让裁就报错
        guard let limit = try? ContextTrim.limit(request: b["max_context_tokens"], server: engine.maxContextTokens) else {
            throw RequestError(400, "max_context_tokens 要是不小于 0 的整数", code: "invalid_max_context_tokens")
        }
        var droppedMessages = 0
        if limit > 0, prompt.count > limit {
            let tooLong = { (tokens: Int) in
                RequestError(400, "提示词有 \(tokens) 个 token，超过了上下文的上限 \(limit)", code: "context_length_exceeded")
            }
            guard b["truncation"] as? String == "auto" else { throw tooLong(prompt.count) }
            do {
                let all = messages
                let everyImage = prepared
                let fitted = try ContextTrim.fit(roles: all.map { $0["role"] as? String ?? "" }, prompt: prompt, limit: limit) { kept in
                    try render(kept.map { all[$0] }, kept.flatMap { everyImage[$0] })
                }
                if let fitted {
                    messages = fitted.kept.map { all[$0] }
                    prepared = fitted.kept.map { everyImage[$0] }
                    droppedMessages = fitted.dropped
                }
                // 再套一遍：留下来的那几条消息的提示词，和图片各在哪里
                prompt = try render(messages, prepared.flatMap { $0 })
            } catch ContextTrim.Failure.tooLong(let tokens, _) {
                throw tooLong(tokens)
            } catch {
                throw RequestError(400, String("对话模板套不上：\(error)".prefix(300)))
            }
        }
        // 提示词是不是停在思考里：最后一个思考的开头在最后一个结尾后面
        var inThink = m.thinking?.endsInside(prompt) ?? false
        var splitter = m.thinking.map { ThinkSplitter(markers: $0, inThink: inThink) }

        func int(_ key: String) -> Int? { (b[key] as? NSNumber)?.intValue }
        let maxTokens = [int("max_tokens"), int("max_completion_tokens")].compactMap { $0 }.first { $0 > 0 } ?? 2048
        var stops: [String] = []
        if let list = b["stop"] as? [Any] { stops = list.compactMap { $0 as? String }.filter { !$0.isEmpty } }
        if let one = b["stop"] as? String, !one.isEmpty { stops = [one] }
        if b["seed"] != nil, !(b["seed"] is NSNull) { engineLog("chat \(id.suffix(6)) seed ignored") }

        let job = ChatJob(id: id, modelID: modelID, prompt: prompt, maxTokens: maxTokens)
        job.images = spans
        let everyTurn = engine.prefixSnapshots
        if spans.isEmpty {
            job.checkpoints = Self.checkpoints(prompt: prompt, messages: messages, context: context, model: m, everyTurn: everyTurn)
        } else {
            // 试套的那几条消息是原来的开头几条（加一条空的），图片也就是开头那几张
            let (everyImage, placed) = (prepared.flatMap { $0 }, spans)
            job.checkpoints = Self.checkpoints(prompt: prompt, messages: messages, context: context, model: m, everyTurn: everyTurn) { probe in
                try render(probe, everyImage, addGenerationPrompt: false)
            }
            spans = placed
        }
        if everyTurn { Self.planSnapshots(job, lastRole: messages.last?["role"] as? String, model: m, step: engine.prefillStep) }
        if m.prefixCache != nil {
            // `--prefix-snapshots`：答完以后那份不存。回答是出字时一个一个（可能并在批里）算进状态的，和下一轮从头预填充同样的
            // token 算出来的不逐位相同，接了答案就可能变
            job.storesAnswer = !everyTurn && Self.answerIsReusable(system: Array(messages.prefix { $0["role"] as? String == "system" })) { kept, generation in
                try m.tokenizer.applyChatTemplate(messages: kept, addGenerationPrompt: generation, context: context)
            }
        }
        job.sampling = try Self.sampling(b)

        var squeeze: JSONWhitespaceFilter?      // `--json-compact`：正文里字符串外面的空白不往外发
        if let format = b["response_format"] as? [String: Any], let type = format["type"] as? String,
           type == "json_schema" || type == "json_object" {
            do {
                var schema: String?
                if type == "json_schema" {
                    // schema 要用请求里的原文：属性的先后顺序决定输出里键的顺序，解成字典再写回去顺序就乱了
                    schema = RawJSON.value(in: raw, at: ["response_format", "json_schema", "schema"])
                        ?? RawJSON.value(in: raw, at: ["response_format", "json_schema"])
                    if let s = schema, s.hasPrefix("\""), let text = try? JSONSerialization.jsonObject(with: Data(s.utf8), options: [.fragmentsAllowed]) as? String {
                        schema = text          // schema 写成了一个字符串
                    }
                    if schema == nil || schema == "{}" || schema == "null" { schema = nil }
                }
                let compiled = try m.grammars().compile(schema: schema, compact: engine.jsonCompact)
                // 思考的那一段不约束：Qwen 的模板把 `<think>` 写在提示词里，gemma 4 的由模型自己开头（见 GrammarProcessor）
                job.grammar = GrammarProcessor(matcher: try GrammarMatcher(compiled), markers: m.thinking, prompt: prompt,
                                               thinking: Self.thinkingOn(context["enable_thinking"]))
                if compiled.stripsWhitespace { squeeze = JSONWhitespaceFilter() }
                // 草稿只在同一个任务的请求之间用：系统提示（到它结束的那个断点）和 Schema 都一样。没有系统提示的不用
                let systemEnd = job.checkpoints.first { $0.kind == .system }?.position ?? 0
                job.draftKey = DraftStore.key(model: modelID, system: Array(prompt[..<systemEnd]), schema: schema)
                job.thinkStart = m.thinking?.start
                job.thinkEnd = m.thinking?.end
                job.startsInThink = inThink
            } catch {
                engineLog("chat \(id.suffix(6)) grammar failed")        // 说明里可能引用 schema，不进日志
                throw RequestError(400, String("response_format 编译不了：\(error)".prefix(300)))
            }
        }
        engine.scheduler.inbox.put(.chat(job))

        func chunk(_ delta: [String: Any], finish: String? = nil) -> [String: Any] {
            ["id": id, "object": "chat.completion.chunk", "created": created, "model": modelID,
             "choices": [["index": 0, "delta": delta, "finish_reason": finish as Any? ?? NSNull()]]]
        }
        func send(_ obj: [String: Any]) throws {
            do { try connection.sendEvent(json: obj) } catch { throw Cancelled() }
        }
        func head() throws {
            guard stream, !connection.started else { return }
            do { try connection.startEventStream() } catch { throw Cancelled() }
            try send(chunk(["role": "assistant", "content": ""]))
        }

        var decoder = StreamingDecoder(m.tokenizer)
        var content = "", reasoning = ""
        var produced = 0
        var blank = 0               // 带 JSON 约束时，正文里只出空白的 token 有几个（只进日志的个数，不记字）
        var finish: String?
        var firstTokenAfter: Double?
        var outcome = "ok"
        var stopped = false         // 正文里出现了停止词

        func emit(_ piece: String) throws {
            var piece = piece
            if !inThink, squeeze != nil { piece = squeeze!.feed(piece) }
            if !inThink, tooling != nil { piece = tooling!.feed(piece) }       // 工具调用的那段不当正文出
            guard !piece.isEmpty else { return }
            // 先查停止词再出：出到停止词结尾为止（停止词本身留着），同一段里后面的字不出
            if !inThink, !stops.isEmpty, let kept = Self.stopCut(content: content, piece: piece, stops: stops) {
                piece = kept
                stopped = true
            }
            if inThink { reasoning += piece } else { content += piece }
            if stream { try send(chunk([inThink ? "reasoning_content" : "content": piece])) }
        }

        defer {
            let wall = Date().timeIntervalSince(t0)
            let decode = produced > 1 ? Double(produced - 1) / max(wall - (firstTokenAfter ?? wall), 1e-3) : 0
            engineLog(String(format: "chat %@ model=%@ prompt=%d cached=%d dropped=%d out=%d blank=%d ttft=%.2fs wall=%.2fs decode=%.1ftok/s outcome=%@",
                             String(id.suffix(6)), modelID, prompt.count, job.cachedTokens, droppedMessages, produced, blank, firstTokenAfter ?? 0, wall, decode, outcome))
        }

        do {
            loop: while true {
                guard let event = job.events.take(timeout: 0.25) else {
                    if connection.isGone() { throw Cancelled() }
                    continue
                }
                switch event {
                case .failure(let status, let code, let message):
                    outcome = code ?? "error"
                    var err: [String: Any] = ["message": message]
                    if code != nil || connection.started { err["type"] = "server_error" }
                    if let code { err["omlx_code"] = code }
                    if connection.started {
                        try send(["error": err])
                    } else {
                        connection.respond(status, json: ["error": err])
                    }
                    return
                case .progress:
                    try head()
                    if connection.isGone() { throw Cancelled() }
                case .token(let token, let fin):
                    try head()
                    produced += 1
                    if firstTokenAfter == nil { firstTokenAfter = Date().timeIntervalSince(t0) }
                    if fin == .stop {                       // 结束符本身不出字；压着没凑成标记的照常出
                        var piece = ""
                        for t in splitter?.flush() ?? [] { piece += decoder.add(t) }
                        try emit(piece + decoder.finish())
                        finish = "stop"
                        break loop
                    }
                    // 思考的开头、结尾不出字（可能是几个 token 连着，见 ThinkSplitter）；放出来的那些按切换以前的状态出
                    let released = splitter?.feed(token) ?? [token]
                    var piece = ""
                    for t in released {
                        let text = decoder.add(t)
                        if job.grammar != nil, !inThink, Self.isBlank(text) { blank += 1 }
                        piece += text
                    }
                    if fin == .length {
                        for t in splitter?.flush() ?? [] { piece += decoder.add(t) }
                        piece += decoder.finish()
                    }
                    try emit(piece)
                    if let s = splitter { inThink = s.inThink }
                    if stopped {
                        job.cancelled = true
                        finish = "stop"
                        break loop
                    }
                    if fin == .length {
                        finish = "length"
                        break loop
                    }
                    if produced % 8 == 0, connection.isGone() { throw Cancelled() }
                }
            }
            var calls: [[String: Any]] = []
            if tooling != nil {
                let rest = tooling!.close()
                if !rest.isEmpty, !stopped {          // 停在停止词上时，留着的那半个开头在停止词后面，不出
                    content += rest
                    if stream { try send(chunk(["content": rest])) }
                }
                calls = m.toolFormat?.format(tooling!.calls, tools: tools) ?? []
                if !calls.isEmpty, finish == "stop" { finish = "tool_calls" }
                if !calls.isEmpty, stream { try send(chunk(["tool_calls": calls])) }
            }
            var usage: [String: Any] = ["prompt_tokens": prompt.count, "completion_tokens": produced, "total_tokens": prompt.count + produced,
                                        "prompt_tokens_details": ["cached_tokens": job.cachedTokens]]
            if droppedMessages > 0 { usage["dropped_messages"] = droppedMessages }
            if stream {
                try head()
                try send(chunk([:], finish: finish ?? "stop"))
                if usageWanted {
                    try send(["id": id, "object": "chat.completion.chunk", "created": created, "model": modelID, "choices": [], "usage": usage])
                }
                do { try connection.sendEvent("[DONE]") } catch { throw Cancelled() }
            } else {
                var message: [String: Any] = ["role": "assistant", "content": content]
                if !reasoning.isEmpty { message["reasoning_content"] = reasoning }
                if !calls.isEmpty { message["tool_calls"] = calls.map { $0.filter { $0.key != "index" } } }
                connection.respond(200, json: ["id": id, "object": "chat.completion", "created": created, "model": modelID,
                                               "choices": [["index": 0, "message": message, "finish_reason": finish ?? "stop"]], "usage": usage])
            }
        } catch is Cancelled {
            job.cancelled = true
            outcome = "cancelled"
        }
    }
}
