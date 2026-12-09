import Foundation

/// 一条读概率的请求（docs/contract.md §9）。HTTP 线程建它、等 reply；调度线程算。
final class DecideJob {
    let id: String
    let modelID: String
    let questions: [Decide.Question]
    /// 提示词里能存、能接前缀缓存的固定位置（token 数）：系统提示结束处、最后一条用户消息之前。和对话请求的是同一些位置，
    /// 存的也是同一种条目，所以系统提示相同的读概率请求和对话请求互相接得上。调度线程只用落在几道题共同开头里的
    let checkpoints: [(position: Int, kind: PrefixCache.Kind)]
    /// `--prefix-snapshots`：预填充另外要停的位置（每一轮的开头，同对话的 `ChatJob.breaks`），不存
    var breaks: [Int] = []
    let reply = Mailbox<Result<(answers: [Decide.Answer], cached: Int), RequestError>>()

    private let lock = NSLock()
    private var _cancelled = false
    /// 对端走了：HTTP 线程置上，调度线程算完下一段时看到就停下。
    var cancelled: Bool {
        get { lock.lock(); defer { lock.unlock() }; return _cancelled }
        set { lock.lock(); _cancelled = newValue; lock.unlock() }
    }

    init(id: String, modelID: String, questions: [Decide.Question], checkpoints: [(position: Int, kind: PrefixCache.Kind)] = []) {
        self.id = id
        self.modelID = modelID
        self.questions = questions
        self.checkpoints = checkpoints
    }
}

/// `/v1/decisions`：选择题、是否题直接读选项的概率。
struct Decisions {
    let engine: Engine
    let connection: HTTPConnection

    static let letters = (0 ..< 26).map { String(UnicodeScalar(UInt8(65 + $0))) }

    /// 把一道题写成接在对话后面的一段话。
    static func block(question: String, options: [String]) -> String {
        var text = question + "\n\n"
        for (i, o) in options.enumerated() { text += "\(letters[i]). \(o)\n" }
        return text + "\n只回答一个字母。"
    }

    func run(_ b: [String: Any], raw: Data) throws {
        let modelID = b["model"] as? String ?? ""
        guard let m = engine.model(modelID) else { throw RequestError(400, "模型 \(modelID) 没加载") }
        let ordered = OrderedJSON.parse(raw)
        var context: [String: any Sendable] = [:]
        if case .object(let pairs)? = ordered?["chat_template_kwargs"] {
            for (k, v) in pairs { context[k] = v.jinja }
        }
        context["enable_thinking"] = false          // 要的是紧接着的那个 token，不能先思考
        let messages = try Messages.plain(ordered?["messages"])
        guard let list = ordered?["questions"]?.arrayValue, !list.isEmpty else { throw RequestError(400, "questions 要是非空列表") }

        struct Parsed {
            let id: String
            let optionIDs: [String]?      // nil 是是否题
        }
        var parsed: [Parsed] = []
        var questions: [Decide.Question] = []
        var firstTurn: [[String: any Sendable]] = []
        for (n, q) in list.enumerated() {
            guard let text = q["question"]?.stringValue, !text.isEmpty else { throw RequestError(400, "每道题要有 question") }
            let id = q["id"]?.stringValue ?? String(n)
            var optionIDs: [String]?
            var optionTexts = ["是", "否"]
            if let options = q["options"]?.arrayValue {
                guard options.count >= 2, options.count <= Self.letters.count else { throw RequestError(400, "options 要有 2 到 26 个") }
                optionIDs = []
                optionTexts = []
                for (i, o) in options.enumerated() {
                    guard let t = o["text"]?.stringValue ?? o.stringValue, !t.isEmpty else { throw RequestError(400, "每个选项要有 text") }
                    optionIDs!.append(o["id"]?.stringValue ?? Self.letters[i])
                    optionTexts.append(t)
                }
                guard Set(optionIDs!).count == optionIDs!.count else { throw RequestError(400, "选项的 id 不能重复") }
            }
            // 题接在最后一条用户消息后面；最后一条不是用户消息就另起一条
            var turn = messages
            let ask = Self.block(question: text, options: optionTexts)
            if let last = turn.last, last["role"] as? String == "user" {
                turn[turn.count - 1]["content"] = (last["content"] as? String ?? "") + "\n\n" + ask
            } else {
                turn.append(["role": "user", "content": ask])
            }
            if n == 0 { firstTurn = turn }
            let prompt: [Int]
            do {
                prompt = try m.tokenizer.applyChatTemplate(messages: turn, context: context)
            } catch {
                throw RequestError(400, String("对话模板套不上：\(error)".prefix(300)))
            }
            let tokens = try Self.letters.prefix(optionTexts.count).map { letter -> Int in
                let t = m.tokenizer.encode(letter)
                guard t.count == 1 else { throw RequestError(500, "这个模型的分词器把「\(letter)」分成了 \(t.count) 个 token，读不了概率") }
                return t[0]
            }
            parsed.append(Parsed(id: id, optionIDs: optionIDs))
            questions.append(Decide.Question(prompt: prompt, optionTokens: tokens))
        }
        guard Set(parsed.map { $0.id }).count == parsed.count else { throw RequestError(400, "题的 id 不能重复") }

        // 能存、能接缓存的位置：系统提示结束处、最后一条用户消息之前（和对话一样切，只由请求本身决定）。
        // 题接在最后一条用户消息里，这两处都在各道题的题面之前
        let shared = Decide.sharedPrefix(questions.map { $0.prompt })
        let checkpoints = Chat.checkpoints(prompt: questions[0].prompt, messages: firstTurn, context: context, model: m)
            .filter { $0.kind == .system || $0.kind == .history }

        let id = "decision-" + Engine.randomHex(12)
        let t0 = Date()
        let job = DecideJob(id: id, modelID: modelID, questions: questions, checkpoints: checkpoints)
        if engine.prefixSnapshots {
            // 和对话一样在每一轮的开头停（只用得上共同开头里的）：几轮固定示例存下的那一份，对话和读概率才互相接得上
            let points = Set(checkpoints.map { $0.position })
            let system = checkpoints.first { $0.kind == .system }?.position ?? 0
            job.breaks = Chat.turnBreaks(prompt: questions[0].prompt, after: system, model: m).filter { !points.contains($0) && $0 < shared }
        }
        engine.scheduler.inbox.put(.decide(job))
        // 等的时候看着对端：关了连接就是取消，让调度线程停下（同对话）
        var reply = job.reply.take(timeout: 0.25)
        while reply == nil {
            if connection.isGone() {
                job.cancelled = true
                engineLog(String(format: "decide %@ model=%@ cancelled wall=%.2fs", String(id.suffix(6)), modelID, Date().timeIntervalSince(t0)))
                return
            }
            reply = job.reply.take(timeout: 0.25)
        }
        // 内存超过上限：回的样子和对话预填充时超了一样（docs/contract.md §4「出错」）
        if case .failure(let e)? = reply, let code = e.code, code == "prefill_memory_aborted" {
            connection.respond(e.status, json: ["error": ["message": e.message, "type": "server_error", "omlx_code": code]])
            return
        }
        let result = try reply!.get()

        var answers: [[String: Any]] = []
        for (p, a) in zip(parsed, result.answers) {
            var out: [String: Any] = ["id": p.id, "mass": a.mass]
            if let ids = p.optionIDs {
                let best = a.probabilities.indices.max { a.probabilities[$0] < a.probabilities[$1] }!
                out["choice"] = ids[best]
                out["probabilities"] = Dictionary(uniqueKeysWithValues: zip(ids, a.probabilities.map { Double($0) }))
            } else {
                out["probability"] = Double(a.probabilities[0])
            }
            answers.append(out)
        }
        let total = shared + questions.reduce(0) { $0 + $1.prompt.count - shared }
        engineLog(String(format: "decide %@ model=%@ questions=%d prompt=%d cached=%d wall=%.2fs",
                         String(id.suffix(6)), modelID, questions.count, total, result.cached, Date().timeIntervalSince(t0)))
        connection.respond(200, json: ["id": id, "object": "decision", "created": Int(t0.timeIntervalSince1970), "model": modelID,
                                       "answers": answers,
                                       "usage": ["prompt_tokens": total, "prompt_tokens_details": ["cached_tokens": result.cached]]])
    }
}
