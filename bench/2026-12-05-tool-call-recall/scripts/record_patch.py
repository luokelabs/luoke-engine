#!/usr/bin/env python3
"""Measurement-only patch, not part of the engine: with LUOKE_ENGINE_RECORD_TOKENS=<file> set, serve appends one JSON line per
finished chat request: the draft key it would have with no Schema (model + system-prompt tokens, as DraftStore.key),
whether it had a Schema, prompt length and the output token ids. Usage: record_patch.py <engine source dir>"""
import sys

p = sys.argv[1] + "/Sources/LuokeEngine/Server/Scheduler.swift"
s = open(p).read()
old = "            if g.isDrafting { job.output.append(token) }\n            if finish != nil {\n"
assert s.count(old) == 1
new = """            if g.isDrafting || TokenRecord.path != nil { job.output.append(token) }
            if finish != nil {
                if let path = TokenRecord.path {
                    let systemEnd = job.checkpoints.first { $0.kind == .system }?.position ?? 0
                    TokenRecord.write(path, ["key": DraftStore.key(model: job.modelID, system: Array(job.prompt[..<systemEnd]), schema: nil) ?? "",
                                             "schema": job.draftKey != nil, "prompt": job.prompt.count, "system": systemEnd, "out": job.output])
                }
"""
s = s.replace(old, new)
s += """

enum TokenRecord {
    static let path = ProcessInfo.processInfo.environment["LUOKE_ENGINE_RECORD_TOKENS"]
    static func write(_ path: String, _ obj: [String: Any]) {
        guard let data = try? JSONSerialization.data(withJSONObject: obj) else { return }
        if !FileManager.default.fileExists(atPath: path) { FileManager.default.createFile(atPath: path, contents: nil) }
        guard let h = FileHandle(forWritingAtPath: path) else { return }
        h.seekToEndOfFile()
        h.write(data + Data("\\n".utf8))
        h.closeFile()
    }
}
"""
open(p, "w").write(s)
print("patched", p)
