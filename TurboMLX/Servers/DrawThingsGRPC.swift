import CryptoKit
import Foundation
import ImageIO

// Draw Things' other protocol: gRPC, on port 7859, encrypted. Unlike its HTTP server, which makes
// the picture with whatever is set in the app, this one is told everything in each request (the
// model's file, the sampler, the steps), says each step as it goes, stops when the call is
// dropped, and lists the models downloaded there (with Enable Model Browsing on). The app is a
// client of that server and nothing more: it holds none of Draw Things' code or schema files; the
// few messages it exchanges are written and read here by hand (`ProtoWire`, `FlatTable`), over
// URLSession's HTTP/2.

/// A model Draw Things' gRPC server lists as downloaded: its file, its name as Draw Things writes
/// it, and its family ("flux1", "sdxl_base_v0.9", "z_image"…), which says how it is sampled.
nonisolated struct DrawThingsModel: Equatable, Codable, Sendable {
    var file: String
    var name: String
    var version: String?

    var modelId: String { LocalApp.drawThings.prefix + file }
}

/// A LoRA Draw Things' gRPC server lists as downloaded there: its file, its name as Draw Things
/// writes it, the family of models it was made for (a model's `version`: "flux1", "z_image"…), the
/// words it was trained on (`prefix`), the strength Draw Things gives it unless told another, and
/// whether Draw Things counts it among those that make the picture in a few steps (`consistency`).
nonisolated struct DrawThingsLoRA: Equatable, Codable, Sendable {
    var file: String
    var name: String
    var version: String?
    var prefix: String? = nil
    var weight: Double? = nil
    var consistency: Bool? = nil

    /// It makes the model reach its picture in a few steps, distilled to run without guidance:
    /// Lightning, Hyper, LCM, one whose name says its steps ("4-Step"), or one Draw Things lists
    /// as a consistency model.
    var speedsUp: Bool {
        let words = Set("\(name) \(file)".lowercased().split { !$0.isLetter && !$0.isNumber }.map(String.init))
        return consistency == true || steps != nil || !words.isDisjoint(with: ["lightning", "hyper", "lcm"])
    }

    /// The steps its name says it makes the picture in ("4-Step", "8_step", "4 steps").
    var steps: Int? {
        for text in [name, file] {
            guard let found = text.range(of: #"(\d{1,2})[ _-]?steps?(?![a-z])"#, options: [.regularExpression, .caseInsensitive]) else { continue }
            if let n = Int(text[found].prefix { $0.isNumber }), (1...16).contains(n) { return n }
        }
        return nil
    }

    /// The words to put in a prompt: its `prefix`, split at its commas.
    var triggerWords: [String] {
        (prefix ?? "").split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty }
    }

    /// Made for the model's family: nil where either does not say.
    func fits(_ model: DrawThingsModel) -> Bool? {
        guard let mine = version, !mine.isEmpty, let theirs = model.version, !theirs.isEmpty else { return nil }
        return mine == theirs
    }
}

/// The messages' fields as protobuf lays them on the wire, written and read by hand: a number
/// (varint) or a run of bytes (a text, a nested message), each after its field's number.
nonisolated enum ProtoWire {
    enum Value {
        case number(UInt64)
        case bytes(Data)
    }

    static func varint(_ value: UInt64) -> Data {
        var out = Data()
        var rest = value
        repeat {
            let byte = UInt8(rest & 0x7f)
            rest >>= 7
            out.append(rest == 0 ? byte : byte | 0x80)
        } while rest != 0
        return out
    }

    static func number(_ field: Int, _ value: UInt64) -> Data { varint(UInt64(field) << 3) + varint(value) }
    static func bytes(_ field: Int, _ data: Data) -> Data { varint(UInt64(field) << 3 | 2) + varint(UInt64(data.count)) + data }
    static func text(_ field: Int, _ text: String) -> Data { bytes(field, Data(text.utf8)) }

    /// A message's fields in the order they come; what cannot be read ends the list.
    static func fields(_ message: Data) -> [(field: Int, value: Value)] {
        let bytes = [UInt8](message)
        var at = 0
        var out: [(field: Int, value: Value)] = []
        func varint() -> UInt64? {
            var value: UInt64 = 0
            var shift: UInt64 = 0
            while at < bytes.count, shift < 64 {
                let byte = bytes[at]
                at += 1
                value |= UInt64(byte & 0x7f) << shift
                if byte & 0x80 == 0 { return value }
                shift += 7
            }
            return nil
        }
        while at < bytes.count {
            guard let key = varint() else { break }
            let field = Int(key >> 3)
            switch key & 7 {
            case 0:
                guard let value = varint() else { return out }
                out.append((field, .number(value)))
            case 2:
                guard let length = varint(), at + Int(length) <= bytes.count else { return out }
                out.append((field, .bytes(Data(bytes[at..<(at + Int(length))]))))
                at += Int(length)
            case 1:
                guard at + 8 <= bytes.count else { return out }
                out.append((field, .bytes(Data(bytes[at..<(at + 8)]))))
                at += 8
            case 5:
                guard at + 4 <= bytes.count else { return out }
                out.append((field, .bytes(Data(bytes[at..<(at + 4)]))))
                at += 4
            default:
                return out
            }
        }
        return out
    }

    /// A message as gRPC sends it: a byte saying it is not compressed, its length, the message.
    static func frame(_ message: Data) -> Data {
        var out = Data([0])
        withUnsafeBytes(of: UInt32(message.count).bigEndian) { out.append(contentsOf: $0) }
        return out + message
    }
}

/// One table of a FlatBuffer, the form Draw Things' generation settings travel in: each field at
/// its slot (its place in the settings' list), those left out taking the list's own defaults.
/// Laid out forwards: where the table is, the slots' places, the table, then its texts and lists.
nonisolated enum FlatTable {
    enum Value: Equatable {
        case u8(UInt8)
        case u16(UInt16)
        case u32(UInt32)
        case f32(Float)
        case text(String)
        /// A list of tables, each of `slots` fields (Draw Things' LoRAs).
        case tables([[Int: Value]], slots: Int)

        fileprivate var size: Int {
            switch self {
            case .u8: return 1
            case .u16: return 2
            case .u32, .f32, .text, .tables: return 4
            }
        }
    }

    static func build(_ fields: [Int: Value], slots: Int) -> Data {
        // The table laid at 4, after where it begins.
        let (bytes, tableAt) = lay(fields, slots: slots)
        var out = Data()
        withUnsafeBytes(of: UInt32(4 + tableAt).littleEndian) { out.append(contentsOf: $0) }
        out.append(contentsOf: bytes)
        return out
    }

    /// A table on its own, on a multiple of 4: its slots' list, the table, and what its fields
    /// point to after it (texts, lists and their tables), with where the table begins.
    private static func lay(_ fields: [Int: Value], slots: Int) -> (bytes: [UInt8], tableAt: Int) {
        let slotsLength = 4 + 2 * slots
        let tableAt = (slotsLength + 3) & ~3
        // The largest first, so that each lands on a multiple of its size.
        let ordered = fields.sorted { ($0.value.size, $1.key) > ($1.value.size, $0.key) }
        var place: [Int: Int] = [:]
        var end = 4
        for (slot, value) in ordered {
            end = (end + value.size - 1) & ~(value.size - 1)
            place[slot] = end
            end += value.size
        }
        let tableLength = (end + 3) & ~3
        var out = [UInt8](repeating: 0, count: tableAt + tableLength)
        func put<T: FixedWidthInteger>(_ value: T, at offset: Int, in bytes: inout [UInt8]) {
            withUnsafeBytes(of: value.littleEndian) { raw in
                for (i, byte) in raw.enumerated() { bytes[offset + i] = byte }
            }
        }
        put(UInt16(slotsLength), at: 0, in: &out)
        put(UInt16(tableLength), at: 2, in: &out)
        for slot in 0..<slots { put(UInt16(place[slot] ?? 0), at: 4 + 2 * slot, in: &out) }
        put(Int32(tableAt), at: tableAt, in: &out)
        func pad() { while out.count % 4 != 0 { out.append(0) } }
        for (slot, value) in ordered {
            let at = tableAt + place[slot]!
            switch value {
            case .u8(let v): put(v, at: at, in: &out)
            case .u16(let v): put(v, at: at, in: &out)
            case .u32(let v): put(v, at: at, in: &out)
            case .f32(let v): put(v.bitPattern, at: at, in: &out)
            case .text(let text):
                // A text: its length, its bytes, a zero; the field holds how far ahead it is.
                put(UInt32(out.count - at), at: at, in: &out)
                let raw = [UInt8](text.utf8)
                withUnsafeBytes(of: UInt32(raw.count).littleEndian) { out.append(contentsOf: $0) }
                out.append(contentsOf: raw)
                out.append(0)
                pad()
            case .tables(let tables, let inner):
                // A list: how many, then how far ahead each table is from its own place in it.
                put(UInt32(out.count - at), at: at, in: &out)
                withUnsafeBytes(of: UInt32(tables.count).littleEndian) { out.append(contentsOf: $0) }
                let listAt = out.count
                out.append(contentsOf: [UInt8](repeating: 0, count: 4 * tables.count))
                for (i, table) in tables.enumerated() {
                    let (bytes, innerAt) = lay(table, slots: inner)
                    let start = out.count
                    out.append(contentsOf: bytes)
                    put(UInt32(start + innerAt - (listAt + 4 * i)), at: listAt + 4 * i, in: &out)
                }
            }
        }
        return (out, tableAt)
    }

    /// Reads a table back, field by field: nil for one left out.
    struct Reader {
        private let bytes: [UInt8]
        private let tableAt: Int
        private let slotsAt: Int

        init?(_ data: Data) {
            let bytes = [UInt8](data)
            guard bytes.count >= 8 else { return nil }
            self.init(bytes, at: Int(FlatTable.Reader.load(UInt32.self, bytes, 0)))
        }

        private init?(_ bytes: [UInt8], at tableAt: Int) {
            self.bytes = bytes
            self.tableAt = tableAt
            guard tableAt >= 0, tableAt + 4 <= bytes.count else { return nil }
            slotsAt = tableAt - Int(Int32(bitPattern: FlatTable.Reader.load(UInt32.self, bytes, tableAt)))
            guard slotsAt >= 0, slotsAt + 4 <= bytes.count else { return nil }
        }

        private static func load<T: FixedWidthInteger>(_ type: T.Type, _ bytes: [UInt8], _ at: Int) -> T {
            var value: T = 0
            for i in 0..<MemoryLayout<T>.size { value |= T(truncatingIfNeeded: bytes[at + i]) << T(8 * i) }
            return value
        }

        private func place(_ slot: Int) -> Int? {
            let length = Int(Reader.load(UInt16.self, bytes, slotsAt))
            guard 4 + 2 * slot + 2 <= length else { return nil }
            let offset = Int(Reader.load(UInt16.self, bytes, slotsAt + 4 + 2 * slot))
            return offset == 0 ? nil : tableAt + offset
        }

        func u8(_ slot: Int) -> UInt8? { place(slot).map { bytes[$0] } }
        func u16(_ slot: Int) -> UInt16? { place(slot).map { Reader.load(UInt16.self, bytes, $0) } }
        func u32(_ slot: Int) -> UInt32? { place(slot).map { Reader.load(UInt32.self, bytes, $0) } }
        func f32(_ slot: Int) -> Float? { u32(slot).map { Float(bitPattern: $0) } }
        func text(_ slot: Int) -> String? {
            guard let at = place(slot) else { return nil }
            let textAt = at + Int(Reader.load(UInt32.self, bytes, at))
            guard textAt + 4 <= bytes.count else { return nil }
            let length = Int(Reader.load(UInt32.self, bytes, textAt))
            guard textAt + 4 + length <= bytes.count else { return nil }
            return String(decoding: bytes[(textAt + 4)..<(textAt + 4 + length)], as: UTF8.self)
        }

        /// A list of tables; nil for none.
        func tables(_ slot: Int) -> [Reader]? {
            guard let at = place(slot) else { return nil }
            let listAt = at + Int(Reader.load(UInt32.self, bytes, at))
            guard listAt + 4 <= bytes.count else { return nil }
            let count = Int(Reader.load(UInt32.self, bytes, listAt))
            guard listAt + 4 + 4 * count <= bytes.count else { return nil }
            return (0..<count).compactMap { i in
                let entry = listAt + 4 + 4 * i
                return Reader(bytes, at: entry + Int(Reader.load(UInt32.self, bytes, entry)))
            }
        }
    }
}

/// How a model is sampled when Turbo MLX leaves it to the model: over gRPC nothing is "as set in
/// Draw Things", so each family goes with the settings it is usually run with (a few steps and no
/// guidance for the distilled ones, more of both for the others). Steps set under Advanced go before these.
nonisolated struct DrawThingsSampling: Equatable, Sendable {
    var steps: Int
    var guidance: Float
    /// The sampler, by its number in Draw Things' list.
    var sampler: UInt8
    var shift: Float
    /// The shift follows the picture's size (the FLUX way) instead of `shift`.
    var shiftBySize: Bool

    static let eulerATrailing: UInt8 = 10
    static let uniPCTrailing: UInt8 = 17
    static let dpmpp2mKarras: UInt8 = 0

    static func of(file: String, version: String? = nil) -> DrawThingsSampling {
        let name = file.lowercased()
        let family = (version ?? "").lowercased()
        func has(_ words: String...) -> Bool { words.contains { name.contains($0) } }
        if has("schnell") { return .init(steps: 4, guidance: 1, sampler: eulerATrailing, shift: 1, shiftBySize: true) }
        if has("z_image", "zimage") || family.hasPrefix("z_image") {
            return has("turbo") ? .init(steps: 8, guidance: 1, sampler: uniPCTrailing, shift: 3, shiftBySize: false)
                : .init(steps: 30, guidance: 4, sampler: uniPCTrailing, shift: 3, shiftBySize: false)
        }
        if has("flux_2", "flux2") || family.hasPrefix("flux2") {
            return has("klein") && !has("base") ? .init(steps: 4, guidance: 1, sampler: eulerATrailing, shift: 1, shiftBySize: true)
                : .init(steps: 28, guidance: 4, sampler: eulerATrailing, shift: 1, shiftBySize: true)
        }
        if has("flux") || family.hasPrefix("flux") { return .init(steps: 20, guidance: 3.5, sampler: eulerATrailing, shift: 1, shiftBySize: true) }
        if has("qwen") || family.hasPrefix("qwen") { return .init(steps: 20, guidance: 4, sampler: uniPCTrailing, shift: 3, shiftBySize: true) }
        if has("hidream") || family.hasPrefix("hidream") {
            return has("fast") ? .init(steps: 16, guidance: 1, sampler: eulerATrailing, shift: 3, shiftBySize: false)
                : has("dev") ? .init(steps: 28, guidance: 1, sampler: eulerATrailing, shift: 3, shiftBySize: false)
                : .init(steps: 50, guidance: 5, sampler: eulerATrailing, shift: 3, shiftBySize: false)
        }
        if has("sd3", "sd_3") || family.hasPrefix("sd3") { return .init(steps: 28, guidance: 4.5, sampler: eulerATrailing, shift: 3, shiftBySize: false) }
        if has("lightning", "turbo", "hyper", "lcm", "dmd") { return .init(steps: 8, guidance: 1, sampler: eulerATrailing, shift: 1, shiftBySize: false) }
        if has("sd_v1", "sd_v2") || family == "v1" || family == "v2" { return .init(steps: 30, guidance: 7.5, sampler: dpmpp2mKarras, shift: 1, shiftBySize: false) }
        return .init(steps: 30, guidance: 7, sampler: dpmpp2mKarras, shift: 1, shiftBySize: false)
    }
}

/// What carries a call to Draw Things' gRPC server and brings its answers back, one message each.
nonisolated protocol DrawThingsCarrier: Sendable {
    /// `method` of its image service with `message`, at `base`; `idle` is how long the server may
    /// say nothing before the call is given up.
    func call(_ method: String, _ message: Data, at base: URL, idle: TimeInterval) -> AsyncThrowingStream<Data, Error>
}

/// The server answered the call with a failure of its own.
nonisolated struct GRPCFailure: Error {
    var status: Int
    var message: String
}

/// gRPC over URLSession's HTTP/2: one POST a call, the answers read as they come. The server's
/// certificate is Draw Things' own (signed by its own authority, for "localhost"), which no Mac
/// knows: it is taken as it is, so the connection is encrypted but the server is not proven to
/// be Draw Things. The address is the one the user gave in Settings › Apps.
nonisolated struct GRPCOverHTTP2: DrawThingsCarrier {
    func call(_ method: String, _ message: Data, at base: URL, idle: TimeInterval) -> AsyncThrowingStream<Data, Error> {
        AsyncThrowingStream { continuation in
            let receiver = Receiver(continuation)
            let config = URLSessionConfiguration.ephemeral
            config.timeoutIntervalForRequest = idle
            config.timeoutIntervalForResource = 24 * 3600
            config.waitsForConnectivity = false
            let session = URLSession(configuration: config, delegate: receiver, delegateQueue: nil)
            var request = URLRequest(url: base.appendingPathComponent("ImageGenerationService/\(method)"))
            request.httpMethod = "POST"
            request.setValue("application/grpc", forHTTPHeaderField: "Content-Type")
            request.setValue("trailers", forHTTPHeaderField: "TE")
            request.httpBody = ProtoWire.frame(message)
            let task = session.dataTask(with: request)
            // Dropping the call (a Cancel) closes it: the server stops the generation.
            continuation.onTermination = { _ in
                task.cancel()
                session.finishTasksAndInvalidate()
            }
            task.resume()
        }
    }

    nonisolated private final class Receiver: NSObject, URLSessionDataDelegate, @unchecked Sendable {
        private let continuation: AsyncThrowingStream<Data, Error>.Continuation
        private var pending = Data()

        init(_ continuation: AsyncThrowingStream<Data, Error>.Continuation) { self.continuation = continuation }

        private func trust(_ challenge: URLAuthenticationChallenge, _ done: (URLSession.AuthChallengeDisposition, URLCredential?) -> Void) {
            guard challenge.protectionSpace.authenticationMethod == NSURLAuthenticationMethodServerTrust, let trust = challenge.protectionSpace.serverTrust else {
                return done(.performDefaultHandling, nil)
            }
            done(.useCredential, URLCredential(trust: trust))
        }

        func urlSession(_ session: URLSession, didReceive challenge: URLAuthenticationChallenge,
                        completionHandler: @escaping (URLSession.AuthChallengeDisposition, URLCredential?) -> Void) {
            trust(challenge, completionHandler)
        }

        func urlSession(_ session: URLSession, task: URLSessionTask, didReceive challenge: URLAuthenticationChallenge,
                        completionHandler: @escaping (URLSession.AuthChallengeDisposition, URLCredential?) -> Void) {
            trust(challenge, completionHandler)
        }

        func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive response: URLResponse,
                        completionHandler: @escaping (URLSession.ResponseDisposition) -> Void) {
            let http = response as? HTTPURLResponse
            // A call refused at once says so in its headers.
            if let status = http?.value(forHTTPHeaderField: "grpc-status").flatMap(Int.init), status != 0 {
                let said = http?.value(forHTTPHeaderField: "grpc-message")?.removingPercentEncoding ?? ""
                continuation.finish(throwing: GRPCFailure(status: status, message: said))
                return completionHandler(.cancel)
            }
            guard http?.statusCode == 200, http?.value(forHTTPHeaderField: "Content-Type")?.hasPrefix("application/grpc") == true else {
                continuation.finish(throwing: GRPCFailure(status: -1, message: "not a gRPC server (HTTP \(http?.statusCode ?? 0))"))
                return completionHandler(.cancel)
            }
            completionHandler(.allow)
        }

        func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive data: Data) {
            pending.append(data)
            // Each message: a byte (1: compressed, which was not asked for), its length, the message.
            while pending.count >= 5 {
                let length = pending.dropFirst().prefix(4).reduce(0) { $0 << 8 | Int($1) }
                guard pending.count >= 5 + length else { break }
                let start = pending.startIndex
                let compressed = pending[start] != 0
                let message = Data(pending[(start + 5)..<(start + 5 + length)])
                pending = Data(pending[(start + 5 + length)...])
                guard !compressed else { return continuation.finish(throwing: GRPCFailure(status: -1, message: "a compressed message, which was not asked for")) }
                continuation.yield(message)
            }
        }

        func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
            if let error { continuation.finish(throwing: error) } else { continuation.finish() }
        }
    }
}

/// Draw Things' gRPC server: what it is asked and what it answers.
nonisolated struct DrawThingsGRPC: DrawThingsTransport {
    /// How the calls travel.
    static let carrier: any DrawThingsCarrier = GRPCOverHTTP2()

    static let defaultPort = 7859
    /// The settings' list has this many places (`FlatTable`).
    static let settingsSlots = 92
    /// The Strength a reference image is changed by when none is given.
    static let defaultStrength = 0.7

    /// The model the picture is made with, and the server's shared secret if it has one.
    var model: DrawThingsModel
    var secret: String?

    // MARK: Hello

    struct Hello: Equatable {
        /// The server wants a shared secret, and the one sent is not it.
        var needsSecret = false
        /// The models downloaded there, with Enable Model Browsing on; none without.
        var models: [DrawThingsModel] = []
        /// The LoRAs downloaded there, listed with the models.
        var loras: [DrawThingsLoRA] = []
    }

    /// Where the gRPC server may be, from the address in Settings: the same host over TLS, at the
    /// address's port, and at gRPC's own (7859) when the address is the HTTP server's (7860).
    static func bases(from base: URL) -> [URL] {
        guard let host = base.host else { return [] }
        let port = base.port ?? defaultPort
        let ports = port == 7860 ? [port, defaultPort] : [port]
        return ports.compactMap { URL(string: "https://\(host.contains(":") ? "[\(host)]" : host):\($0)") }
    }

    /// Asks the server to say hello: nil when nothing answers gRPC there.
    static func hello(at base: URL, secret: String?, timeout: TimeInterval = 2) async -> Hello? {
        var message = ProtoWire.text(1, "Turbo MLX")
        if let secret, !secret.isEmpty { message += ProtoWire.text(2, secret) }
        do {
            for try await reply in carrier.call("Echo", message, at: base, idle: timeout) {
                var hello = Hello()
                for (field, value) in ProtoWire.fields(reply) {
                    switch (field, value) {
                    case (3, .bytes(let override)):
                        for (part, inner) in ProtoWire.fields(override) {
                            guard case .bytes(let json) = inner else { continue }
                            if part == 1 { hello.models = models(json) } else if part == 2 { hello.loras = loras(json) }
                        }
                    case (4, .number(let missing)):
                        hello.needsSecret = missing != 0
                    default:
                        break
                    }
                }
                return hello
            }
        } catch {}
        return nil
    }

    /// The models of the server's list: each with a file and a name, in the list's order.
    static func models(_ json: Data) -> [DrawThingsModel] {
        guard let list = (try? JSONSerialization.jsonObject(with: json)) as? [Any] else { return [] }
        var seen = Set<String>()
        return list.compactMap { entry in
            guard let entry = entry as? [String: Any], let file = entry["file"] as? String, !file.isEmpty, seen.insert(file).inserted else { return nil }
            let name = (entry["name"] as? String).flatMap { $0.isEmpty ? nil : $0 } ?? DrawThings.modelName(file)
            return DrawThingsModel(file: file, name: name, version: entry["version"] as? String)
        }
    }

    /// The LoRAs of the server's list, each with a file, in the list's order: its strength is an
    /// object (`value`, `lower_bound`, `upper_bound`), the value left out where it has none; those
    /// it marks deprecated are left out.
    static func loras(_ json: Data) -> [DrawThingsLoRA] {
        guard let list = (try? JSONSerialization.jsonObject(with: json)) as? [Any] else { return [] }
        var seen = Set<String>()
        return list.compactMap { entry in
            guard let entry = entry as? [String: Any], let file = entry["file"] as? String, !file.isEmpty, seen.insert(file).inserted,
                  entry["deprecated"] as? Bool != true else { return nil }
            let name = (entry["name"] as? String).flatMap { $0.isEmpty ? nil : $0 } ?? DrawThings.loraName(file)
            let weight = ((entry["weight"] as? [String: Any])?["value"] as? NSNumber)?.doubleValue ?? (entry["weight"] as? NSNumber)?.doubleValue
            return DrawThingsLoRA(file: file, name: name, version: (entry["version"] as? String).flatMap { $0.isEmpty ? nil : $0 },
                                  prefix: (entry["prefix"] as? String).flatMap { $0.trimmingCharacters(in: .whitespaces).isEmpty ? nil : $0 },
                                  weight: weight, consistency: entry["is_consistency_model"] as? Bool == true ? true : nil)
        }
    }

    // MARK: A picture

    /// The settings a request goes with: the image's size, seed and steps, the model's file and the
    /// way its family is sampled (`DrawThingsSampling`), the LoRAs, one picture; the rest by the
    /// list's defaults.
    static func settings(_ request: DrawThingsRequest, model: DrawThingsModel) -> (table: Data, steps: Int) {
        let sampling = DrawThingsSampling.of(file: model.file, version: model.version)
        let steps = request.steps > 0 ? request.steps : sampling.steps
        let strength = request.images.isEmpty ? 1 : Float(request.strength ?? defaultStrength)
        var fields: [Int: FlatTable.Value] = [
            1: .u16(UInt16(clamping: request.width / 64)), 2: .u16(UInt16(clamping: request.height / 64)),
            3: .u32(UInt32(truncatingIfNeeded: request.seed)), 4: .u32(UInt32(steps)), 5: .f32(request.guidance ?? sampling.guidance), 6: .f32(strength),
            7: .text(model.file), 8: .u8(sampling.sampler), 9: .u32(1), 10: .u32(1),
            // The seed read the way Draw Things reads it by default (Scale Alike), one frame, a soft mask's edge.
            17: .u8(2), 21: .f32(1.5), 46: .u32(1),
            49: .f32(sampling.shift), 71: .u8(sampling.shiftBySize ? 1 : 0),
        ]
        // The LoRAs, each its file there and its strength, on the whole model (the list's field 20:
        // a table of its file, its weight and its mode, the mode left to its default).
        if !request.loras.isEmpty {
            fields[20] = .tables(request.loras.map { [0: .text($0.file), 1: .f32(Float($0.scale))] }, slots: 3)
        }
        return (FlatTable.build(fields, slots: settingsSlots), steps)
    }

    /// The request: the prompts, the settings, the reference image (named by its hash, its
    /// values beside), who asks, and the shared secret.
    static func message(_ request: DrawThingsRequest, model: DrawThingsModel, secret: String?) throws -> (message: Data, steps: Int) {
        let (table, steps) = settings(request, model: model)
        var message = ProtoWire.number(2, 1) + ProtoWire.text(5, request.prompt)
        if let negative = request.negativePrompt, !negative.isEmpty { message += ProtoWire.text(6, negative) }
        message += ProtoWire.bytes(7, table) + ProtoWire.text(10, "Turbo MLX") + ProtoWire.number(11, 2)
        if let picture = request.images.first {
            let fitted = try DrawThings.picture(picture, width: request.width, height: request.height)
            guard let source = CGImageSourceCreateWithData(fitted as CFData, nil), let image = CGImageSourceCreateImageAtIndex(source, 0, nil) else {
                throw DrawThingsRefusal(message: "The reference image cannot be read")
            }
            let tensor = try DrawThingsTensor.tensor(image, width: request.width, height: request.height)
            message += ProtoWire.bytes(1, Data(SHA256.hash(data: tensor))) + ProtoWire.bytes(12, tensor)
        }
        if let secret, !secret.isEmpty { message += ProtoWire.text(13, secret) }
        // A large picture may come in pieces.
        message += ProtoWire.number(14, 1)
        return (message, steps)
    }

    /// What one answer says: where the generation is, and the picture's bytes when it has them.
    struct Answer {
        var event: DrawThingsEvent?
        var picture: Data?
        /// More of the picture's bytes follow.
        var more = false
    }

    static func answer(_ reply: Data, steps: Int) -> Answer {
        var answer = Answer()
        for (field, value) in ProtoWire.fields(reply) {
            switch (field, value) {
            case (1, .bytes(let picture)):
                // The first picture's bytes (one is asked for).
                if answer.picture == nil { answer.picture = picture }
            case (2, .bytes(let signpost)):
                for (stage, inner) in ProtoWire.fields(signpost) {
                    switch stage {
                    case 1, 2: answer.event = .phase("encoding")
                    case 3, 6:
                        guard case .bytes(let sampling) = inner else { break }
                        var step = 0
                        for case (1, .number(let n)) in ProtoWire.fields(sampling) { step = Int(n) }
                        // The second pass (stage 6) counts its own steps: the bar stays full.
                        answer.event = stage == 3 ? .progress(step: min(step, steps), total: steps) : .phase("denoising")
                    case 4, 7, 8, 9: answer.event = .phase("decoding")
                    default: break
                    }
                }
            case (8, .number(let state)):
                answer.more = state == 1
            default:
                break
            }
        }
        return answer
    }

    func generate(_ request: DrawThingsRequest, at base: URL, onEvent: @escaping @MainActor (DrawThingsEvent) -> Void) async throws -> Data {
        let (message, steps) = try DrawThingsGRPC.message(request, model: model, secret: secret)
        var picture = Data()
        var whole = false
        do {
            for try await reply in DrawThingsGRPC.carrier.call("GenerateImage", message, at: base, idle: 3600) {
                let answer = DrawThingsGRPC.answer(reply, steps: steps)
                if let event = answer.event { await onEvent(event) }
                if let bytes = answer.picture, !whole {
                    picture.append(bytes)
                    whole = !answer.more
                }
            }
        } catch let failure as GRPCFailure {
            // A wrong shared secret is refused as the call begins.
            throw DrawThingsRefusal(message: failure.message.isEmpty ? DrawThings.refusedCall
                                           : "Draw Things refused: \(failure.message)")
        }
        try Task.checkCancellation()
        guard whole, !picture.isEmpty else {
            throw DrawThingsRefusal(message: "Draw Things made no picture with \(model.name) — is the model whole there, and does it make pictures?")
        }
        do {
            return try DrawThingsTensor.png(picture)
        } catch {
            throw DrawThingsRefusal(message: "Draw Things gave a picture that cannot be read")
        }
    }
}
