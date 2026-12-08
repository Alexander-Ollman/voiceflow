import Foundation
import Network
import AVFoundation
import CryptoKit

/// Payload extracted from a Pebble Index 01 webhook POST request.
struct PebbleWebhookPayload: Sendable {
    let audioData: Data?
    let audioFilename: String?
    let audioContentType: String?
    let transcription: String?
    let recordedAt: String?
    let client: String?
    let isTest: Bool
}

/// Decodes compressed audio bytes (e.g. Pebble Index 01 `audio/mp4` AAC-LC 16kHz mono)
/// into 16 kHz mono Float32 PCM samples suitable for VoiceFlow's ASR engines.
enum PebbleAudioDecoder {
    enum DecodeError: Error, LocalizedError {
        case emptyData
        case invalidTargetFormat
        case converterCreationFailed
        case conversionFailed(String)

        var errorDescription: String? {
            switch self {
            case .emptyData: return "Audio payload is empty"
            case .invalidTargetFormat: return "Failed to create 16kHz mono Float32 audio format"
            case .converterCreationFailed: return "Failed to create AVAudioConverter"
            case .conversionFailed(let msg): return "Audio conversion failed: \(msg)"
            }
        }
    }

    static func decodeTo16kMonoFloat32(
        data: Data,
        filename: String? = nil,
        contentType: String? = nil
    ) throws -> [Float] {
        guard !data.isEmpty else { throw DecodeError.emptyData }

        let ext = Self.fileExtension(filename: filename, contentType: contentType)
        let tempURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("pebble-webhook-\(UUID().uuidString).\(ext)")
        try data.write(to: tempURL, options: .atomic)
        defer { try? FileManager.default.removeItem(at: tempURL) }

        let audioFile = try AVAudioFile(forReading: tempURL)
        let inputFormat = audioFile.processingFormat

        guard let targetFormat = AVAudioFormat(
            commonFormat: .pcmFormatFloat32,
            sampleRate: 16000.0,
            channels: 1,
            interleaved: false
        ) else {
            throw DecodeError.invalidTargetFormat
        }

        // Fast path: already 16kHz mono Float32
        if inputFormat.sampleRate == 16000.0 && inputFormat.channelCount == 1 && inputFormat.commonFormat == .pcmFormatFloat32 {
            let totalFrames = AVAudioFrameCount(audioFile.length)
            guard totalFrames > 0,
                  let buffer = AVAudioPCMBuffer(pcmFormat: inputFormat, frameCapacity: totalFrames) else {
                return []
            }
            try audioFile.read(into: buffer)
            guard let channelData = buffer.floatChannelData?[0] else { return [] }
            return Array(UnsafeBufferPointer(start: channelData, count: Int(buffer.frameLength)))
        }

        guard let converter = AVAudioConverter(from: inputFormat, to: targetFormat) else {
            throw DecodeError.converterCreationFailed
        }

        let inputChunkFrames: AVAudioFrameCount = 8192
        guard let inputBuffer = AVAudioPCMBuffer(pcmFormat: inputFormat, frameCapacity: inputChunkFrames) else {
            throw DecodeError.conversionFailed("Failed to allocate input buffer")
        }

        let ratio = targetFormat.sampleRate / inputFormat.sampleRate
        let outputChunkFrames = AVAudioFrameCount(max(Double(inputChunkFrames) * ratio + 1024, 4096))
        guard let outputBuffer = AVAudioPCMBuffer(pcmFormat: targetFormat, frameCapacity: outputChunkFrames) else {
            throw DecodeError.conversionFailed("Failed to allocate output buffer")
        }

        var samples: [Float] = []
        samples.reserveCapacity(Int(Double(audioFile.length) * ratio) + 1024)

        var reachedEOF = false
        while true {
            var conversionError: NSError?
            let inputBlock: AVAudioConverterInputBlock = { _, outStatus in
                if reachedEOF {
                    outStatus.pointee = .endOfStream
                    return nil
                }
                do {
                    inputBuffer.frameLength = 0
                    try audioFile.read(into: inputBuffer)
                    if inputBuffer.frameLength == 0 {
                        reachedEOF = true
                        outStatus.pointee = .endOfStream
                        return nil
                    }
                    outStatus.pointee = .haveData
                    return inputBuffer
                } catch {
                    reachedEOF = true
                    outStatus.pointee = .endOfStream
                    return nil
                }
            }

            outputBuffer.frameLength = 0
            let status = converter.convert(to: outputBuffer, error: &conversionError, withInputFrom: inputBlock)

            if let error = conversionError {
                throw DecodeError.conversionFailed(error.localizedDescription)
            }

            if outputBuffer.frameLength > 0, let channelData = outputBuffer.floatChannelData?[0] {
                samples.append(contentsOf: UnsafeBufferPointer(start: channelData, count: Int(outputBuffer.frameLength)))
            }

            if status == .endOfStream || status == .error {
                break
            }
        }

        return samples
    }

    private static func fileExtension(filename: String?, contentType: String?) -> String {
        if let name = filename {
            let ext = (name as NSString).pathExtension.lowercased()
            if !ext.isEmpty && ext.count <= 5 {
                return ext
            }
        }
        if let ct = contentType?.lowercased() {
            if ct.contains("wav") { return "wav" }
            if ct.contains("mpeg") || ct.contains("mp3") { return "mp3" }
            if ct.contains("ogg") { return "ogg" }
            if ct.contains("caf") { return "caf" }
            if ct.contains("mp4") || ct.contains("m4a") || ct.contains("aac") { return "m4a" }
        }
        return "m4a"
    }
}

/// Lightweight localhost HTTP server that accepts Pebble Index 01 webhooks
/// (designed to sit behind `tailscale serve` for private HTTPS from the phone).
///
/// Authenticates requests via any of:
/// - Pebble's native HMAC-SHA256 signature (`X-Index-Signature` + `X-Index-Timestamp`
///   + `X-Index-Delivery` + `X-Index-Trigger` + `X-Index-Webhook-Version`)
/// - `Authorization: Bearer <token>` header
/// - `?token=<token>` query parameter
final class PebbleWebhookServer {
    static let defaultPort: UInt16 = 8765
    private static let portDefaultsKey = "voiceflow.pebbleWebhook.port"
    private static let tokenDefaultsKey = "voiceflow.pebbleWebhook.token"
    private static let enabledDefaultsKey = "voiceflow.pebbleWebhook.enabled"
    private static let maxBodyBytes = 25 * 1024 * 1024 // 25 MB
    private static let timestampToleranceSeconds: TimeInterval = 300

    private let queue = DispatchQueue(label: "com.voiceflow.pebble-webhook", qos: .userInitiated)
    private var listener: NWListener?
    private let onPayload: (PebbleWebhookPayload) -> Void

    let port: UInt16
    let authToken: String

    init(onPayload: @escaping (PebbleWebhookPayload) -> Void) {
        self.onPayload = onPayload

        if let envPort = ProcessInfo.processInfo.environment["VOICEFLOW_PEBBLE_WEBHOOK_PORT"],
           let parsed = UInt16(envPort), parsed > 0 {
            self.port = parsed
        } else {
            let savedPort = UserDefaults.standard.integer(forKey: Self.portDefaultsKey)
            self.port = (savedPort > 0 && savedPort <= Int(UInt16.max)) ? UInt16(savedPort) : Self.defaultPort
        }

        if let envToken = ProcessInfo.processInfo.environment["VOICEFLOW_PEBBLE_WEBHOOK_TOKEN"],
           !envToken.isEmpty {
            self.authToken = envToken
        } else if let saved = UserDefaults.standard.string(forKey: Self.tokenDefaultsKey), !saved.isEmpty {
            self.authToken = saved
        } else {
            let generated = Self.generateToken()
            UserDefaults.standard.set(generated, forKey: Self.tokenDefaultsKey)
            self.authToken = generated
        }
    }

    static var isEnabled: Bool {
        if UserDefaults.standard.object(forKey: enabledDefaultsKey) == nil {
            return true
        }
        return UserDefaults.standard.bool(forKey: enabledDefaultsKey)
    }

    func start() {
        guard Self.isEnabled else {
            NSLog("[PebbleWebhook] Disabled via UserDefaults")
            return
        }
        guard listener == nil else { return }

        guard let nwPort = NWEndpoint.Port(rawValue: port) else {
            NSLog("[PebbleWebhook] Invalid port %d", port)
            return
        }

        let params = NWParameters.tcp
        params.requiredLocalEndpoint = NWEndpoint.hostPort(host: .ipv4(.loopback), port: nwPort)

        do {
            let listener = try NWListener(using: params)
            listener.stateUpdateHandler = { [port] state in
                switch state {
                case .ready:
                    NSLog("[PebbleWebhook] Listening on http://127.0.0.1:%d/pebble", port)
                case .failed(let error):
                    NSLog("[PebbleWebhook] Listener failed: %@", error.localizedDescription)
                default:
                    break
                }
            }
            listener.newConnectionHandler = { [weak self] connection in
                self?.handleConnection(connection)
            }
            listener.start(queue: queue)
            self.listener = listener
        } catch {
            NSLog("[PebbleWebhook] Failed to start listener on port %d: %@", port, error.localizedDescription)
        }
    }

    func stop() {
        listener?.cancel()
        listener = nil
        NSLog("[PebbleWebhook] Stopped")
    }

    private static func generateToken() -> String {
        var bytes = [UInt8](repeating: 0, count: 24)
        _ = SecRandomCopyBytes(kSecRandomDefault, bytes.count, &bytes)
        return bytes.map { String(format: "%02x", $0) }.joined()
    }

    // MARK: - Connection handling

    private func handleConnection(_ connection: NWConnection) {
        connection.start(queue: queue)
        let buffer = ConnectionBuffer()
        receiveNextChunk(on: connection, buffer: buffer)
    }

    private final class ConnectionBuffer {
        var data = Data()
        var headerEndIndex: Int?
        var contentLength: Int?
        var isChunked = false
        var sentContinue = false
    }

    private func receiveNextChunk(on connection: NWConnection, buffer: ConnectionBuffer) {
        connection.receive(minimumIncompleteLength: 1, maximumLength: 65536) { [weak self] chunk, _, isComplete, error in
            guard let self else {
                connection.cancel()
                return
            }

            if let chunk, !chunk.isEmpty {
                buffer.data.append(chunk)
            }

            if buffer.data.count > Self.maxBodyBytes {
                self.sendResponse(connection, status: "413 Payload Too Large", body: #"{"error":"payload_too_large"}"#)
                return
            }

            if buffer.headerEndIndex == nil,
               let range = buffer.data.range(of: Data("\r\n\r\n".utf8)) {
                buffer.headerEndIndex = range.upperBound
                let headerData = buffer.data.subdata(in: 0..<range.lowerBound)
                if let headerStr = String(data: headerData, encoding: .utf8) {
                    let headers = Self.parseHeaders(headerStr)
                    if let cl = headers["content-length"], let len = Int(cl) {
                        buffer.contentLength = len
                    }
                    if let te = headers["transfer-encoding"], te.lowercased().contains("chunked") {
                        buffer.isChunked = true
                    }
                    if let expect = headers["expect"], expect.lowercased().contains("100-continue"), !buffer.sentContinue {
                        buffer.sentContinue = true
                        let cont = Data("HTTP/1.1 100 Continue\r\n\r\n".utf8)
                        connection.send(content: cont, completion: .contentProcessed { _ in })
                    }
                }
            }

            if let headerEnd = buffer.headerEndIndex {
                let bodyLength = buffer.data.count - headerEnd
                let bodyReady: Bool
                if let cl = buffer.contentLength {
                    bodyReady = bodyLength >= cl
                } else if buffer.isChunked {
                    bodyReady = buffer.data[headerEnd...].range(of: Data("0\r\n\r\n".utf8)) != nil
                } else {
                    bodyReady = true
                }

                if bodyReady {
                    self.processHTTPRequest(buffer.data, on: connection)
                    return
                }
            }

            if isComplete || error != nil {
                if buffer.headerEndIndex != nil {
                    self.processHTTPRequest(buffer.data, on: connection)
                } else {
                    connection.cancel()
                }
                return
            }

            self.receiveNextChunk(on: connection, buffer: buffer)
        }
    }

    private func processHTTPRequest(_ rawData: Data, on connection: NWConnection) {
        guard let separatorRange = rawData.range(of: Data("\r\n\r\n".utf8)),
              let headerSection = String(data: rawData.subdata(in: 0..<separatorRange.lowerBound), encoding: .utf8) else {
            sendResponse(connection, status: "400 Bad Request", body: #"{"error":"malformed_http"}"#)
            return
        }

        let lines = headerSection.components(separatedBy: "\r\n")
        guard let requestLine = lines.first else {
            sendResponse(connection, status: "400 Bad Request", body: #"{"error":"missing_request_line"}"#)
            return
        }

        let requestParts = requestLine.split(separator: " ", maxSplits: 2)
        guard requestParts.count >= 2 else {
            sendResponse(connection, status: "400 Bad Request", body: #"{"error":"invalid_request_line"}"#)
            return
        }

        let method = String(requestParts[0]).uppercased()
        let rawTarget = String(requestParts[1])
        let components = URLComponents(string: "http://localhost" + rawTarget)
        let path = components?.path ?? rawTarget
        let queryToken = components?.queryItems?.first(where: { $0.name == "token" })?.value
        let headers = Self.parseHeaders(headerSection)

        // Health endpoint
        if method == "GET" && (path == "/health" || path == "/") {
            sendResponse(connection, status: "200 OK", body: #"{"status":"ok","service":"voiceflow-pebble-webhook"}"#)
            return
        }

        guard method == "POST" && (path == "/pebble" || path == "/webhook" || path == "/") else {
            sendResponse(connection, status: "404 Not Found", body: #"{"error":"not_found"}"#)
            return
        }

        var bodyData = rawData.subdata(in: separatorRange.upperBound..<rawData.count)
        if let te = headers["transfer-encoding"], te.lowercased().contains("chunked") {
            bodyData = Self.decodeChunked(bodyData)
        } else if let cl = headers["content-length"], let len = Int(cl), bodyData.count > len {
            bodyData = bodyData.prefix(len)
        }

        // Authenticate via Pebble HMAC-SHA256 signature, Authorization: Bearer <token>, or ?token=<token>
        guard isAuthorized(headers: headers, queryToken: queryToken, body: bodyData) else {
            NSLog("[PebbleWebhook] Unauthorized request to %@", path)
            sendResponse(connection, status: "401 Unauthorized", body: #"{"error":"unauthorized"}"#)
            return
        }

        let contentType = headers["content-type"] ?? ""
        let payload: PebbleWebhookPayload

        if contentType.lowercased().contains("multipart/form-data"),
           let boundary = Self.extractBoundary(from: contentType) {
            payload = Self.parseMultipart(body: bodyData, boundary: boundary)
        } else if contentType.lowercased().hasPrefix("audio/") {
            payload = PebbleWebhookPayload(
                audioData: bodyData,
                audioFilename: nil,
                audioContentType: contentType,
                transcription: nil,
                recordedAt: nil,
                client: "raw-audio",
                isTest: false
            )
        } else if contentType.lowercased().contains("application/json"),
                  let json = try? JSONSerialization.jsonObject(with: bodyData) as? [String: Any] {
            let text = (json["transcription"] as? String) ?? (json["text"] as? String)
            let isTest = (json["test"] as? Bool) ?? ((json["test"] as? String)?.lowercased() == "true")
            payload = PebbleWebhookPayload(
                audioData: nil,
                audioFilename: nil,
                audioContentType: nil,
                transcription: text,
                recordedAt: json["recordedAt"].map { "\($0)" },
                client: json["client"] as? String,
                isTest: isTest
            )
        } else {
            NSLog("[PebbleWebhook] Unsupported Content-Type: %@", contentType)
            sendResponse(connection, status: "415 Unsupported Media Type", body: #"{"error":"unsupported_content_type"}"#)
            return
        }

        if payload.isTest || headers["x-index-test"]?.lowercased() == "true" || headers["x-index-trigger"]?.lowercased() == "test-event" {
            NSLog("[PebbleWebhook] Test event received (client=%@)", payload.client ?? "unknown")
            sendResponse(connection, status: "200 OK", body: #"{"status":"test_ok"}"#)
            return
        }

        guard (payload.audioData != nil && !(payload.audioData?.isEmpty ?? true)) ||
              (payload.transcription != nil && !(payload.transcription?.isEmpty ?? true)) else {
            NSLog("[PebbleWebhook] Empty payload (no audio or transcription)")
            sendResponse(connection, status: "400 Bad Request", body: #"{"error":"empty_payload"}"#)
            return
        }

        NSLog("[PebbleWebhook] Accepted payload: audio=%d bytes (%@), transcription=%d chars, client=%@",
              payload.audioData?.count ?? 0,
              payload.audioContentType ?? "none",
              payload.transcription?.count ?? 0,
              payload.client ?? "unknown")

        // Acknowledge immediately so the Pebble mobile app doesn't time out while STT+LLM run.
        sendResponse(connection, status: "200 OK", body: #"{"status":"accepted"}"#)
        onPayload(payload)
    }

    private func isAuthorized(headers: [String: String], queryToken: String?, body: Data) -> Bool {
        // 1. Pebble Index 01 native HMAC-SHA256 signing secret
        if let signature = headers["x-index-signature"]?.lowercased(),
           let timestamp = headers["x-index-timestamp"],
           let deliveryId = headers["x-index-delivery"],
           let trigger = headers["x-index-trigger"],
           let tsValue = TimeInterval(timestamp),
           abs(Date().timeIntervalSince1970 - tsValue) <= Self.timestampToleranceSeconds {
            let version = headers["x-index-webhook-version"] ?? "1"
            let isTestFlag = headers["x-index-test"]?.lowercased() == "true" ? "1" : "0"
            let prefix = "v\(version)\n\(timestamp)\n\(deliveryId)\n\(trigger)\n\(isTestFlag)\n"
            var signedData = Data(prefix.utf8)
            signedData.append(body)
            let key = SymmetricKey(data: Data(authToken.trimmingCharacters(in: .whitespacesAndNewlines).utf8))
            let mac = HMAC<SHA256>.authenticationCode(for: signedData, using: key)
            let expected = mac.map { String(format: "%02x", $0) }.joined()
            if Self.constantTimeEqual(signature, expected) {
                return true
            }
        }

        // 2. Authorization: Bearer <token>
        if let auth = headers["authorization"] {
            let prefix = "bearer "
            if auth.lowercased().hasPrefix(prefix) {
                let candidate = String(auth.dropFirst(prefix.count)).trimmingCharacters(in: .whitespaces)
                if Self.constantTimeEqual(candidate, authToken) {
                    return true
                }
            }
        }

        // 3. ?token=<token> query parameter
        if let qt = queryToken, Self.constantTimeEqual(qt, authToken) {
            return true
        }

        return false
    }

    private static func constantTimeEqual(_ a: String, _ b: String) -> Bool {
        let aBytes = Array(a.utf8)
        let bBytes = Array(b.utf8)
        guard aBytes.count == bBytes.count else { return false }
        var diff: UInt8 = 0
        for i in 0..<aBytes.count {
            diff |= aBytes[i] ^ bBytes[i]
        }
        return diff == 0
    }

    private func sendResponse(_ connection: NWConnection, status: String, body: String) {
        let bodyData = Data(body.utf8)
        let response = "HTTP/1.1 \(status)\r\nContent-Type: application/json\r\nContent-Length: \(bodyData.count)\r\nConnection: close\r\n\r\n"
        var full = Data(response.utf8)
        full.append(bodyData)
        connection.send(content: full, completion: .contentProcessed { _ in
            connection.cancel()
        })
    }

    // MARK: - HTTP & Multipart Parsing

    private static func parseHeaders(_ headerSection: String) -> [String: String] {
        var result: [String: String] = [:]
        let lines = headerSection.components(separatedBy: "\r\n")
        for line in lines.dropFirst() {
            guard let colon = line.firstIndex(of: ":") else { continue }
            let key = line[..<colon].trimmingCharacters(in: .whitespaces).lowercased()
            let value = line[line.index(after: colon)...].trimmingCharacters(in: .whitespaces)
            result[key] = value
        }
        return result
    }

    private static func extractBoundary(from contentType: String) -> String? {
        for part in contentType.split(separator: ";") {
            let trimmed = part.trimmingCharacters(in: .whitespaces)
            if trimmed.lowercased().hasPrefix("boundary=") {
                var val = String(trimmed.dropFirst("boundary=".count))
                if val.hasPrefix("\"") && val.hasSuffix("\"") && val.count >= 2 {
                    val = String(val.dropFirst().dropLast())
                }
                return val
            }
        }
        return nil
    }

    private static func parseMultipart(body: Data, boundary: String) -> PebbleWebhookPayload {
        let delimiter = Data("--\(boundary)".utf8)
        let headerSep = Data("\r\n\r\n".utf8)

        var audioData: Data?
        var audioFilename: String?
        var audioContentType: String?
        var transcription: String?
        var recordedAt: String?
        var client: String?
        var isTest = false

        var searchStart = body.startIndex
        while let startRange = body.range(of: delimiter, in: searchStart..<body.endIndex) {
            let afterDelimiter = startRange.upperBound
            // Check for closing "--"
            if afterDelimiter + 2 <= body.endIndex,
               body[afterDelimiter] == UInt8(ascii: "-"),
               body[afterDelimiter + 1] == UInt8(ascii: "-") {
                break
            }

            // Skip optional \r\n right after boundary
            var partStart = afterDelimiter
            if partStart + 2 <= body.endIndex,
               body[partStart] == 13, body[partStart + 1] == 10 {
                partStart += 2
            }

            guard let nextBoundary = body.range(of: delimiter, in: partStart..<body.endIndex) else {
                break
            }

            // Trim trailing \r\n before the next boundary
            var partEnd = nextBoundary.lowerBound
            if partEnd >= partStart + 2,
               body[partEnd - 2] == 13, body[partEnd - 1] == 10 {
                partEnd -= 2
            }

            if let sep = body.range(of: headerSep, in: partStart..<partEnd),
               let partHeadersStr = String(data: body.subdata(in: partStart..<sep.lowerBound), encoding: .utf8) {
                let partHeaders = parseHeaders("PART\r\n" + partHeadersStr)
                let partBody = body.subdata(in: sep.upperBound..<partEnd)

                if let disposition = partHeaders["content-disposition"] {
                    let fieldName = extractDispositionParam("name", from: disposition)?.lowercased()
                    let filename = extractDispositionParam("filename", from: disposition)

                    switch fieldName {
                    case "audio", "file", "recording":
                        audioData = partBody
                        audioFilename = filename
                        audioContentType = partHeaders["content-type"]
                    case "transcription", "transcript", "text":
                        transcription = String(data: partBody, encoding: .utf8)?.trimmingCharacters(in: .whitespacesAndNewlines)
                    case "recordedat", "recorded_at":
                        recordedAt = String(data: partBody, encoding: .utf8)?.trimmingCharacters(in: .whitespacesAndNewlines)
                    case "client":
                        client = String(data: partBody, encoding: .utf8)?.trimmingCharacters(in: .whitespacesAndNewlines)
                    case "test":
                        let val = String(data: partBody, encoding: .utf8)?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
                        isTest = (val == "true" || val == "1" || val == "yes")
                    default:
                        break
                    }
                }
            }

            searchStart = nextBoundary.lowerBound
        }

        return PebbleWebhookPayload(
            audioData: audioData,
            audioFilename: audioFilename,
            audioContentType: audioContentType,
            transcription: transcription,
            recordedAt: recordedAt,
            client: client,
            isTest: isTest
        )
    }

    private static func extractDispositionParam(_ param: String, from disposition: String) -> String? {
        let prefix = "\(param)="
        for segment in disposition.split(separator: ";") {
            let trimmed = segment.trimmingCharacters(in: .whitespaces)
            if trimmed.lowercased().hasPrefix(prefix) {
                var val = String(trimmed.dropFirst(prefix.count))
                if val.hasPrefix("\"") && val.hasSuffix("\"") && val.count >= 2 {
                    val = String(val.dropFirst().dropLast())
                }
                return val
            }
        }
        return nil
    }

    private static func decodeChunked(_ data: Data) -> Data {
        var result = Data()
        var idx = data.startIndex
        let crlf = Data("\r\n".utf8)
        while idx < data.endIndex {
            guard let lineEnd = data.range(of: crlf, in: idx..<data.endIndex),
                  let sizeStr = String(data: data.subdata(in: idx..<lineEnd.lowerBound), encoding: .utf8)?
                    .split(separator: ";").first
                    .map({ String($0).trimmingCharacters(in: .whitespaces) }),
                  let chunkSize = Int(sizeStr, radix: 16) else {
                break
            }
            if chunkSize == 0 { break }
            let chunkStart = lineEnd.upperBound
            let chunkEnd = min(chunkStart + chunkSize, data.endIndex)
            result.append(data.subdata(in: chunkStart..<chunkEnd))
            idx = min(chunkEnd + 2, data.endIndex)
        }
        return result
    }
}
