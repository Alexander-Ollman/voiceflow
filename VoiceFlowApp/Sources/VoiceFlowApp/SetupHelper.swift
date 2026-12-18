import Foundation

/// Tracks download bytes-per-second over a recent time window so we can
/// estimate time-remaining without showing a wildly-jittery number. We
/// keep the most-recent samples in a small ring and compute the slope
/// between the oldest and newest sample in the window.
private final class DownloadRateTracker {
    private struct Sample {
        let time: Date
        let bytes: Int64
    }
    private var samples: [Sample] = []
    private let windowSeconds: TimeInterval = 5.0

    func reset() {
        samples.removeAll()
    }

    func record(totalBytesDone: Int64) {
        let now = Date()
        samples.append(Sample(time: now, bytes: totalBytesDone))
        while let first = samples.first, now.timeIntervalSince(first.time) > windowSeconds {
            samples.removeFirst()
        }
    }

    /// Recent throughput in bytes/sec, or nil if we don't have enough data yet.
    var bytesPerSecond: Double? {
        guard samples.count >= 2,
              let first = samples.first,
              let last = samples.last else { return nil }
        let dt = last.time.timeIntervalSince(first.time)
        guard dt >= 0.5 else { return nil }   // need at least half a second
        let db = Double(last.bytes - first.bytes)
        guard db > 0 else { return nil }
        return db / dt
    }
}

/// Downloads the selected speech model through the bundled helper and Bonsai
/// through URLSession. Onboarding and Models settings share this setup flow.
/// SetupHelper is intentionally not @MainActor: SwiftUI views' implicit init runs
/// off the main actor in Swift 6, and an `@StateObject` that constructs a MainActor
/// type from there triggers actor-isolation runtime warnings (which on macOS can
/// manifest as a blank view). Mutations of @Published vars are dispatched to main
/// explicitly inside the methods that need it.
final class SetupHelper: ObservableObject {

    enum Phase: Equatable {
        case idle
        case downloadingBonsai(bytesDone: Int64, bytesTotal: Int64)
        /// The speech helper doesn't expose download progress directly — we poll the HF
        /// cache directory on disk and report observed size vs. an estimate.
        case loadingSpeech(bytesDone: Int64, bytesTotal: Int64)
        case complete
        case failed(String)
    }

    @Published var phase: Phase = .idle {
        didSet {
            // Reset rate samples when entering a fresh download flow (idle/failed
            // /complete → downloading). Don't reset on Bonsai→speech transition:
            // both downloads are HF-bound so the recent rate carries over and
            // the ETA stays smooth across the handoff.
            let wasInDownload: Bool = {
                switch oldValue {
                case .downloadingBonsai, .loadingSpeech: return true
                default: return false
                }
            }()
            let nowInDownload: Bool = {
                switch phase {
                case .downloadingBonsai, .loadingSpeech: return true
                default: return false
                }
            }()
            if nowInDownload && !wasInDownload {
                rateTracker.reset()
            }
            // Sample for ETA. Use *global* bytes-done (sum across both models)
            // so the rate corresponds to overall install progress, not just
            // the current phase.
            switch phase {
            case .downloadingBonsai(let done, _):
                rateTracker.record(totalBytesDone: done)
            case .loadingSpeech(let done, _):
                rateTracker.record(totalBytesDone: Self.bonsaiApproxBytes + done)
            default:
                break
            }
        }
    }

    // Public switches — true once the corresponding artifact is on disk/loaded.
    @Published var bonsaiInstalled: Bool = false
    @Published var speechInstalled: Bool = false

    private var bonsaiDownloadTask: URLSessionDownloadTask?
    private let rateTracker = DownloadRateTracker()

    init() {
        refreshInstallState()
    }

    // MARK: - Paths

    static let bonsaiFilename = "Bonsai-8B-Q1_0.gguf"
    static let bonsaiURL = URL(string: "https://huggingface.co/prism-ml/Bonsai-8B-gguf/resolve/main/Bonsai-8B-Q1_0.gguf")!
    /// Approximate size used purely for the UI rundown.
    static let bonsaiApproxBytes: Int64 = 1_152_000_000  // ~1.1 GB
    let speechModel = DictationSpeechModel.selected
    var totalApproxBytes: Int64 { Self.bonsaiApproxBytes + speechModel.approximateBytes }

    static var modelsDirectory: URL {
        let appSupport = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first!
        let dir = appSupport.appendingPathComponent("com.era-laboratories.voiceflow/models")
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    static var bonsaiPath: URL {
        modelsDirectory.appendingPathComponent(bonsaiFilename)
    }

    // MARK: - State refresh

    func refreshInstallState() {
        bonsaiInstalled = FileManager.default.fileExists(atPath: Self.bonsaiPath.path)
        speechInstalled = speechModel.weightsCached
    }

    var isFullyInstalled: Bool {
        bonsaiInstalled && speechInstalled
    }

    // MARK: - Setup driver

    /// Run the complete install: Bonsai GGUF download, then speech model load.
    /// Idempotent — skips steps that already have artifacts present.
    @MainActor
    func runSetup() async {
        phase = .idle
        // Without this, App Nap throttles the multi-GB download whenever the
        // wizard is behind another app: measured 251 KB/s in the background vs
        // 1,870 KB/s frontmost on the same connection.
        let activity = ProcessInfo.processInfo.beginActivity(
            options: [.userInitiated, .idleSystemSleepDisabled],
            reason: "Downloading VoiceFlow models")
        defer { ProcessInfo.processInfo.endActivity(activity) }
        do {
            if !bonsaiInstalled {
                try await downloadBonsai()
            }
            try await loadSpeechModel()
            refreshInstallState()
            phase = .complete
        } catch {
            phase = .failed(error.localizedDescription)
        }
    }

    // MARK: - Bonsai download

    private func downloadBonsai() async throws {
        phase = .downloadingBonsai(bytesDone: 0, bytesTotal: Self.bonsaiApproxBytes)

        let dest = Self.bonsaiPath
        let tmp = dest.appendingPathExtension("part")

        // Resume support: if a .part file exists, treat its size as already-downloaded.
        // Simpler approach for now: always re-download from scratch.
        try? FileManager.default.removeItem(at: tmp)

        try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
            // IMPORTANT: do NOT pass a completion handler to downloadTask(with:).
            // Apple docs: "If you create a download task with a completion handler,
            // neither the URLSessionTaskDelegate nor URLSessionDownloadTaskDelegate
            // methods of your session delegate are called for that task." That bug
            // froze the progress bar at 0/1099 MB in v2.0.4 and earlier — the
            // download was actually running but didWriteData was silently muted.
            // Delegate-only: progress fires, file move happens in didFinishDownloadingTo,
            // failures surface via didCompleteWithError.
            let delegate = DownloadProgressDelegate(
                destination: dest,
                onProgress: { [weak self] done, total in
                    Task { @MainActor in
                        self?.phase = .downloadingBonsai(
                            bytesDone: done,
                            bytesTotal: max(total, Self.bonsaiApproxBytes)
                        )
                    }
                },
                onComplete: { result in
                    continuation.resume(with: result)
                }
            )

            let session = URLSession(configuration: .default, delegate: delegate, delegateQueue: nil)
            var req = URLRequest(url: Self.bonsaiURL)
            req.timeoutInterval = 60
            let task = session.downloadTask(with: req)
            self.bonsaiDownloadTask = task
            task.resume()
        }

        bonsaiInstalled = true
    }

    // MARK: - Speech model load

    @MainActor
    private func loadSpeechModel() async throws {
        phase = .loadingSpeech(bytesDone: 0, bytesTotal: speechModel.approximateBytes)
        let engine = ParakeetASREngine.shared
        let speechModel = engine.backend

        // Poll the HF cache directory while the speech helper downloads weights.
        // Cancellation: we set this token to true when load completes.
        let pollDone = ParakeetPollFlag()
        Task.detached { [weak self] in
            while !pollDone.done {
                let bytes = SetupHelper.directorySize(speechModel.cachePath)
                await MainActor.run { [weak self] in
                    guard let self = self else { return }
                    if case .loadingSpeech = self.phase {
                        self.phase = .loadingSpeech(
                            bytesDone: bytes,
                            bytesTotal: max(bytes, speechModel.approximateBytes)
                        )
                    }
                }
                try? await Task.sleep(nanoseconds: 500_000_000)
            }
        }

        await engine.loadModel()
        pollDone.done = true

        switch engine.state {
        case .ready:
            speechInstalled = true
        case .error(let message):
            throw ParakeetASRError.socketError(message)
        default:
            throw CancellationError()
        }
    }

    /// Compute total bytes under a directory — fast walk via FileManager enumerator.
    private static func directorySize(_ url: URL) -> Int64 {
        guard FileManager.default.fileExists(atPath: url.path) else { return 0 }
        let enumerator = FileManager.default.enumerator(
            at: url, includingPropertiesForKeys: [.fileSizeKey]
        )
        var total: Int64 = 0
        while let f = enumerator?.nextObject() as? URL {
            if let v = try? f.resourceValues(forKeys: [.fileSizeKey]),
               let s = v.fileSize {
                total += Int64(s)
            }
        }
        return total
    }

    // MARK: - Progress helpers for UI

    var progressFraction: Double? {
        switch phase {
        case .downloadingBonsai(let done, let total):
            guard total > 0 else { return nil }
            return Double(done) / Double(total) * 0.5  // Bonsai is the first half
        case .loadingSpeech(let done, let total):
            guard total > 0 else { return 0.5 }
            return 0.5 + Double(done) / Double(total) * 0.5
        case .complete:
            return 1.0
        default:
            return nil
        }
    }

    var phaseLabel: String {
        switch phase {
        case .idle:
            return ""
        case .downloadingBonsai(let done, _):
            return downloadLabel(globalDone: done)
        case .loadingSpeech(let done, _):
            // The speech model’s HF cache directory is empty at the moment of the
            // call until the daemon actually starts pulling bytes (~1s).
            // During that window show a preparing label so the user doesn't
            // see "0%" hang.
            if done < 1_048_576 {
                return "Preparing…"
            }
            return downloadLabel(globalDone: Self.bonsaiApproxBytes + done)
        case .complete:
            return "Setup complete. Models installed."
        case .failed(let msg):
            return "Setup failed: \(msg)"
        }
    }

    /// Compose the user-facing "Downloading… X% · ~Y min remaining" string from
    /// total bytes-done across both models. ETA is dropped if the rate sampler
    /// hasn't accumulated enough data yet (first ~1s of a download).
    private func downloadLabel(globalDone: Int64) -> String {
        let total = totalApproxBytes
        guard total > 0 else { return "Downloading…" }
        let clampedDone = min(globalDone, total)
        let pct = Int(Double(clampedDone) / Double(total) * 100)
        var label = "Downloading… \(pct)%"
        if let bps = rateTracker.bytesPerSecond, bps > 1024 {
            let remaining = max(0, total - clampedDone)
            let secondsLeft = Double(remaining) / bps
            label += " · \(Self.formatRemaining(secondsLeft)) remaining"
        }
        return label
    }

    private static func formatRemaining(_ seconds: Double) -> String {
        if seconds < 10 { return "~\(max(1, Int(seconds)))s" }
        if seconds < 60 { return "~\(Int(seconds))s" }
        if seconds < 3600 {
            let m = Int((seconds + 30) / 60)   // round to nearest minute
            return "~\(max(1, m)) min"
        }
        let h = Int(seconds / 3600)
        let m = Int((seconds - Double(h * 3600)) / 60)
        return "~\(h)h \(m)m"
    }
}

/// Simple flag wrapper so the detached polling Task can be told to stop.
final class ParakeetPollFlag: @unchecked Sendable {
    var done: Bool = false
}

enum SetupError: Error, LocalizedError {
    case downloadFailed(String)

    var errorDescription: String? {
        switch self {
        case .downloadFailed(let msg): return msg
        }
    }
}

/// URLSession delegate that surfaces byte-level download progress AND owns
/// the final move-to-destination step. Delegate-only — no completion handler
/// on the underlying downloadTask, otherwise didWriteData/didFinishDownloadingTo
/// stay silent (Apple's docs: passing a completion handler suppresses the
/// delegate's progress callbacks for that task).
final class DownloadProgressDelegate: NSObject, URLSessionDownloadDelegate, @unchecked Sendable {
    let destination: URL
    let onProgress: (Int64, Int64) -> Void
    let onComplete: (Result<Void, Error>) -> Void
    private var hasCompleted = false

    init(
        destination: URL,
        onProgress: @escaping (Int64, Int64) -> Void,
        onComplete: @escaping (Result<Void, Error>) -> Void
    ) {
        self.destination = destination
        self.onProgress = onProgress
        self.onComplete = onComplete
    }

    func urlSession(
        _ session: URLSession,
        downloadTask: URLSessionDownloadTask,
        didWriteData bytesWritten: Int64,
        totalBytesWritten: Int64,
        totalBytesExpectedToWrite: Int64
    ) {
        onProgress(totalBytesWritten, totalBytesExpectedToWrite)
    }

    func urlSession(
        _ session: URLSession,
        downloadTask: URLSessionDownloadTask,
        didFinishDownloadingTo location: URL
    ) {
        // location is a temp URL that gets deleted shortly after this method
        // returns, so the move has to be synchronous here.
        guard !hasCompleted else { return }
        do {
            try? FileManager.default.removeItem(at: destination)
            try FileManager.default.moveItem(at: location, to: destination)
            hasCompleted = true
            onComplete(.success(()))
        } catch {
            hasCompleted = true
            onComplete(.failure(error))
        }
    }

    func urlSession(
        _ session: URLSession,
        task: URLSessionTask,
        didCompleteWithError error: Error?
    ) {
        guard !hasCompleted else { return }
        if let error = error {
            hasCompleted = true
            onComplete(.failure(error))
        }
        // Success was already signaled from didFinishDownloadingTo.
    }
}
