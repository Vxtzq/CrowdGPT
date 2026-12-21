import Combine
import Foundation
import UIKit

/// One event from the Rust client, as `crowdgpt_core.h` describes it.
struct CoreEvent: Decodable {
    let type: String
    let status: String?
    let paused: Bool?
    let done: Int64?
    let total: Int64?
    let step: Int?
    let steps: Int?
    let loss: Double?
    let tokensPerSec: Double?
    let minutesLeft: Double?
    let round: Int?
    let counted: Bool?
    let level: String?
    let message: String?
}

struct LogLine: Identifiable {
    let id = UUID()
    let time: Date
    let level: String
    let message: String
}

/// Receives the Rust client's events on its threads and hands them to the main thread.
final class EventSink {
    weak var worker: Worker?

    init(worker: Worker) {
        self.worker = worker
    }

    func handle(_ json: UnsafePointer<CChar>) {
        let data = Data(bytes: json, count: strlen(json))
        // Events come from several of the run's threads at once: one decoder each.
        guard let event = try? JSONDecoder().decode(CoreEvent.self, from: data) else { return }
        // The sink may be gone by then (the run ended); the worker is what matters.
        DispatchQueue.main.async { [weak worker] in
            worker?.apply(event)
        }
    }
}

/// The C callback: `context` is the run's `EventSink`.
private let coreCallback: cg_callback = { context, json in
    guard let context, let json else { return }
    Unmanaged<EventSink>.fromOpaque(context).takeUnretainedValue().handle(json)
}

/// The CrowdGPT client running on this iPad: starts and stops `cg_run`, and keeps what
/// the screen shows.
final class Worker: ObservableObject {
    enum Phase: String {
        case stopped = "Stopped"
        case running = "Running"
        case stopping = "Stopping"
    }

    @Published private(set) var phase: Phase = .stopped
    @Published private(set) var status = "idle"
    @Published private(set) var paused = false
    @Published private(set) var step = 0
    @Published private(set) var steps = 0
    @Published private(set) var loss: Double?
    @Published private(set) var tokensPerSec: Double?
    @Published private(set) var minutesLeft: Double?
    @Published private(set) var round = 0
    @Published private(set) var downloadDone: Int64 = 0
    @Published private(set) var downloadTotal: Int64 = 0
    @Published private(set) var sessionCounted = 0
    @Published private(set) var sessionNotCounted = 0
    @Published private(set) var lastExit: Int32?
    @Published private(set) var log: [LogLine] = []

    /// Uploads the coordinator counted, over every run on this iPad.
    @Published private(set) var totalCounted = UserDefaults.standard.integer(forKey: "totalCounted")

    /// Paused because the app left the screen, not by the user.
    private var pausedForBackground = false
    private var backgroundTask: UIBackgroundTaskIdentifier = .invalid

    private static let maxLogLines = 300

    // MARK: Running

    /// Starts training with a session token, or anonymously when `token` is nil; without
    /// the engram table when `engram` is false (`--no-engram`).
    func start(server: String, token: String?, vramGB: Double?, engram: Bool) {
        guard phase == .stopped else { return }
        var arguments = ["--server", server, "--device", "metal", "--no-tui"]
        if let token {
            arguments += ["--token", token]
        } else {
            arguments.append("--anon")
        }
        if let vramGB {
            arguments += ["--vram-gb", String(format: "%.2f", vramGB)]
        }
        if !engram {
            arguments.append("--no-engram")
        }
        phase = .running
        status = "idle"
        paused = false
        pausedForBackground = false
        lastExit = nil
        sessionCounted = 0
        sessionNotCounted = 0
        UIApplication.shared.isIdleTimerDisabled = true
        append(level: "INFO", "Starting the CrowdGPT client")

        let sink = EventSink(worker: self)
        let thread = Thread {
            let code = Worker.runCore(arguments, sink: sink)
            DispatchQueue.main.async { [weak self] in
                self?.finished(code)
            }
        }
        // Burn builds deep call stacks; a secondary thread's default 512 KB is not enough.
        thread.stackSize = 64 << 20
        thread.qualityOfService = .userInitiated
        thread.name = "crowdgpt-core"
        thread.start()
    }

    /// Calls `cg_run` with `arguments`; blocks until the run ends.
    private static func runCore(_ arguments: [String], sink: EventSink) -> Int32 {
        let owned: [UnsafeMutablePointer<CChar>?] = arguments.map { strdup($0) }
        defer { owned.forEach { free($0) } }
        let argv: [UnsafePointer<CChar>?] = owned.map { $0.map { UnsafePointer($0) } }
        let context = Unmanaged.passRetained(sink).toOpaque()
        defer { Unmanaged<EventSink>.fromOpaque(context).release() }
        return argv.withUnsafeBufferPointer { buffer in
            cg_run(buffer.baseAddress, buffer.count, coreCallback, context)
        }
    }

    /// Ends the run: training stops at the next safe step, an upload gets 15 s more.
    func stop() {
        guard phase == .running else { return }
        phase = .stopping
        append(level: "INFO", "Stopping at the next safe step")
        cg_stop()
    }

    func setPaused(_ paused: Bool) {
        guard phase == .running else { return }
        pausedForBackground = false
        cg_set_paused(paused)
    }

    private func finished(_ code: Int32) {
        phase = .stopped
        status = "idle"
        lastExit = code
        UIApplication.shared.isIdleTimerDisabled = false
        append(level: code == 0 ? "INFO" : "ERROR", "Client ended: \(Worker.describe(exit: code))")
        endBackgroundTask()
    }

    static func describe(exit code: Int32) -> String {
        switch code {
        case 0: return "done"
        case 1: return "failed (see the log)"
        case 2: return "no session: sign in or train anonymously"
        case 3: return "the GPU could not be opened"
        case 6: return "a task this client can't train"
        case 7: return "the coordinator refused this client"
        case 64: return "bad options"
        case 101: return "the client crashed (see the log)"
        default: return "exit code \(code)"
        }
    }

    // MARK: Events

    fileprivate func apply(_ event: CoreEvent) {
        switch event.type {
        case "status":
            status = event.status ?? status
            if status != "downloading" {
                downloadDone = 0
                downloadTotal = 0
            }
        case "paused":
            paused = event.paused ?? paused
        case "progress":
            downloadDone = event.done ?? 0
            downloadTotal = event.total ?? 0
        case "step":
            step = event.step ?? step
            steps = event.steps ?? steps
            loss = event.loss
            tokensPerSec = event.tokensPerSec
            minutesLeft = event.minutesLeft
            round = event.round ?? round
        case "submitted":
            if event.counted == true {
                sessionCounted += 1
                totalCounted += 1
                UserDefaults.standard.set(totalCounted, forKey: "totalCounted")
            } else {
                sessionNotCounted += 1
            }
        case "log":
            append(level: event.level ?? "INFO", event.message ?? "")
        default:
            break
        }
    }

    private func append(level: String, _ message: String) {
        log.append(LogLine(time: Date(), level: level, message: message))
        if log.count > Worker.maxLogLines {
            log.removeFirst(log.count - Worker.maxLogLines)
        }
    }

    // MARK: Leaving the screen

    /// iPadOS doesn't let a background app use the GPU, so training pauses when the app
    /// leaves the screen; an upload under way gets the background time iPadOS allows.
    func enteredBackground() {
        guard phase == .running else { return }
        if !paused {
            pausedForBackground = true
            cg_set_paused(true)
        }
        backgroundTask = UIApplication.shared.beginBackgroundTask(withName: "CrowdGPT upload") { [weak self] in
            self?.endBackgroundTask()
        }
    }

    func becameActive() {
        endBackgroundTask()
        if phase == .running && pausedForBackground {
            pausedForBackground = false
            cg_set_paused(false)
        }
    }

    private func endBackgroundTask() {
        if backgroundTask != .invalid {
            UIApplication.shared.endBackgroundTask(backgroundTask)
            backgroundTask = .invalid
        }
    }
}

/// Signs in on a background thread; the token or why there is none.
func signIn(server: String, user: String, password: String) async -> Result<String, Error> {
    struct LoginError: LocalizedError {
        let errorDescription: String?
    }
    return await withCheckedContinuation { continuation in
        DispatchQueue.global(qos: .userInitiated).async {
            var token: UnsafeMutablePointer<CChar>?
            var error: UnsafeMutablePointer<CChar>?
            let ok = cg_login(server, user, password, &token, &error)
            defer {
                cg_string_free(token)
                cg_string_free(error)
            }
            if ok, let token {
                continuation.resume(returning: .success(String(cString: token)))
            } else {
                let reason = error.map { String(cString: $0) } ?? "login failed"
                continuation.resume(returning: .failure(LoginError(errorDescription: reason)))
            }
        }
    }
}

/// The coordinator the client uses when none is set.
let defaultServer: String = {
    guard let text = cg_default_server() else { return "https://server.crowdgpt.net" }
    defer { cg_string_free(text) }
    return String(cString: text)
}()

/// What iPadOS still lets this app allocate, in GB: the most training can use.
func availableMemoryGB() -> Double {
    Double(os_proc_available_memory()) / 1_073_741_824
}
