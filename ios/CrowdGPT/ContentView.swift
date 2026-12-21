import Combine
import SwiftUI

/// The whole app: an account, a start button, and what the client is doing.
struct ContentView: View {
    @EnvironmentObject private var worker: Worker

    @AppStorage("server") private var server = defaultServer
    @AppStorage("anonymous") private var anonymous = false
    /// 0 means: let the client measure the memory it may use.
    @AppStorage("vramGB") private var vramGB = 0.0
    /// Whether to train the engram table (off: `--no-engram`).
    @AppStorage("engram") private var engram = true

    @State private var account = Keychain.load()
    @State private var signingIn = false
    @State private var thermal = ProcessInfo.processInfo.thermalState
    @State private var memoryGB = availableMemoryGB()

    private let thermalChanges = NotificationCenter.default.publisher(
        for: ProcessInfo.thermalStateDidChangeNotification)

    var body: some View {
        NavigationStack {
            Form {
                accountSection
                controlSection
                statusSection
                contributionSection
                deviceSection
                logSection
            }
            .navigationTitle("CrowdGPT")
            .sheet(isPresented: $signingIn) {
                SignInView(server: server) { user, token in
                    Keychain.save(token: token, user: user)
                    account = (user, token)
                    anonymous = false
                }
            }
            .onReceive(thermalChanges) { _ in
                thermal = ProcessInfo.processInfo.thermalState
            }
            .task {
                // The budget the client will measure when it starts.
                while !Task.isCancelled {
                    memoryGB = availableMemoryGB()
                    try? await Task.sleep(nanoseconds: 5_000_000_000)
                }
            }
        }
    }

    // MARK: Sections

    private var accountSection: some View {
        Section("Account") {
            if let account {
                LabeledContent("Signed in as", value: account.user)
                Button("Sign out", role: .destructive) {
                    Keychain.delete()
                    self.account = nil
                }
                .disabled(worker.phase != .stopped)
            } else {
                Button("Sign in") { signingIn = true }
                Toggle("Train without an account", isOn: $anonymous)
            }
            DisclosureGroup("Advanced") {
                TextField("Coordinator", text: $server)
                    .textInputAutocapitalization(.never)
                    .autocorrectionDisabled()
                    .keyboardType(.URL)
                Stepper(value: $vramGB, in: 0...32, step: 0.5) {
                    LabeledContent("Memory cap",
                                   value: vramGB == 0 ? "measured" : String(format: "%.1f GB", vramGB))
                }
            }
            .disabled(worker.phase != .stopped)
        }
    }

    private var canStart: Bool {
        account != nil || anonymous
    }

    private var controlSection: some View {
        Section {
            Toggle("Train the engram table", isOn: $engram)
                .disabled(worker.phase != .stopped)
            if !engram {
                Text("Off saves at least 1.4 GB of memory and skips its download. You'll only be paired with clients that also turned it off.")
                    .font(.footnote)
                    .foregroundStyle(.secondary)
            }
            switch worker.phase {
            case .stopped:
                Button {
                    worker.start(server: server,
                                 token: anonymous ? nil : account?.token,
                                 vramGB: vramGB > 0 ? vramGB : nil,
                                 engram: engram)
                } label: {
                    Label("Start contributing", systemImage: "play.fill")
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(.borderedProminent)
                .controlSize(.large)
                .disabled(!canStart)
                if !canStart {
                    Text("Sign in, or turn on training without an account.")
                        .font(.footnote)
                        .foregroundStyle(.secondary)
                }
            case .running, .stopping:
                HStack {
                    Button {
                        worker.setPaused(!worker.paused)
                    } label: {
                        Label(worker.paused ? "Resume" : "Pause",
                              systemImage: worker.paused ? "play.fill" : "pause.fill")
                            .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.bordered)
                    Button(role: .destructive) {
                        worker.stop()
                    } label: {
                        Label("Stop", systemImage: "stop.fill")
                            .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.borderedProminent)
                }
                .controlSize(.large)
                .disabled(worker.phase == .stopping)
                Text("Keep CrowdGPT open on screen while it trains: iPadOS pauses it in the background.")
                    .font(.footnote)
                    .foregroundStyle(.secondary)
            }
            if let code = worker.lastExit, worker.phase == .stopped {
                LabeledContent("Last run", value: Worker.describe(exit: code))
            }
        }
    }

    private var statusSection: some View {
        Section("Now") {
            LabeledContent("State", value: stateText)
            if worker.status == "downloading" && worker.downloadTotal > 0 {
                ProgressView(value: Double(worker.downloadDone), total: Double(worker.downloadTotal)) {
                    Text("Downloading weights")
                } currentValueLabel: {
                    Text("\(megabytes(worker.downloadDone)) of \(megabytes(worker.downloadTotal))")
                }
            }
            if worker.steps > 0 {
                ProgressView(value: Double(min(worker.step, worker.steps)), total: Double(worker.steps)) {
                    Text("Round \(worker.round): step \(worker.step) of \(worker.steps)")
                }
                if let loss = worker.loss {
                    LabeledContent("Loss", value: String(format: "%.4f", loss))
                }
                if let rate = worker.tokensPerSec {
                    LabeledContent("Speed", value: String(format: "%.0f tokens/s", rate))
                }
                if let left = worker.minutesLeft, worker.status == "training" {
                    LabeledContent("Time left", value: String(format: "%.0f min", left))
                }
            }
        }
    }

    private var contributionSection: some View {
        Section("Contribution") {
            LabeledContent("Rounds counted, this run", value: "\(worker.sessionCounted)")
            if worker.sessionNotCounted > 0 {
                LabeledContent("Uploads not counted, this run", value: "\(worker.sessionNotCounted)")
            }
            LabeledContent("Rounds counted on this iPad", value: "\(worker.totalCounted)")
        }
    }

    private var deviceSection: some View {
        Section("This iPad") {
            LabeledContent("Memory the app may use", value: String(format: "%.1f GB", memoryGB))
            if memoryGB < neededGB && worker.phase == .stopped {
                Text(engram
                     ? "Training needs about 11 GB, plus at least 1.4 GB for the engram table. With less, the client may run out of memory; turning the engram off helps."
                     : "Training needs about 11 GB; with less, the client may run out of memory.")
                    .font(.footnote)
                    .foregroundStyle(.orange)
            }
            LabeledContent("Temperature", value: thermalText)
        }
    }

    private var logSection: some View {
        Section {
            DisclosureGroup("Log (\(worker.log.count))") {
                ForEach(worker.log.suffix(100).reversed()) { line in
                    VStack(alignment: .leading, spacing: 2) {
                        Text(line.time, style: .time)
                            .font(.caption2)
                            .foregroundStyle(.secondary)
                        Text(line.message)
                            .font(.caption.monospaced())
                            .foregroundStyle(color(of: line))
                            .textSelection(.enabled)
                    }
                }
            }
        }
    }

    /// The memory training needs: the model's estimate, plus the engram table's weights
    /// (its optimizer state grows on top as rows are touched).
    private var neededGB: Double {
        engram ? 12.4 : 11
    }

    // MARK: Text

    private var stateText: String {
        switch worker.phase {
        case .stopped: return "Stopped"
        case .stopping: return "Stopping"
        case .running:
            if worker.paused { return "Paused" }
            switch worker.status {
            case "waiting": return "Waiting for a round and a partner"
            case "downloading": return "Downloading weights"
            case "preparing": return "Preparing"
            case "training": return "Training"
            case "uploading": return "Uploading"
            default: return "Starting"
            }
        }
    }

    private var thermalText: String {
        switch thermal {
        case .nominal: return "Normal"
        case .fair: return "Warm"
        case .serious: return "Hot: iPadOS is slowing it down"
        case .critical: return "Critical"
        @unknown default: return "Unknown"
        }
    }

    private func color(of line: LogLine) -> Color {
        switch line.level {
        case "ERROR": return .red
        case "WARNING": return .orange
        default: return .primary
        }
    }

    private func megabytes(_ bytes: Int64) -> String {
        String(format: "%.0f MB", Double(bytes) / 1_048_576)
    }
}

/// Signs in to the coordinator and returns the session token; the password is never kept.
struct SignInView: View {
    let server: String
    let signedIn: (String, String) -> Void

    init(server: String, signedIn: @escaping (String, String) -> Void) {
        self.server = server
        self.signedIn = signedIn
    }

    @Environment(\.dismiss) private var dismiss
    @State private var user = ""
    @State private var password = ""
    @State private var busy = false
    @State private var failure: String?

    var body: some View {
        NavigationStack {
            Form {
                Section {
                    TextField("Username", text: $user)
                        .textContentType(.username)
                        .textInputAutocapitalization(.never)
                        .autocorrectionDisabled()
                    SecureField("Password", text: $password)
                        .textContentType(.password)
                }
                if let failure {
                    Text(failure).foregroundStyle(.red)
                }
            }
            .navigationTitle("Sign in to CrowdGPT")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Cancel") { dismiss() }
                }
                ToolbarItem(placement: .confirmationAction) {
                    if busy {
                        ProgressView()
                    } else {
                        Button("Sign in") { Task { await submit() } }
                            .disabled(user.isEmpty || password.isEmpty)
                    }
                }
            }
        }
    }

    private func submit() async {
        busy = true
        failure = nil
        let result = await signIn(server: server, user: user, password: password)
        busy = false
        switch result {
        case .success(let token):
            password = ""
            signedIn(user, token)
            dismiss()
        case .failure(let error):
            failure = error.localizedDescription
        }
    }
}
