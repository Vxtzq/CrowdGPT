import SwiftUI

@main
struct CrowdGPTApp: App {
    @StateObject private var worker = Worker()
    @Environment(\.scenePhase) private var scenePhase

    var body: some Scene {
        WindowGroup {
            ContentView()
                .environmentObject(worker)
        }
        .onChange(of: scenePhase) { _, phase in
            switch phase {
            case .background: worker.enteredBackground()
            case .active: worker.becameActive()
            default: break
            }
        }
    }
}
