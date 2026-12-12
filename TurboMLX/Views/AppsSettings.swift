import SwiftUI

/// The tabs of the Settings window, remembered between openings; a button elsewhere opens it at one.
enum SettingsTab: String {
    case general, engine, models, apps, agents, history, about

    static let key = "settingsTab"

    /// Opens Settings at `tab`.
    static func open(_ tab: SettingsTab, with openSettings: OpenSettingsAction) {
        UserDefaults.standard.set(tab.rawValue, forKey: key)
        openSettings()
    }
}

/// Settings › Apps: LM Studio and Draw Things, each with the address of its server, whether it
/// answers, its secret and what it offers. Asked again whenever the tab shows.
struct AppsSettings: View {
    var body: some View {
        Form {
            ForEach(LocalApp.allCases) { app in
                LocalAppSection(app: app)
            }
        }
        .formStyle(.grouped)
        .onAppear { LocalAppCatalog.shared.refreshAll() }
    }
}

private struct LocalAppSection: View {
    let app: LocalApp
    @Environment(AppModel.self) private var model
    @State private var address = ""
    @State private var secret = ""
    @State private var failure: String?

    private var apps: LocalAppCatalog { LocalAppCatalog.shared }

    var body: some View {
        Section {
            LabeledContent("Status") {
                HStack(spacing: 10) {
                    status
                    Button("Refresh") { apps.refresh(app) }
                }
            }
            TextField("Address", text: $address, prompt: Text(app.defaultAddress))
                .onSubmit(saveAddress)
                .help("Where its server listens: \(app.defaultAddress) on this Mac by default; another Mac of the network by its address.")
            SecureField(app == .lmStudio ? "API token" : "Shared secret", text: $secret, prompt: Text("None"))
                .onSubmit(saveSecret)
                .help(app == .lmStudio
                    ? "Only for a server set to ask for one (Require Authentication in LM Studio’s server settings). Kept in the keychain."
                    : "Only for a gRPC server with a shared secret set in Draw Things. Kept in the keychain.")
            offers
            if let failure {
                Text(failure).font(.caption).foregroundStyle(.red)
            }
        } header: {
            VStack(alignment: .leading, spacing: 2) {
                Text(app.title)
                Text(app.detail)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .fontWeight(.regular)
            }
        } footer: {
            Text(app.howTo)
                .font(.caption)
                .foregroundStyle(.secondary)
        }
        .onAppear {
            address = apps.isDefaultAddress(app) ? "" : apps.address(of: app)
            secret = apps.secret(of: app) ?? ""
        }
        // What was typed counts when the tab or the window goes, as after Return.
        .onDisappear {
            saveAddress()
            saveSecret()
        }
    }

    @ViewBuilder
    private var status: some View {
        switch apps.status[app] ?? .unknown {
        case .reachable:
            Label(app == .drawThings ? "Running, over \(apps.drawThingsProtocol.rawValue)" : "Running", systemImage: "circle.fill")
                .foregroundStyle(.green)
        case .unreachable:
            Label("Not running", systemImage: "circle.fill")
                .foregroundStyle(.secondary)
        case .unknown:
            Label("Looking…", systemImage: "circle.dotted")
                .foregroundStyle(.secondary)
        }
    }

    /// What the server offers, as last seen.
    @ViewBuilder
    private var offers: some View {
        switch app {
        case .lmStudio:
            let models = apps.textModels
            LabeledContent("Language models") {
                Text(models.isEmpty ? "None seen yet" : models.map(\.name).joined(separator: ", "))
                    .lineLimit(3)
                    .multilineTextAlignment(.trailing)
                    .foregroundStyle(.secondary)
            }
            let seeing = models.filter { $0.vision == true }
            if !seeing.isEmpty {
                Picker("Describe Image uses", selection: Binding(
                    get: {
                        let choice = model.describerChoice
                        return choice == AppModel.builtInDescriber || seeing.contains { $0.key == choice } ? choice : nil
                    },
                    set: { model.describerChoice = $0 }
                )) {
                    Text("Automatic").tag(String?.none)
                    ForEach(seeing) { Text($0.name).tag(String?.some($0.key)) }
                    Text("\(ModelCatalog.describer.name), in Turbo MLX").tag(String?.some(AppModel.builtInDescriber))
                }
                .help("What writes a prompt from a picture. Automatic: LM Studio while its server runs, \(ModelCatalog.describer.name) in Turbo MLX otherwise.")
            }
        case .drawThings:
            LabeledContent("Models") {
                Group {
                    if apps.drawThingsProtocol == .grpc {
                        if apps.drawThingsNeedsSecret {
                            Text("Its server asks for the shared secret")
                        } else if apps.drawThingsLists {
                            Text("\(apps.drawThingsModels.count) listed: choose one in the model picker")
                        } else {
                            Text("Turn on Enable Model Browsing in Draw Things to list them")
                        }
                    } else if let model = apps.drawThingsModel {
                        Text("\(DrawThings.modelName(model)), selected in Draw Things")
                    } else {
                        Text(apps.isReachable(.drawThings) ? "None selected in Draw Things" : "None seen yet")
                    }
                }
                .multilineTextAlignment(.trailing)
                .foregroundStyle(.secondary)
            }
        }
    }

    private func saveAddress() {
        apps.setAddress(address, of: app)
    }

    private func saveSecret() {
        guard secret != (apps.secret(of: app) ?? "") else { return }
        do {
            try apps.setSecret(secret, of: app)
            failure = nil
        } catch {
            failure = "Couldn’t keep the \(app.secretName) in the keychain: \(error.localizedDescription)"
        }
    }
}
