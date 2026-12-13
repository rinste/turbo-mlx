import SwiftUI

/// The What's New sheet: what `News` says of the version and of the one before, and a button that
/// closes it.
struct NewsView: View {
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        VStack(spacing: 24) {
            Text("What’s New in Turbo MLX \(News.version)")
                .font(.title)
                .fontWeight(.bold)
            VStack(alignment: .leading, spacing: 14) {
                rows(News.items)
                if let earlier = News.earlier {
                    Divider()
                    Text("New in \(earlier.version)")
                        .font(.title3)
                        .fontWeight(.semibold)
                        .accessibilityAddTraits(.isHeader)
                    rows(earlier.items)
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            Button { dismiss() } label: {
                Text("Continue").frame(minWidth: 120)
            }
            .keyboardShortcut(.defaultAction)
            .buttonStyle(.primaryAction)
        }
        .padding(.horizontal, 36)
        .padding(.top, 32)
        .padding(.bottom, 24)
        .frame(width: 520)
        .onExitCommand { dismiss() }
    }

    private func rows(_ items: [News.Item]) -> some View {
        ForEach(items, id: \.title) { item in
            HStack(alignment: .top, spacing: 14) {
                Image(systemName: item.symbol)
                    .font(.title2)
                    .foregroundStyle(.tint)
                    .frame(width: 32)
                    .accessibilityHidden(true)
                VStack(alignment: .leading, spacing: 2) {
                    Text(item.title)
                        .font(.headline)
                    Text(item.text)
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            .accessibilityElement(children: .combine)
        }
    }
}
