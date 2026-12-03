#if os(macOS)
import Foundation
import Testing
@testable import TurboCLIKit

/// The token's sources, in order. The keychain item is the sandboxed app's: another program
/// reading it (turbo, outside the sandbox) would stop on a keychain-access dialog, so the tool
/// uses HF_TOKEN and the huggingface CLI's file only.
@Suite struct HuggingFaceTokenTests {
    @Test func theEnvironmentFirst() {
        #expect(HuggingFaceToken.pick(environment: ["HF_TOKEN": "env"], sandboxed: true, saved: { "keychain" }, file: { "file" }) == "env")
        #expect(HuggingFaceToken.pick(environment: ["HUGGING_FACE_HUB_TOKEN": "hub"], sandboxed: false, saved: { nil }, file: { "file" }) == "hub")
    }

    @Test func theAppReadsItsKeychainThenTheFile() {
        #expect(HuggingFaceToken.pick(environment: [:], sandboxed: true, saved: { "keychain" }, file: { "file" }) == "keychain")
        #expect(HuggingFaceToken.pick(environment: [:], sandboxed: true, saved: { nil }, file: { "file" }) == "file")
    }

    @Test func outsideTheSandboxTheKeychainIsNeverAsked() {
        var asked = false
        let token = HuggingFaceToken.pick(environment: [:], sandboxed: false, saved: { asked = true; return "keychain" }, file: { "file" })
        #expect(token == "file")
        #expect(!asked)
    }
}
#endif
