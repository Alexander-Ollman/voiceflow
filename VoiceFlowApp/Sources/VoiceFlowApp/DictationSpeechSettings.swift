import SwiftUI

struct DictationSpeechSettings: View {
    @AppStorage(DictationSpeechModel.preferenceKey) private var speechModel = DictationSpeechModel.cohere
    @AppStorage(DictationSpeechModel.languageKey) private var speechLanguage = "auto"

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Picker("Speech model", selection: $speechModel) {
                Text("Parakeet").tag(DictationSpeechModel.parakeet)
                Text("Cohere Nano").tag(DictationSpeechModel.cohere)
            }
            if speechModel == .cohere {
                Picker("Spoken language", selection: $speechLanguage) {
                    ForEach(DictationSpeechModel.languages, id: \.0) { language in
                        Text(language.1).tag(language.0)
                    }
                }
                Text("Choose a language for short dictations. Automatic and non-English dictation use Cohere’s own cleanup. English uses VoiceFlow formatting. Text appears when you release the hotkey.")
                    .font(.system(size: 11))
                    .foregroundStyle(.secondary)
            }
            Text("Quit and reopen VoiceFlow to apply speech settings.")
                .font(.system(size: 11))
                .foregroundStyle(.secondary)
        }
    }
}
