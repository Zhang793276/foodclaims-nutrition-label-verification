import Foundation
import Vision

struct Token: Encodable {
    let text: String
    let x: Double
    let y: Double
    let width: Double
    let height: Double
}

let encoder = JSONEncoder()
let language = ProcessInfo.processInfo.environment["FOOD_OCR_LANGUAGE"]
for path in CommandLine.arguments.dropFirst() {
    let request = VNRecognizeTextRequest()
    request.recognitionLevel = .accurate
    request.recognitionLanguages = language.map { [$0, "en-US"] }
        ?? ["fr-FR", "en-US", "de-DE", "es-ES", "it-IT", "zh-Hans"]
    request.usesLanguageCorrection = false
    let handler = VNImageRequestHandler(url: URL(fileURLWithPath: path))
    do {
        try handler.perform([request])
        let tokens = (request.results ?? []).flatMap { observation -> [Token] in
            guard let candidate = observation.topCandidates(1).first else { return [] }
            let string = candidate.string
            let regex = try! NSRegularExpression(pattern: #"\S+"#)
            return regex.matches(in: string, range: NSRange(string.startIndex..., in: string)).compactMap { match in
                guard let range = Range(match.range, in: string),
                      let bounds = try? candidate.boundingBox(for: range) else { return nil }
                let rect = bounds.boundingBox
                return Token(text: String(string[range]), x: rect.midX, y: rect.midY,
                             width: rect.width, height: rect.height)
            }
        }
        let data = try encoder.encode(tokens)
        print(String(decoding: data, as: UTF8.self))
    } catch {
        FileHandle.standardError.write(Data("\(path): \(error)\n".utf8))
        print("null")
    }
}
