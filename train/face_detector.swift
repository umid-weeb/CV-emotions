import Foundation
import CoreGraphics
import Vision

let args = CommandLine.arguments
guard args.count == 3, let width = Int(args[1]), let height = Int(args[2]),
      (32...400).contains(width), (32...400).contains(height) else { exit(2) }
let bytes = FileHandle.standardInput.readDataToEndOfFile()
guard bytes.count == width * height,
      let provider = CGDataProvider(data: bytes as CFData),
      let image = CGImage(width: width, height: height, bitsPerComponent: 8,
        bitsPerPixel: 8, bytesPerRow: width, space: CGColorSpaceCreateDeviceGray(),
        bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue),
        provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent) else { exit(2) }
let request = VNDetectFaceRectanglesRequest()
let handler = VNImageRequestHandler(cgImage: image, orientation: .up, options: [:])
do {
    try handler.perform([request])
    let faces = (request.results ?? []).map { face -> [String: Double] in
        let b = face.boundingBox
        return ["x": b.minX, "y": 1-b.maxY, "w": b.width, "h": b.height]
    }
    let data = try JSONSerialization.data(withJSONObject: faces, options: [])
    FileHandle.standardOutput.write(data)
} catch {
    FileHandle.standardError.write(Data("Vision face detection failed\n".utf8))
    exit(1)
}
