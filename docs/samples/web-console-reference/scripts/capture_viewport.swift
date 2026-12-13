import AppKit
import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers
import Vision

func findChromeWindowID(expectedWidth: Double, expectedHeight: Double) -> (CGWindowID, CGRect)? {
    guard let infoList = CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements], kCGNullWindowID) as? [[String: Any]] else {
        return nil
    }
    var bestMatch: (CGWindowID, CGRect, Double)? = nil
    for info in infoList {
        guard let ownerName = info[kCGWindowOwnerName as String] as? String,
              ownerName == "Google Chrome",
              let layer = info[kCGWindowLayer as String] as? Int,
              layer == 0,
              let windowID = info[kCGWindowNumber as String] as? CGWindowID,
              let boundsDict = info[kCGWindowBounds as String] as? [String: Any],
              let rect = CGRect(dictionaryRepresentation: boundsDict as CFDictionary) else {
            continue
        }
        if rect.width < 300 || rect.height < 300 { continue }
        let score = abs(Double(rect.width) - expectedWidth) + abs(Double(rect.height) - expectedHeight)
        if bestMatch == nil || score < bestMatch!.2 {
            bestMatch = (windowID, rect, score)
        }
    }
    if let m = bestMatch {
        return (m.0, m.1)
    }
    return nil
}

func saveCGImageAsPNG(_ image: CGImage, to url: URL) throws {
    guard let dest = CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil) else {
        throw NSError(domain: "Capture", code: 2, userInfo: [NSLocalizedDescriptionKey: "Cannot create PNG destination"])
    }
    CGImageDestinationAddImage(dest, image, nil)
    if !CGImageDestinationFinalize(dest) {
        throw NSError(domain: "Capture", code: 3, userInfo: [NSLocalizedDescriptionKey: "Cannot finalize PNG"])
    }
}

func runOCRAudit(imagePath: String) throws {
    let url = URL(fileURLWithPath: imagePath)
    guard let src = CGImageSourceCreateWithURL(url as CFURL, nil),
          let cgImg = CGImageSourceCreateImageAtIndex(src, 0, nil) else {
        throw NSError(domain: "OCR", code: 1, userInfo: [NSLocalizedDescriptionKey: "Failed to load image \(imagePath)"])
    }
    let req = VNRecognizeTextRequest()
    req.recognitionLevel = .accurate
    req.recognitionLanguages = ["zh-Hans", "en-US"]
    req.usesLanguageCorrection = true
    let handler = VNImageRequestHandler(cgImage: cgImg, options: [:])
    try handler.perform([req])
    let lines = (req.results ?? []).compactMap { $0.topCandidates(1).first?.string }
    let payload: [String: Any] = [
        "file": (imagePath as NSString).lastPathComponent,
        "width": cgImg.width,
        "height": cgImg.height,
        "lineCount": lines.count,
        "lines": lines,
    ]
    let data = try JSONSerialization.data(withJSONObject: payload, options: [])
    print(String(data: data, encoding: .utf8)!)
}

let args = CommandLine.arguments
if args.count >= 3 && args[1] == "--ocr" {
    try runOCRAudit(imagePath: args[2])
    exit(0)
}

guard args.count >= 6,
      let outerW = Double(args[1]),
      let outerH = Double(args[2]),
      let innerW = Double(args[3]),
      let innerH = Double(args[4]) else {
    fputs("Usage: capture_viewport.swift <outerW> <outerH> <innerW> <innerH> <out.png>\n       capture_viewport.swift --ocr <image>\n", stderr)
    exit(1)
}
let outPath = args[5]

guard let (winID, winBounds) = findChromeWindowID(expectedWidth: outerW, expectedHeight: outerH) else {
    fputs("Error: Chrome window not found\n", stderr)
    exit(1)
}

let tmpRaw = outPath + ".raw_window.png"
defer { try? FileManager.default.removeItem(atPath: tmpRaw) }
let proc = Process()
proc.executableURL = URL(fileURLWithPath: "/usr/sbin/screencapture")
proc.arguments = ["-x", "-o", "-l", String(winID), tmpRaw]
try proc.run()
proc.waitUntilExit()
guard proc.terminationStatus == 0,
      let src = CGImageSourceCreateWithURL(URL(fileURLWithPath: tmpRaw) as CFURL, nil),
      let fullImg = CGImageSourceCreateImageAtIndex(src, 0, nil) else {
    fputs("Error: screencapture -l failed\n", stderr)
    exit(1)
}

let scaleX = Double(fullImg.width) / Double(winBounds.width)
let scaleY = Double(fullImg.height) / Double(winBounds.height)

// Compute exact inner web viewport rectangle (excludes top Chrome tab/URL/bookmark bars & any sidebars)
let chromeTopPt = max(0.0, Double(winBounds.height) - innerH)
let chromeLeftPt = max(0.0, (Double(winBounds.width) - innerW) / 2.0)

let cropRect = CGRect(
    x: round(chromeLeftPt * scaleX),
    y: round(chromeTopPt * scaleY),
    width: min(Double(fullImg.width) - round(chromeLeftPt * scaleX), round(innerW * scaleX)),
    height: min(Double(fullImg.height) - round(chromeTopPt * scaleY), round(innerH * scaleY))
)

guard let cropped = fullImg.cropping(to: cropRect) else {
    fputs("Error: Cropping failed for rect \(cropRect)\n", stderr)
    exit(1)
}

try saveCGImageAsPNG(cropped, to: URL(fileURLWithPath: outPath))
print("{\"ok\":true,\"width\":\(cropped.width),\"height\":\(cropped.height)}")
