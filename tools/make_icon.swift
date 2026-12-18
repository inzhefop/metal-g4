// Renders the metal-g4 icon: a glowing, molten-metal chip on a graphite tile.
//   swift tools/make_icon.swift assets/icon.png 256      256px PNG (the one in assets/)
//   swift tools/make_icon.swift icon-1024.png             full 1024px master
import AppKit
import CoreGraphics
import CoreText

let rgb = CGColorSpace(name: CGColorSpace.sRGB)!

func color(_ hex: UInt32, _ alpha: CGFloat = 1) -> CGColor {
    CGColor(colorSpace: rgb, components: [CGFloat((hex >> 16) & 0xFF) / 255, CGFloat((hex >> 8) & 0xFF) / 255,
                                          CGFloat(hex & 0xFF) / 255, alpha])!
}

func gradient(_ stops: [(UInt32, CGFloat, CGFloat)]) -> CGGradient {
    CGGradient(colorsSpace: rgb, colors: stops.map { color($0.0, $0.1) } as CFArray, locations: stops.map { $0.2 })!
}

/// Apple-style continuous-corner squircle (superellipse, n = 5).
func squircle(_ rect: CGRect, exponent n: CGFloat = 5) -> CGPath {
    let path = CGMutablePath()
    let a = rect.width / 2, b = rect.height / 2
    for i in 0...720 {
        let t = CGFloat(i) / 720 * 2 * .pi
        let c = cos(t), s = sin(t)
        let p = CGPoint(x: rect.midX + a * (c < 0 ? -1 : 1) * pow(abs(c), 2 / n),
                        y: rect.midY + b * (s < 0 ? -1 : 1) * pow(abs(s), 2 / n))
        i == 0 ? path.move(to: p) : path.addLine(to: p)
    }
    path.closeSubpath()
    return path
}

func rounded(_ r: CGRect, _ radius: CGFloat) -> CGPath {
    CGPath(roundedRect: r, cornerWidth: radius, cornerHeight: radius, transform: nil)
}

/// Draws the icon in a 1024×1024 coordinate space (origin bottom-left).
func draw(_ ctx: CGContext) {
    let body = CGRect(x: 100, y: 100, width: 824, height: 824)
    let tile = squircle(body)

    // Tile with drop shadow.
    ctx.saveGState()
    ctx.setShadow(offset: CGSize(width: 0, height: -12), blur: 28, color: color(0x000000, 0.4))
    ctx.addPath(tile); ctx.setFillColor(color(0x17181C)); ctx.fillPath()
    ctx.restoreGState()

    // Graphite background, a warm glow behind the chip, and a top sheen.
    ctx.saveGState()
    ctx.addPath(tile); ctx.clip()
    ctx.drawLinearGradient(gradient([(0x34363D, 1, 0), (0x1C1D22, 1, 0.55), (0x0E0E11, 1, 1)]),
                           start: CGPoint(x: 512, y: body.maxY), end: CGPoint(x: 512, y: body.minY), options: [])
    ctx.drawRadialGradient(gradient([(0xFF5A1F, 0.42, 0), (0xFF3D17, 0.12, 0.5), (0xFF3D17, 0, 1)]),
                           startCenter: CGPoint(x: 512, y: 500), startRadius: 0,
                           endCenter: CGPoint(x: 512, y: 500), endRadius: 470, options: [])
    ctx.drawLinearGradient(gradient([(0xFFFFFF, 0.10, 0), (0xFFFFFF, 0, 1)]),
                           start: CGPoint(x: 512, y: body.maxY), end: CGPoint(x: 512, y: 640), options: [])
    ctx.restoreGState()

    ctx.saveGState()
    ctx.addPath(squircle(body.insetBy(dx: 1.5, dy: 1.5)))
    ctx.setStrokeColor(color(0xFFFFFF, 0.14)); ctx.setLineWidth(3); ctx.strokePath()
    ctx.restoreGState()

    // Package and pins.
    let package = CGRect(x: 292, y: 292, width: 440, height: 440)
    let pinCount = 6, pinWidth: CGFloat = 30, pinLength: CGFloat = 62
    let pitch = (package.width - 120) / CGFloat(pinCount - 1)
    let pins = CGMutablePath()
    for i in 0..<pinCount {
        let o = package.minX + 60 + CGFloat(i) * pitch - pinWidth / 2
        pins.addPath(rounded(CGRect(x: o, y: package.maxY - 10, width: pinWidth, height: pinLength), 10))
        pins.addPath(rounded(CGRect(x: o, y: package.minY - pinLength + 10, width: pinWidth, height: pinLength), 10))
        pins.addPath(rounded(CGRect(x: package.minX - pinLength + 10, y: o, width: pinLength, height: pinWidth), 10))
        pins.addPath(rounded(CGRect(x: package.maxX - 10, y: o, width: pinLength, height: pinWidth), 10))
    }
    ctx.saveGState()
    ctx.addPath(pins); ctx.clip()
    ctx.drawLinearGradient(gradient([(0xF2F3F6, 1, 0), (0x9EA2AC, 1, 0.6), (0x6C7079, 1, 1)]),
                           start: CGPoint(x: 300, y: 820), end: CGPoint(x: 724, y: 200), options: [])
    ctx.restoreGState()

    // Brushed steel package body.
    ctx.saveGState()
    ctx.setShadow(offset: CGSize(width: 0, height: -14), blur: 34, color: color(0x000000, 0.6))
    ctx.addPath(rounded(package, 56)); ctx.setFillColor(color(0x8A8E97)); ctx.fillPath()
    ctx.restoreGState()
    ctx.saveGState()
    ctx.addPath(rounded(package, 56)); ctx.clip()
    ctx.drawLinearGradient(gradient([(0xE9EBEF, 1, 0), (0xA9ADB6, 1, 0.45), (0x6F737C, 1, 1)]),
                           start: CGPoint(x: package.minX, y: package.maxY), end: CGPoint(x: package.maxX, y: package.minY), options: [])
    // Fine brushing lines.
    for y in stride(from: package.minY, through: package.maxY, by: 6) {
        ctx.setStrokeColor(color(0xFFFFFF, (Int(y) / 6) % 3 == 0 ? 0.09 : 0.03))
        ctx.setLineWidth(2)
        ctx.move(to: CGPoint(x: package.minX, y: y)); ctx.addLine(to: CGPoint(x: package.maxX, y: y)); ctx.strokePath()
    }
    ctx.restoreGState()

    // Molten die.
    let die = package.insetBy(dx: 52, dy: 52)
    ctx.saveGState()
    ctx.setShadow(offset: .zero, blur: 44, color: color(0xFF4A1A, 0.9))
    ctx.addPath(rounded(die, 34)); ctx.setFillColor(color(0xFF4A1A)); ctx.fillPath()
    ctx.restoreGState()
    ctx.saveGState()
    ctx.addPath(rounded(die, 34)); ctx.clip()
    ctx.drawLinearGradient(gradient([(0xFFB347, 1, 0), (0xFF6A1F, 1, 0.45), (0xD62A0E, 1, 1)]),
                           start: CGPoint(x: die.minX, y: die.maxY), end: CGPoint(x: die.maxX, y: die.minY), options: [])
    ctx.drawRadialGradient(gradient([(0xFFE9B0, 0.75, 0), (0xFFE9B0, 0, 1)]),
                           startCenter: CGPoint(x: die.midX - 40, y: die.midY + 60), startRadius: 0,
                           endCenter: CGPoint(x: die.midX - 40, y: die.midY + 60), endRadius: 230, options: [])
    ctx.restoreGState()
    ctx.saveGState()
    ctx.addPath(rounded(die.insetBy(dx: 1.5, dy: 1.5), 33))
    ctx.setStrokeColor(color(0xFFF1D6, 0.55)); ctx.setLineWidth(3); ctx.strokePath()
    ctx.restoreGState()

    // "G4" stamped into the die.
    let font = NSFont.systemFont(ofSize: 190, weight: .heavy)
    let text = NSAttributedString(string: "G4", attributes: [.font: font, .kern: -6,
                                                            .foregroundColor: NSColor(cgColor: color(0x3A0A02, 0.88))!])
    let line = CTLineCreateWithAttributedString(text)
    let bounds = CTLineGetImageBounds(line, ctx)
    ctx.saveGState()
    ctx.setShadow(offset: CGSize(width: 0, height: -3), blur: 2, color: color(0xFFE0A0, 0.6))
    ctx.textPosition = CGPoint(x: die.midX - bounds.width / 2 - bounds.minX, y: die.midY - bounds.height / 2 - bounds.minY)
    CTLineDraw(line, ctx)
    ctx.restoreGState()
}

let output = URL(fileURLWithPath: CommandLine.arguments[1])
let px = CommandLine.arguments.count > 2 ? Int(CommandLine.arguments[2])! : 1024
let ctx = CGContext(data: nil, width: px, height: px, bitsPerComponent: 8, bytesPerRow: 0, space: rgb,
                    bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
ctx.interpolationQuality = .high
ctx.scaleBy(x: CGFloat(px) / 1024, y: CGFloat(px) / 1024)
draw(ctx)
try NSBitmapImageRep(cgImage: ctx.makeImage()!).representation(using: .png, properties: [:])!.write(to: output)
