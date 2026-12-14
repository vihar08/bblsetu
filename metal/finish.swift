// Host for Finish.metal (macOS, Apple GPU).
//   swiftc -O metal/finish.swift -o finish
//   ./finish RAW_DIR WIDTH HEIGHT FIRST LAST | ffmpeg -f rawvideo -pix_fmt rgb48le -s WxH -r 24 -i - ...
// RAW_DIR holds f_####.beauty (float32 RGBA), f_####.depth (float32), f_####.motion (float32 x4),
// top row first, as written by tools/exr_to_raw.py. Grade comes from data/grade.json.
import Foundation
import Metal

struct Grade {  // must match the Metal struct layout (float3 = 16 bytes)
    var shutter: Float; var taps: Int32; var exposure: Float; var _p0: Float = 0
    var white_balance: SIMD3<Float>; var haze_color: SIMD3<Float>
    var haze_density: Float; var haze_max_depth: Float; var haze_sky: Float; var saturation: Float
    var shadow_tint: SIMD3<Float>; var highlight_tint: SIMD3<Float>
    var vignette: Float; var grain: Float; var frame: UInt32
}

let a = CommandLine.arguments
guard a.count == 6, let W = Int(a[2]), let H = Int(a[3]), let first = Int(a[4]), let last = Int(a[5]) else {
    FileHandle.standardError.write("usage: finish RAW_DIR WIDTH HEIGHT FIRST LAST\n".data(using: .utf8)!); exit(2)
}
let here = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
let json = try JSONSerialization.jsonObject(with: Data(contentsOf: here.appendingPathComponent("../data/grade.json"))) as! [String: Any]
func f(_ k: String) -> Float { Float((json[k] as! NSNumber).doubleValue) }
func v(_ k: String) -> SIMD3<Float> { let x = json[k] as! [NSNumber]; return SIMD3(Float(x[0].doubleValue), Float(x[1].doubleValue), Float(x[2].doubleValue)) }
var grade = Grade(shutter: f("shutter"), taps: Int32(f("blur_taps")), exposure: f("exposure"),
                  white_balance: v("white_balance"), haze_color: v("haze_color"),
                  haze_density: f("haze_density"), haze_max_depth: f("haze_max_depth"), haze_sky: f("haze_sky"),
                  saturation: f("saturation"), shadow_tint: v("shadow_tint"), highlight_tint: v("highlight_tint"),
                  vignette: f("vignette"), grain: f("grain"), frame: 0)

let dev = MTLCreateSystemDefaultDevice()!
let src = try String(contentsOf: here.appendingPathComponent("Finish.metal"), encoding: .utf8)
let pso = try dev.makeComputePipelineState(function: dev.makeLibrary(source: src, options: nil).makeFunction(name: "finish")!)
let queue = dev.makeCommandQueue()!

func tex(_ fmt: MTLPixelFormat, _ usage: MTLTextureUsage) -> MTLTexture {
    let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: fmt, width: W, height: H, mipmapped: false)
    d.usage = usage; d.storageMode = .shared
    return dev.makeTexture(descriptor: d)!
}
let tBeauty = tex(.rgba32Float, .shaderRead), tDepth = tex(.r32Float, .shaderRead)
let tMotion = tex(.rgba32Float, .shaderRead), tOut = tex(.rgba32Float, .shaderWrite)
let region = MTLRegionMake2D(0, 0, W, H)
func load(_ t: MTLTexture, _ path: String, _ ch: Int) {
    let d = try! Data(contentsOf: URL(fileURLWithPath: path))
    precondition(d.count == W * H * ch * 4, "bad size: \(path)")
    d.withUnsafeBytes { t.replace(region: region, mipmapLevel: 0, withBytes: $0.baseAddress!, bytesPerRow: W * ch * 4) }
}

var px = [Float](repeating: 0, count: W * H * 4)
var out16 = [UInt16](repeating: 0, count: W * H * 3)
let stdout = FileHandle.standardOutput
for fr in first...last {
    let base = String(format: "%@/f_%04d", a[1], fr)
    load(tBeauty, base + ".beauty", 4); load(tDepth, base + ".depth", 1); load(tMotion, base + ".motion", 4)
    grade.frame = UInt32(fr)
    let cb = queue.makeCommandBuffer()!, enc = cb.makeComputeCommandEncoder()!
    enc.setComputePipelineState(pso)
    enc.setTextures([tBeauty, tDepth, tMotion, tOut], range: 0..<4)
    enc.setBytes(&grade, length: MemoryLayout<Grade>.stride, index: 0)
    enc.dispatchThreads(MTLSize(width: W, height: H, depth: 1), threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
    enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
    px.withUnsafeMutableBytes { tOut.getBytes($0.baseAddress!, bytesPerRow: W * 16, from: region, mipmapLevel: 0) }
    for i in 0..<(W * H) { for c in 0..<3 { out16[i * 3 + c] = UInt16(max(0, min(1, px[i * 4 + c])) * 65535) } }
    out16.withUnsafeBytes { stdout.write(Data($0)) }
    FileHandle.standardError.write("[metal] frame \(fr)\n".data(using: .utf8)!)
}
