import Foundation
import Metal
import Darwin

private let metalShaderSource = """
#include <metal_stdlib>
using namespace metal;

constant uint INVALID_LABEL = 0xFFFFFFFFu;

struct VolumeParams {
    uint Z;
    uint Y;
    uint X;
    uint XY;
    uint total;
    uint flagsCount;
};

inline uint find_root_compress(device atomic_uint* parent, uint x) {
    uint p = atomic_load_explicit(&parent[x], memory_order_relaxed);
    while (p != x) {
        uint gp = atomic_load_explicit(&parent[p], memory_order_relaxed);
        if (gp != p) {
            atomic_fetch_min_explicit(&parent[x], gp, memory_order_relaxed);
        }
        x = gp;
        p = atomic_load_explicit(&parent[x], memory_order_relaxed);
    }
    return x;
}

inline void union_nodes(device atomic_uint* parent, uint a, uint b) {
    while (true) {
        a = find_root_compress(parent, a);
        b = find_root_compress(parent, b);
        if (a == b) return;
        if (a < b) {
            uint tmp = a;
            a = b;
            b = tmp;
        }
        uint expected = a;
        if (atomic_compare_exchange_weak_explicit(
                &parent[a], &expected, b,
                memory_order_relaxed, memory_order_relaxed)) {
            return;
        }
        a = expected;
    }
}

kernel void init_labels(
    device const uchar* volume [[buffer(0)]],
    device uint* parent [[buffer(1)]],
    constant VolumeParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]],
    uint grid_size [[threads_per_grid]]
) {
    for (uint idx = gid; idx < p.total; idx += grid_size) {
        parent[idx] = (volume[idx] != 0) ? idx : INVALID_LABEL;
    }
}

kernel void union_neighbors(
    device const uchar* volume [[buffer(0)]],
    device atomic_uint* parent [[buffer(1)]],
    constant VolumeParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]],
    uint grid_size [[threads_per_grid]]
) {
    uint X = p.X;
    uint XY = p.XY;
    for (uint idx = gid; idx < p.total; idx += grid_size) {
        if (volume[idx] == 0) continue;

        uint z = idx / XY;
        uint rem = idx - z * XY;
        uint y = rem / X;
        uint x = rem - y * X;

        if (x > 0 && volume[idx - 1] != 0) {
            union_nodes(parent, idx, idx - 1);
        }
        if (y > 0 && volume[idx - X] != 0) {
            union_nodes(parent, idx, idx - X);
        }
        if (z > 0 && volume[idx - XY] != 0) {
            union_nodes(parent, idx, idx - XY);
        }
    }
}

kernel void flatten_labels(
    device atomic_uint* parent [[buffer(0)]],
    constant VolumeParams& p [[buffer(1)]],
    uint gid [[thread_position_in_grid]],
    uint grid_size [[threads_per_grid]]
) {
    for (uint idx = gid; idx < p.total; idx += grid_size) {
        uint cur = atomic_load_explicit(&parent[idx], memory_order_relaxed);
        if (cur == INVALID_LABEL) continue;
        uint next = atomic_load_explicit(&parent[cur], memory_order_relaxed);
        while (next != cur) {
            cur = next;
            next = atomic_load_explicit(&parent[cur], memory_order_relaxed);
        }
        atomic_store_explicit(&parent[idx], cur, memory_order_relaxed);
    }
}

kernel void mark_faces(
    device const uint* parent [[buffer(0)]],
    device atomic_uint* flags [[buffer(1)]],
    constant VolumeParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]],
    uint grid_size [[threads_per_grid]]
) {
    uint topOffset = 0;
    uint botOffset = (p.Z - 1u) * p.XY;
    for (uint i = gid; i < p.XY; i += grid_size) {
        uint rTop = parent[topOffset + i];
        if (rTop != INVALID_LABEL) {
            uint word = rTop >> 4;
            uint shift = (rTop & 15u) * 2u;
            atomic_fetch_or_explicit(&flags[word], 1u << shift, memory_order_relaxed);
        }
        uint rBot = parent[botOffset + i];
        if (rBot != INVALID_LABEL) {
            uint word = rBot >> 4;
            uint shift = (rBot & 15u) * 2u;
            atomic_fetch_or_explicit(&flags[word], 2u << shift, memory_order_relaxed);
        }
    }
}

kernel void classify_output(
    device const uint* parent [[buffer(0)]],
    device const uint* flags [[buffer(1)]],
    device uchar* output [[buffer(2)]],
    constant VolumeParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]],
    uint grid_size [[threads_per_grid]]
) {
    for (uint idx = gid; idx < p.total; idx += grid_size) {
        uint r = parent[idx];
        if (r == INVALID_LABEL) {
            output[idx] = 0;
        } else {
            uint word = flags[r >> 4];
            uint shift = (r & 15u) * 2u;
            uint f = (word >> shift) & 3u;
            output[idx] = (f == 3u) ? 2 : 1;
        }
    }
}
"""

struct VolumeParams {
    var Z: UInt32
    var Y: UInt32
    var X: UInt32
    var XY: UInt32
    var total: UInt32
    var flagsCount: UInt32
}

enum CLIError: Error, CustomStringConvertible {
    case usage(String)
    case message(String)

    var description: String {
        switch self {
        case .usage(let s): return s
        case .message(let s): return "Error: \(s)"
        }
    }
}

func fail(_ message: String) -> Never {
    FileHandle.standardError.write(Data((message + "\n").utf8))
    exit(1)
}

func readExactFile(path: String, into dst: UnsafeMutableRawPointer, expectedBytes: Int) throws {
    let fd = open(path, O_RDONLY)
    if fd < 0 {
        throw CLIError.message("Cannot open input file '\(path)': \(String(cString: strerror(errno)))")
    }
    defer { close(fd) }

    var st = stat()
    if fstat(fd, &st) != 0 {
        throw CLIError.message("Cannot stat input file '\(path)': \(String(cString: strerror(errno)))")
    }
    let fileSize = Int(st.st_size)
    if fileSize != expectedBytes {
        throw CLIError.message("Input file size (\(fileSize) bytes) does not match Z*Y*X (\(expectedBytes) bytes)")
    }

    var offset = 0
    let maxChunk = 64 * 1024 * 1024
    while offset < expectedBytes {
        let toRead = min(maxChunk, expectedBytes - offset)
        let n = read(fd, dst.advanced(by: offset), toRead)
        if n < 0 {
            if errno == EINTR { continue }
            throw CLIError.message("Read failed on '\(path)': \(String(cString: strerror(errno)))")
        }
        if n == 0 {
            throw CLIError.message("Unexpected EOF while reading '\(path)' at byte \(offset)")
        }
        offset += n
    }
}

func writeExactFile(path: String, from src: UnsafeRawPointer, byteCount: Int) throws {
    let fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0o644)
    if fd < 0 {
        throw CLIError.message("Cannot open output file '\(path)': \(String(cString: strerror(errno)))")
    }
    defer { close(fd) }

    var offset = 0
    let maxChunk = 64 * 1024 * 1024
    while offset < byteCount {
        let toWrite = min(maxChunk, byteCount - offset)
        let n = write(fd, src.advanced(by: offset), toWrite)
        if n < 0 {
            if errno == EINTR { continue }
            throw CLIError.message("Write failed on '\(path)': \(String(cString: strerror(errno)))")
        }
        offset += n
    }
}

func parsePositiveInt(_ str: String, name: String) throws -> Int {
    guard let val = Int(str), val >= 1 else {
        throw CLIError.message("Dimension \(name) must be a positive integer, got '\(str)'")
    }
    return val
}

func dispatch1D(
    encoder: MTLComputeCommandEncoder,
    pipeline: MTLComputePipelineState,
    count: Int
) {
    let tgWidth = min(pipeline.maxTotalThreadsPerThreadgroup, 256)
    let maxGridThreads = 65535 * tgWidth
    let gridWidth = min(count, maxGridThreads)
    encoder.dispatchThreads(
        MTLSize(width: gridWidth, height: 1, depth: 1),
        threadsPerThreadgroup: MTLSize(width: tgWidth, height: 1, depth: 1)
    )
}

func run() throws {
    let args = CommandLine.arguments
    if args.count == 2 && (args[1] == "-h" || args[1] == "--help") {
        print("Usage: \(args[0]) INPUT.raw Z Y X OUTPUT.bin")
        exit(0)
    }
    guard args.count == 6 else {
        throw CLIError.usage("Usage: \(args[0]) INPUT.raw Z Y X OUTPUT.bin")
    }

    let inputPath = args[1]
    let zDim = try parsePositiveInt(args[2], name: "Z")
    let yDim = try parsePositiveInt(args[3], name: "Y")
    let xDim = try parsePositiveInt(args[4], name: "X")
    let outputPath = args[5]

    let (xy, ov1) = yDim.multipliedReportingOverflow(by: xDim)
    let (total, ov2) = zDim.multipliedReportingOverflow(by: xy)
    if ov1 || ov2 {
        throw CLIError.message("Volume dimensions \(zDim)x\(yDim)x\(xDim) overflow 64-bit integer")
    }
    // 0xFFFFFFFF is reserved as INVALID_LABEL, so max voxels is UInt32.max - 1.
    if total > Int(UInt32.max) - 1 {
        throw CLIError.message("Volume voxel count (\(total)) exceeds 32-bit Metal label limit (\(UInt32.max - 1))")
    }

    guard let device = MTLCreateSystemDefaultDevice() else {
        throw CLIError.message("No Metal-capable GPU device available")
    }

    let parentByteCount = total * MemoryLayout<UInt32>.stride
    let flagsWordCount = (total + 15) / 16
    let flagsByteCount = max(4, flagsWordCount * MemoryLayout<UInt32>.stride)
    let ioByteCount = total

    let maxBuf = device.maxBufferLength
    if parentByteCount > maxBuf {
        throw CLIError.message(
            "Required label buffer (\(parentByteCount) bytes) exceeds Metal device maxBufferLength (\(maxBuf) bytes)"
        )
    }

    let tStart = CFAbsoluteTimeGetCurrent()

    let library: MTLLibrary
    do {
        library = try device.makeLibrary(source: metalShaderSource, options: nil)
    } catch {
        throw CLIError.message("Failed to compile Metal shaders at runtime: \(error)")
    }

    func makePipeline(_ name: String) throws -> MTLComputePipelineState {
        guard let fn = library.makeFunction(name: name) else {
            throw CLIError.message("Missing Metal kernel function '\(name)'")
        }
        return try device.makeComputePipelineState(function: fn)
    }

    let initPSO = try makePipeline("init_labels")
    let unionPSO = try makePipeline("union_neighbors")
    let flattenPSO = try makePipeline("flatten_labels")
    let markFacesPSO = try makePipeline("mark_faces")
    let classifyPSO = try makePipeline("classify_output")

    guard let commandQueue = device.makeCommandQueue() else {
        throw CLIError.message("Failed to create Metal command queue")
    }

    guard let ioBuffer = device.makeBuffer(length: ioByteCount, options: .storageModeShared),
          let parentBuffer = device.makeBuffer(length: parentByteCount, options: .storageModePrivate),
          let flagsBuffer = device.makeBuffer(length: flagsByteCount, options: .storageModePrivate)
    else {
        throw CLIError.message("Failed to allocate Metal buffers for \(zDim)x\(yDim)x\(xDim) volume")
    }

    let tReadStart = CFAbsoluteTimeGetCurrent()
    try readExactFile(path: inputPath, into: ioBuffer.contents(), expectedBytes: ioByteCount)
    let bytes = UnsafeBufferPointer(start: ioBuffer.contents().assumingMemoryBound(to: UInt8.self), count: ioByteCount)
    if bytes.contains(where: { $0 > 1 }) {
        throw CLIError.message("Expected binary input (0 or 1)")
    }
    let tReadEnd = CFAbsoluteTimeGetCurrent()

    var params = VolumeParams(
        Z: UInt32(zDim),
        Y: UInt32(yDim),
        X: UInt32(xDim),
        XY: UInt32(xy),
        total: UInt32(total),
        flagsCount: UInt32(flagsWordCount)
    )

    guard let cmdBuffer = commandQueue.makeCommandBuffer() else {
        throw CLIError.message("Failed to create Metal command buffer")
    }

    // Zero flags buffer on GPU
    guard let blit = cmdBuffer.makeBlitCommandEncoder() else {
        throw CLIError.message("Failed to create blit command encoder")
    }
    blit.fill(buffer: flagsBuffer, range: 0..<flagsByteCount, value: 0)
    blit.endEncoding()

    // Pass 1: init_labels
    guard let enc1 = cmdBuffer.makeComputeCommandEncoder() else {
        throw CLIError.message("Failed to create compute encoder 1")
    }
    enc1.setComputePipelineState(initPSO)
    enc1.setBuffer(ioBuffer, offset: 0, index: 0)
    enc1.setBuffer(parentBuffer, offset: 0, index: 1)
    enc1.setBytes(&params, length: MemoryLayout<VolumeParams>.size, index: 2)
    dispatch1D(encoder: enc1, pipeline: initPSO, count: total)
    enc1.endEncoding()

    // Pass 2: union_neighbors
    guard let enc2 = cmdBuffer.makeComputeCommandEncoder() else {
        throw CLIError.message("Failed to create compute encoder 2")
    }
    enc2.setComputePipelineState(unionPSO)
    enc2.setBuffer(ioBuffer, offset: 0, index: 0)
    enc2.setBuffer(parentBuffer, offset: 0, index: 1)
    enc2.setBytes(&params, length: MemoryLayout<VolumeParams>.size, index: 2)
    dispatch1D(encoder: enc2, pipeline: unionPSO, count: total)
    enc2.endEncoding()

    // Pass 3: flatten_labels
    guard let enc3 = cmdBuffer.makeComputeCommandEncoder() else {
        throw CLIError.message("Failed to create compute encoder 3")
    }
    enc3.setComputePipelineState(flattenPSO)
    enc3.setBuffer(parentBuffer, offset: 0, index: 0)
    enc3.setBytes(&params, length: MemoryLayout<VolumeParams>.size, index: 1)
    dispatch1D(encoder: enc3, pipeline: flattenPSO, count: total)
    enc3.endEncoding()

    // Pass 4: mark_faces (z = 0 and z = Z - 1)
    guard let enc4 = cmdBuffer.makeComputeCommandEncoder() else {
        throw CLIError.message("Failed to create compute encoder 4")
    }
    enc4.setComputePipelineState(markFacesPSO)
    enc4.setBuffer(parentBuffer, offset: 0, index: 0)
    enc4.setBuffer(flagsBuffer, offset: 0, index: 1)
    enc4.setBytes(&params, length: MemoryLayout<VolumeParams>.size, index: 2)
    dispatch1D(encoder: enc4, pipeline: markFacesPSO, count: xy)
    enc4.endEncoding()

    // Pass 5: classify_output (writes in-place into ioBuffer)
    guard let enc5 = cmdBuffer.makeComputeCommandEncoder() else {
        throw CLIError.message("Failed to create compute encoder 5")
    }
    enc5.setComputePipelineState(classifyPSO)
    enc5.setBuffer(parentBuffer, offset: 0, index: 0)
    enc5.setBuffer(flagsBuffer, offset: 0, index: 1)
    enc5.setBuffer(ioBuffer, offset: 0, index: 2)
    enc5.setBytes(&params, length: MemoryLayout<VolumeParams>.size, index: 3)
    dispatch1D(encoder: enc5, pipeline: classifyPSO, count: total)
    enc5.endEncoding()

    let tGpuStart = CFAbsoluteTimeGetCurrent()
    cmdBuffer.commit()
    cmdBuffer.waitUntilCompleted()
    let tGpuEnd = CFAbsoluteTimeGetCurrent()

    if cmdBuffer.status != .completed {
        let errDesc = cmdBuffer.error?.localizedDescription ?? "unknown Metal execution error"
        throw CLIError.message("Metal command buffer failed (status \(cmdBuffer.status.rawValue)): \(errDesc)")
    }

    let tWriteStart = CFAbsoluteTimeGetCurrent()
    try writeExactFile(path: outputPath, from: ioBuffer.contents(), byteCount: ioByteCount)
    let tWriteEnd = CFAbsoluteTimeGetCurrent()

    if ProcessInfo.processInfo.environment["PORE_METAL_TIMING"] == "1" {
        let compileMs = (tReadStart - tStart) * 1000.0
        let readMs = (tReadEnd - tReadStart) * 1000.0
        let gpuMs = (tGpuEnd - tGpuStart) * 1000.0
        let writeMs = (tWriteEnd - tWriteStart) * 1000.0
        let msg = String(
            format: "[pore-metal] device=%@ shape=%dx%dx%d compile=%.2fms read=%.2fms gpu=%.2fms write=%.2fms\n",
            device.name, zDim, yDim, xDim, compileMs, readMs, gpuMs, writeMs
        )
        FileHandle.standardError.write(Data(msg.utf8))
    }
}

do {
    try run()
} catch let err as CLIError {
    fail(err.description)
} catch {
    fail("Error: \(error.localizedDescription)")
}
