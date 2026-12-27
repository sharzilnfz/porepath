import Darwin
import Foundation
import Metal

public final class PoreMetalEngine {
    private static let initLock = NSLock()
    private static var _shared: PoreMetalEngine?

    public static func shared() throws -> (engine: PoreMetalEngine, compileMs: Double) {
        initLock.lock()
        defer { initLock.unlock() }
        if let existing = _shared {
            return (existing, 0.0)
        }
        let (eng, compileMs) = try PoreMetalEngine.create()
        _shared = eng
        return (eng, compileMs)
    }

    public let device: MTLDevice
    let commandQueue: MTLCommandQueue
    let pipelines: MetalPipelines
    let execLock = NSLock()

    // Reusable buffers across persistent dylib calls and slabs
    var parentBuffer: MTLBuffer?
    var flagsBuffer: MTLBuffer?
    var statsBuffer: MTLBuffer
    var stagingInputBuffer: MTLBuffer?
    var h6BitBuffer: MTLBuffer?
    var h6MultiBuffer: MTLBuffer?
    var h6TileRootsBuffer: MTLBuffer?
    var h6SpanBitsBuffer: MTLBuffer?
    var outputBuffers: [MTLBuffer?] = [nil, nil]
    private var topFaceBuffers: [MTLBuffer?] = [nil, nil]
    private var botFaceBuffers: [MTLBuffer?] = [nil, nil]
    private var spanningRootsBuffer: MTLBuffer?

    private static func create() throws -> (PoreMetalEngine, Double) {
        guard let dev = MTLCreateSystemDefaultDevice() else {
            throw PoreMetalError.device("No Metal-capable GPU device available")
        }
        let tCompile0 = CFAbsoluteTimeGetCurrent()
        let pipelines = try buildMetalPipelines(device: dev)
        let simd32Pipelines: [(String, MTLComputePipelineState)] = [
            ("tile_label", pipelines.tileLabel),
            ("stitch_y", pipelines.stitchY),
            ("stitch_z", pipelines.stitchZ),
            ("stitch_x", pipelines.stitchX),
            ("classify_output", pipelines.classifyOutput),
            ("h6_tile_label", pipelines.h6TileLabel),
            ("h6_stitch_y", pipelines.h6StitchY),
            ("h6_stitch_z", pipelines.h6StitchZ),
            ("h6_stitch_x", pipelines.h6StitchX),
            ("h6_classify_bit", pipelines.h6ClassifyBit),
            ("h6_pack_u8_to_bit", pipelines.h6PackU8ToBit),
            ("h6_classify_u8", pipelines.h6ClassifyU8),
        ]
        for (name, pso) in simd32Pipelines {
            guard pso.threadExecutionWidth == 32 else {
                throw PoreMetalError.device(
                    "Unsupported Metal SIMD execution width \(pso.threadExecutionWidth) for '\(name)'; expected 32"
                )
            }
        }
        guard let queue = dev.makeCommandQueue() else {
            throw PoreMetalError.device("Failed to create Metal command queue")
        }
        let compileMs = (CFAbsoluteTimeGetCurrent() - tCompile0) * 1000.0
        guard let sBuf = dev.makeBuffer(length: 1024, options: .storageModeShared) else {
            throw PoreMetalError.device("Failed to allocate stats buffer")
        }
        return (PoreMetalEngine(device: dev, commandQueue: queue, pipelines: pipelines, statsBuffer: sBuf), compileMs)
    }

    private init(device: MTLDevice, commandQueue: MTLCommandQueue, pipelines: MetalPipelines, statsBuffer: MTLBuffer) {
        self.device = device
        self.commandQueue = commandQueue
        self.pipelines = pipelines
        self.statsBuffer = statsBuffer
    }

    func ensureBuffer(_ slot: inout MTLBuffer?, minBytes: Int, options: MTLResourceOptions, label: String) throws -> MTLBuffer {
        let needed = max(64, minBytes)
        if let existing = slot, existing.length >= needed {
            return existing
        }
        slot = nil
        guard needed <= device.maxBufferLength else {
            throw PoreMetalError.device(
                "Requested \(label) buffer (\(needed) bytes) exceeds maxBufferLength (\(device.maxBufferLength))"
            )
        }
        guard let buf = device.makeBuffer(length: needed, options: options) else {
            throw PoreMetalError.device("Failed to allocate \(label) buffer (\(needed) bytes)")
        }
        slot = buf
        return buf
    }

    func prepareInput(
        source: SlabSource,
        byteOffset: Int,
        byteLength: Int,
        label: String
    ) throws -> (buffer: MTLBuffer, offset: UInt32, copyMs: Double) {
        switch source {
        case .mapped(let mapped):
            guard let (buf, pad) = mapped.makeZeroCopyBuffer(
                device: device, byteOffset: byteOffset, byteLength: byteLength
            ) else {
                throw PoreMetalError.device("Failed to wrap \(label) in zero-copy Metal buffer")
            }
            return (buf, pad, 0.0)
        case .pointer(let ptr):
            let buf = try ensureBuffer(&stagingInputBuffer, minBytes: byteLength, options: .storageModeShared, label: label)
            let t0 = CFAbsoluteTimeGetCurrent()
            memcpy(buf.contents(), ptr.advanced(by: byteOffset), byteLength)
            return (buf, 0, (CFAbsoluteTimeGetCurrent() - t0) * 1000.0)
        }
    }

    func ensureStatsZeroed() {
        memset(statsBuffer.contents(), 0, 768)
    }

    func readStats() -> (invalid: Bool, foreground: UInt64, spanning: UInt64) {
        let p = statsBuffer.contents().assumingMemoryBound(to: UInt32.self)
        return (p[0] != 0, (UInt64(p[2]) << 32) | UInt64(p[1]), (UInt64(p[4]) << 32) | UInt64(p[3]))
    }

    func readH6Stats() -> (invalid: Bool, foreground: UInt64, spanning: UInt64, extraCount: UInt32) {
        let p = statsBuffer.contents().assumingMemoryBound(to: UInt32.self)
        return (p[0] != 0, (UInt64(p[33]) << 32) | UInt64(p[32]), (UInt64(p[65]) << 32) | UInt64(p[64]), p[96])
    }

    private func chooseDepth(shape: VolumeShape, requestedDepth: Int) throws -> (depth: Int, useSlabbed: Bool) {
        let maxBuf = Int(device.maxBufferLength)
        let wholeBudgetParent = min(maxBuf, max(256 * 1024 * 1024, Int(device.recommendedMaxWorkingSetSize) / 4))

        if requestedDepth > 0 {
            let d = min(requestedDepth, shape.Z)
            let slabVoxels = d * shape.xy
            if slabVoxels > Int(UInt32.max) - 1 || slabVoxels * 4 > maxBuf {
                throw PoreMetalError.invalidArg(
                    "Slab depth \(d) for \(shape.Y)x\(shape.X) exceeds 32-bit label or Metal maxBufferLength limit"
                )
            }
            return d >= shape.Z ? (shape.Z, false) : (d, true)
        }

        if shape.total <= Int(UInt32.max) - 1 && shape.total * 4 <= wholeBudgetParent {
            return (shape.Z, false)
        }

        let targetVoxels = min(32 * 1024 * 1024, maxBuf / 4)
        let autoD = max(1, min(shape.Z, targetVoxels / shape.xy))
        if autoD * shape.xy > Int(UInt32.max) - 1 || autoD * shape.xy * 4 > maxBuf {
            throw PoreMetalError.invalidArg("Single Z-slice exceeds Metal maxBufferLength (\(maxBuf) bytes)")
        }
        return (autoD, autoD < shape.Z)
    }

    // -------------------------------------------------------------------------
    // Metal Command Encoding Helpers
    // -------------------------------------------------------------------------
    func makeCommandBuffer(_ context: String) throws -> MTLCommandBuffer {
        guard let cmd = commandQueue.makeCommandBuffer() else {
            throw PoreMetalError.runtime("Failed to create command buffer for \(context)")
        }
        return cmd
    }

    func encodeZeroFlags(cmdBuffer: MTLCommandBuffer, flagsBuffer: MTLBuffer, byteCount: Int) throws {
        guard let blit = cmdBuffer.makeBlitCommandEncoder() else {
            throw PoreMetalError.runtime("Failed to create blit encoder")
        }
        blit.fill(buffer: flagsBuffer, range: 0..<byteCount, value: 0)
        blit.endEncoding()
    }

    private func encodeCompute(
        cmdBuffer: MTLCommandBuffer,
        pipeline: MTLComputePipelineState,
        buffers: [MTLBuffer],
        params: inout VolumeParams,
        grid: MTLSize,
        tg: MTLSize,
        dispatchByThreads: Bool,
        label: String
    ) throws {
        guard let enc = cmdBuffer.makeComputeCommandEncoder() else {
            throw PoreMetalError.runtime("Failed to create \(label) encoder")
        }
        enc.setComputePipelineState(pipeline)
        for (i, buf) in buffers.enumerated() {
            enc.setBuffer(buf, offset: 0, index: i)
        }
        enc.setBytes(&params, length: MemoryLayout<VolumeParams>.size, index: buffers.count)
        if dispatchByThreads {
            enc.dispatchThreads(grid, threadsPerThreadgroup: tg)
        } else {
            enc.dispatchThreadgroups(grid, threadsPerThreadgroup: tg)
        }
        enc.endEncoding()
    }

    private func encodeLabeling(cmdBuffer: MTLCommandBuffer, inputBuffer: MTLBuffer, parentBuffer: MTLBuffer, params: inout VolumeParams) throws {
        let Z = Int(params.Z), Y = Int(params.Y), X = Int(params.X)
        try encodeCompute(
            cmdBuffer: cmdBuffer, pipeline: pipelines.tileLabel,
            buffers: [inputBuffer, parentBuffer, statsBuffer], params: &params,
            grid: MTLSize(width: (X + kTileX - 1) / kTileX, height: (Y + kTileY - 1) / kTileY, depth: (Z + kTileZ - 1) / kTileZ),
            tg: MTLSize(width: kTileX, height: kTileY, depth: 1),
            dispatchByThreads: false, label: "tile_label"
        )

        let seamsY = (Y - 1) / kTileY, seamsZ = (Z - 1) / kTileZ, seamsX = (X - 1) / kTileX
        guard seamsY > 0 || seamsZ > 0 || seamsX > 0 else { return }

        guard let encStitch = cmdBuffer.makeComputeCommandEncoder(dispatchType: .concurrent) else {
            throw PoreMetalError.runtime("Failed to create concurrent encoder for stitch")
        }
        func dispatchStitch(_ pipeline: MTLComputePipelineState, grid: MTLSize, tg: MTLSize) {
            encStitch.setComputePipelineState(pipeline)
            encStitch.setBuffer(inputBuffer, offset: 0, index: 0)
            encStitch.setBuffer(parentBuffer, offset: 0, index: 1)
            encStitch.setBytes(&params, length: MemoryLayout<VolumeParams>.size, index: 2)
            encStitch.dispatchThreadgroups(grid, threadsPerThreadgroup: tg)
        }
        if seamsY > 0 {
            dispatchStitch(pipelines.stitchY, grid: MTLSize(width: (X + 31) / 32, height: seamsY, depth: (Z + 7) / 8), tg: MTLSize(width: 32, height: 1, depth: 8))
        }
        if seamsZ > 0 {
            dispatchStitch(pipelines.stitchZ, grid: MTLSize(width: (X + 31) / 32, height: (Y + 7) / 8, depth: seamsZ), tg: MTLSize(width: 32, height: 8, depth: 1))
        }
        if seamsX > 0 {
            dispatchStitch(pipelines.stitchX, grid: MTLSize(width: seamsX, height: (Y + 31) / 32, depth: (Z + 7) / 8), tg: MTLSize(width: 32, height: 8, depth: 1))
        }
        encStitch.endEncoding()
    }

    private func encodeMarkFaces(cmdBuffer: MTLCommandBuffer, inputBuffer: MTLBuffer, parentBuffer: MTLBuffer, flagsBuffer: MTLBuffer, params: inout VolumeParams) throws {
        try encodeCompute(
            cmdBuffer: cmdBuffer, pipeline: pipelines.markFaces,
            buffers: [inputBuffer, parentBuffer, flagsBuffer], params: &params,
            grid: MTLSize(width: Int(params.X), height: Int(params.Y), depth: 1),
            tg: MTLSize(width: 32, height: 8, depth: 1),
            dispatchByThreads: true, label: "mark_faces"
        )
    }

    private func encodeExtractFaces(cmdBuffer: MTLCommandBuffer, inputBuffer: MTLBuffer, parentBuffer: MTLBuffer, topFace: MTLBuffer, botFace: MTLBuffer, params: inout VolumeParams) throws {
        try encodeCompute(
            cmdBuffer: cmdBuffer, pipeline: pipelines.extractFaces,
            buffers: [inputBuffer, parentBuffer, topFace, botFace], params: &params,
            grid: MTLSize(width: Int(params.X), height: Int(params.Y), depth: 1),
            tg: MTLSize(width: 32, height: 8, depth: 1),
            dispatchByThreads: true, label: "extract_faces"
        )
    }

    private func encodeMarkSpanningRoots(cmdBuffer: MTLCommandBuffer, roots: [UInt32], rootsBuffer: MTLBuffer, flagsBuffer: MTLBuffer) throws {
        guard !roots.isEmpty else { return }
        _ = roots.withUnsafeBytes { memcpy(rootsBuffer.contents(), $0.baseAddress!, $0.count) }
        var countU32 = UInt32(roots.count)
        guard let enc = cmdBuffer.makeComputeCommandEncoder() else {
            throw PoreMetalError.runtime("Failed to create mark_spanning_roots encoder")
        }
        enc.setComputePipelineState(pipelines.markSpanningRoots)
        enc.setBuffer(rootsBuffer, offset: 0, index: 0)
        enc.setBuffer(flagsBuffer, offset: 0, index: 1)
        enc.setBytes(&countU32, length: MemoryLayout<UInt32>.size, index: 2)
        let tg = min(pipelines.markSpanningRoots.maxTotalThreadsPerThreadgroup, 256)
        enc.dispatchThreads(MTLSize(width: roots.count, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: tg, height: 1, depth: 1))
        enc.endEncoding()
    }

    private func encodeClassify(cmdBuffer: MTLCommandBuffer, inputBuffer: MTLBuffer, parentBuffer: MTLBuffer, flagsBuffer: MTLBuffer, outputBuffer: MTLBuffer, params: inout VolumeParams) throws {
        try encodeCompute(
            cmdBuffer: cmdBuffer, pipeline: pipelines.classifyOutput,
            buffers: [inputBuffer, parentBuffer, flagsBuffer, outputBuffer, statsBuffer], params: &params,
            grid: MTLSize(width: (Int(params.X) + 31) / 32, height: (Int(params.Y) + 7) / 8, depth: (Int(params.Z) + kTileZ - 1) / kTileZ),
            tg: MTLSize(width: 32, height: 8, depth: 1),
            dispatchByThreads: false, label: "classify"
        )
    }

    private func encodeSlabClassify(
        cmdBuffer: MTLCommandBuffer,
        inputBuffer: MTLBuffer,
        parentBuffer: MTLBuffer,
        flagsBuffer: MTLBuffer,
        outputBuffer: MTLBuffer,
        flagsBytes: Int,
        spanningRoots: [UInt32],
        rootsBuffer: MTLBuffer?,
        params: inout VolumeParams
    ) throws {
        try encodeZeroFlags(cmdBuffer: cmdBuffer, flagsBuffer: flagsBuffer, byteCount: flagsBytes)
        try encodeLabeling(cmdBuffer: cmdBuffer, inputBuffer: inputBuffer, parentBuffer: parentBuffer, params: &params)
        if let rBuf = rootsBuffer {
            try encodeMarkSpanningRoots(cmdBuffer: cmdBuffer, roots: spanningRoots, rootsBuffer: rBuf, flagsBuffer: flagsBuffer)
        }
        try encodeClassify(
            cmdBuffer: cmdBuffer, inputBuffer: inputBuffer, parentBuffer: parentBuffer,
            flagsBuffer: flagsBuffer, outputBuffer: outputBuffer, params: &params
        )
    }

    private func waitAndMeasure(_ cmd: MTLCommandBuffer, submittedAt t0: CFAbsoluteTime, context: String) throws -> Double {
        cmd.waitUntilCompleted()
        let wallMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
        let gpuMs = (cmd.gpuEndTime > cmd.gpuStartTime) ? (cmd.gpuEndTime - cmd.gpuStartTime) * 1000.0 : wallMs
        if cmd.status != .completed {
            throw PoreMetalError.runtime("Metal \(context) failed: \(cmd.error?.localizedDescription ?? "unknown")")
        }
        return gpuMs
    }

    func commitAndMeasure(_ cmd: MTLCommandBuffer, context: String) throws -> Double {
        let t0 = CFAbsoluteTimeGetCurrent()
        cmd.commit()
        return try waitAndMeasure(cmd, submittedAt: t0, context: context)
    }

    // -------------------------------------------------------------------------
    // Public Entry Points (File-to-File and In-Memory Buffer)
    // -------------------------------------------------------------------------
    public func solveFile(
        inputPath: String, Z: Int, Y: Int, X: Int, outputPath: String, requestedDepth: Int = 0, compileMs: Double = 0.0
    ) throws -> SolveResult {
        execLock.lock()
        defer { execLock.unlock() }

        let shape = try validateDims(Z: Z, Y: Y, X: X)
        let (depth, useSlabbed) = try chooseDepth(shape: shape, requestedDepth: requestedDepth)
        try checkDistinctPaths(inputPath: inputPath, outputPath: outputPath)

        let tReadStart = CFAbsoluteTimeGetCurrent()
        let mapped = try MappedInputFile(path: inputPath, expectedBytes: shape.total)
        let readMs = (CFAbsoluteTimeGetCurrent() - tReadStart) * 1000.0

        return try solve(
            source: .mapped(mapped),
            openSink: { .file(try openOutputFD(path: outputPath, distinctFrom: mapped, expectedBytes: shape.total), outputPath) },
            shape: shape, depth: depth, useSlabbed: useSlabbed, requestedDepth: requestedDepth, compileMs: compileMs, initialReadMs: readMs
        )
    }

    public func solveBuffer(
        input: UnsafePointer<UInt8>, Z: Int, Y: Int, X: Int, output: UnsafeMutablePointer<UInt8>, requestedDepth: Int = 0, compileMs: Double = 0.0
    ) throws -> SolveResult {
        execLock.lock()
        defer { execLock.unlock() }

        let shape = try validateDims(Z: Z, Y: Y, X: X)
        let (depth, useSlabbed) = try chooseDepth(shape: shape, requestedDepth: requestedDepth)

        return try solve(
            source: .pointer(input),
            openSink: { .pointer(output) },
            shape: shape, depth: depth, useSlabbed: useSlabbed, requestedDepth: requestedDepth, compileMs: compileMs, initialReadMs: 0.0
        )
    }

    private func solve(
        source: SlabSource,
        openSink: () throws -> SlabSink,
        shape: VolumeShape,
        depth: Int,
        useSlabbed: Bool,
        requestedDepth: Int,
        compileMs: Double,
        initialReadMs: Double
    ) throws -> SolveResult {
        if requestedDepth == 0 {
            let h6Env = ProcessInfo.processInfo.environment["PORE_METAL_H6_U8"]
            let wantH6 = (h6Env == "1") || (h6Env != "0" && shape.total >= 2 * 1024 * 1024)
            if wantH6 && canUseH6WholeVolumeU8(shape: shape) {
                do {
                    return try solveWholeVolumeH6U8(source: source, openSink: openSink, shape: shape, compileMs: compileMs, initialReadMs: initialReadMs)
                } catch PoreMetalError.device where h6Env != "1" {
                    // Fall back to voxel-level whole-volume or slabbed solver on extreme geometry/density.
                }
            }
        }
        if !useSlabbed {
            return try solveWholeVolume(source: source, openSink: openSink, shape: shape, compileMs: compileMs, initialReadMs: initialReadMs)
        }
        return try solveSlabbed(source: source, openSink: openSink, shape: shape, depth: depth, compileMs: compileMs, initialReadMs: initialReadMs)
    }

    private func canUseH6WholeVolumeU8(shape: VolumeShape) -> Bool {
        guard let bshape = try? validateBitDims(Z: shape.Z, Y: shape.Y, X: shape.X) else { return false }
        let maxBuf = Int(device.maxBufferLength)
        let parentEst = (bshape.numBlocks + max(1024, bshape.numBlocks / 16)) * 4
        let outBufBytes: Int
        let outTotalEst: Int
        if shape.total > 128 * 1024 * 1024 {
            let rawChunkZ = max(2, (64 * 1024 * 1024) / max(1, shape.xy))
            let chunkZ = min(shape.Z, max(2, rawChunkZ & ~1))
            let (cb, ov) = chunkZ.multipliedReportingOverflow(by: shape.xy)
            if ov { return false }
            outBufBytes = cb
            let (doubleCb, ov2) = cb.multipliedReportingOverflow(by: 2)
            if ov2 { return false }
            outTotalEst = doubleCb
        } else {
            outBufBytes = shape.total
            outTotalEst = shape.total
        }
        guard parentEst <= maxBuf && bshape.bitBytes <= maxBuf && outBufBytes <= maxBuf else { return false }
        let memBudget = max(512 * 1024 * 1024, Int(device.recommendedMaxWorkingSetSize) / 2)
        return (parentEst + bshape.bitBytes + outTotalEst + 64 * 1024 * 1024) <= memBudget
    }

    // -------------------------------------------------------------------------
    // Unified Whole-Volume Solver
    // -------------------------------------------------------------------------
    private func solveWholeVolume(
        source: SlabSource, openSink: () throws -> SlabSink, shape: VolumeShape, compileMs: Double, initialReadMs: Double
    ) throws -> SolveResult {
        let flagsBytes = max(4, ((shape.total + 15) / 16) * 4)
        let (inBuf, inPad, copyInMs) = try prepareInput(source: source, byteOffset: 0, byteLength: shape.total, label: "input")
        let pBuf = try ensureBuffer(&parentBuffer, minBytes: shape.total * 4, options: .storageModePrivate, label: "parent")
        let fBuf = try ensureBuffer(&flagsBuffer, minBytes: flagsBytes, options: .storageModePrivate, label: "flags")
        let outBuf = try ensureBuffer(&outputBuffers[0], minBytes: shape.total, options: .storageModeShared, label: "output")

        ensureStatsZeroed()

        var params = VolumeParams(Z: UInt32(shape.Z), Y: UInt32(shape.Y), X: UInt32(shape.X), XY: UInt32(shape.xy), inputOffset: inPad)
        let cmd = try makeCommandBuffer("whole-volume")
        try encodeZeroFlags(cmdBuffer: cmd, flagsBuffer: fBuf, byteCount: flagsBytes)
        try encodeLabeling(cmdBuffer: cmd, inputBuffer: inBuf, parentBuffer: pBuf, params: &params)
        try encodeMarkFaces(cmdBuffer: cmd, inputBuffer: inBuf, parentBuffer: pBuf, flagsBuffer: fBuf, params: &params)
        try encodeClassify(cmdBuffer: cmd, inputBuffer: inBuf, parentBuffer: pBuf, flagsBuffer: fBuf, outputBuffer: outBuf, params: &params)

        let gpuMs = try commitAndMeasure(cmd, context: "command buffer")
        let stats = readStats()
        if stats.invalid {
            throw PoreMetalError.nonBinary("Expected binary input (0 or 1)")
        }

        let tWriteStart = CFAbsoluteTimeGetCurrent()
        let sink = try openSink()
        defer { sink.closeIfFile() }
        switch sink {
        case .file(let outFD, let outputPath):
            try writeExactFD(outFD, from: outBuf.contents(), byteCount: shape.total, path: outputPath)
        case .pointer(let dst):
            memcpy(dst, outBuf.contents(), shape.total)
        }
        let writeMs = (CFAbsoluteTimeGetCurrent() - tWriteStart) * 1000.0

        return SolveResult(
            deviceName: device.name, Z: shape.Z, Y: shape.Y, X: shape.X,
            foreground: stats.foreground, spanning: stats.spanning,
            compileMs: compileMs, readMs: initialReadMs + copyInMs, gpuMs: gpuMs, writeMs: writeMs,
            slabs: 1, depth: shape.Z
        )
    }

    // -------------------------------------------------------------------------
    // Unified Slabbed Out-of-Core Solver (double-buffered GPU/CPU and GPU/disk)
    // -------------------------------------------------------------------------
    private func solveSlabbed(
        source: SlabSource, openSink: () throws -> SlabSink, shape: VolumeShape, depth: Int, compileMs: Double, initialReadMs: Double
    ) throws -> SolveResult {
        let numSlabs = (shape.Z + depth - 1) / depth
        let maxSlabVoxels = min(depth, shape.Z) * shape.xy
        let flagsBytes = max(4, ((maxSlabVoxels + 15) / 16) * 4)
        let faceBytes = shape.xy * 4

        let pBuf = try ensureBuffer(&parentBuffer, minBytes: maxSlabVoxels * 4, options: .storageModePrivate, label: "slab-parent")
        let fBuf = try ensureBuffer(&flagsBuffer, minBytes: flagsBytes, options: .storageModePrivate, label: "slab-flags")
        let topBufs = [
            try ensureBuffer(&topFaceBuffers[0], minBytes: faceBytes, options: .storageModeShared, label: "top-face0"),
            try ensureBuffer(&topFaceBuffers[1], minBytes: faceBytes, options: .storageModeShared, label: "top-face1"),
        ]
        let botBufs = [
            try ensureBuffer(&botFaceBuffers[0], minBytes: faceBytes, options: .storageModeShared, label: "bot-face0"),
            try ensureBuffer(&botFaceBuffers[1], minBytes: faceBytes, options: .storageModeShared, label: "bot-face1"),
        ]
        let outBufs = [
            try ensureBuffer(&outputBuffers[0], minBytes: maxSlabVoxels, options: .storageModeShared, label: "slab-out0"),
            try ensureBuffer(&outputBuffers[1], minBytes: maxSlabVoxels, options: .storageModeShared, label: "slab-out1"),
        ]

        var stitcher = SlabStitcher(numSlabs: numSlabs, xy: shape.xy)
        var totalReadMs = initialReadMs
        var totalGpuMs = 0.0
        var totalWriteMs = 0.0

        // Release mapped input pages after Pass 1 only when file exceeds half working set;
        // smaller volumes stay warm in OS page cache for Pass 2 and are released after Pass 2.
        let releaseAfterPass1 = shape.total > Int(device.recommendedMaxWorkingSetSize) / 2

        func submitPass1(_ s: Int) throws -> (cmd: MTLCommandBuffer, t0: CFAbsoluteTime, byteOffset: Int, slabVoxels: Int) {
            let zStart = s * depth
            let slabZ = min(depth, shape.Z - zStart)
            let slabVoxels = slabZ * shape.xy
            let byteOffset = zStart * shape.xy

            let (inBuf, inPad, copyMs) = try prepareInput(
                source: source, byteOffset: byteOffset, byteLength: slabVoxels, label: "slab \(s) pass 1"
            )
            totalReadMs += copyMs
            ensureStatsZeroed()

            var params = VolumeParams(Z: UInt32(slabZ), Y: UInt32(shape.Y), X: UInt32(shape.X), XY: UInt32(shape.xy), inputOffset: inPad)
            let cmd = try makeCommandBuffer("slab \(s) pass 1")
            try encodeLabeling(cmdBuffer: cmd, inputBuffer: inBuf, parentBuffer: pBuf, params: &params)
            let slot = s & 1
            try encodeExtractFaces(cmdBuffer: cmd, inputBuffer: inBuf, parentBuffer: pBuf, topFace: topBufs[slot], botFace: botBufs[slot], params: &params)

            let t0 = CFAbsoluteTimeGetCurrent()
            cmd.commit()
            return (cmd, t0, byteOffset, slabVoxels)
        }

        // ---------------- Pass 1: Pipelined GPU labeling + overlapped CPU face stitching ----------------
        var inflight: (cmd: MTLCommandBuffer, t0: CFAbsoluteTime, byteOffset: Int, slabVoxels: Int)? = try submitPass1(0)
        defer { inflight?.cmd.waitUntilCompleted() }

        for s in 0..<numSlabs {
            let cur = inflight!
            inflight = nil
            totalGpuMs += try waitAndMeasure(cur.cmd, submittedAt: cur.t0, context: "slab \(s) pass 1")
            if readStats().invalid {
                throw PoreMetalError.nonBinary("Expected binary input (0 or 1)")
            }
            if releaseAfterPass1 {
                source.adviseDontNeed(byteOffset: cur.byteOffset, byteLength: cur.slabVoxels)
            }
            if s + 1 < numSlabs {
                inflight = try submitPass1(s + 1)
            }
            let slot = s & 1
            stitcher.ingestSlab(
                s,
                topPtr: topBufs[slot].contents().assumingMemoryBound(to: UInt32.self),
                botPtr: botBufs[slot].contents().assumingMemoryBound(to: UInt32.self)
            )
        }

        // ---------------- Resolve Global Spanning Roots ----------------
        let (slabSpanningLocalRoots, maxSpanningCount) = stitcher.resolveSpanningLocalRoots()
        let rootsBuf: MTLBuffer? = maxSpanningCount > 0
            ? try ensureBuffer(&spanningRootsBuffer, minBytes: maxSpanningCount * 4, options: .storageModeShared, label: "spanning-roots")
            : nil

        // ---------------- Pass 2: Classify each slab & double-buffered stream-write ----------------
        let sink = try openSink()
        defer { sink.closeIfFile() }

        let writeQueue = DispatchQueue(label: "porepath.metal.writer")
        let slotGroups = [DispatchGroup(), DispatchGroup()]
        // Registered AFTER sink.closeIfFile() so LIFO defers drain all in-flight async writes
        // before closing outFD and before releasing execLock on every normal or error path.
        defer {
            slotGroups[0].wait()
            slotGroups[1].wait()
        }
        let writeErr = WriteErrorBox()

        var totalForeground: UInt64 = 0
        var totalSpanning: UInt64 = 0

        for s in 0..<numSlabs {
            let zStart = s * depth
            let slabZ = min(depth, shape.Z - zStart)
            let slabVoxels = slabZ * shape.xy
            let byteOffset = zStart * shape.xy
            let slabFlagsBytes = max(4, ((slabVoxels + 15) / 16) * 4)
            let slot = s & 1

            // Wait only for this slot's previous write (slab s - 2), overlapping GPU(s) with disk(s - 1).
            if case .file = sink {
                let tw0 = CFAbsoluteTimeGetCurrent()
                slotGroups[slot].wait()
                totalWriteMs += (CFAbsoluteTimeGetCurrent() - tw0) * 1000.0
                if let err = writeErr.get() { throw err }
            }

            let (inBuf, inPad, copyMs) = try prepareInput(
                source: source, byteOffset: byteOffset, byteLength: slabVoxels, label: "slab \(s) pass 2"
            )
            totalReadMs += copyMs
            ensureStatsZeroed()

            var params = VolumeParams(Z: UInt32(slabZ), Y: UInt32(shape.Y), X: UInt32(shape.X), XY: UInt32(shape.xy), inputOffset: inPad)
            let cmd = try makeCommandBuffer("slab \(s) pass 2")
            try encodeSlabClassify(
                cmdBuffer: cmd, inputBuffer: inBuf, parentBuffer: pBuf, flagsBuffer: fBuf, outputBuffer: outBufs[slot],
                flagsBytes: slabFlagsBytes, spanningRoots: slabSpanningLocalRoots[s], rootsBuffer: rootsBuf, params: &params
            )

            totalGpuMs += try commitAndMeasure(cmd, context: "slab \(s) pass 2")
            let st = readStats()
            if st.invalid {
                throw PoreMetalError.nonBinary("Expected binary input (0 or 1)")
            }
            totalForeground += st.foreground
            totalSpanning += st.spanning
            source.adviseDontNeed(byteOffset: byteOffset, byteLength: slabVoxels)

            switch sink {
            case .file(let outFD, let outputPath):
                if let err = writeErr.get() { throw err }
                let outBuf = outBufs[slot]
                let group = slotGroups[slot]
                group.enter()
                writeQueue.async {
                    defer { group.leave() }
                    if writeErr.get() != nil { return }
                    do {
                        try writeExactFD(outFD, from: outBuf.contents(), byteCount: slabVoxels, path: outputPath)
                    } catch {
                        writeErr.recordIfFirst(error)
                    }
                }
            case .pointer(let dst):
                let tw0 = CFAbsoluteTimeGetCurrent()
                memcpy(dst.advanced(by: byteOffset), outBufs[slot].contents(), slabVoxels)
                totalWriteMs += (CFAbsoluteTimeGetCurrent() - tw0) * 1000.0
            }
        }

        if case .file = sink {
            let twFinal = CFAbsoluteTimeGetCurrent()
            slotGroups[0].wait()
            slotGroups[1].wait()
            totalWriteMs += (CFAbsoluteTimeGetCurrent() - twFinal) * 1000.0
            if let err = writeErr.get() { throw err }
        }

        return SolveResult(
            deviceName: device.name, Z: shape.Z, Y: shape.Y, X: shape.X,
            foreground: totalForeground, spanning: totalSpanning,
            compileMs: compileMs, readMs: totalReadMs, gpuMs: totalGpuMs, writeMs: totalWriteMs,
            slabs: numSlabs, depth: depth
        )
    }

    // -------------------------------------------------------------------------
    // Hybrid CPU + GPU Single-Slab APIs
    // -------------------------------------------------------------------------
    public func labelSlab(
        slabInput: UnsafePointer<UInt8>, slabZ: Int, Y: Int, X: Int,
        topFaceOut: UnsafeMutablePointer<UInt32>, bottomFaceOut: UnsafeMutablePointer<UInt32>,
        faceRootsOut: UnsafeMutablePointer<UInt32>?, faceRootsCap: Int
    ) throws -> (faceCount: UInt32, gpuMs: Double) {
        execLock.lock()
        defer { execLock.unlock() }

        let shape = try validateDims(Z: slabZ, Y: Y, X: X, require32BitTotal: true)
        let (inBuf, _, _) = try prepareInput(source: .pointer(slabInput), byteOffset: 0, byteLength: shape.total, label: "slab-in")
        let pBuf = try ensureBuffer(&parentBuffer, minBytes: shape.total * 4, options: .storageModePrivate, label: "slab-parent")
        let topBuf = try ensureBuffer(&topFaceBuffers[0], minBytes: shape.xy * 4, options: .storageModeShared, label: "top-face")
        let botBuf = try ensureBuffer(&botFaceBuffers[0], minBytes: shape.xy * 4, options: .storageModeShared, label: "bot-face")

        ensureStatsZeroed()

        var params = VolumeParams(Z: UInt32(shape.Z), Y: UInt32(shape.Y), X: UInt32(shape.X), XY: UInt32(shape.xy), inputOffset: 0)
        let cmd = try makeCommandBuffer("labelSlab")
        try encodeLabeling(cmdBuffer: cmd, inputBuffer: inBuf, parentBuffer: pBuf, params: &params)
        try encodeExtractFaces(cmdBuffer: cmd, inputBuffer: inBuf, parentBuffer: pBuf, topFace: topBuf, botFace: botBuf, params: &params)

        let gpuMs = try commitAndMeasure(cmd, context: "labelSlab")
        if readStats().invalid {
            throw PoreMetalError.nonBinary("Expected binary input (0 or 1)")
        }

        var rootMap = RootMap(initialCapacity: 2048)
        var nextID: UInt32 = 1
        var overflowCap = false

        func compactFace(_ src: UnsafePointer<UInt32>, into dst: UnsafeMutablePointer<UInt32>) {
            for i in 0..<shape.xy {
                let lr = src[i]
                if lr == 0xFFFFFFFF {
                    dst[i] = 0
                } else {
                    dst[i] = rootMap.getOrInsert(lr) {
                        let assigned = nextID
                        nextID += 1
                        if let outRoots = faceRootsOut {
                            let idx = Int(assigned - 1)
                            if idx < faceRootsCap {
                                outRoots[idx] = lr
                            } else {
                                overflowCap = true
                            }
                        }
                        return assigned
                    }
                }
            }
        }

        compactFace(topBuf.contents().assumingMemoryBound(to: UInt32.self), into: topFaceOut)
        compactFace(botBuf.contents().assumingMemoryBound(to: UInt32.self), into: bottomFaceOut)

        if overflowCap {
            throw PoreMetalError.invalidArg(
                "face_roots_out capacity (\(faceRootsCap)) is smaller than distinct face root count (\(nextID - 1))"
            )
        }
        return (nextID - 1, gpuMs)
    }

    public func classifySlab(
        slabInput: UnsafePointer<UInt8>, slabZ: Int, Y: Int, X: Int,
        faceRoots: UnsafePointer<UInt32>?, accepted: UnsafePointer<UInt8>?, faceCount: Int,
        output: UnsafeMutablePointer<UInt8>
    ) throws -> (foreground: UInt64, spanning: UInt64, gpuMs: Double) {
        execLock.lock()
        defer { execLock.unlock() }

        let shape = try validateDims(Z: slabZ, Y: Y, X: X, require32BitTotal: true)

        var acceptedRoots: [UInt32] = []
        if faceCount > 0 {
            guard let fRoots = faceRoots, let acc = accepted else {
                throw PoreMetalError.invalidArg("face_roots and accepted must be non-NULL when face_count > 0")
            }
            acceptedRoots.reserveCapacity(min(faceCount, 1024))
            for k in 1...faceCount where acc[k] != 0 {
                let lr = fRoots[k - 1]
                if lr < UInt32(shape.total) {
                    acceptedRoots.append(lr)
                }
            }
        }

        let flagsBytes = max(4, ((shape.total + 15) / 16) * 4)
        let (inBuf, _, _) = try prepareInput(source: .pointer(slabInput), byteOffset: 0, byteLength: shape.total, label: "slab-in")
        let pBuf = try ensureBuffer(&parentBuffer, minBytes: shape.total * 4, options: .storageModePrivate, label: "slab-parent")
        let fBuf = try ensureBuffer(&flagsBuffer, minBytes: flagsBytes, options: .storageModePrivate, label: "slab-flags")
        let outBuf = try ensureBuffer(&outputBuffers[0], minBytes: shape.total, options: .storageModeShared, label: "slab-out")

        ensureStatsZeroed()

        var params = VolumeParams(Z: UInt32(shape.Z), Y: UInt32(shape.Y), X: UInt32(shape.X), XY: UInt32(shape.xy), inputOffset: 0)
        let cmd = try makeCommandBuffer("classifySlab")
        let rBuf: MTLBuffer? = acceptedRoots.isEmpty
            ? nil
            : try ensureBuffer(&spanningRootsBuffer, minBytes: acceptedRoots.count * 4, options: .storageModeShared, label: "span-roots")
        try encodeSlabClassify(
            cmdBuffer: cmd, inputBuffer: inBuf, parentBuffer: pBuf, flagsBuffer: fBuf, outputBuffer: outBuf,
            flagsBytes: flagsBytes, spanningRoots: acceptedRoots, rootsBuffer: rBuf, params: &params
        )

        let gpuMs = try commitAndMeasure(cmd, context: "classifySlab")
        let st = readStats()
        if st.invalid {
            throw PoreMetalError.nonBinary("Expected binary input (0 or 1)")
        }

        memcpy(output, outBuf.contents(), shape.total)
        return (st.foreground, st.spanning, gpuMs)
    }
}
