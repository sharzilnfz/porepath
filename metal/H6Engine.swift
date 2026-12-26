import Darwin
import Foundation
import Metal

struct BitVolumeShape {
    let Z: Int
    let Y: Int
    let X: Int
    let W64: Int
    let W32: Int
    let bitBytes: Int
    let BZ: Int
    let BY: Int
    let BX: Int
    let BXY: Int
    let numBlocks: Int
    let lastMaskLo: UInt32
    let lastMaskHi: UInt32
}

private let kH6MaxNodeIndex = Int(0x3FFF_FFFE) // 30-bit UF node index (bit 31 = multi; keeps 4 * max <= UINT32_MAX)

func validateBitDims(Z: Int, Y: Int, X: Int) throws -> BitVolumeShape {
    guard Z >= 1 && Y >= 1 && X >= 1 else {
        throw PoreMetalError.invalidArg("Dimensions Z, Y, X must be positive integers")
    }
    guard Z <= Int(UInt32.max) && Y <= Int(UInt32.max) && X <= Int(UInt32.max) else {
        throw PoreMetalError.invalidArg("Dimensions Z, Y, X exceed 32-bit range")
    }
    let W64 = (X + 63) / 64
    let W32 = W64 * 2
    let (yw, ov1) = Y.multipliedReportingOverflow(by: W64)
    let (zyw, ov2) = Z.multipliedReportingOverflow(by: yw)
    let (bitBytes, ov3) = zyw.multipliedReportingOverflow(by: 8)
    if ov1 || ov2 || ov3 || zyw * 2 > Int(UInt32.max) {
        throw PoreMetalError.invalidArg("Bit-packed volume dimensions \(Z)x\(Y)x\(X) overflow limits")
    }
    let BZ = (Z + 1) / 2
    let BY = (Y + 1) / 2
    let BX = (X + 1) / 2
    let (bxy, ov4) = BY.multipliedReportingOverflow(by: BX)
    let (numBlocks, ov5) = BZ.multipliedReportingOverflow(by: bxy)
    if ov4 || ov5 || numBlocks > kH6MaxNodeIndex {
        throw PoreMetalError.invalidArg("Block grid \(BZ)x\(BY)x\(BX) exceeds 30-bit H6-BUF limit")
    }
    let rem = X & 63
    let lastWordMask: UInt64 = (rem == 0) ? ~UInt64(0) : ((UInt64(1) << UInt64(rem)) - 1)
    return BitVolumeShape(
        Z: Z, Y: Y, X: X, W64: W64, W32: W32, bitBytes: bitBytes,
        BZ: BZ, BY: BY, BX: BX, BXY: bxy, numBlocks: numBlocks,
        lastMaskLo: UInt32(truncatingIfNeeded: lastWordMask),
        lastMaskHi: UInt32(truncatingIfNeeded: lastWordMask >> 32)
    )
}

extension PoreMetalEngine {
    // -------------------------------------------------------------------------
    // Public Native 1-Bit Entry Points
    // -------------------------------------------------------------------------
    public func solveBitFile(
        inputPath: String, Z: Int, Y: Int, X: Int, outputPath: String, compileMs: Double = 0.0
    ) throws -> SolveResult {
        execLock.lock()
        defer { execLock.unlock() }

        let bshape = try validateBitDims(Z: Z, Y: Y, X: X)
        try checkDistinctPaths(inputPath: inputPath, outputPath: outputPath)

        let tReadStart = CFAbsoluteTimeGetCurrent()
        let mapped = try MappedInputFile(path: inputPath, expectedBytes: bshape.bitBytes)
        let readMs = (CFAbsoluteTimeGetCurrent() - tReadStart) * 1000.0

        guard let (inBuf, inPad) = mapped.makeZeroCopyBuffer(
            device: device, byteOffset: 0, byteLength: bshape.bitBytes
        ) else {
            throw PoreMetalError.device("Failed to wrap bit-packed input in zero-copy Metal buffer")
        }
        precondition(inPad == 0)

        let outBuf = try ensureBuffer(&outputBuffers[0], minBytes: bshape.bitBytes, options: .storageModeShared, label: "bit-output")
        let (fg, sp, gpuMs) = try runH6BitToBit(inBuf: inBuf, outBuf: outBuf, bshape: bshape)

        let tWriteStart = CFAbsoluteTimeGetCurrent()
        let outFD = try openOutputFD(path: outputPath, distinctFrom: mapped, expectedBytes: bshape.bitBytes)
        defer { close(outFD) }
        try writeExactFD(outFD, from: outBuf.contents(), byteCount: bshape.bitBytes, path: outputPath)
        let writeMs = (CFAbsoluteTimeGetCurrent() - tWriteStart) * 1000.0

        return SolveResult(
            deviceName: device.name, Z: Z, Y: Y, X: X,
            foreground: fg, spanning: sp,
            compileMs: compileMs, readMs: readMs, gpuMs: gpuMs, writeMs: writeMs,
            slabs: 1, depth: Z
        )
    }

    public func solveBitBuffer(
        input: UnsafePointer<UInt64>, Z: Int, Y: Int, X: Int, output: UnsafeMutablePointer<UInt64>, compileMs: Double = 0.0
    ) throws -> SolveResult {
        execLock.lock()
        defer { execLock.unlock() }

        let bshape = try validateBitDims(Z: Z, Y: Y, X: X)
        let inBuf = try ensureBuffer(&stagingInputBuffer, minBytes: bshape.bitBytes, options: .storageModeShared, label: "bit-in")
        let tRead0 = CFAbsoluteTimeGetCurrent()
        memcpy(inBuf.contents(), input, bshape.bitBytes)
        let readMs = (CFAbsoluteTimeGetCurrent() - tRead0) * 1000.0

        let outBuf = try ensureBuffer(&outputBuffers[0], minBytes: bshape.bitBytes, options: .storageModeShared, label: "bit-output")
        let (fg, sp, gpuMs) = try runH6BitToBit(inBuf: inBuf, outBuf: outBuf, bshape: bshape)

        let tWrite0 = CFAbsoluteTimeGetCurrent()
        memcpy(output, outBuf.contents(), bshape.bitBytes)
        let writeMs = (CFAbsoluteTimeGetCurrent() - tWrite0) * 1000.0

        return SolveResult(
            deviceName: device.name, Z: Z, Y: Y, X: X,
            foreground: fg, spanning: sp,
            compileMs: compileMs, readMs: readMs, gpuMs: gpuMs, writeMs: writeMs,
            slabs: 1, depth: Z
        )
    }

    // -------------------------------------------------------------------------
    // Core H6-BUF Pipeline (with automatic overflow reallocation)
    // -------------------------------------------------------------------------
    func computeInitialExtraCap(numBlocks: Int) -> Int {
        if let env = ProcessInfo.processInfo.environment["PORE_METAL_H6_EXTRA_CAP"],
           let forced = Int(env), forced >= 0 {
            return min(forced, max(0, kH6MaxNodeIndex - numBlocks))
        }
        let defaultExtra = max(1024, numBlocks / 16)
        if let existing = parentBuffer {
            let existingSlots = existing.length / 4
            if existingSlots > numBlocks + defaultExtra {
                return min(existingSlots - numBlocks, kH6MaxNodeIndex - numBlocks)
            }
        }
        return min(defaultExtra, kH6MaxNodeIndex - numBlocks)
    }

    private func makeH6Params(
        bshape: BitVolumeShape, extraCap: Int, tileRootsCap: Int, bzStart: Int = 0, bzEnd: Int? = nil
    ) -> H6Params {
        H6Params(
            Z: UInt32(bshape.Z), Y: UInt32(bshape.Y), X: UInt32(bshape.X), W32: UInt32(bshape.W32),
            BZ: UInt32(bshape.BZ), BY: UInt32(bshape.BY), BX: UInt32(bshape.BX), BXY: UInt32(bshape.BXY),
            numBlocks: UInt32(bshape.numBlocks), extraCap: UInt32(extraCap),
            tileRootsCap: UInt32(tileRootsCap), bzStart: UInt32(bzStart),
            lastMaskLo: bshape.lastMaskLo, lastMaskHi: bshape.lastMaskHi,
            W64: UInt32(bshape.W64), bzEnd: UInt32(bzEnd ?? bshape.BZ)
        )
    }

    private func encodeH6ZeroBuffers(
        cmdBuffer: MTLCommandBuffer,
        fBuf: MTLBuffer, flagsBytes: Int,
        sBuf: MTLBuffer, spanBitsBytes: Int
    ) throws {
        guard let blit = cmdBuffer.makeBlitCommandEncoder() else {
            throw PoreMetalError.runtime("Failed to create blit encoder")
        }
        blit.fill(buffer: fBuf, range: 0..<flagsBytes, value: 0)
        blit.fill(buffer: sBuf, range: 0..<spanBitsBytes, value: 0)
        blit.endEncoding()
    }

    private func dispatchH6(
        _ enc: MTLComputeCommandEncoder,
        pipeline: MTLComputePipelineState,
        buffers: [MTLBuffer],
        params: inout H6Params,
        grid: MTLSize,
        tg: MTLSize,
        dispatchByThreads: Bool = false
    ) {
        enc.setComputePipelineState(pipeline)
        for (i, buf) in buffers.enumerated() {
            enc.setBuffer(buf, offset: 0, index: i)
        }
        enc.setBytes(&params, length: MemoryLayout<H6Params>.size, index: buffers.count)
        if dispatchByThreads {
            enc.dispatchThreads(grid, threadsPerThreadgroup: tg)
        } else {
            enc.dispatchThreadgroups(grid, threadsPerThreadgroup: tg)
        }
    }

    private func encodeH6Compute(
        cmdBuffer: MTLCommandBuffer,
        pipeline: MTLComputePipelineState,
        buffers: [MTLBuffer],
        params: inout H6Params,
        grid: MTLSize,
        tg: MTLSize,
        dispatchByThreads: Bool,
        label: String
    ) throws {
        guard let enc = cmdBuffer.makeComputeCommandEncoder() else {
            throw PoreMetalError.runtime("Failed to create \(label) encoder")
        }
        dispatchH6(enc, pipeline: pipeline, buffers: buffers, params: &params, grid: grid, tg: tg, dispatchByThreads: dispatchByThreads)
        enc.endEncoding()
    }

    func encodeH6Core(
        enc: MTLComputeCommandEncoder,
        inBuf: MTLBuffer,
        pBuf: MTLBuffer,
        fBuf: MTLBuffer,
        sBuf: MTLBuffer,
        mBuf: MTLBuffer,
        trBuf: MTLBuffer,
        bshape: BitVolumeShape,
        params: inout H6Params
    ) {
        let tgTile = MTLSize(width: kH6TileX, height: kH6TileY, depth: 1)
        let gridTile = MTLSize(
            width: bshape.W64,
            height: (bshape.BY + kH6TileY - 1) / kH6TileY,
            depth: (bshape.BZ + kH6TileZ - 1) / kH6TileZ
        )

        dispatchH6(
            enc, pipeline: pipelines.h6TileLabel,
            buffers: [inBuf, pBuf, mBuf, trBuf, statsBuffer], params: &params,
            grid: gridTile, tg: tgTile
        )

        let seamsY = (bshape.BY - 1) / kH6TileY
        let seamsZ = (bshape.BZ - 1) / kH6TileZ
        let seamsX = (bshape.BX - 1) / kH6TileX

        if seamsY > 0 {
            dispatchH6(
                enc, pipeline: pipelines.h6StitchY,
                buffers: [inBuf, pBuf, statsBuffer], params: &params,
                grid: MTLSize(width: bshape.W64, height: seamsY, depth: (bshape.BZ + 7) / 8),
                tg: MTLSize(width: 32, height: 1, depth: 8)
            )
        }
        if seamsZ > 0 {
            dispatchH6(
                enc, pipeline: pipelines.h6StitchZ,
                buffers: [inBuf, pBuf, statsBuffer], params: &params,
                grid: MTLSize(width: bshape.W64, height: (bshape.BY + 7) / 8, depth: seamsZ),
                tg: MTLSize(width: 32, height: 8, depth: 1)
            )
        }
        if seamsX > 0 {
            dispatchH6(
                enc, pipeline: pipelines.h6StitchX,
                buffers: [inBuf, pBuf, statsBuffer], params: &params,
                grid: MTLSize(width: seamsX, height: (bshape.BY + 31) / 32, depth: (bshape.BZ + 7) / 8),
                tg: MTLSize(width: 32, height: 8, depth: 1)
            )
        }
        dispatchH6(
            enc, pipeline: pipelines.h6StitchMulti,
            buffers: [inBuf, pBuf, mBuf, statsBuffer], params: &params,
            grid: MTLSize(width: 256, height: 1, depth: 1),
            tg: MTLSize(width: 256, height: 1, depth: 1)
        )
        dispatchH6(
            enc, pipeline: pipelines.h6MarkFaces,
            buffers: [inBuf, pBuf, fBuf, statsBuffer], params: &params,
            grid: MTLSize(width: bshape.BX, height: bshape.BY, depth: 1),
            tg: MTLSize(width: 32, height: 8, depth: 1),
            dispatchByThreads: true
        )
        dispatchH6(
            enc, pipeline: pipelines.h6MarkTileRoots,
            buffers: [pBuf, fBuf, sBuf, trBuf, statsBuffer], params: &params,
            grid: MTLSize(width: 256, height: 1, depth: 1),
            tg: MTLSize(width: 256, height: 1, depth: 1)
        )
    }

    func runH6BitToBit(
        inBuf: MTLBuffer,
        outBuf: MTLBuffer,
        bshape: BitVolumeShape
    ) throws -> (foreground: UInt64, spanning: UInt64, gpuMs: Double) {
        var extraCap = computeInitialExtraCap(numBlocks: bshape.numBlocks)
        let tileRootsCap = max(65536, bshape.numBlocks / 16)
        var totalGpuMs = 0.0
        let profile = ProcessInfo.processInfo.environment["PORE_METAL_H6_PROFILE"] == "1"

        for attempt in 0..<2 {
            let totalSlots = bshape.numBlocks + extraCap
            guard totalSlots <= kH6MaxNodeIndex else {
                throw PoreMetalError.device("H6-BUF total UF slots (\(totalSlots)) exceeds 30-bit limit")
            }
            let flagsBytes = max(4, ((totalSlots + 15) / 16) * 4)
            let spanBitsBytes = max(4, ((bshape.numBlocks + 31) / 32) * 4)
            let multiBytes = max(64, ((extraCap / 2) + 1) * 4)
            let pBuf = try ensureBuffer(&parentBuffer, minBytes: totalSlots * 4, options: .storageModePrivate, label: "h6-parent")
            let fBuf = try ensureBuffer(&flagsBuffer, minBytes: flagsBytes, options: .storageModePrivate, label: "h6-flags")
            let sBuf = try ensureBuffer(&h6SpanBitsBuffer, minBytes: spanBitsBytes, options: .storageModePrivate, label: "h6-span-bits")
            let mBuf = try ensureBuffer(&h6MultiBuffer, minBytes: multiBytes, options: .storageModePrivate, label: "h6-multi")
            let trBuf = try ensureBuffer(&h6TileRootsBuffer, minBytes: tileRootsCap * 4, options: .storageModePrivate, label: "h6-tile-roots")

            ensureStatsZeroed()
            var params = makeH6Params(bshape: bshape, extraCap: extraCap, tileRootsCap: tileRootsCap)
            let tg32x8 = MTLSize(width: 32, height: 8, depth: 1)
            let tgTile = MTLSize(width: kH6TileX, height: kH6TileY, depth: 1)
            let gridTile = MTLSize(
                width: bshape.W64,
                height: (bshape.BY + kH6TileY - 1) / kH6TileY,
                depth: (bshape.BZ + kH6TileZ - 1) / kH6TileZ
            )
            let gridClassify = MTLSize(width: bshape.W64, height: (bshape.BY + 7) / 8, depth: (bshape.BZ + 15) / 16)

            if profile {
                func measurePass(_ name: String, _ encode: (MTLCommandBuffer) throws -> Void) throws -> Double {
                    let c = try makeCommandBuffer(name)
                    try encode(c)
                    let ms = try commitAndMeasure(c, context: name)
                    FileHandle.standardError.write(Data(String(format: "  [prof %@] %.2f ms\n", name, ms).utf8))
                    return ms
                }
                totalGpuMs += try measurePass("zero_flags") {
                    try encodeZeroFlags(cmdBuffer: $0, flagsBuffer: fBuf, byteCount: flagsBytes)
                    try encodeZeroFlags(cmdBuffer: $0, flagsBuffer: sBuf, byteCount: spanBitsBytes)
                }
                totalGpuMs += try measurePass("h6_tile_label") {
                    try encodeH6Compute(cmdBuffer: $0, pipeline: pipelines.h6TileLabel, buffers: [inBuf, pBuf, mBuf, trBuf, statsBuffer], params: &params, grid: gridTile, tg: tgTile, dispatchByThreads: false, label: "h6_tile_label")
                }
                let seamsY = (bshape.BY - 1) / kH6TileY
                let seamsZ = (bshape.BZ - 1) / kH6TileZ
                let seamsX = (bshape.BX - 1) / kH6TileX
                if seamsY > 0 {
                    totalGpuMs += try measurePass("h6_stitch_y") {
                        try encodeH6Compute(cmdBuffer: $0, pipeline: pipelines.h6StitchY, buffers: [inBuf, pBuf, statsBuffer], params: &params, grid: MTLSize(width: bshape.W64, height: seamsY, depth: (bshape.BZ + 7) / 8), tg: MTLSize(width: 32, height: 1, depth: 8), dispatchByThreads: false, label: "h6_stitch_y")
                    }
                }
                if seamsZ > 0 {
                    totalGpuMs += try measurePass("h6_stitch_z") {
                        try encodeH6Compute(cmdBuffer: $0, pipeline: pipelines.h6StitchZ, buffers: [inBuf, pBuf, statsBuffer], params: &params, grid: MTLSize(width: bshape.W64, height: (bshape.BY + 7) / 8, depth: seamsZ), tg: MTLSize(width: 32, height: 8, depth: 1), dispatchByThreads: false, label: "h6_stitch_z")
                    }
                }
                if seamsX > 0 {
                    totalGpuMs += try measurePass("h6_stitch_x") {
                        try encodeH6Compute(cmdBuffer: $0, pipeline: pipelines.h6StitchX, buffers: [inBuf, pBuf, statsBuffer], params: &params, grid: MTLSize(width: seamsX, height: (bshape.BY + 31) / 32, depth: (bshape.BZ + 7) / 8), tg: MTLSize(width: 32, height: 8, depth: 1), dispatchByThreads: false, label: "h6_stitch_x")
                    }
                }
                totalGpuMs += try measurePass("h6_stitch_multi") {
                    try encodeH6Compute(cmdBuffer: $0, pipeline: pipelines.h6StitchMulti, buffers: [inBuf, pBuf, mBuf, statsBuffer], params: &params, grid: MTLSize(width: 256, height: 1, depth: 1), tg: MTLSize(width: 256, height: 1, depth: 1), dispatchByThreads: false, label: "h6_stitch_multi")
                }
                totalGpuMs += try measurePass("h6_mark_faces") {
                    try encodeH6Compute(cmdBuffer: $0, pipeline: pipelines.h6MarkFaces, buffers: [inBuf, pBuf, fBuf, statsBuffer], params: &params, grid: MTLSize(width: bshape.BX, height: bshape.BY, depth: 1), tg: tg32x8, dispatchByThreads: true, label: "h6_mark_faces")
                }
                totalGpuMs += try measurePass("h6_mark_tile_roots") {
                    try encodeH6Compute(cmdBuffer: $0, pipeline: pipelines.h6MarkTileRoots, buffers: [pBuf, fBuf, sBuf, trBuf, statsBuffer], params: &params, grid: MTLSize(width: 256, height: 1, depth: 1), tg: MTLSize(width: 256, height: 1, depth: 1), dispatchByThreads: false, label: "h6_mark_tile_roots")
                }
                totalGpuMs += try measurePass("h6_classify_bit") {
                    try encodeH6Compute(cmdBuffer: $0, pipeline: pipelines.h6ClassifyBit, buffers: [inBuf, pBuf, fBuf, sBuf, outBuf, statsBuffer], params: &params, grid: gridClassify, tg: tg32x8, dispatchByThreads: false, label: "h6_classify_bit")
                }
                let sp = statsBuffer.contents().assumingMemoryBound(to: UInt32.self)
                FileHandle.standardError.write(Data("  [prof counts] extra=\(sp[96]) multi=\(sp[128]) tileRoots=\(sp[160])/\(tileRootsCap)\n".utf8))
            } else {
                let cmd = try makeCommandBuffer("h6-bit")
                try encodeH6ZeroBuffers(cmdBuffer: cmd, fBuf: fBuf, flagsBytes: flagsBytes, sBuf: sBuf, spanBitsBytes: spanBitsBytes)
                guard let enc = cmd.makeComputeCommandEncoder() else {
                    throw PoreMetalError.runtime("Failed to create compute encoder for h6-bit")
                }
                encodeH6Core(enc: enc, inBuf: inBuf, pBuf: pBuf, fBuf: fBuf, sBuf: sBuf, mBuf: mBuf, trBuf: trBuf, bshape: bshape, params: &params)
                dispatchH6(
                    enc, pipeline: pipelines.h6ClassifyBit,
                    buffers: [inBuf, pBuf, fBuf, sBuf, outBuf, statsBuffer], params: &params,
                    grid: gridClassify, tg: tg32x8
                )
                enc.endEncoding()
                totalGpuMs += try commitAndMeasure(cmd, context: "h6-bit")
            }

            let st = readH6Stats()
            if st.extraCount <= UInt32(extraCap) {
                return (st.foreground, st.spanning, totalGpuMs)
            }
            if attempt == 1 {
                throw PoreMetalError.runtime("H6-BUF extraCount (\(st.extraCount)) still exceeded extraCap (\(extraCap)) after reallocation")
            }
            let needed = Int(st.extraCount)
            guard bshape.numBlocks + needed <= kH6MaxNodeIndex else {
                throw PoreMetalError.device("H6-BUF required UF slots (\(bshape.numBlocks + needed)) exceeds 30-bit limit")
            }
            extraCap = needed
        }
        fatalError("Unreachable")
    }

    // -------------------------------------------------------------------------
    // H6-BUF Whole-Volume u8 Mode (streamed pack + single-pass H6 + streamed classify)
    // -------------------------------------------------------------------------
    func solveWholeVolumeH6U8(
        source: SlabSource, openSink: () throws -> SlabSink, shape: VolumeShape, compileMs: Double, initialReadMs: Double
    ) throws -> SolveResult {
        let bshape = try validateBitDims(Z: shape.Z, Y: shape.Y, X: shape.X)
        let bitBuf = try ensureBuffer(&h6BitBuffer, minBytes: bshape.bitBytes, options: .storageModePrivate, label: "h6-u8-bit")

        let streamThreshold = 128 * 1024 * 1024
        let useStream = shape.total > streamThreshold
        let tg32x8 = MTLSize(width: 32, height: 8, depth: 1)

        var totalReadMs = initialReadMs
        var totalGpuMs = 0.0
        var totalWriteMs = 0.0

        // Fast single-command-buffer path for <= 128 MiB u8 volumes (font, Berea128, etc.)
        if !useStream {
            let (inBuf, inPad, copyInMs) = try prepareInput(source: source, byteOffset: 0, byteLength: shape.total, label: "u8-input")
            totalReadMs += copyInMs
            let outBuf = try ensureBuffer(&outputBuffers[0], minBytes: shape.total, options: .storageModeShared, label: "u8-output")

            var extraCap = computeInitialExtraCap(numBlocks: bshape.numBlocks)
            let tileRootsCap = max(65536, bshape.numBlocks / 16)
            var finalFg: UInt64 = 0
            var finalSp: UInt64 = 0

            for attempt in 0..<2 {
                let totalSlots = bshape.numBlocks + extraCap
                guard totalSlots <= kH6MaxNodeIndex else {
                    throw PoreMetalError.device("H6-BUF total UF slots (\(totalSlots)) exceeds 30-bit limit")
                }
                let flagsBytes = max(4, ((totalSlots + 15) / 16) * 4)
                let spanBitsBytes = max(4, ((bshape.numBlocks + 31) / 32) * 4)
                let multiBytes = max(64, ((extraCap / 2) + 1) * 4)
                let pBuf = try ensureBuffer(&parentBuffer, minBytes: totalSlots * 4, options: .storageModePrivate, label: "h6-parent")
                let fBuf = try ensureBuffer(&flagsBuffer, minBytes: flagsBytes, options: .storageModePrivate, label: "h6-flags")
                let sBuf = try ensureBuffer(&h6SpanBitsBuffer, minBytes: spanBitsBytes, options: .storageModePrivate, label: "h6-span-bits")
                let mBuf = try ensureBuffer(&h6MultiBuffer, minBytes: multiBytes, options: .storageModePrivate, label: "h6-multi")
                let trBuf = try ensureBuffer(&h6TileRootsBuffer, minBytes: tileRootsCap * 4, options: .storageModePrivate, label: "h6-tile-roots")

                ensureStatsZeroed()
                let cmd = try makeCommandBuffer("h6-u8")
                try encodeH6ZeroBuffers(cmdBuffer: cmd, fBuf: fBuf, flagsBytes: flagsBytes, sBuf: sBuf, spanBitsBytes: spanBitsBytes)
                guard let enc = cmd.makeComputeCommandEncoder() else {
                    throw PoreMetalError.runtime("Failed to create compute encoder for h6-u8")
                }
                if attempt == 0 {
                    var vp = VolumeParams(Z: UInt32(shape.Z), Y: UInt32(shape.Y), X: UInt32(shape.X), XY: UInt32(shape.xy), inputOffset: inPad)
                    var packMeta = SIMD2<UInt32>(UInt32(bshape.W32), 0)
                    enc.setComputePipelineState(pipelines.h6PackU8ToBit)
                    enc.setBuffer(inBuf, offset: 0, index: 0)
                    enc.setBuffer(bitBuf, offset: 0, index: 1)
                    enc.setBuffer(statsBuffer, offset: 0, index: 2)
                    enc.setBytes(&vp, length: MemoryLayout<VolumeParams>.size, index: 3)
                    enc.setBytes(&packMeta, length: MemoryLayout<SIMD2<UInt32>>.size, index: 4)
                    enc.dispatchThreadgroups(
                        MTLSize(width: bshape.W32, height: (shape.Y + 7) / 8, depth: shape.Z),
                        threadsPerThreadgroup: tg32x8
                    )
                }

                var params = makeH6Params(bshape: bshape, extraCap: extraCap, tileRootsCap: tileRootsCap)
                encodeH6Core(enc: enc, inBuf: bitBuf, pBuf: pBuf, fBuf: fBuf, sBuf: sBuf, mBuf: mBuf, trBuf: trBuf, bshape: bshape, params: &params)
                dispatchH6(
                    enc, pipeline: pipelines.h6ClassifyU8,
                    buffers: [bitBuf, pBuf, fBuf, sBuf, outBuf, statsBuffer], params: &params,
                    grid: MTLSize(width: bshape.W64, height: (bshape.BY + 7) / 8, depth: (bshape.BZ + 3) / 4),
                    tg: tg32x8
                )
                enc.endEncoding()

                totalGpuMs += try commitAndMeasure(cmd, context: "h6-u8")
                let st = readH6Stats()
                if st.invalid { throw PoreMetalError.nonBinary("Expected binary input (0 or 1)") }
                if st.extraCount <= UInt32(extraCap) {
                    finalFg = st.foreground
                    finalSp = st.spanning
                    break
                }
                if attempt == 1 {
                    throw PoreMetalError.runtime("H6-BUF extraCount exceeded extraCap after reallocation")
                }
                extraCap = Int(st.extraCount)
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
            totalWriteMs = (CFAbsoluteTimeGetCurrent() - tWriteStart) * 1000.0

            return SolveResult(
                deviceName: device.name, Z: shape.Z, Y: shape.Y, X: shape.X,
                foreground: finalFg, spanning: finalSp,
                compileMs: compileMs, readMs: totalReadMs, gpuMs: totalGpuMs, writeMs: totalWriteMs,
                slabs: 1, depth: shape.Z
            )
        }

        // Streamed whole-volume H6-BUF for large u8 volumes (> 128 MiB, e.g. 537M berea.raw):
        // Keeps peak RAM bounded (~480 MiB vs 1.4 GiB) and overlaps GPU classify with async disk write!
        let targetChunkBytes = 64 * 1024 * 1024
        let rawChunkZ = max(2, min(shape.Z, targetChunkBytes / shape.xy))
        let chunkZ = max(2, rawChunkZ & ~1) // even so chunks align cleanly to 2x2x2 block rows

        // Phase 1: Stream-pack u8 -> 1-bit bitBuf (68 MiB) & validate binary input
        ensureStatsZeroed()
        var zPos = 0
        while zPos < shape.Z {
            let cz = min(chunkZ, shape.Z - zPos)
            let byteOff = zPos * shape.xy
            let byteLen = cz * shape.xy
            let (inBuf, inPad, copyMs) = try prepareInput(source: source, byteOffset: byteOff, byteLength: byteLen, label: "h6-u8-pack")
            totalReadMs += copyMs

            let cmd = try makeCommandBuffer("h6-u8-pack")
            guard let enc = cmd.makeComputeCommandEncoder() else {
                throw PoreMetalError.runtime("Failed to create h6_pack_u8_to_bit encoder")
            }
            var vp = VolumeParams(Z: UInt32(cz), Y: UInt32(shape.Y), X: UInt32(shape.X), XY: UInt32(shape.xy), inputOffset: inPad)
            var packMeta = SIMD2<UInt32>(UInt32(bshape.W32), UInt32(zPos))
            enc.setComputePipelineState(pipelines.h6PackU8ToBit)
            enc.setBuffer(inBuf, offset: 0, index: 0)
            enc.setBuffer(bitBuf, offset: 0, index: 1)
            enc.setBuffer(statsBuffer, offset: 0, index: 2)
            enc.setBytes(&vp, length: MemoryLayout<VolumeParams>.size, index: 3)
            enc.setBytes(&packMeta, length: MemoryLayout<SIMD2<UInt32>>.size, index: 4)
            enc.dispatchThreadgroups(
                MTLSize(width: bshape.W32, height: (shape.Y + 7) / 8, depth: cz),
                threadsPerThreadgroup: tg32x8
            )
            enc.endEncoding()
            totalGpuMs += try commitAndMeasure(cmd, context: "h6-u8-pack")
            source.adviseDontNeed(byteOffset: byteOff, byteLength: byteLen)
            if readH6Stats().invalid {
                throw PoreMetalError.nonBinary("Expected binary input (0 or 1)")
            }
            zPos += cz
        }

        // Phase 2: Whole-volume H6-BUF solve in 1 pass (zero slab stitching!)
        var extraCap = computeInitialExtraCap(numBlocks: bshape.numBlocks)
        let tileRootsCap = max(65536, bshape.numBlocks / 16)
        var finalPBuf: MTLBuffer!
        var finalFBuf: MTLBuffer!
        var finalSBuf: MTLBuffer!

        for attempt in 0..<2 {
            let totalSlots = bshape.numBlocks + extraCap
            guard totalSlots <= kH6MaxNodeIndex else {
                throw PoreMetalError.device("H6-BUF total UF slots (\(totalSlots)) exceeds 30-bit limit")
            }
            let flagsBytes = max(4, ((totalSlots + 15) / 16) * 4)
            let spanBitsBytes = max(4, ((bshape.numBlocks + 31) / 32) * 4)
            let multiBytes = max(64, ((extraCap / 2) + 1) * 4)
            let pBuf = try ensureBuffer(&parentBuffer, minBytes: totalSlots * 4, options: .storageModePrivate, label: "h6-parent")
            let fBuf = try ensureBuffer(&flagsBuffer, minBytes: flagsBytes, options: .storageModePrivate, label: "h6-flags")
            let sBuf = try ensureBuffer(&h6SpanBitsBuffer, minBytes: spanBitsBytes, options: .storageModePrivate, label: "h6-span-bits")
            let mBuf = try ensureBuffer(&h6MultiBuffer, minBytes: multiBytes, options: .storageModePrivate, label: "h6-multi")
            let trBuf = try ensureBuffer(&h6TileRootsBuffer, minBytes: tileRootsCap * 4, options: .storageModePrivate, label: "h6-tile-roots")

            ensureStatsZeroed()
            let cmd = try makeCommandBuffer("h6-u8-core")
            try encodeH6ZeroBuffers(cmdBuffer: cmd, fBuf: fBuf, flagsBytes: flagsBytes, sBuf: sBuf, spanBitsBytes: spanBitsBytes)
            guard let enc = cmd.makeComputeCommandEncoder() else {
                throw PoreMetalError.runtime("Failed to create compute encoder for h6-u8-core")
            }
            var params = makeH6Params(bshape: bshape, extraCap: extraCap, tileRootsCap: tileRootsCap)
            encodeH6Core(enc: enc, inBuf: bitBuf, pBuf: pBuf, fBuf: fBuf, sBuf: sBuf, mBuf: mBuf, trBuf: trBuf, bshape: bshape, params: &params)
            enc.endEncoding()

            totalGpuMs += try commitAndMeasure(cmd, context: "h6-u8-core")
            let st = readH6Stats()
            if st.extraCount <= UInt32(extraCap) {
                finalPBuf = pBuf; finalFBuf = fBuf; finalSBuf = sBuf
                break
            }
            if attempt == 1 {
                throw PoreMetalError.runtime("H6-BUF extraCount exceeded extraCap after reallocation")
            }
            extraCap = Int(st.extraCount)
        }

        // Phase 3: Double-buffered streamed classify -> u8 overlapped with async disk write
        let maxChunkBytes = min(chunkZ, shape.Z) * shape.xy
        let outBufs = [
            try ensureBuffer(&outputBuffers[0], minBytes: maxChunkBytes, options: .storageModeShared, label: "h6-u8-out0"),
            try ensureBuffer(&outputBuffers[1], minBytes: maxChunkBytes, options: .storageModeShared, label: "h6-u8-out1"),
        ]
        let sink = try openSink()
        defer { sink.closeIfFile() }

        let writeQueue = DispatchQueue(label: "porepath.metal.h6u8.writer")
        let slotGroups = [DispatchGroup(), DispatchGroup()]
        defer {
            slotGroups[0].wait()
            slotGroups[1].wait()
        }
        let writeErr = WriteErrorBox()

        var chunkIdx = 0
        zPos = 0
        while zPos < shape.Z {
            let cz = min(chunkZ, shape.Z - zPos)
            let bzStart = zPos / 2
            let bzEnd = min(bshape.BZ, (zPos + cz + 1) / 2)
            let byteOff = zPos * shape.xy
            let byteLen = cz * shape.xy
            let slot = chunkIdx & 1

            if case .file = sink {
                let tw0 = CFAbsoluteTimeGetCurrent()
                slotGroups[slot].wait()
                totalWriteMs += (CFAbsoluteTimeGetCurrent() - tw0) * 1000.0
                if let err = writeErr.get() { throw err }
            }

            let cmd = try makeCommandBuffer("h6-u8-classify")
            guard let enc = cmd.makeComputeCommandEncoder() else {
                throw PoreMetalError.runtime("Failed to create h6_classify_u8 encoder")
            }
            var params = makeH6Params(bshape: bshape, extraCap: extraCap, tileRootsCap: tileRootsCap, bzStart: bzStart, bzEnd: bzEnd)
            dispatchH6(
                enc, pipeline: pipelines.h6ClassifyU8,
                buffers: [bitBuf, finalPBuf, finalFBuf, finalSBuf, outBufs[slot], statsBuffer], params: &params,
                grid: MTLSize(width: bshape.W64, height: (bshape.BY + 7) / 8, depth: ((bzEnd - bzStart) + 3) / 4),
                tg: tg32x8
            )
            enc.endEncoding()
            totalGpuMs += try commitAndMeasure(cmd, context: "h6-u8-classify")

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
                        try writeExactFD(outFD, from: outBuf.contents(), byteCount: byteLen, path: outputPath)
                    } catch {
                        writeErr.recordIfFirst(error)
                    }
                }
            case .pointer(let dst):
                let tw0 = CFAbsoluteTimeGetCurrent()
                memcpy(dst.advanced(by: byteOff), outBufs[slot].contents(), byteLen)
                totalWriteMs += (CFAbsoluteTimeGetCurrent() - tw0) * 1000.0
            }

            zPos += cz
            chunkIdx += 1
        }

        if case .file = sink {
            let twFinal = CFAbsoluteTimeGetCurrent()
            slotGroups[0].wait()
            slotGroups[1].wait()
            totalWriteMs += (CFAbsoluteTimeGetCurrent() - twFinal) * 1000.0
            if let err = writeErr.get() { throw err }
        }

        let finalSt = readH6Stats()
        return SolveResult(
            deviceName: device.name, Z: shape.Z, Y: shape.Y, X: shape.X,
            foreground: finalSt.foreground, spanning: finalSt.spanning,
            compileMs: compileMs, readMs: totalReadMs, gpuMs: totalGpuMs, writeMs: totalWriteMs,
            slabs: 1, depth: shape.Z
        )
    }
}
