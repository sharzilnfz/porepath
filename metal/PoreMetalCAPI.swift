import Darwin
import Foundation

// C-ABI compatible output statistics struct (matches pore_metal.h)
@frozen
public struct PoreMetalStats {
    public var foreground: UInt64 = 0
    public var spanning: UInt64 = 0
    public var compile_ms: Double = 0
    public var read_ms: Double = 0
    public var gpu_ms: Double = 0
    public var write_ms: Double = 0
    public var slabs: UInt32 = 0
    public var depth: UInt32 = 0
}

private let _verifyStatsLayout: Void = {
    precondition(MemoryLayout<PoreMetalStats>.size == 56)
    precondition(MemoryLayout<PoreMetalStats>.stride == 56)
    precondition(MemoryLayout<PoreMetalStats>.alignment == 8)
    precondition(MemoryLayout<PoreMetalStats>.offset(of: \.foreground) == 0)
    precondition(MemoryLayout<PoreMetalStats>.offset(of: \.spanning) == 8)
    precondition(MemoryLayout<PoreMetalStats>.offset(of: \.compile_ms) == 16)
    precondition(MemoryLayout<PoreMetalStats>.offset(of: \.read_ms) == 24)
    precondition(MemoryLayout<PoreMetalStats>.offset(of: \.gpu_ms) == 32)
    precondition(MemoryLayout<PoreMetalStats>.offset(of: \.write_ms) == 40)
    precondition(MemoryLayout<PoreMetalStats>.offset(of: \.slabs) == 48)
    precondition(MemoryLayout<PoreMetalStats>.offset(of: \.depth) == 52)
}()

private let emptyErrorCString: UnsafePointer<CChar> = {
    let p = UnsafeMutablePointer<CChar>.allocate(capacity: 1)
    p.pointee = 0
    return UnsafePointer(p)
}()

// Thread-local error storage so concurrent threads never clobber or free each other's error strings.
private let lastErrorKey: pthread_key_t = {
    var key = pthread_key_t()
    let rc = pthread_key_create(&key) { ptr in
        free(ptr)
    }
    precondition(rc == 0, "pthread_key_create failed with error \(rc)")
    return key
}()

private func setLastError(_ msg: String) {
    if let old = pthread_getspecific(lastErrorKey) {
        free(old)
    }
    if let dup = strdup(msg) {
        pthread_setspecific(lastErrorKey, dup)
    } else {
        pthread_setspecific(lastErrorKey, nil)
    }
}

private func clearLastError() {
    if let old = pthread_getspecific(lastErrorKey) {
        free(old)
        pthread_setspecific(lastErrorKey, nil)
    }
}

private func handleError(_ error: Error) -> Int32 {
    if let pe = error as? PoreMetalError {
        setLastError(pe.description)
        return pe.code
    }
    setLastError(error.localizedDescription)
    return 5
}

@_cdecl("pore_metal_last_error")
public func pore_metal_last_error() -> UnsafePointer<CChar> {
    if let raw = pthread_getspecific(lastErrorKey) {
        return UnsafePointer(raw.assumingMemoryBound(to: CChar.self))
    }
    return emptyErrorCString
}

@_cdecl("pore_metal_init")
public func pore_metal_init() -> Int32 {
    do {
        _ = try PoreMetalEngine.shared()
        clearLastError()
        return 0
    } catch {
        return handleError(error)
    }
}

private func writeStats(_ ptr: UnsafeMutableRawPointer?, _ res: SolveResult) {
    _ = _verifyStatsLayout
    guard let p = ptr else { return }
    let stats = PoreMetalStats(
        foreground: res.foreground,
        spanning: res.spanning,
        compile_ms: res.compileMs,
        read_ms: res.readMs,
        gpu_ms: res.gpuMs,
        write_ms: res.writeMs,
        slabs: UInt32(res.slabs),
        depth: UInt32(res.depth)
    )
    p.storeBytes(of: stats, as: PoreMetalStats.self)
}

@_cdecl("pore_metal_solve")
public func pore_metal_solve(
    _ inputPath: UnsafePointer<CChar>?,
    _ Z: UInt32,
    _ Y: UInt32,
    _ X: UInt32,
    _ outputPath: UnsafePointer<CChar>?,
    _ depth: UInt32,
    _ outStats: UnsafeMutableRawPointer?
) -> Int32 {
    guard let inC = inputPath, let outC = outputPath else {
        setLastError("input_path and output_path must be non-NULL")
        return 1
    }
    do {
        let (engine, compileMs) = try PoreMetalEngine.shared()
        let res = try engine.solveFile(
            inputPath: String(cString: inC),
            Z: Int(Z),
            Y: Int(Y),
            X: Int(X),
            outputPath: String(cString: outC),
            requestedDepth: Int(depth),
            compileMs: compileMs
        )
        writeStats(outStats, res)
        clearLastError()
        return 0
    } catch {
        return handleError(error)
    }
}

@_cdecl("pore_metal_solve_buffer")
public func pore_metal_solve_buffer(
    _ input: UnsafePointer<UInt8>?,
    _ Z: UInt32,
    _ Y: UInt32,
    _ X: UInt32,
    _ output: UnsafeMutablePointer<UInt8>?,
    _ depth: UInt32,
    _ outStats: UnsafeMutableRawPointer?
) -> Int32 {
    guard let inPtr = input, let outPtr = output else {
        setLastError("input and output pointers must be non-NULL")
        return 1
    }
    do {
        let (engine, compileMs) = try PoreMetalEngine.shared()
        let res = try engine.solveBuffer(
            input: inPtr,
            Z: Int(Z),
            Y: Int(Y),
            X: Int(X),
            output: outPtr,
            requestedDepth: Int(depth),
            compileMs: compileMs
        )
        writeStats(outStats, res)
        clearLastError()
        return 0
    } catch {
        return handleError(error)
    }
}

@_cdecl("pore_metal_solve_bit")
public func pore_metal_solve_bit(
    _ inputPath: UnsafePointer<CChar>?,
    _ Z: UInt32,
    _ Y: UInt32,
    _ X: UInt32,
    _ outputPath: UnsafePointer<CChar>?,
    _ outStats: UnsafeMutableRawPointer?
) -> Int32 {
    guard let inC = inputPath, let outC = outputPath else {
        setLastError("input_path and output_path must be non-NULL")
        return 1
    }
    do {
        let (engine, compileMs) = try PoreMetalEngine.shared()
        let res = try engine.solveBitFile(
            inputPath: String(cString: inC),
            Z: Int(Z),
            Y: Int(Y),
            X: Int(X),
            outputPath: String(cString: outC),
            compileMs: compileMs
        )
        writeStats(outStats, res)
        clearLastError()
        return 0
    } catch {
        return handleError(error)
    }
}

@_cdecl("pore_metal_solve_bit_buffer")
public func pore_metal_solve_bit_buffer(
    _ inputU64: UnsafePointer<UInt64>?,
    _ Z: UInt32,
    _ Y: UInt32,
    _ X: UInt32,
    _ outputU64: UnsafeMutablePointer<UInt64>?,
    _ outStats: UnsafeMutableRawPointer?
) -> Int32 {
    guard let inPtr = inputU64, let outPtr = outputU64 else {
        setLastError("input_u64 and output_u64 pointers must be non-NULL")
        return 1
    }
    do {
        let (engine, compileMs) = try PoreMetalEngine.shared()
        let res = try engine.solveBitBuffer(
            input: inPtr,
            Z: Int(Z),
            Y: Int(Y),
            X: Int(X),
            output: outPtr,
            compileMs: compileMs
        )
        writeStats(outStats, res)
        clearLastError()
        return 0
    } catch {
        return handleError(error)
    }
}

@_cdecl("pore_metal_label_slab")
public func pore_metal_label_slab(
    _ slabInput: UnsafePointer<UInt8>?,
    _ slabZ: UInt32,
    _ Y: UInt32,
    _ X: UInt32,
    _ topFaceOut: UnsafeMutablePointer<UInt32>?,
    _ bottomFaceOut: UnsafeMutablePointer<UInt32>?,
    _ faceRootsOut: UnsafeMutablePointer<UInt32>?,
    _ faceRootsCap: UInt32,
    _ outFaceCount: UnsafeMutablePointer<UInt32>?,
    _ outGpuMs: UnsafeMutablePointer<Double>?
) -> Int32 {
    guard let inPtr = slabInput, let topOut = topFaceOut, let botOut = bottomFaceOut, let countOut = outFaceCount else {
        setLastError("slab_input, top_face_out, bottom_face_out, and out_face_count must be non-NULL")
        return 1
    }
    do {
        let (engine, _) = try PoreMetalEngine.shared()
        let (faceCount, gpuMs) = try engine.labelSlab(
            slabInput: inPtr,
            slabZ: Int(slabZ),
            Y: Int(Y),
            X: Int(X),
            topFaceOut: topOut,
            bottomFaceOut: botOut,
            faceRootsOut: faceRootsOut,
            faceRootsCap: Int(faceRootsCap)
        )
        countOut.pointee = faceCount
        if let ms = outGpuMs {
            ms.pointee = gpuMs
        }
        clearLastError()
        return 0
    } catch {
        return handleError(error)
    }
}

@_cdecl("pore_metal_classify_slab")
public func pore_metal_classify_slab(
    _ slabInput: UnsafePointer<UInt8>?,
    _ slabZ: UInt32,
    _ Y: UInt32,
    _ X: UInt32,
    _ faceRoots: UnsafePointer<UInt32>?,
    _ accepted: UnsafePointer<UInt8>?,
    _ faceCount: UInt32,
    _ output: UnsafeMutablePointer<UInt8>?,
    _ outForeground: UnsafeMutablePointer<UInt64>?,
    _ outSpanning: UnsafeMutablePointer<UInt64>?,
    _ outGpuMs: UnsafeMutablePointer<Double>?
) -> Int32 {
    guard let inPtr = slabInput, let outPtr = output else {
        setLastError("slab_input and output must be non-NULL")
        return 1
    }
    do {
        let (engine, _) = try PoreMetalEngine.shared()
        let (fg, sp, gpuMs) = try engine.classifySlab(
            slabInput: inPtr,
            slabZ: Int(slabZ),
            Y: Int(Y),
            X: Int(X),
            faceRoots: faceRoots,
            accepted: accepted,
            faceCount: Int(faceCount),
            output: outPtr
        )
        if let fgPtr = outForeground { fgPtr.pointee = fg }
        if let spPtr = outSpanning { spPtr.pointee = sp }
        if let msPtr = outGpuMs { msPtr.pointee = gpuMs }
        clearLastError()
        return 0
    } catch {
        return handleError(error)
    }
}
