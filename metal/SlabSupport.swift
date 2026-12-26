import Darwin
import Foundation
import Metal

public enum PoreMetalError: Error, CustomStringConvertible {
    case invalidArg(String)
    case io(String)
    case nonBinary(String)
    case device(String)
    case runtime(String)

    public var code: Int32 {
        switch self {
        case .invalidArg: return 1
        case .io: return 2
        case .nonBinary: return 3
        case .device: return 4
        case .runtime: return 5
        }
    }

    public var description: String {
        switch self {
        case .invalidArg(let s),
             .io(let s),
             .nonBinary(let s),
             .device(let s),
             .runtime(let s):
            return s
        }
    }
}

public struct SolveResult {
    public var deviceName: String
    public var Z: Int
    public var Y: Int
    public var X: Int
    public var foreground: UInt64
    public var spanning: UInt64
    public var compileMs: Double
    public var readMs: Double
    public var gpuMs: Double
    public var writeMs: Double
    public var slabs: Int
    public var depth: Int
}

struct VolumeShape {
    let Z: Int
    let Y: Int
    let X: Int
    let xy: Int
    let total: Int
}

// Fast open-addressing hash table mapping UInt32 localRoot -> UInt32 compactID (1-based)
struct RootMap {
    private var keys: [UInt32]
    private var vals: [UInt32]
    private var mask: Int
    private(set) var count: Int = 0

    init(initialCapacity: Int = 4096) {
        var cap = 16
        while cap < initialCapacity * 2 { cap <<= 1 }
        self.keys = [UInt32](repeating: 0xFFFFFFFF, count: cap)
        self.vals = [UInt32](repeating: 0, count: cap)
        self.mask = cap - 1
    }

    mutating func reset() {
        _ = keys.withUnsafeMutableBufferPointer { buf in
            memset(buf.baseAddress!, 0xFF, buf.count * MemoryLayout<UInt32>.stride)
        }
        count = 0
    }

    @inline(__always)
    private static func mix(_ k: UInt32) -> Int {
        var h = k
        h ^= h >> 16
        h &*= 0x7feb352d
        h ^= h >> 15
        h &*= 0x846ca68b
        h ^= h >> 16
        return Int(h)
    }

    private mutating func grow() {
        let oldKeys = keys
        let oldVals = vals
        let newCap = oldKeys.count * 2
        keys = [UInt32](repeating: 0xFFFFFFFF, count: newCap)
        vals = [UInt32](repeating: 0, count: newCap)
        mask = newCap - 1
        for i in 0..<oldKeys.count {
            let k = oldKeys[i]
            if k != 0xFFFFFFFF {
                var slot = Self.mix(k) & mask
                while keys[slot] != 0xFFFFFFFF {
                    slot = (slot + 1) & mask
                }
                keys[slot] = k
                vals[slot] = oldVals[i]
            }
        }
    }

    @inline(__always)
    mutating func getOrInsert(_ key: UInt32, nextID: () -> UInt32) -> UInt32 {
        if (count + 1) * 10 >= keys.count * 7 {
            grow()
        }
        var slot = Self.mix(key) & mask
        while true {
            let k = keys[slot]
            if k == key {
                return vals[slot]
            }
            if k == 0xFFFFFFFF {
                let id = nextID()
                keys[slot] = key
                vals[slot] = id
                count += 1
                return id
            }
            slot = (slot + 1) & mask
        }
    }
}

// Fast flat CPU Union-Find for stitching slab boundary faces
private struct FlatUnionFind {
    // 1-based IDs: parent[0] unused
    var parent: [UInt32] = [0]

    mutating func allocateID() -> UInt32 {
        let id = UInt32(parent.count)
        parent.append(id)
        return id
    }

    @inline(__always)
    mutating func find(_ x: UInt32) -> UInt32 {
        var cur = Int(x)
        var p = Int(parent[cur])
        while p != cur {
            let gp = Int(parent[p])
            parent[cur] = UInt32(gp)
            cur = gp
            p = Int(parent[cur])
        }
        return UInt32(cur)
    }

    @inline(__always)
    mutating func unite(_ a: UInt32, _ b: UInt32) {
        let ra = find(a)
        let rb = find(b)
        if ra == rb { return }
        if ra < rb {
            parent[Int(rb)] = ra
        } else {
            parent[Int(ra)] = rb
        }
    }
}

// Cross-slab boundary face stitcher shared by file-backed and in-memory slabbed solves
struct SlabStitcher {
    let numSlabs: Int
    let xy: Int
    private var uf = FlatUnionFind()
    private var rootMap = RootMap(initialCapacity: 4096)
    private var prevBotGlobal: [UInt32]
    private var curTopGlobal: [UInt32]
    private var curBotGlobal: [UInt32]
    private var inletIDs: [UInt32] = []
    private var outletIDs: [UInt32] = []
    private var slabLocalRoots: [[UInt32]]
    private var slabGlobalIDs: [[UInt32]]

    init(numSlabs: Int, xy: Int) {
        self.numSlabs = numSlabs
        self.xy = xy
        self.prevBotGlobal = [UInt32](repeating: 0, count: xy)
        self.curTopGlobal = [UInt32](repeating: 0, count: xy)
        self.curBotGlobal = [UInt32](repeating: 0, count: xy)
        self.slabLocalRoots = Array(repeating: [], count: numSlabs)
        self.slabGlobalIDs = Array(repeating: [], count: numSlabs)
    }

    private static func compactFace(
        _ facePtr: UnsafePointer<UInt32>,
        xy: Int,
        rootMap: inout RootMap,
        uf: inout FlatUnionFind,
        into outGlobal: inout [UInt32],
        localRoots: inout [UInt32],
        globalIDs: inout [UInt32]
    ) {
        outGlobal.withUnsafeMutableBufferPointer { dst in
            for i in 0..<xy {
                let lr = facePtr[i]
                if lr == 0xFFFFFFFF {
                    dst[i] = 0
                } else {
                    dst[i] = rootMap.getOrInsert(lr) {
                        let newID = uf.allocateID()
                        localRoots.append(lr)
                        globalIDs.append(newID)
                        return newID
                    }
                }
            }
        }
    }

    mutating func ingestSlab(
        _ s: Int,
        topPtr: UnsafePointer<UInt32>,
        botPtr: UnsafePointer<UInt32>
    ) {
        rootMap.reset()
        var localRoots: [UInt32] = []
        var globalIDs: [UInt32] = []

        Self.compactFace(
            topPtr, xy: xy, rootMap: &rootMap, uf: &uf,
            into: &curTopGlobal, localRoots: &localRoots, globalIDs: &globalIDs
        )

        if s == 0 {
            var seen = Set<UInt32>()
            for gid in curTopGlobal where gid != 0 && seen.insert(gid).inserted {
                inletIDs.append(gid)
            }
        } else {
            prevBotGlobal.withUnsafeBufferPointer { prevBot in
                curTopGlobal.withUnsafeBufferPointer { curTop in
                    for i in 0..<xy {
                        let a = prevBot[i]
                        let b = curTop[i]
                        if a != 0 && b != 0 {
                            uf.unite(a, b)
                        }
                    }
                }
            }
        }

        Self.compactFace(
            botPtr, xy: xy, rootMap: &rootMap, uf: &uf,
            into: &curBotGlobal, localRoots: &localRoots, globalIDs: &globalIDs
        )

        if s == numSlabs - 1 {
            var seen = Set<UInt32>()
            for gid in curBotGlobal where gid != 0 && seen.insert(gid).inserted {
                outletIDs.append(gid)
            }
        }

        swap(&prevBotGlobal, &curBotGlobal)
        slabLocalRoots[s] = localRoots
        slabGlobalIDs[s] = globalIDs
    }

    mutating func resolveSpanningLocalRoots() -> (perSlab: [[UInt32]], maxCount: Int) {
        var inletRoots = Set<UInt32>()
        inletRoots.reserveCapacity(inletIDs.count)
        for id in inletIDs {
            inletRoots.insert(uf.find(id))
        }
        var spanningRoots = Set<UInt32>()
        for id in outletIDs {
            let r = uf.find(id)
            if inletRoots.contains(r) {
                spanningRoots.insert(r)
            }
        }

        var perSlab: [[UInt32]] = Array(repeating: [], count: numSlabs)
        var maxCount = 0
        for s in 0..<numSlabs {
            let lrs = slabLocalRoots[s]
            let gids = slabGlobalIDs[s]
            var accepted: [UInt32] = []
            for i in 0..<lrs.count where spanningRoots.contains(uf.find(gids[i])) {
                accepted.append(lrs[i])
            }
            perSlab[s] = accepted
            if accepted.count > maxCount { maxCount = accepted.count }
        }
        slabLocalRoots.removeAll()
        slabGlobalIDs.removeAll()
        return (perSlab, maxCount)
    }
}

// RAII wrapper for read-only mmap'd input file
final class MappedInputFile {
    let fd: Int32
    let dev: dev_t
    let ino: ino_t
    let ptr: UnsafeMutableRawPointer
    let size: Int
    let pageSize: Int

    init(path: String, expectedBytes: Int) throws {
        let fd = open(path, O_RDONLY)
        if fd < 0 {
            throw PoreMetalError.io("Cannot open input file '\(path)': \(String(cString: strerror(errno)))")
        }
        var st = stat()
        if fstat(fd, &st) != 0 {
            let err = errno
            close(fd)
            throw PoreMetalError.io("Cannot stat input file '\(path)': \(String(cString: strerror(err)))")
        }
        let fileSize = Int(st.st_size)
        if fileSize != expectedBytes {
            close(fd)
            throw PoreMetalError.io(
                "Input file size (\(fileSize) bytes) does not match Z*Y*X (\(expectedBytes) bytes)"
            )
        }
        let mapped = mmap(nil, fileSize, PROT_READ, MAP_PRIVATE, fd, 0)
        if mapped == MAP_FAILED || mapped == nil {
            let err = errno
            close(fd)
            throw PoreMetalError.io("mmap failed on '\(path)': \(String(cString: strerror(err)))")
        }
        madvise(mapped!, fileSize, MADV_SEQUENTIAL)
        self.fd = fd
        self.dev = st.st_dev
        self.ino = st.st_ino
        self.ptr = mapped!
        self.size = fileSize
        self.pageSize = Int(getpagesize())
    }

    func makeZeroCopyBuffer(device: MTLDevice, byteOffset: Int, byteLength: Int) -> (MTLBuffer, UInt32)? {
        let alignedStart = byteOffset & ~(pageSize - 1)
        let pad = byteOffset - alignedStart
        let alignedLen = ((pad + byteLength) + pageSize - 1) & ~(pageSize - 1)
        guard alignedLen <= device.maxBufferLength else { return nil }
        guard let buf = device.makeBuffer(
            bytesNoCopy: ptr.advanced(by: alignedStart),
            length: alignedLen,
            options: .storageModeShared,
            deallocator: nil
        ) else {
            return nil
        }
        return (buf, UInt32(pad))
    }

    func adviseDontNeed(byteOffset: Int, byteLength: Int) {
        let alignedStart = (byteOffset + pageSize - 1) & ~(pageSize - 1)
        let end = (byteOffset + byteLength) & ~(pageSize - 1)
        if end > alignedStart {
            madvise(ptr.advanced(by: alignedStart), end - alignedStart, MADV_DONTNEED)
        }
    }

    deinit {
        munmap(ptr, size)
        close(fd)
    }
}

enum SlabSource {
    case mapped(MappedInputFile)
    case pointer(UnsafePointer<UInt8>)

    func adviseDontNeed(byteOffset: Int, byteLength: Int) {
        if case .mapped(let mapped) = self {
            mapped.adviseDontNeed(byteOffset: byteOffset, byteLength: byteLength)
        }
    }
}

enum SlabSink {
    case file(Int32, String)
    case pointer(UnsafeMutablePointer<UInt8>)

    func closeIfFile() {
        if case .file(let fd, _) = self {
            close(fd)
        }
    }
}

final class WriteErrorBox: @unchecked Sendable {
    private let lock = NSLock()
    private var error: Error?

    func get() -> Error? {
        lock.lock()
        defer { lock.unlock() }
        return error
    }

    func recordIfFirst(_ err: Error) {
        lock.lock()
        if error == nil { error = err }
        lock.unlock()
    }
}

func checkDistinctPaths(inputPath: String, outputPath: String) throws {
    var inSt = stat()
    guard stat(inputPath, &inSt) == 0 else { return }
    var outSt = stat()
    if stat(outputPath, &outSt) == 0 && inSt.st_dev == outSt.st_dev && inSt.st_ino == outSt.st_ino {
        throw PoreMetalError.invalidArg("Input and output must refer to distinct files")
    }
}

func openOutputFD(path: String, distinctFrom mapped: MappedInputFile, expectedBytes: Int) throws -> Int32 {
    var preSt = stat()
    if stat(path, &preSt) == 0 && preSt.st_dev == mapped.dev && preSt.st_ino == mapped.ino {
        throw PoreMetalError.invalidArg("Input and output must refer to distinct files")
    }
    let fd = open(path, O_WRONLY | O_CREAT, 0o644)
    if fd < 0 {
        throw PoreMetalError.io("Cannot open output file '\(path)': \(String(cString: strerror(errno)))")
    }
    var outSt = stat()
    if fstat(fd, &outSt) != 0 {
        let err = errno
        close(fd)
        throw PoreMetalError.io("Cannot stat output file '\(path)': \(String(cString: strerror(err)))")
    }
    if outSt.st_dev == mapped.dev && outSt.st_ino == mapped.ino {
        close(fd)
        throw PoreMetalError.invalidArg("Input and output must refer to distinct files")
    }
    if (outSt.st_mode & S_IFMT) == S_IFREG {
        let curSize = Int(outSt.st_size)
        if curSize > expectedBytes {
            if ftruncate(fd, off_t(expectedBytes)) != 0 {
                let err = errno
                close(fd)
                throw PoreMetalError.io("Cannot truncate output file '\(path)': \(String(cString: strerror(err)))")
            }
        } else if curSize == 0 && expectedBytes >= 4 * 1024 * 1024 {
            var store = fstore_t(
                fst_flags: UInt32(F_ALLOCATEALL),
                fst_posmode: F_PEOFPOSMODE,
                fst_offset: 0,
                fst_length: off_t(expectedBytes),
                fst_bytesalloc: 0
            )
            _ = fcntl(fd, F_PREALLOCATE, &store)
        }
    }
    return fd
}

func writeExactFD(_ fd: Int32, from src: UnsafeRawPointer, byteCount: Int, path: String) throws {
    var offset = 0
    let maxChunk = 64 * 1024 * 1024
    while offset < byteCount {
        let toWrite = min(maxChunk, byteCount - offset)
        let n = write(fd, src.advanced(by: offset), toWrite)
        if n < 0 {
            if errno == EINTR { continue }
            throw PoreMetalError.io("Write failed on '\(path)': \(String(cString: strerror(errno)))")
        }
        if n == 0 {
            throw PoreMetalError.io("Short write (0 bytes) on '\(path)' after \(offset)/\(byteCount) bytes")
        }
        offset += n
    }
}

func validateDims(Z: Int, Y: Int, X: Int, require32BitTotal: Bool = false) throws -> VolumeShape {
    guard Z >= 1 && Y >= 1 && X >= 1 else {
        throw PoreMetalError.invalidArg("Dimensions Z, Y, X must be positive integers")
    }
    let (xy, ov1) = Y.multipliedReportingOverflow(by: X)
    let (total, ov2) = Z.multipliedReportingOverflow(by: xy)
    if ov1 || ov2 {
        throw PoreMetalError.invalidArg("Volume dimensions \(Z)x\(Y)x\(X) overflow 64-bit integer")
    }
    if xy > Int(UInt32.max) - 1 {
        throw PoreMetalError.invalidArg("Single Z-slice area (\(xy)) exceeds 32-bit Metal label limit")
    }
    if require32BitTotal && total > Int(UInt32.max) - 1 {
        throw PoreMetalError.invalidArg("Slab voxel count overflows 32-bit Metal limit")
    }
    return VolumeShape(Z: Z, Y: Y, X: X, xy: xy, total: total)
}
