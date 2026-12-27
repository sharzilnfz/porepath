import Darwin
import Foundation

private func fail(_ message: String) -> Never {
    FileHandle.standardError.write(Data((message + "\n").utf8))
    exit(1)
}

private func printUsage(_ prog: String) {
    print("Usage: \(prog) [--bitpacked] INPUT Z Y X OUTPUT [--depth D] [--json]")
}

private func parsePositiveInt(_ str: String, name: String) throws -> Int {
    guard let val = Int(str), val >= 1 else {
        throw PoreMetalError.invalidArg("Dimension \(name) must be a positive integer, got '\(str)'")
    }
    return val
}

private func parseNonNegativeInt(_ str: String, name: String) throws -> Int {
    guard let val = Int(str), val >= 0 else {
        throw PoreMetalError.invalidArg("Option \(name) must be a non-negative integer, got '\(str)'")
    }
    return val
}

private func jsonEscape(_ s: String) -> String {
    var out = ""
    out.reserveCapacity(s.count)
    for ch in s {
        switch ch {
        case "\"": out += "\\\""
        case "\\": out += "\\\\"
        case "\n": out += "\\n"
        case "\r": out += "\\r"
        case "\t": out += "\\t"
        default: out.append(ch)
        }
    }
    return out
}

private func runCLI() throws {
    let args = CommandLine.arguments
    let prog = args.first ?? "pore-metal"

    var positional: [String] = []
    var requestedDepth = 0
    var emitJSON = false
    var bitpacked = false

    var i = 1
    while i < args.count {
        let arg = args[i]
        if arg == "-h" || arg == "--help" {
            printUsage(prog)
            exit(0)
        } else if arg == "--json" {
            emitJSON = true
            i += 1
        } else if arg == "--bitpacked" {
            bitpacked = true
            i += 1
        } else if arg == "--depth" {
            guard i + 1 < args.count else {
                throw PoreMetalError.invalidArg("--depth requires an integer argument")
            }
            requestedDepth = try parseNonNegativeInt(args[i + 1], name: "--depth")
            i += 2
        } else if arg.hasPrefix("--depth=") {
            let valStr = String(arg.dropFirst("--depth=".count))
            requestedDepth = try parseNonNegativeInt(valStr, name: "--depth")
            i += 1
        } else if arg.hasPrefix("-") {
            throw PoreMetalError.invalidArg("Unknown option '\(arg)'")
        } else {
            positional.append(arg)
            i += 1
        }
    }

    guard positional.count == 5 else {
        fail("Usage: \(prog) [--bitpacked] INPUT Z Y X OUTPUT [--depth D] [--json]")
    }

    if bitpacked && requestedDepth > 0 {
        throw PoreMetalError.invalidArg("--depth is not supported with --bitpacked")
    }

    let inputPath = positional[0]
    let zDim = try parsePositiveInt(positional[1], name: "Z")
    let yDim = try parsePositiveInt(positional[2], name: "Y")
    let xDim = try parsePositiveInt(positional[3], name: "X")
    let outputPath = positional[4]

    let (engine, compileMs) = try PoreMetalEngine.shared()
    let res: SolveResult
    if bitpacked {
        res = try engine.solveBitFile(
            inputPath: inputPath,
            Z: zDim,
            Y: yDim,
            X: xDim,
            outputPath: outputPath,
            compileMs: compileMs
        )
    } else {
        res = try engine.solveFile(
            inputPath: inputPath,
            Z: zDim,
            Y: yDim,
            X: xDim,
            outputPath: outputPath,
            requestedDepth: requestedDepth,
            compileMs: compileMs
        )
    }

    if emitJSON {
        let json = String(
            format: "{\"device\":\"%@\",\"shape\":[%d,%d,%d],\"foreground\":%llu,\"spanning\":%llu,\"compile_ms\":%.3f,\"read_ms\":%.3f,\"gpu_ms\":%.3f,\"write_ms\":%.3f,\"slabs\":%d,\"depth\":%d}\n",
            jsonEscape(res.deviceName),
            res.Z, res.Y, res.X,
            res.foreground, res.spanning,
            res.compileMs, res.readMs, res.gpuMs, res.writeMs,
            res.slabs, res.depth
        )
        FileHandle.standardOutput.write(Data(json.utf8))
    }

    if ProcessInfo.processInfo.environment["PORE_METAL_TIMING"] == "1" {
        let msg = String(
            format: "[pore-metal] device=%@ shape=%dx%dx%d slabs=%d depth=%d compile=%.2fms read=%.2fms gpu=%.2fms write=%.2fms fg=%llu span=%llu\n",
            res.deviceName, res.Z, res.Y, res.X, res.slabs, res.depth,
            res.compileMs, res.readMs, res.gpuMs, res.writeMs,
            res.foreground, res.spanning
        )
        FileHandle.standardError.write(Data(msg.utf8))
    }
}

do {
    try runCLI()
} catch let err as PoreMetalError {
    fail("Error: \(err.description)")
} catch {
    fail("Error: \(error.localizedDescription)")
}
