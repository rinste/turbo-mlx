import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers

/// A picture as Draw Things' gRPC server carries it: 68 bytes of header (17 numbers of 32 bits:
/// how the values are packed, where they live, their layout, their kind, a spare one, then the
/// sizes: 1, height, width, channels) and the values, from -1 to 1, as half floats, row by row.
/// With Response Compression on in Draw Things the values come packed (`Fpzip`) as floats.
nonisolated enum DrawThingsTensor {
    struct Unreadable: Error {}

    static let headerSize = 68
    /// The first number of a header whose values are packed with fpzip.
    static let packed: UInt32 = 0xf7217
    /// The kind of the values: half floats.
    private static let halfFloats: UInt32 = 0x20000

    /// What a tensor holds: its sizes and its values as floats.
    struct Values {
        var height: Int
        var width: Int
        var channels: Int
        var floats: [Float]
    }

    static func values(_ data: Data) throws -> Values {
        guard data.count > headerSize else { throw Unreadable() }
        let header: [UInt32] = data.prefix(headerSize).withUnsafeBytes { raw in
            (0..<17).map { UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: $0 * 4, as: UInt32.self)) }
        }
        let height = Int(header[6]), width = Int(header[7]), channels = Int(header[8])
        let count = height * width * channels
        guard header[5] == 1, height > 0, width > 0, channels > 0, count <= 1 << 28 else { throw Unreadable() }
        let body = data.dropFirst(headerSize)
        if header[0] == packed {
            let floats = try Fpzip.floats(Data(body))
            guard floats.count == count else { throw Unreadable() }
            return Values(height: height, width: width, channels: channels, floats: floats)
        }
        guard header[0] == 0, header[3] == halfFloats, body.count >= count * 2 else { throw Unreadable() }
        let floats: [Float] = body.withUnsafeBytes { raw in
            (0..<count).map { float(half: UInt16(littleEndian: raw.loadUnaligned(fromByteOffset: $0 * 2, as: UInt16.self))) }
        }
        return Values(height: height, width: width, channels: channels, floats: floats)
    }

    /// The picture a tensor of three channels (or four, the last one dropped) holds, as a PNG.
    static func png(_ data: Data) throws -> Data {
        let tensor = try values(data)
        guard tensor.channels == 3 || tensor.channels == 4 else { throw Unreadable() }
        var pixels = [UInt8](repeating: 255, count: tensor.width * tensor.height * 4)
        tensor.floats.withUnsafeBufferPointer { floats in
            for i in 0..<(tensor.width * tensor.height) {
                for c in 0..<3 {
                    let v = floats[i * tensor.channels + c]
                    pixels[i * 4 + c] = UInt8(max(0, min(255, ((v.isNaN ? 0 : v) + 1) * 127.5)).rounded())
                }
            }
        }
        guard let provider = CGDataProvider(data: Data(pixels) as CFData),
              let image = CGImage(width: tensor.width, height: tensor.height, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: tensor.width * 4,
                                  space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
                                  provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent) else { throw Unreadable() }
        let out = NSMutableData()
        guard let destination = CGImageDestinationCreateWithData(out, UTType.png.identifier as CFString, 1, nil) else { throw Unreadable() }
        CGImageDestinationAddImage(destination, image, nil)
        guard CGImageDestinationFinalize(destination) else { throw Unreadable() }
        return out as Data
    }

    /// A picture as a tensor, at `width` × `height`, its values not packed: what a picture the
    /// reference image is sent as.
    static func tensor(_ image: CGImage, width: Int, height: Int) throws -> Data {
        var pixels = [UInt8](repeating: 0, count: width * height * 4)
        guard let context = CGContext(data: &pixels, width: width, height: height, bitsPerComponent: 8, bytesPerRow: width * 4,
                                      space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) else { throw Unreadable() }
        context.interpolationQuality = .high
        context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
        var data = Data(capacity: headerSize + width * height * 6)
        for number in [0, 1, 2, halfFloats, 0, 1, UInt32(height), UInt32(width), 3, 0, 0, 0, 0, 0, 0, 0, 0] as [UInt32] {
            withUnsafeBytes(of: number.littleEndian) { data.append(contentsOf: $0) }
        }
        var halves = [UInt16](repeating: 0, count: width * height * 3)
        for i in 0..<(width * height) {
            for c in 0..<3 { halves[i * 3 + c] = half(float: Float(pixels[i * 4 + c]) / 127.5 - 1).littleEndian }
        }
        halves.withUnsafeBytes { data.append(contentsOf: $0) }
        return data
    }

    static func float(half h: UInt16) -> Float {
        let sign = UInt32(h & 0x8000) << 16
        let exponent = UInt32(h >> 10) & 0x1f
        let fraction = UInt32(h & 0x3ff)
        if exponent == 0 {
            if fraction == 0 { return Float(bitPattern: sign) }
            // A number too small for the usual form: its fraction moved up until it fits.
            var e: UInt32 = 113, f = fraction
            while f & 0x400 == 0 { f <<= 1; e -= 1 }
            return Float(bitPattern: sign | (e << 23) | ((f & 0x3ff) << 13))
        }
        if exponent == 31 { return Float(bitPattern: sign | 0x7f80_0000 | (fraction << 13)) }
        return Float(bitPattern: sign | ((exponent + 112) << 23) | (fraction << 13))
    }

    static func half(float value: Float) -> UInt16 {
        let bits = value.bitPattern
        let sign = UInt16((bits >> 16) & 0x8000)
        let exponent = Int((bits >> 23) & 0xff) - 127 + 15
        let fraction = bits & 0x7f_ffff
        if exponent <= 0 {
            if exponent < -10 { return sign }
            let f = (fraction | 0x80_0000) >> UInt32(1 - exponent)
            return sign | UInt16((f + 0x1000) >> 13)
        }
        if exponent >= 31 { return sign | 0x7c00 }
        let rounded = (UInt32(exponent) << 10 | fraction >> 13) + ((fraction & 0x1000) != 0 ? 1 : 0)
        return sign | UInt16(truncatingIfNeeded: rounded)
    }
}

// fpzip's reader below is written after fpzip's source, which comes under this licence; the
// notice goes with the app wherever its other notices go.
//
// BSD 3-Clause License
//
// Copyright (c) 2018-2019, Lawrence Livermore National Security, LLC
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
// * Redistributions of source code must retain the above copyright notice, this
//   list of conditions and the following disclaimer.
//
// * Redistributions in binary form must reproduce the above copyright notice,
//   this list of conditions and the following disclaimer in the documentation
//   and/or other materials provided with the distribution.
//
// * Neither the name of the copyright holder nor the names of its
//   contributors may be used to endorse or promote products derived from
//   this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
// DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
// FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
// DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
// SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
// CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
// OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
// OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

/// Reads floats packed with fpzip (LLNL's lossless packing of arrays of floats, BSD 3-Clause,
/// Copyright (c) 2018-2019, Lawrence Livermore National Security, LLC): each value is told from
/// its neighbours already read (those before it along each of three axes), and what is left of
/// it is read from a range coder that learns how often each size of what is left comes. This is
/// its reader alone, for floats, written after its source (read.cpp, pcdecoder, pcmap, front,
/// rcdecoder, rcqsmodel), every step in the order it has there: one changed is a picture of noise.
nonisolated enum Fpzip {
    struct Unreadable: Error {}

    static func floats(_ data: Data) throws -> [Float] {
        try data.withUnsafeBytes { raw -> [Float] in
            var reader = Reader(bytes: raw.bindMemory(to: UInt8.self))
            reader.start()
            // "fpz\0", the format's version (0x0110) and the arithmetic it was packed with.
            guard reader.number(8) == 0x66, reader.number(8) == 0x70, reader.number(8) == 0x7a, reader.number(8) == 0, reader.number(16) == 0x0110 else { throw Unreadable() }
            let arithmetic = reader.number(8)
            guard arithmetic == 1 || arithmetic == 2 else { throw Unreadable() }
            let doubles = reader.number(1) != 0
            let precision = Int(reader.number(7))
            let nx = Int(reader.wide(32)), ny = Int(reader.wide(32)), nz = Int(reader.wide(32)), nf = Int(reader.wide(32))
            let bits = precision == 0 ? 32 : precision
            guard !doubles, bits > 8, bits <= 32, nx > 0, ny > 0, nz > 0, nf > 0, nx * ny * nz * nf <= 1 << 28 else { throw Unreadable() }
            var out = [Float](repeating: 0, count: nx * ny * nz * nf)
            try out.withUnsafeMutableBufferPointer { values in
                for field in 0..<nf {
                    try field3d(&reader, into: values.baseAddress! + field * nx * ny * nz, nx: nx, ny: ny, nz: nz, bits: UInt32(bits), safe: arithmetic == 2)
                }
            }
            guard !reader.failed else { throw Unreadable() }
            return out
        }
    }

    /// One array of three axes: each value from the seven before it, and what the coder says is left.
    private static func field3d(_ reader: inout Reader, into out: UnsafeMutablePointer<Float>, nx: Int, ny: Int, nz: Int, bits: UInt32, safe: Bool) throws {
        var model = Model(symbols: 2 * bits + 1)
        let bias = bits
        let shift = 32 - bits
        @inline(__always) func forward(_ d: Float) -> UInt32 {
            var r = ~d.bitPattern
            r >>= shift
            r ^= (0 &- (r >> (bits - 1))) >> (shift + 1)
            return r
        }
        @inline(__always) func inverse(_ value: UInt32) -> Float {
            var r = value
            r ^= (0 &- (r >> (bits - 1))) >> (shift + 1)
            r = ~r
            r <<= shift
            return Float(bitPattern: r)
        }
        // The front: the values read last, as far back as one plane, one row and one value.
        let dx = 1, dy = nx + 1, dz = dy * (ny + 1)
        var mask = dx + dy + dz - 1
        while mask & (mask + 1) != 0 { mask |= mask + 1 }
        let front = UnsafeMutablePointer<Float>.allocate(capacity: mask + 1)
        front.initialize(repeating: 0, count: mask + 1)
        defer { front.deallocate() }
        var at = 0
        @inline(__always) func push(_ value: Float, _ times: Int) {
            for _ in 0..<times { front[at & mask] = value; at &+= 1 }
        }
        @inline(__always) func seen(_ x: Int, _ y: Int, _ z: Int) -> Float { front[(at &- dx * x &- dy * y &- dz * z) & mask] }
        var written = 0
        push(0, dz)
        for _ in 0..<nz {
            push(0, dy)
            for _ in 0..<ny {
                push(0, dx)
                for _ in 0..<nx {
                    var p: Float
                    if safe {
                        p = seen(1, 1, 1)
                        p += seen(1, 0, 0)
                        p -= seen(0, 1, 1)
                        p += seen(0, 1, 0)
                        p -= seen(1, 0, 1)
                        p += seen(0, 0, 1)
                        p -= seen(1, 1, 0)
                    } else {
                        p = seen(1, 0, 0) - seen(0, 1, 1)
                        p += seen(0, 1, 0)
                        p -= seen(1, 0, 1)
                        p += seen(0, 0, 1)
                        p -= seen(1, 1, 0)
                        p += seen(1, 1, 1)
                    }
                    let symbol = reader.symbol(&model)
                    let value: Float
                    if symbol > bias {
                        let k = symbol - bias - 1
                        let d = (UInt32(1) << k) &+ reader.wide(k)
                        value = inverse(forward(p) &+ d)
                    } else if symbol < bias {
                        let k = bias - 1 - symbol
                        let d = (UInt32(1) << k) &+ reader.wide(k)
                        value = inverse(forward(p) &- d)
                    } else {
                        value = Float(bitPattern: (p.bitPattern >> shift) << shift)
                    }
                    out[written] = value
                    written += 1
                    push(value, 1)
                    if reader.failed { throw Unreadable() }
                }
            }
        }
    }

    /// The range coder's reader.
    private struct Reader {
        let bytes: UnsafeBufferPointer<UInt8>
        var position = 0
        var failed = false
        var low: UInt32 = 0
        var range: UInt32 = .max
        var code: UInt32 = 0

        init(bytes: UnsafeBufferPointer<UInt8>) { self.bytes = bytes }

        mutating func start() { take(4) }

        private mutating func take(_ count: Int) {
            for _ in 0..<count {
                var byte: UInt32 = 0
                if position < bytes.count { byte = UInt32(bytes[position]) } else if position > bytes.count + 8 { failed = true }
                position += 1
                code = (code << 8) | byte
                low <<= 8
            }
        }

        private mutating func normalize() {
            while (low ^ (low &+ range)) >> 24 == 0 {
                take(1)
                range <<= 8
            }
            if range >> 16 == 0 {
                take(2)
                range = 0 &- low
            }
        }

        /// A number of up to 16 bits.
        mutating func number(_ bits: UInt32) -> UInt32 {
            range >>= bits
            guard range != 0 else { failed = true; return 0 }
            let s = (code &- low) / range
            low = low &+ range &* s
            normalize()
            return s
        }

        /// A number of up to 32 bits: its low 16 first.
        mutating func wide(_ bits: UInt32) -> UInt32 {
            guard bits > 16 else { return number(bits) }
            let lowPart = number(16)
            return (number(bits - 16) << 16) &+ lowPart
        }

        mutating func symbol(_ model: inout Model) -> UInt32 {
            range >>= Model.bits
            guard range != 0 else { failed = true; return 0 }
            var l = (code &- low) / range
            var r: UInt32 = 0
            let s = model.decode(&l, &r)
            low = low &+ range &* l
            range = range &* r
            normalize()
            return s
        }
    }

    /// How often each symbol came so far, brought up to date every so many symbols.
    private struct Model {
        static let bits: UInt32 = 16
        private static let tableShift: UInt32 = 7
        private static let targetRescale: UInt32 = 0x400
        let symbols: Int
        private var left: UInt32 = 0
        private var more: UInt32 = 0
        private var incr: UInt32 = 0
        private var rescale: UInt32
        private var symf: [UInt32]
        private var cumf: [UInt32]
        private var search: [UInt32]
        private let searchShift: UInt32 = Model.bits - Model.tableShift

        init(symbols count: UInt32) {
            symbols = Int(count)
            symf = [UInt32](repeating: 0, count: symbols + 1)
            cumf = [UInt32](repeating: 0, count: symbols + 1)
            cumf[symbols] = 1 << Model.bits
            search = [UInt32](repeating: 0, count: (1 << Int(Model.tableShift)) + 1)
            rescale = (count >> 4) | 2
            let f = cumf[symbols] / count, m = Int(cumf[symbols] % count)
            for i in 0..<symbols { symf[i] = i < m ? f + 1 : f }
            update()
        }

        mutating func decode(_ l: inout UInt32, _ r: inout UInt32) -> UInt32 {
            let i = min(Int(l >> searchShift), search.count - 2)
            var s = Int(search[i])
            var h = Int(search[i + 1]) + 1
            while s + 1 < h {
                let m = (s + h) / 2
                if l < cumf[m] { h = m } else { s = m }
            }
            l = cumf[s]
            r = cumf[s + 1] &- l
            if left == 0 { update() }
            left -= 1
            symf[s] = symf[s] &+ incr
            return UInt32(s)
        }

        private mutating func update() {
            if more != 0 {
                left = more
                more = 0
                incr += 1
                return
            }
            if rescale != Model.targetRescale { rescale = min(rescale * 2, Model.targetRescale) }
            var cf = cumf[symbols]
            var count = cf
            for i in stride(from: symbols - 1, through: 0, by: -1) {
                var sf = symf[i]
                cf = cf &- sf
                cumf[i] = cf
                sf = (sf >> 1) | 1
                count = count &- sf
                symf[i] = sf
            }
            incr = count / rescale
            more = count % rescale
            left = rescale - more
            var h = UInt32(1) << Model.tableShift
            for i in stride(from: symbols - 1, through: 0, by: -1) {
                var l = cumf[i] >> searchShift
                while l <= h {
                    search[Int(l)] = UInt32(i)
                    l += 1
                }
                h = cumf[i] >> searchShift
            }
        }
    }
}
