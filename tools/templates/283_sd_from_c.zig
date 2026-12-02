//
// ─── Exercise 283: the SD card, from C ────────────────────────────────
//
// The second seam of Part VII: its file system (239) is Zig, running on
// your own machine and calling 238's driver, which is Zig too. On the
// outline's computer they are C, compiled for it, on it. This exercise
// and the next move them there, starting at the bottom: the driver.
//
// What does a driver need from the hardware? A way to move bytes. 238's
// SPI master, put on the bus like 222 put the UART there, is two
// registers:
//
//     0x30000000  write: send this byte (and, at the same time, receive one)
//                 read:  the byte that came back
//     0x30000004  read:  bit 0 = idle, ready for the next byte
//
// Every SPI transfer is an exchange (238), so "send" and "receive" are
// the same act: write a byte, wait for idle, read what came back. That
// is spi_xchg() below, and it is all the hardware this driver ever
// touches. Everything above it is protocol: 238's commands, CRC and
// start token, now in the C your compiler understands, with ints and
// char arrays where the Zig had u7s and [6]u8s.
//
// Two things to watch in this C. There is no `unsigned`: a byte read
// from a `char *` is 0 to 255 here (227 loads it with ldrb), but an int
// shifted right keeps its sign, so mask what you shift. And there are no
// u7s: the CRC is an int that you keep to 7 bits yourself, with `& 127`.
//
// On the machine, the SPI port is a model (the emulator's board hands
// each byte to 238's SdCard), so the tests can read and write the card
// from both sides: C writes, Zig checks; Zig writes, C reads. (In gates
// it would be 238's spi_master on 222's bus; the driver would not
// change, only how long it waits for idle.)
//
// YOUR TASK: in C, the CRC, the command frame, and reading a block.
//
const std = @import("std");

//@export sd_c
/// crc7(bytes, n): 238's crc7, in C. The register starts at 0. For each
/// byte, for each bit from the top (bit 7) down: the bit coming in, and
/// the register's top bit (bit 6); shift the register left, keeping 7
/// bits; if the two bits differed, XOR it with 9.
//⟪
const sd_crc7 =
    \\int crc7(char *bytes, int n) {
    \\    int crc = 0;
    \\    for (int i = 0; i < n; i++) {
    \\        for (int k = 7; k >= 0; k--) {
    \\            int bit = (bytes[i] >> k) & 1;
    \\            int top = (crc >> 6) & 1;
    \\            crc = (crc << 1) & 127;
    \\            if (top != bit) crc = crc ^ 9;
    \\        }
    \\    }
    \\    return crc;
    \\}
    \\
;
//|||
const sd_crc7 = ???;
//⟫

/// sd_frame(frame, cmd, arg): the six bytes of a command, into `frame`.
/// 0x40 with the command number; the argument, big end first; and the
/// CRC of those five, shifted left once, with a 1 below it.
//⟪
const sd_frame =
    \\int sd_frame(char *frame, int cmd, int arg) {
    \\    frame[0] = 0x40 | cmd;
    \\    frame[1] = (arg >> 24) & 255;
    \\    frame[2] = (arg >> 16) & 255;
    \\    frame[3] = (arg >> 8) & 255;
    \\    frame[4] = arg & 255;
    \\    frame[5] = (crc7(frame, 5) << 1) | 1;
    \\    return 0;
    \\}
    \\
;
//|||
const sd_frame = ???;
//⟫

/// In sd_read(block, out), after the card has said yes to command 17:
/// exchange 0xff until the start token 0xfe comes back, giving up with
/// `return -2` once 100 bytes have come back that weren't it; then the
/// 512 bytes, into out[0] to out[511].
//⟪
const sd_read_data =
    \\    int tries = 0;
    \\    while (spi_xchg(0xff) != 0xfe) {
    \\        tries++;
    \\        if (tries == 100) return -2;
    \\    }
    \\    for (int i = 0; i < 512; i++) out[i] = spi_xchg(0xff);
    \\
;
//|||
const sd_read_data = ???;
//⟫

const sd_driver_c =
    \\int *spi = (int *)0x30000000;
    \\
    \\/* one byte out, one byte in */
    \\int spi_xchg(int byte) {
    \\    while ((spi[1] & 1) == 0) ;
    \\    spi[0] = byte;
    \\    while ((spi[1] & 1) == 0) ;
    \\    return spi[0] & 255;
    \\}
    \\
++ sd_crc7 ++ sd_frame ++
    \\/* Sends a command; returns the card's R1, or 255 if none came. */
    \\int sd_command(int cmd, int arg) {
    \\    char frame[6];
    \\    sd_frame(frame, cmd, arg);
    \\    for (int i = 0; i < 6; i++) spi_xchg(frame[i]);
    \\    for (int i = 0; i < 8; i++) {
    \\        int r1 = spi_xchg(0xff);
    \\        if ((r1 & 0x80) == 0) return r1;
    \\    }
    \\    return 255;
    \\}
    \\
    \\/* Wakes the card up: 0, or -1 if there is no card, -2 if it never gets ready. */
    \\int sd_init() {
    \\    for (int i = 0; i < 10; i++) spi_xchg(0xff);
    \\    if (sd_command(0, 0) != 1) return -1;
    \\    for (int i = 0; i < 100; i++) {
    \\        if (sd_command(1, 0) == 0) return 0;
    \\    }
    \\    return -2;
    \\}
    \\
    \\/* Reads a block: 0, or -1 if the card refused, -2 if no data came. */
    \\int sd_read(int block, char *out) {
    \\    if (sd_command(17, block * 512) != 0) return -1;
    \\
++ sd_read_data ++
    \\    spi_xchg(0xff);     /* the CRC, which nobody checks */
    \\    spi_xchg(0xff);
    \\    return 0;
    \\}
    \\
    \\/* Writes a block: 0, or -1 if the card refused, -3 if it didn't accept the data. */
    \\int sd_write(int block, char *data) {
    \\    if (sd_command(24, block * 512) != 0) return -1;
    \\    spi_xchg(0xfe);
    \\    for (int i = 0; i < 512; i++) spi_xchg(data[i]);
    \\    spi_xchg(0xff);
    \\    spi_xchg(0xff);
    \\    if ((spi_xchg(0xff) & 0x1f) != 5) return -3;
    \\    return 0;
    \\}
    \\
;

const spi_base: u32 = 0x30000000;

/// 218's Board with an SPI port on it, wired to a model of a card.
const SpiBoard = struct {
    board: *Board,
    card: *SdCard,
    received: u8 = 0xff,

    fn read(b: *SpiBoard, addr: u32, size: u3) !u32 {
        if (addr == spi_base) return b.received;
        if (addr == spi_base + 4) return 1; // the model answers at once: always idle
        return b.board.read(addr, size);
    }

    fn write(b: *SpiBoard, addr: u32, size: u3, value: u32) !void {
        if (addr == spi_base) {
            b.received = b.card.exchange(@truncate(value));
            return;
        }
        return b.board.write(addr, size, value);
    }
};

/// Compiles `program` with the library and runs it on the emulator with
/// `card` on the SPI port. The caller frees the output.
fn runWithCard(gpa: std.mem.Allocator, card: *SdCard, c_files: []const []const u8) !CRun {
    const image = try buildProgram(gpa, c_files, &.{}, 0);
    defer gpa.free(image);
    var board = try Board.init(gpa, 0x10000);
    defer board.deinit();
    board.load(0, image);
    var spi: SpiBoard = .{ .board = &board, .card = card };
    var cpu: Cpu = .{};
    const event = cpu.run(&spi, 50_000_000) orelse return error.RanTooLong;
    if (event != .swi) {
        std.debug.print("the program stopped at pc = 0x{x}: {any}\n", .{ cpu.r[PC], event });
        return error.ProgramCrashed;
    }
    return .{ .result = cpu.r[0], .output = try gpa.dupe(u8, board.uart_out.items) };
}
//@end

const ta = std.testing.allocator;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const expectEqualStrings = std.testing.expectEqualStrings;

/// A card of `blocks` blocks, each byte a pattern of its address.
fn testCard(blocks: usize) !SdCard {
    const disk = try ta.alloc(u8, blocks * block_size);
    for (disk, 0..) |*b, i| b.* = @truncate(i * 7 + i / 512);
    return .{ .disk = disk };
}

fn run(card: *SdCard, comptime program: []const u8) !CRun {
    return runWithCard(ta, card, &.{ program, sd_driver_c, libc_c });
}

test "command frames, against 238's" {
    var card = try testCard(4);
    defer ta.free(card.disk);
    const out = try run(&card,
        \\char frame[6];
        \\int show(int cmd, int arg) {
        \\    sd_frame(frame, cmd, arg);
        \\    for (int i = 0; i < 6; i++) { print_hex(frame[i]); putchar(' '); }
        \\    putchar('\n');
        \\    return 0;
        \\}
        \\int main() {
        \\    show(0, 0);
        \\    show(8, 0x1aa);
        \\    show(17, 0x200);
        \\    show(24, 0x7ffe00);
        \\    show(18, 0x12345678);
        \\    show(55, -1);
        \\    return 0;
        \\}
    );
    defer ta.free(out.output);
    var want: std.Io.Writer.Allocating = .init(ta);
    defer want.deinit();
    const cases = [_]struct { u6, u32 }{ .{ 0, 0 }, .{ 8, 0x1aa }, .{ 17, 0x200 }, .{ 24, 0x7ffe00 }, .{ 18, 0x12345678 }, .{ 55, 0xffffffff } };
    for (cases) |c| {
        for (sdCommand(c[0], c[1])) |b| try want.writer.print("{x:0>8} ", .{b});
        try want.writer.writeAll("\n");
    }
    try expectEqualStrings(want.written(), out.output);
    // the two everyone knows by heart: CMD0's CRC byte is 0x95, CMD8's 0x87
    try expect(std.mem.indexOf(u8, out.output, "00000095 \n") != null);
    try expect(std.mem.indexOf(u8, out.output, "00000087 \n") != null);
}

test "reading what Zig put on the card" {
    var card = try testCard(16);
    defer ta.free(card.disk);
    const out = try run(&card,
        \\char block[512];
        \\int main() {
        \\    if (sd_init() != 0) return 1;
        \\    for (int n = 0; n < 16; n += 5) {
        \\        if (sd_read(n, block) != 0) return 2;
        \\        int sum = 0;
        \\        for (int i = 0; i < 512; i++) sum = sum * 31 + block[i];
        \\        print_hex(sum);
        \\        putchar(' ');
        \\    }
        \\    return 0;
        \\}
    );
    defer ta.free(out.output);
    try expectEqual(@as(u32, 0), out.result);
    var want: std.Io.Writer.Allocating = .init(ta);
    defer want.deinit();
    var n: usize = 0;
    while (n < 16) : (n += 5) {
        var sum: u32 = 0;
        for (card.disk[n * block_size ..][0..block_size]) |b| sum = sum *% 31 +% b;
        try want.writer.print("{x:0>8} ", .{sum});
    }
    try expectEqualStrings(want.written(), out.output);
}

test "writing a block, and only that block" {
    var card = try testCard(8);
    defer ta.free(card.disk);
    const before = try ta.dupe(u8, card.disk);
    defer ta.free(before);
    const out = try run(&card,
        \\char block[512];
        \\int main() {
        \\    if (sd_init() != 0) return 1;
        \\    for (int i = 0; i < 512; i++) block[i] = 255 - i;
        \\    if (sd_write(5, block) != 0) return 2;
        \\    for (int i = 0; i < 512; i++) block[i] = 0;
        \\    if (sd_read(5, block) != 0) return 3;
        \\    for (int i = 0; i < 512; i++) if (block[i] != ((255 - i) & 255)) return 4;
        \\    return 0;
        \\}
    );
    defer ta.free(out.output);
    try expectEqual(@as(u32, 0), out.result);
    for (0..block_size) |i| try expectEqual(@as(u8, @truncate(255 -% i)), card.disk[5 * block_size + i]);
    try std.testing.expectEqualSlices(u8, before[0 .. 5 * block_size], card.disk[0 .. 5 * block_size]);
    try std.testing.expectEqualSlices(u8, before[6 * block_size ..], card.disk[6 * block_size ..]);
}

test "a card that says no" {
    var card = try testCard(4);
    defer ta.free(card.disk);
    const out = try run(&card,
        \\char block[512];
        \\int main() {
        \\    print_int(sd_read(0, block));         /* before sd_init: an illegal command */
        \\    print_int(sd_init());
        \\    print_int(sd_read(4, block));         /* past the end: an address error */
        \\    print_int(sd_write(9, block));
        \\    print_int(sd_read(3, block));         /* and still fine afterwards */
        \\    return 0;
        \\}
    );
    defer ta.free(out.output);
    try expectEqualStrings("-10-1-10", out.output);
}

test "a card that takes its time, or never sends the data" {
    // A card that waits before the start token: the driver keeps asking.
    // One that never sends it: the driver gives up after 100 bytes.
    const Slow = struct {
        card: SdCard,
        delay: usize,
        held: usize = 0,
        fn exchange(s: *@This(), mosi: u8) u8 {
            const byte = s.card.exchange(mosi);
            if (byte == 0xfe and s.held < s.delay) {
                s.held += 1;
                s.card.reply_at -= 1; // say it again later
                return 0xff;
            }
            return byte;
        }
    };
    for ([_]usize{ 0, 96, 97, 1000 }) |delay| {
        var slow: Slow = .{ .card = try testCard(2), .delay = delay };
        defer ta.free(slow.card.disk);
        const image = try buildProgram(ta, &.{
            \\char block[512];
            \\int main() { sd_init(); print_int(sd_read(1, block)); print_int(block[3]); return 0; }
            ,
            sd_driver_c,
            libc_c,
        }, &.{}, 0);
        defer ta.free(image);
        var board = try Board.init(ta, 0x10000);
        defer board.deinit();
        board.load(0, image);
        const Port = struct {
            board: *Board,
            slow: *Slow,
            received: u8 = 0xff,
            fn read(p: *@This(), addr: u32, size: u3) !u32 {
                if (addr == spi_base) return p.received;
                if (addr == spi_base + 4) return 1;
                return p.board.read(addr, size);
            }
            fn write(p: *@This(), addr: u32, size: u3, value: u32) !void {
                if (addr == spi_base) {
                    p.received = p.slow.exchange(@truncate(value));
                    return;
                }
                return p.board.write(addr, size, value);
            }
        };
        var port: Port = .{ .board = &board, .slow = &slow };
        var cpu: Cpu = .{};
        try expectEqual(Event{ .swi = 0 }, cpu.run(&port, 10_000_000).?);
        // the token is the fourth 0xff-or-0xfe byte after R1 (238's model), and
        // 100 tries are allowed: up to 96 extra waits are fine
        const want: []const u8 = if (delay <= 96) "022" else "-20";
        try expectEqualStrings(want, board.uart_out.items);
    }
}

// ─── Finished code from earlier exercises ─────────────────────────────
//
// Everything below is code you finished in earlier exercises, pasted in
// whole so this file compiles on its own. You don't need to read it
// again: this exercise is everything above.

//@include c_lex
//@include c_expr
//@include c_parse
//@include c_gen
//@include c_lower
//@include linker
//@include libc
//@include arm_enc
//@include arm_alu
//@include arm_asm_line
//@include arm_asm
//@include arm_emu
//@include sd
