//
// ─── Exercise 284: FAT, in C, on the machine ──────────────────────────
//
// 239 taught FAT in Zig, on your own computer. This is the same file
// system in C, compiled by your compiler, running on the machine, on top
// of 283's driver: the layout from the boot sector, the chain of
// clusters in the table, the directory of 32-byte entries. Nothing in it
// is new except the language, and that is the point the outline makes
// by putting it here: C is how every one of these was really written,
// and the struct-less, unsigned-less dialect you built (230) is enough.
//
// The hard parts of 239 come back in a different shape:
//
//   LITTLE-ENDIAN FIELDS   Zig had std.mem.readInt. Here a 16-bit field
//                          is two bytes put together by hand:
//                              p[0] | (p[1] << 8)
//                          (get16 and get32 below; and put16, put32).
//   ONE SECTOR BUFFER      There is no allocator worth the name (230's
//                          malloc has 8 KB), so the code reads a sector
//                          into a global buffer, uses it, and moves on.
//                          Anything that reads another sector, fat_next()
//                          for one, overwrites it: take what you need
//                          from a directory entry BEFORE you follow its
//                          chain. (Real kernels have a *buffer cache*
//                          for this, with many buffers and rules about
//                          who may hold one.)
//   NO ERRORS             C returns numbers. Here 0 or more is success
//                          and negative is trouble: -1 no such file,
//                          -2 a damaged disk, -3 full.
//
// The tests are the strongest kind a file system can have: two
// implementations of the same format, checking each other. 239's Zig
// formats a card and writes files on it, scattered by deletions; your C
// lists and reads them. Then the C writes and deletes, and the Zig reads
// what it left.
//
// YOUR TASK: the layout, following a link in the table, reading a file
// along its chain, and freeing a chain.
//
const std = @import("std");

//@export fat_c
/// In fat_mount(), with `reserved`, `fat_copies`, `fat_sectors` and
/// `root_entries` read from the boot sector: where the root directory
/// starts (after the reserved sectors and every copy of the FAT), and
/// where the data starts (after the root directory, 32 bytes an entry,
/// rounded up to whole sectors). And cluster_sector(c): the first sector
/// of cluster c, where cluster 2 is the first of the data.
//⟪
const fat_layout =
    \\    root_start = reserved + fat_copies * fat_sectors;
    \\    data_start = root_start + (root_entries * 32 + 511) / 512;
    \\
;
const fat_cluster_sector =
    \\int cluster_sector(int c) { return data_start + (c - 2) * per_cluster; }
    \\
;
//|||
const fat_layout = ???;
const fat_cluster_sector = ???;
//⟫

/// fat_next(c): the table's entry for cluster c, the cluster after it.
/// 256 two-byte entries fit in a sector: read the right sector of the
/// first FAT into `sector`, and get16 the entry.
//⟪
const fat_next_c =
    \\int fat_next(int c) {
    \\    sd_read(fat_start + c / 256, sector);
    \\    return get16(sector + (c % 256) * 2);
    \\}
    \\
;
//|||
const fat_next_c = ???;
//⟫

/// In fat_read(name, out): the file's first cluster is `c` and its size
/// `size`. Copy `size` bytes into `out`, from c's sectors one after
/// another (per_cluster of them, through `block`, a 512-byte buffer),
/// then from the cluster fat_next(c) says, and so on, counting the bytes
/// in `done`. A cluster number below 2 or at 0xfff8 and above, while
/// bytes are still missing, is a damaged disk: return -2.
//⟪
const fat_read_chain =
    \\    int done = 0;
    \\    while (done < size) {
    \\        if (c < 2 || c >= 0xfff8) return -2;
    \\        for (int k = 0; k < per_cluster && done < size; k++) {
    \\            sd_read(cluster_sector(c) + k, block);
    \\            for (int i = 0; i < 512 && done < size; i++) out[done++] = block[i];
    \\        }
    \\        c = fat_next(c);
    \\    }
    \\
;
//|||
const fat_read_chain = ???;
//⟫

/// In fat_remove(name): starting from cluster `c`, every cluster of the
/// chain becomes free, fat_set(cluster, 0), until the chain ends (a
/// number below 2 or at 0xfff8 and above). Read each link before you
/// wipe it.
//⟪
const fat_free_chain =
    \\    while (c >= 2 && c < 0xfff8) {
    \\        int following = fat_next(c);
    \\        fat_set(c, 0);
    \\        c = following;
    \\    }
    \\
;
//|||
const fat_free_chain = ???;
//⟫

const fat_c =
    \\char sector[512];       /* the one buffer for tables and directories */
    \\char block[512];        /* and one for data */
    \\int per_cluster;
    \\int fat_start;
    \\int fat_sectors;
    \\int fat_copies;
    \\int root_start;
    \\int root_entries;
    \\int data_start;
    \\int clusters;
    \\
    \\int get16(char *p) { return p[0] | (p[1] << 8); }
    \\int get32(char *p) { return get16(p) | (get16(p + 2) << 16); }
    \\int put16(char *p, int v) { p[0] = v & 255; p[1] = (v >> 8) & 255; return 0; }
    \\int put32(char *p, int v) { put16(p, v); put16(p + 2, (v >> 16) & 65535); return 0; }
    \\
    \\/* 0, or -1 without a card, -2 if it isn't FAT */
    \\int fat_mount() {
    \\    if (sd_init() != 0) return -1;
    \\    if (sd_read(0, sector) != 0) return -1;
    \\    if (sector[510] != 0x55 || sector[511] != 0xaa) return -2;
    \\    if (get16(sector + 11) != 512 || sector[13] == 0) return -2;
    \\    int reserved = get16(sector + 14);
    \\    fat_copies = sector[16];
    \\    root_entries = get16(sector + 17);
    \\    fat_sectors = get16(sector + 22);
    \\    per_cluster = sector[13];
    \\    fat_start = reserved;
    \\
++ fat_layout ++
    \\    int total = get16(sector + 19);
    \\    if (total == 0) total = get32(sector + 32);
    \\    clusters = (total - data_start) / per_cluster;
    \\    if (clusters > fat_sectors * 256 - 2) clusters = fat_sectors * 256 - 2;
    \\    return 0;
    \\}
    \\
++ fat_cluster_sector ++ fat_next_c ++
    \\int fat_set(int c, int v) {
    \\    for (int copy = 0; copy < fat_copies; copy++) {
    \\        int s = fat_start + copy * fat_sectors + c / 256;
    \\        sd_read(s, sector);
    \\        put16(sector + (c % 256) * 2, v);
    \\        sd_write(s, sector);
    \\    }
    \\    return 0;
    \\}
    \\
    \\int upper(int c) { if (c >= 'a' && c <= 'z') return c - 32; return c; }
    \\
    \\/* "notes.txt" -> "NOTES   TXT"; -1 if it can't be one */
    \\int name83(char *name, char *raw) {
    \\    for (int i = 0; i < 11; i++) raw[i] = ' ';
    \\    int n = 0;
    \\    while (name[n] && name[n] != '.') n++;
    \\    if (n == 0 || n > 8) return -1;
    \\    for (int i = 0; i < n; i++) raw[i] = upper(name[i]);
    \\    if (name[n] == '.') {
    \\        for (int k = 0; name[n + 1 + k]; k++) {
    \\            if (k == 3) return -1;
    \\            raw[8 + k] = upper(name[n + 1 + k]);
    \\        }
    \\    }
    \\    return 0;
    \\}
    \\
    \\/* The directory entry of the file with this 8.3 name: its number, and
    \\   the entry itself left in `sector` at (number % 16) * 32; or -1. */
    \\int dir_find(char *raw) {
    \\    for (int e = 0; e < root_entries; e++) {
    \\        if (e % 16 == 0) sd_read(root_start + e / 16, sector);
    \\        char *p = sector + (e % 16) * 32;
    \\        if (p[0] == 0) return -1;
    \\        if (p[0] == 0xe5 || (p[11] & 0x18)) continue;
    \\        int same = 1;
    \\        for (int i = 0; i < 11; i++) if (p[i] != raw[i]) same = 0;
    \\        if (same) return e;
    \\    }
    \\    return -1;
    \\}
    \\
    \\/* Reads a whole file into `out`: its size, or -1, -2. */
    \\int fat_read(char *name, char *out) {
    \\    char raw[11];
    \\    if (name83(name, raw) != 0) return -1;
    \\    int e = dir_find(raw);
    \\    if (e < 0) return -1;
    \\    char *p = sector + (e % 16) * 32;
    \\    int c = get16(p + 26);
    \\    int size = get32(p + 28);
    \\
++ fat_read_chain ++
    \\    return size;
    \\}
    \\
    \\/* Deletes a file: 0, or -1. */
    \\int fat_remove(char *name) {
    \\    char raw[11];
    \\    if (name83(name, raw) != 0) return -1;
    \\    int e = dir_find(raw);
    \\    if (e < 0) return -1;
    \\    int c = get16(sector + (e % 16) * 32 + 26);
    \\
++ fat_free_chain ++
    \\    sd_read(root_start + e / 16, sector);
    \\    sector[(e % 16) * 32] = 0xe5;
    \\    sd_write(root_start + e / 16, sector);
    \\    return 0;
    \\}
    \\
    \\/* Makes a file of n bytes: 0, or -1 a bad name, -4 it exists, -3 no room. */
    \\int fat_create(char *name, char *data, int n) {
    \\    char raw[11];
    \\    if (name83(name, raw) != 0) return -1;
    \\    if (dir_find(raw) >= 0) return -4;
    \\    int bytes = per_cluster * 512;
    \\    int need = (n + bytes - 1) / bytes;
    \\    int free = 0;
    \\    for (int c = 2; c < clusters + 2 && free < need; c++) if (fat_next(c) == 0) free++;
    \\    if (free < need) return -3;
    \\    int slot = -1;
    \\    for (int e = 0; e < root_entries && slot < 0; e++) {
    \\        if (e % 16 == 0) sd_read(root_start + e / 16, sector);
    \\        int first_byte = sector[(e % 16) * 32];
    \\        if (first_byte == 0 || first_byte == 0xe5) slot = e;
    \\    }
    \\    if (slot < 0) return -3;
    \\    int first = 0;
    \\    int previous = 0;
    \\    int done = 0;
    \\    while (done < n) {
    \\        int c = 2;
    \\        while (fat_next(c) != 0) c++;
    \\        fat_set(c, 0xffff);
    \\        if (previous == 0) first = c;
    \\        else fat_set(previous, c);
    \\        previous = c;
    \\        for (int k = 0; k < per_cluster; k++) {
    \\            for (int i = 0; i < 512; i++) {
    \\                if (done < n) block[i] = data[done++];
    \\                else block[i] = 0;
    \\            }
    \\            sd_write(cluster_sector(c) + k, block);
    \\        }
    \\    }
    \\    sd_read(root_start + slot / 16, sector);
    \\    char *p = sector + (slot % 16) * 32;
    \\    for (int i = 0; i < 32; i++) p[i] = 0;
    \\    for (int i = 0; i < 11; i++) p[i] = raw[i];
    \\    p[11] = 0x20;
    \\    put16(p + 26, first);
    \\    put32(p + 28, n);
    \\    sd_write(root_start + slot / 16, sector);
    \\    return 0;
    \\}
    \\
    \\/* Prints "NAME.EXT size" for every file. */
    \\int fat_ls() {
    \\    for (int e = 0; e < root_entries; e++) {
    \\        if (e % 16 == 0) sd_read(root_start + e / 16, sector);
    \\        char *p = sector + (e % 16) * 32;
    \\        if (p[0] == 0) return 0;
    \\        if (p[0] == 0xe5 || (p[11] & 0x18)) continue;
    \\        for (int i = 0; i < 8 && p[i] != ' '; i++) putchar(p[i]);
    \\        if (p[8] != ' ') {
    \\            putchar('.');
    \\            for (int i = 8; i < 11 && p[i] != ' '; i++) putchar(p[i]);
    \\        }
    \\        putchar(' ');
    \\        print_int(get32(p + 28));
    \\        putchar('\n');
    \\    }
    \\    return 0;
    \\}
    \\
;
//@end

const ta = std.testing.allocator;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const expectEqualStrings = std.testing.expectEqualStrings;

/// A 64 KB card, formatted by 239's Zig, with files on it, some of them
/// scattered: OLD.TXT is deleted after NEXT.BIN, so SCATTER.BIN fills
/// its hole first and then goes on after NEXT.BIN.
fn preparedCard() !SdCard {
    const disk = try ta.alloc(u8, 128 * block_size);
    @memset(disk, 0xee);
    var card: SdCard = .{ .disk = disk };
    try sdInit(&card);
    var d: Disk = .{ .card = &card };
    try fatFormat(&d);
    var fat = try Fat.mount(&d);
    try fat.create("notes.txt", "buy more RAM\n");
    try fat.create("old.txt", "x" ** 700);
    try fat.create("next.bin", &sampleBytes(1500, 3));
    try fat.remove("old.txt");
    try fat.create("scatter.bin", &sampleBytes(2500, 11));
    try fat.create("empty", "");
    return card;
}

fn sampleBytes(comptime n: usize, seed: u8) [n]u8 {
    var out: [n]u8 = undefined;
    for (&out, 0..) |*b, i| b.* = @truncate(i * seed + i / 251);
    return out;
}

fn run(card: *SdCard, comptime program: []const u8) !CRun {
    return runWithCard(ta, card, &.{ program, fat_c, sd_driver_c, libc_c });
}

test "listing what Zig wrote" {
    var card = try preparedCard();
    defer ta.free(card.disk);
    const out = try run(&card,
        \\int main() { if (fat_mount() != 0) return 1; fat_ls(); return 0; }
    );
    defer ta.free(out.output);
    try expectEqual(@as(u32, 0), out.result);
    // 239's list, in the same format
    var d: Disk = .{ .card = &card };
    var fat = try Fat.mount(&d);
    const files = try fat.list(ta);
    defer ta.free(files);
    var want: std.Io.Writer.Allocating = .init(ta);
    defer want.deinit();
    for (files) |f| try want.writer.print("{s} {d}\n", .{ f.name(), f.size });
    try expectEqualStrings(want.written(), out.output);
    try expectEqualStrings("NOTES.TXT 13\nSCATTER.BIN 2500\nNEXT.BIN 1500\nEMPTY 0\n", out.output);
}

test "reading files, scattered ones too" {
    var card = try preparedCard();
    defer ta.free(card.disk);
    const out = try run(&card,
        \\char data[4096];
        \\int show(char *name) {
        \\    int n = fat_read(name, data);
        \\    print_int(n);
        \\    int sum = 0;
        \\    for (int i = 0; i < n; i++) sum = sum * 31 + data[i];
        \\    putchar(' '); print_hex(sum); putchar('\n');
        \\    return 0;
        \\}
        \\int main() {
        \\    if (fat_mount() != 0) return 1;
        \\    show("notes.txt");
        \\    show("Scatter.Bin");
        \\    show("next.bin");
        \\    show("empty");
        \\    show("old.txt");            /* deleted */
        \\    show("missing.txt");
        \\    show("waytoolongname.txt");
        \\    fat_read("notes.txt", data);
        \\    data[13] = 0;
        \\    puts(data);
        \\    return 0;
        \\}
    );
    defer ta.free(out.output);
    var want: std.Io.Writer.Allocating = .init(ta);
    defer want.deinit();
    var d: Disk = .{ .card = &card };
    var fat = try Fat.mount(&d);
    for ([_][]const u8{ "notes.txt", "scatter.bin", "next.bin", "empty" }) |name| {
        const data = try fat.read(ta, name);
        defer ta.free(data);
        var sum: u32 = 0;
        for (data) |b| sum = sum *% 31 +% b;
        try want.writer.print("{d} {x:0>8}\n", .{ data.len, sum });
    }
    try want.writer.writeAll("-1 00000000\n" ** 3 ++ "buy more RAM\n");
    try expectEqualStrings(want.written(), out.output);
}

test "a chain that ends too soon is a damaged disk" {
    var card = try preparedCard();
    defer ta.free(card.disk);
    var d: Disk = .{ .card = &card };
    var fat = try Fat.mount(&d);
    const found = try fat.find("scatter.bin");
    // cut scatter.bin before its final cluster with the lowest end-of-chain
    // marker (0xfff8), and cut next.bin before its final cluster with reserved cluster 1
    const second = try fat.after(found.file.first_cluster);
    try fat.setAfter(second, 0xfff8);
    const next = try fat.find("next.bin");
    try fat.setAfter(next.file.first_cluster, 1);
    const out = try run(&card,
        \\char data[4096];
        \\int main() {
        \\    fat_mount();
        \\    print_int(fat_read("scatter.bin", data));
        \\    print_int(fat_read("next.bin", data));
        \\    print_int(fat_read("notes.txt", data));
        \\    return 0;
        \\}
    );
    defer ta.free(out.output);
    try expectEqualStrings("-2-213", out.output);
}

test "what C writes, Zig reads" {
    var card = try preparedCard();
    defer ta.free(card.disk);
    const out = try run(&card,
        \\char data[3000];
        \\int main() {
        \\    if (fat_mount() != 0) return 1;
        \\    for (int i = 0; i < 3000; i++) data[i] = 'a' + i % 23;
        \\    print_int(fat_create("hello.txt", data, 3000));
        \\    print_int(fat_create("hello.txt", data, 5));     /* it exists */
        \\    print_int(fat_create("x.toolong", data, 5));
        \\    print_int(fat_create("tiny", "hi", 2));
        \\    return 0;
        \\}
    );
    defer ta.free(out.output);
    try expectEqualStrings("0-4-10", out.output);
    var d: Disk = .{ .card = &card };
    var fat = try Fat.mount(&d);
    const got = try fat.read(ta, "hello.txt");
    defer ta.free(got);
    try expectEqual(@as(usize, 3000), got.len);
    for (got, 0..) |b, i| try expectEqual(@as(u8, @intCast('a' + i % 23)), b);
    const tiny = try fat.read(ta, "tiny");
    defer ta.free(tiny);
    try expectEqualStrings("hi", tiny);
    // and the old files are as they were
    const next = try fat.read(ta, "next.bin");
    defer ta.free(next);
    try std.testing.expectEqualSlices(u8, &sampleBytes(1500, 3), next);
}

test "what C deletes is gone, and its clusters are free" {
    var card = try preparedCard();
    defer ta.free(card.disk);
    var d: Disk = .{ .card = &card };
    var fat = try Fat.mount(&d);
    const scatter = (try fat.find("scatter.bin")).file;
    var chain: std.ArrayList(u16) = .empty;
    defer chain.deinit(ta);
    var c = scatter.first_cluster;
    while (c >= 2 and c < fat_end) : (c = try fat.after(c)) try chain.append(ta, c);
    try expectEqual(@as(usize, 3), chain.items.len);
    const out = try run(&card,
        \\int main() { fat_mount(); print_int(fat_remove("scatter.bin")); print_int(fat_remove("scatter.bin")); fat_ls(); return 0; }
    );
    defer ta.free(out.output);
    try expectEqualStrings("0-1NOTES.TXT 13\nNEXT.BIN 1500\nEMPTY 0\n", out.output);
    try std.testing.expectError(error.FileNotFound, fat.find("scatter.bin"));
    for (chain.items) |cluster| try expectEqual(@as(u16, 0), try fat.after(cluster));
    // both copies of the table agree (239's setAfter writes both; so does C's)
    const l = fat.layout;
    try std.testing.expectEqualSlices(u8, card.disk[l.fat_start * block_size ..][0 .. l.fat_sectors * block_size], card.disk[(l.fat_start + l.fat_sectors) * block_size ..][0 .. l.fat_sectors * block_size]);
    // and the space can be used again, by Zig
    try fat.create("again.bin", &sampleBytes(3000, 5));

    // also delete a file at cluster 2 (the lowest valid cluster), one whose
    // chain stops at reserved cluster 1 (must not wipe FAT entry 1), and one
    // ending with 0xfff8 (must not follow past the end-of-chain marker)
    const notes = (try fat.find("notes.txt")).file;
    try expectEqual(@as(u16, 2), notes.first_cluster);
    const next_file = (try fat.find("next.bin")).file;
    try fat.setAfter(next_file.first_cluster, 1);
    try fat.setAfter(notes.first_cluster, 0xfff8);
    // entry 248 (0xf8) in FAT sector 0 points to again.bin's first cluster,
    // so following 0xfff8 on a failed read would corrupt again.bin
    const again = (try fat.find("again.bin")).file;
    try fat.setAfter(0xf8, again.first_cluster);
    const out2 = try run(&card,
        \\int main() {
        \\    fat_mount();
        \\    print_int(fat_remove("notes.txt"));
        \\    print_int(fat_remove("next.bin"));
        \\    return 0;
        \\}
    );
    defer ta.free(out2.output);
    try expectEqualStrings("00", out2.output);
    try expectEqual(@as(u16, 0), try fat.after(2));
    try expectEqual(@as(u16, 0xffff), try fat.after(1));
    try expect(try fat.after(again.first_cluster) != 0);
}

test "a card that isn't FAT, and a layout that isn't 239's" {
    var blank: SdCard = .{ .disk = try ta.alloc(u8, 16 * block_size) };
    defer ta.free(blank.disk);
    @memset(blank.disk, 0);
    const none = try run(&blank, "int main() { print_int(fat_mount()); return 0; }");
    defer ta.free(none.output);
    try expectEqualStrings("-2", none.output);

    // 4 sectors to a cluster, 2 reserved, 1 FAT copy of 1 sector, 497
    // root entries (32 sectors, not a multiple of 16): everything moves,
    // and the C must follow
    var card = try preparedCard();
    defer ta.free(card.disk);
    const boot = card.disk[0..block_size];
    boot[13] = 4;
    std.mem.writeInt(u16, boot[14..16], 2, .little);
    boot[16] = 1;
    std.mem.writeInt(u16, boot[17..19], 497, .little);
    std.mem.writeInt(u16, boot[22..24], 1, .little);
    @memset(card.disk[block_size..], 0);
    var d: Disk = .{ .card = &card };
    var fat = try Fat.mount(&d);
    try fat.setAfter(0, 0xfff8);
    try fat.setAfter(1, 0xffff);
    try fat.create("first.txt", "one");
    try fat.create("second.bin", &sampleBytes(4500, 7));
    const out = try run(&card,
        \\char data[5000];
        \\int main() {
        \\    fat_mount();
        \\    print_int(data_start); putchar(' ');
        \\    int n = fat_read("second.bin", data);
        \\    int sum = 0;
        \\    for (int i = 0; i < n; i++) sum = sum * 31 + data[i];
        \\    print_int(n); putchar(' '); print_hex(sum); putchar(' ');
        \\    print_int(fat_create("third.txt", "three", 5));
        \\    return 0;
        \\}
    );
    defer ta.free(out.output);
    var sum: u32 = 0;
    for (sampleBytes(4500, 7)) |b| sum = sum *% 31 +% b;
    var want_buf: [64]u8 = undefined;
    try expectEqualStrings(try std.fmt.bufPrint(&want_buf, "{d} 4500 {x:0>8} 0", .{ fat.layout.data_start, sum }), out.output);
    try expectEqual(@as(u32, 2 + 1 + 32), fat.layout.data_start);
    const third = try fat.read(ta, "third.txt");
    defer ta.free(third);
    try expectEqualStrings("three", third);
}

test "a two-sector FAT table: chains past cluster 255" {
    // 320 sectors, 1 sector per cluster, 2 FAT sectors so entries 255 and
    // 256 live in different sectors of the table.
    const disk = try ta.alloc(u8, 320 * block_size);
    defer ta.free(disk);
    @memset(disk, 0);
    var card: SdCard = .{ .disk = disk };
    try sdInit(&card);
    const boot = card.disk[0..block_size];
    std.mem.writeInt(u16, boot[11..13], 512, .little);
    boot[13] = 1;
    std.mem.writeInt(u16, boot[14..16], 1, .little);
    boot[16] = 1;
    std.mem.writeInt(u16, boot[17..19], 16, .little);
    std.mem.writeInt(u16, boot[19..21], 320, .little);
    std.mem.writeInt(u16, boot[22..24], 2, .little);
    boot[510] = 0x55;
    boot[511] = 0xaa;
    var d: Disk = .{ .card = &card };
    var fat = try Fat.mount(&d);
    try fat.setAfter(0, 0xfff8);
    try fat.setAfter(1, 0xffff);
    // mark clusters 2..254 used so the next file spans clusters 255, 256, 257
    for (2..255) |c| try fat.setAfter(@intCast(c), 0xffff);
    const payload = sampleBytes(1200, 19);
    try fat.create("far.bin", &payload);
    const out = try run(&card,
        \\char data[1500];
        \\int main() {
        \\    if (fat_mount() != 0) return 1;
        \\    int n = fat_read("far.bin", data);
        \\    int sum = 0;
        \\    for (int i = 0; i < n; i++) sum = sum * 31 + data[i];
        \\    print_int(n); putchar(' '); print_hex(sum);
        \\    return 0;
        \\}
    );
    defer ta.free(out.output);
    var sum: u32 = 0;
    for (payload) |b| sum = sum *% 31 +% b;
    var want_buf: [64]u8 = undefined;
    try expectEqualStrings(try std.fmt.bufPrint(&want_buf, "1200 {x:0>8}", .{sum}), out.output);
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
//@include fat
//@include sd_c
