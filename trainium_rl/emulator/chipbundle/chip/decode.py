"""Field decode from tests/decode_table.json (2z; verified by tests/test_fields_2z.py + mutation check).
Same encoding semantics as test_fields_2z.fval, but returns RAW codes (no enum-name mapping): the gates compare codes."""
import json, os, struct, functools

HERE = os.path.dirname(os.path.abspath(__file__))
TABLE_PATH = os.path.join(HERE, '..', 'tests', 'decode_table.json')


@functools.lru_cache(maxsize=1)
def table():
    return json.load(open(TABLE_PATH))


def fields(opcode):
    """{field name: entry} for an opcode byte, {} if the opcode has no decoded fields."""
    return table()['opcodes'].get(f'{opcode:02x}', {})


def raw_value(entry, row):
    off, w, enc = entry['offset'], entry['width'], entry['encoding']
    b = row[off:off + w]
    big = entry.get('endian', 'little') == 'big'
    if enc.startswith(('u16x', 'i16x')):
        return tuple(int.from_bytes(b[i:i + 2], 'big' if big else 'little', signed=enc[0] == 'i') for i in range(0, w, 2))
    if enc.startswith('u8x'):
        return tuple(b[::-1] if big else b)
    if enc.startswith('u32x'):     # 2zt-D (a7 Move immediate[8])
        return tuple(int.from_bytes(b[i:i + 4], 'little') for i in range(0, w, 4))
    if enc.startswith(('ascii', 'raw')):
        return b.hex()
    bb = b[::-1] if big else b
    if enc in ('u8', 'u16', 'u32', 'u64'): return int.from_bytes(bb, 'little')
    if enc in ('i8', 'i16', 'i32'): return int.from_bytes(bb, 'little', signed=True)
    if enc == 'f32': return struct.unpack('<f', bb)[0]
    if enc == 'bf16': return struct.unpack('<f', b'\0\0' + bb)[0]
    if enc == 'f16': return struct.unpack('<e', bb)[0]
    if enc == 'nib_lo': return bb[0] & 15
    if enc == 'nib_hi': return bb[0] >> 4
    if enc == 'lo3': return bb[0] & 7          # 2zw: low 3 bits (a9 cond)
    if enc.startswith('bit'): return (bb[0] >> int(enc[3:])) & 1
    raise ValueError(f'unknown encoding {enc}')
