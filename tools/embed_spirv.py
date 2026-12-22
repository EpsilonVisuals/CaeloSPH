"""Embed build-generated SPIR-V modules into C++ headers/sources."""
import pathlib
import struct
import sys

args = sys.argv[1:]
split_cpp = None
if len(args) >= 2 and args[0] == '--split':
    split_cpp = pathlib.Path(args[1])
    args = args[2:]

destination = pathlib.Path(args[0])
destination.parent.mkdir(parents=True, exist_ok=True)
header_chunks = [
    '#pragma once\n'
    '#include <cstddef>\n'
    '#include <cstdint>\n'
    'namespace caelosph::shaders {\n'
]
source_chunks = [
    '#include <cstdint>\n'
    'namespace caelosph::shaders {\n'
] if split_cpp else None

for filename in args[1:]:
    path = pathlib.Path(filename)
    data = path.read_bytes()
    if len(data) % 4 or data[:4] != b'\x03\x02\x23\x07':
        raise ValueError(f'Invalid SPIR-V module: {path}')
    name = path.name.replace('.spv', '').replace('.', '_')
    words = struct.unpack('<' + str(len(data) // 4) + 'I', data)
    if split_cpp:
        header_chunks.append(f'extern const std::uint32_t {name}[{len(words)}];\n')
        source_chunks.append(f'extern const std::uint32_t {name}[{len(words)}] = {{\n')
        for i in range(0, len(words), 8):
            source_chunks.append(','.join(hex(value) for value in words[i:i + 8]) + ',\n')
        source_chunks.append('};\n')
    else:
        header_chunks.append(f'inline constexpr std::uint32_t {name}[] = {{\n')
        for i in range(0, len(words), 8):
            header_chunks.append(','.join(hex(value) for value in words[i:i + 8]) + ',\n')
        header_chunks.append('};\n')

header_chunks.append('}\n')
destination.write_text(''.join(header_chunks), encoding='utf-8')

if split_cpp:
    split_cpp.parent.mkdir(parents=True, exist_ok=True)
    source_chunks.append('}\n')
    split_cpp.write_text(''.join(source_chunks), encoding='utf-8')
