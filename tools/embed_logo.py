"""Embed rasterized CaeloSPH PNG logo assets as RGBA8 C++ arrays."""
import pathlib
import sys
from PIL import Image


def emit_image(symbol: str, png_path: pathlib.Path, header_lines: list[str], source_lines: list[str]) -> None:
    img = Image.open(png_path).convert('RGBA')
    w, h = img.size
    data = img.tobytes()
    header_lines.append(f'inline constexpr unsigned {symbol}_width = {w}u;\n')
    header_lines.append(f'inline constexpr unsigned {symbol}_height = {h}u;\n')
    header_lines.append(f'extern const unsigned char {symbol}_rgba[{len(data)}];\n')
    source_lines.append(f'extern const unsigned char {symbol}_rgba[{len(data)}] = {{\n')
    for i in range(0, len(data), 16):
        source_lines.append(','.join(str(b) for b in data[i:i + 16]) + ',\n')
    source_lines.append('};\n')


def main() -> None:
    if len(sys.argv) < 5 or (len(sys.argv) - 3) % 2 != 0:
        raise SystemExit('Usage: embed_logo.py <out.hpp> <out.cpp> <symbol> <png> [<symbol> <png> ...]')
    out_hpp = pathlib.Path(sys.argv[1])
    out_cpp = pathlib.Path(sys.argv[2])
    out_hpp.parent.mkdir(parents=True, exist_ok=True)
    out_cpp.parent.mkdir(parents=True, exist_ok=True)

    header_lines = ['#pragma once\n#include <cstddef>\nnamespace caelosph::assets {\n']
    source_lines = ['namespace caelosph::assets {\n']

    pairs = sys.argv[3:]
    for i in range(0, len(pairs), 2):
        emit_image(pairs[i], pathlib.Path(pairs[i + 1]), header_lines, source_lines)

    header_lines.append('}\n')
    source_lines.append('}\n')
    out_hpp.write_text(''.join(header_lines), encoding='utf-8')
    out_cpp.write_text(''.join(source_lines), encoding='utf-8')


if __name__ == '__main__':
    main()
