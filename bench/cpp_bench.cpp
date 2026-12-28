// Warm in-process C++ google/draco@1.5.7 benchmark matching bench/blood_bench/main.blood.
// Usage: cpp_bench <bundle.drcb> <warmup> <iters> <dump_once.bin>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <utility>
#include <vector>

#include "draco/compression/decode.h"
#include "draco/core/data_buffer.h"
#include "draco/core/decoder_buffer.h"
#include "draco/mesh/mesh.h"

namespace {

inline void AppendU32(std::vector<uint8_t> *out, uint32_t v) {
  const uint8_t b[4] = {
      static_cast<uint8_t>(v & 0xFFu),
      static_cast<uint8_t>((v >> 8) & 0xFFu),
      static_cast<uint8_t>((v >> 16) & 0xFFu),
      static_cast<uint8_t>((v >> 24) & 0xFFu),
  };
  out->insert(out->end(), b, b + 4);
}

inline uint32_t ReadU32(const uint8_t *p) {
  uint32_t v = 0;
  std::memcpy(&v, p, 4);
  return v;
}

bool ReadFile(const char *path, std::vector<uint8_t> *out) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) return false;
  const std::streamsize size = in.tellg();
  if (size < 0) return false;
  out->resize(static_cast<size_t>(size));
  in.seekg(0, std::ios::beg);
  if (size > 0 && !in.read(reinterpret_cast<char *>(out->data()), size)) return false;
  return true;
}

bool AppendDrc0(std::vector<uint8_t> *out, const draco::Mesh *mesh) {
  const uint32_t num_faces = mesh->num_faces();
  const uint32_t num_points = mesh->num_points();
  const int raw_num_attrs = mesh->num_attributes();
  if (raw_num_attrs < 0) return false;
  const uint32_t num_attributes = static_cast<uint32_t>(raw_num_attrs);

  const char magic[4] = {'D', 'R', 'C', '0'};
  out->insert(out->end(), magic, magic + 4);
  AppendU32(out, 1u);
  AppendU32(out, num_faces);
  AppendU32(out, num_points);
  AppendU32(out, num_attributes);

  for (draco::FaceIndex f(0); f < num_faces; ++f) {
    const auto &face = mesh->face(f);
    AppendU32(out, face[0].value());
    AppendU32(out, face[1].value());
    AppendU32(out, face[2].value());
  }

  for (uint32_t ai = 0; ai < num_attributes; ++ai) {
    const draco::PointAttribute *att = mesh->attribute(static_cast<int>(ai));
    if (!att) return false;
    const int64_t comp_bytes = draco::DataTypeLength(att->data_type());
    const int64_t nc = static_cast<int64_t>(att->num_components());
    if (comp_bytes <= 0 || nc <= 0) return false;
    const uint32_t byte_stride = static_cast<uint32_t>(nc * comp_bytes);
    const uint32_t byte_length = static_cast<uint32_t>(static_cast<uint64_t>(num_points) * byte_stride);

    AppendU32(out, att->unique_id());
    AppendU32(out, static_cast<uint32_t>(static_cast<int32_t>(att->attribute_type())));
    AppendU32(out, static_cast<uint32_t>(static_cast<int32_t>(att->data_type())));
    AppendU32(out, static_cast<uint32_t>(nc));
    AppendU32(out, att->normalized() ? 1u : 0u);
    AppendU32(out, byte_stride);
    AppendU32(out, byte_length);

    const size_t base = out->size();
    out->resize(base + byte_length);
    uint8_t *dst = out->data() + base;
    for (draco::PointIndex p(0); p < num_points; ++p) {
      const draco::AttributeValueIndex avi = att->mapped_index(p);
      const uint8_t *src = att->GetAddress(avi);
      if (!src) return false;
      std::memcpy(dst + static_cast<size_t>(p.value()) * byte_stride, src, byte_stride);
    }
  }
  return true;
}

inline std::pair<uint64_t, uint64_t> SizeAndChecksum(const draco::Mesh *mesh) {
  const uint32_t num_faces = mesh->num_faces();
  const uint32_t num_points = mesh->num_points();
  uint64_t bytes = 20ull + static_cast<uint64_t>(num_faces) * 12ull;
  uint64_t h = static_cast<uint64_t>(num_faces) ^ (static_cast<uint64_t>(num_points) << 16);
  if (num_faces > 0) {
    const auto &f0 = mesh->face(draco::FaceIndex(0));
    const auto &fl = mesh->face(draco::FaceIndex(num_faces - 1));
    h ^= static_cast<uint64_t>(f0[0].value()) ^ (static_cast<uint64_t>(fl[2].value()) << 8);
  }
  const int na = mesh->num_attributes();
  for (int ai = 0; ai < na; ++ai) {
    const draco::PointAttribute *att = mesh->attribute(ai);
    const uint64_t stride =
        static_cast<uint64_t>(att->num_components()) * static_cast<uint64_t>(draco::DataTypeLength(att->data_type()));
    const uint64_t dlen = static_cast<uint64_t>(num_points) * stride;
    bytes += 28ull + dlen;
    h = h * 1099511628211ull ^ dlen;
    if (dlen > 0 && num_points > 0) {
      const uint8_t *s0 = att->GetAddress(att->mapped_index(draco::PointIndex(0)));
      const uint8_t *sl = att->GetAddress(att->mapped_index(draco::PointIndex(num_points - 1)));
      h ^= static_cast<uint64_t>(s0[0]) ^ (static_cast<uint64_t>(sl[stride - 1]) << 4);
    }
  }
  return {bytes, h};
}

}  // namespace

int main(int argc, char **argv) {
  if (argc < 5) {
    std::cerr << "usage: " << argv[0] << " <bundle.drcb> <warmup> <iters> <dump_once.bin>\n";
    return 2;
  }
  const char *bundle_path = argv[1];
  const uint64_t warmup = std::strtoull(argv[2], nullptr, 10);
  const uint64_t iters = std::strtoull(argv[3], nullptr, 10);
  const char *dump_path = argv[4];

  std::vector<uint8_t> raw;
  if (!ReadFile(bundle_path, &raw) || raw.size() < 8 || std::memcmp(raw.data(), "DRCB", 4) != 0) {
    std::cerr << "invalid DRCB bundle: " << bundle_path << "\n";
    return 1;
  }
  const uint32_t count = ReadU32(raw.data() + 4);
  std::vector<std::pair<size_t, size_t>> spans;
  spans.reserve(count);
  size_t off = 8;
  for (uint32_t i = 0; i < count; ++i) {
    if (off + 4 > raw.size()) return 1;
    const uint32_t blen = ReadU32(raw.data() + off);
    off += 4;
    if (blen > raw.size() - off) return 1;
    spans.emplace_back(off, blen);
    off += blen;
  }
  if (off != raw.size()) return 1;

  // Untimed verification pass producing exact DRC0 concatenation.
  std::vector<uint8_t> dump;
  for (size_t i = 0; i < spans.size(); ++i) {
    draco::DecoderBuffer buffer;
    buffer.Init(reinterpret_cast<const char *>(raw.data() + spans[i].first), spans[i].second);
    draco::Decoder decoder;
    auto st = decoder.DecodeMeshFromBuffer(&buffer);
    if (!st.ok()) {
      std::cerr << "decode err blob " << i << ": " << st.status().error_msg_string() << "\n";
      return 1;
    }
    if (!AppendDrc0(&dump, st.value().get())) return 1;
  }
  const uint64_t decoded_bytes = dump.size();
  {
    std::ofstream out(dump_path, std::ios::binary | std::ios::trunc);
    if (!out) return 1;
    if (!dump.empty()) out.write(reinterpret_cast<const char *>(dump.data()), static_cast<std::streamsize>(dump.size()));
    if (!out.good()) return 1;
  }
  std::vector<uint8_t>().swap(dump);

  volatile uint64_t sink = 0;
  for (uint64_t w = 0; w < warmup; ++w) {
    for (const auto &sp : spans) {
      draco::DecoderBuffer buffer;
      buffer.Init(reinterpret_cast<const char *>(raw.data() + sp.first), sp.second);
      draco::Decoder decoder;
      auto st = decoder.DecodeMeshFromBuffer(&buffer);
      if (!st.ok()) return 1;
      sink = SizeAndChecksum(st.value().get()).second;
    }
  }

  std::vector<uint64_t> elapsed_ns;
  elapsed_ns.reserve(iters);
  uint64_t last_chk = 0;
  uint64_t last_bytes = 0;
  for (uint64_t t = 0; t < iters; ++t) {
    const auto t0 = std::chrono::steady_clock::now();
    uint64_t iter_bytes = 0;
    uint64_t iter_chk = 0;
    for (const auto &sp : spans) {
      draco::DecoderBuffer buffer;
      buffer.Init(reinterpret_cast<const char *>(raw.data() + sp.first), sp.second);
      draco::Decoder decoder;
      auto st = decoder.DecodeMeshFromBuffer(&buffer);
      if (!st.ok()) return 1;
      auto [sz, h] = SizeAndChecksum(st.value().get());
      iter_bytes += sz;
      iter_chk = iter_chk * 1099511628211ull ^ h;
    }
    const auto t1 = std::chrono::steady_clock::now();
    sink = iter_chk;
    last_chk = iter_chk;
    last_bytes = iter_bytes;
    elapsed_ns.push_back(static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count()));
  }
  (void)sink;

  if (last_bytes != decoded_bytes) {
    std::cerr << "decoded_bytes mismatch\n";
    return 1;
  }

  std::cout << "{\"blobs\":" << spans.size()
            << ",\"decoded_bytes\":" << decoded_bytes
            << ",\"checksum\":" << last_chk
            << ",\"elapsed_ns\":[";
  for (size_t i = 0; i < elapsed_ns.size(); ++i) {
    if (i > 0) std::cout << ',';
    std::cout << elapsed_ns[i];
  }
  std::cout << "]}\n";
  return 0;
}
