// Deterministic reference oracle decoder for google/draco 1.5.7.
// Usage: draco_oracle <input.drc> <output.bin>
//
// Binary output format (little-endian):
//   [4]  magic          = "DRC0"
//   [4]  version        = u32(1)
//   [4]  num_faces      = u32
//   [4]  num_points     = u32
//   [4]  num_attributes = u32
//   [num_faces * 3 * 4] indices (u32, face 0 corners 0,1,2, ...)
//   For each attribute i in 0..num_attributes-1 (in mesh->attribute(i) order):
//     [4] unique_id      = u32
//     [4] att_type       = u32 (draco::GeometryAttribute::Type, cast from int32)
//     [4] data_type      = u32 (draco::DataType)
//     [4] num_components = u32
//     [4] normalized     = u32 (0 or 1)
//     [4] byte_stride    = u32 (num_components * DataTypeLength(data_type))
//     [4] byte_length    = u32 (num_points * byte_stride)
//     [byte_length] raw packed per-point attribute bytes (PointIndex 0..num_points-1)

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <vector>

#include "draco/compression/decode.h"
#include "draco/core/data_buffer.h"
#include "draco/core/decoder_buffer.h"
#include "draco/mesh/mesh.h"

namespace {

void WriteU32(std::ostream &out, uint32_t v) {
  const uint8_t b[4] = {
      static_cast<uint8_t>(v & 0xFFu),
      static_cast<uint8_t>((v >> 8) & 0xFFu),
      static_cast<uint8_t>((v >> 16) & 0xFFu),
      static_cast<uint8_t>((v >> 24) & 0xFFu),
  };
  out.write(reinterpret_cast<const char *>(b), 4);
}

bool ReadFile(const char *path, std::vector<char> *out) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) {
    return false;
  }
  const std::streamsize size = in.tellg();
  if (size < 0) {
    return false;
  }
  out->resize(static_cast<size_t>(size));
  in.seekg(0, std::ios::beg);
  if (size > 0 && !in.read(out->data(), size)) {
    return false;
  }
  return true;
}

}  // namespace

int main(int argc, char **argv) {
  if (argc != 3) {
    std::cerr << "Usage: " << argv[0] << " <input.drc> <output.bin>\n";
    return 2;
  }
  std::vector<char> raw;
  if (!ReadFile(argv[1], &raw)) {
    std::cerr << "Failed to read input: " << argv[1] << "\n";
    return 1;
  }

  draco::DecoderBuffer buffer;
  buffer.Init(raw.data(), raw.size());

  auto type_status = draco::Decoder::GetEncodedGeometryType(&buffer);
  if (!type_status.ok() || type_status.value() != draco::TRIANGULAR_MESH) {
    std::cerr << "Not a triangular mesh Draco stream: " << argv[1] << "\n";
    return 1;
  }

  draco::Decoder decoder;
  auto mesh_status = decoder.DecodeMeshFromBuffer(&buffer);
  if (!mesh_status.ok()) {
    std::cerr << "DecodeMeshFromBuffer failed (" << argv[1]
              << "): " << mesh_status.status().error_msg_string() << "\n";
    return 1;
  }
  const draco::Mesh *mesh = mesh_status.value().get();
  if (mesh == nullptr) {
    std::cerr << "DecodeMeshFromBuffer returned null mesh: " << argv[1] << "\n";
    return 1;
  }
  const uint32_t num_faces = mesh->num_faces();
  const uint32_t num_points = mesh->num_points();
  const int raw_num_attrs = mesh->num_attributes();
  if (raw_num_attrs < 0) {
    std::cerr << "Invalid negative attribute count: " << raw_num_attrs << "\n";
    return 1;
  }
  const uint32_t num_attributes = static_cast<uint32_t>(raw_num_attrs);

  std::ofstream out(argv[2], std::ios::binary | std::ios::trunc);
  if (!out) {
    std::cerr << "Failed to open output: " << argv[2] << "\n";
    return 1;
  }

  out.write("DRC0", 4);
  WriteU32(out, 1u);
  WriteU32(out, num_faces);
  WriteU32(out, num_points);
  WriteU32(out, num_attributes);

  for (draco::FaceIndex f(0); f < num_faces; ++f) {
    const auto &face = mesh->face(f);
    WriteU32(out, face[0].value());
    WriteU32(out, face[1].value());
    WriteU32(out, face[2].value());
  }

  for (uint32_t ai = 0; ai < num_attributes; ++ai) {
    const draco::PointAttribute *att = mesh->attribute(static_cast<int>(ai));
    if (att == nullptr) {
      std::cerr << "Null attribute pointer on attribute " << ai << "\n";
      return 1;
    }
    const int64_t comp_bytes = draco::DataTypeLength(att->data_type());
    if (comp_bytes <= 0) {
      std::cerr << "Unsupported data type on attribute " << ai << "\n";
      return 1;
    }
    const int64_t raw_num_components = static_cast<int64_t>(att->num_components());
    if (raw_num_components <= 0) {
      std::cerr << "Invalid num_components on attribute " << ai << ": "
                << raw_num_components << "\n";
      return 1;
    }
    const uint64_t stride64 =
        static_cast<uint64_t>(raw_num_components) * static_cast<uint64_t>(comp_bytes);
    if (stride64 == 0 || stride64 > std::numeric_limits<uint32_t>::max()) {
      std::cerr << "Attribute byte_stride overflow on attribute " << ai << "\n";
      return 1;
    }
    const uint64_t length64 = static_cast<uint64_t>(num_points) * stride64;
    if (length64 > std::numeric_limits<uint32_t>::max()) {
      std::cerr << "Attribute byte_length overflow on attribute " << ai << "\n";
      return 1;
    }
    if (att->byte_stride() < static_cast<int64_t>(stride64)) {
      std::cerr << "Unexpected byte_stride " << att->byte_stride()
                << " < packed " << stride64 << " on attribute " << ai << "\n";
      return 1;
    }
    const uint32_t num_components = static_cast<uint32_t>(raw_num_components);
    const uint32_t byte_stride = static_cast<uint32_t>(stride64);
    const uint32_t byte_length = static_cast<uint32_t>(length64);

    WriteU32(out, att->unique_id());
    WriteU32(out, static_cast<uint32_t>(static_cast<int32_t>(att->attribute_type())));
    WriteU32(out, static_cast<uint32_t>(static_cast<int32_t>(att->data_type())));
    WriteU32(out, num_components);
    WriteU32(out, att->normalized() ? 1u : 0u);
    WriteU32(out, byte_stride);
    WriteU32(out, byte_length);

    for (draco::PointIndex p(0); p < num_points; ++p) {
      const draco::AttributeValueIndex avi = att->mapped_index(p);
      const uint8_t *src = att->GetAddress(avi);
      if (src == nullptr) {
        std::cerr << "Null attribute address on attr " << ai << " point "
                  << p.value() << "\n";
        return 1;
      }
      out.write(reinterpret_cast<const char *>(src), byte_stride);
    }
  }

  if (!out.good()) {
    std::cerr << "Write failed: " << argv[2] << "\n";
    return 1;
  }
  return 0;
}
