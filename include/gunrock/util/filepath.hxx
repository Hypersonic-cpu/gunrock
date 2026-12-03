#pragma once

#include <string>
#include <string_view>

namespace gunrock {
namespace util {

std::string extract_filename(std::string path, std::string delim = "/") {
  size_t lastSlashIndex = path.find_last_of("/");
  return path.substr(lastSlashIndex + 1);
}

std::string extract_dataset(std::string filename) {
  size_t lastindex = filename.find_last_of(".");
  return filename.substr(0, lastindex);
}

bool is_market(std::string_view filename) {
  const auto extension = filename.find_last_of('.');
  if (extension == std::string_view::npos)
    return false;
  const auto suffix = filename.substr(extension);
  return suffix == ".mtx" || suffix == ".mmio";
}

bool is_binary_csr(std::string_view filename) {
  return filename.size() >= 4 && filename.substr(filename.size() - 4) == ".csr";
}

}  // namespace util
}  // namespace gunrock
