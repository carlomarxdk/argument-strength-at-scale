#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

namespace {

class MappedFile {
 public:
  explicit MappedFile(const std::string &path) {
    fd_ = open(path.c_str(), O_RDONLY);
    if (fd_ < 0) {
      throw std::runtime_error("open failed: " + path + ": " +
                               std::strerror(errno));
    }
    struct stat st {};
    if (fstat(fd_, &st) != 0) {
      throw std::runtime_error("fstat failed: " + path);
    }
    size_ = static_cast<std::size_t>(st.st_size);
    data_ = static_cast<const char *>(
        mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0));
    if (data_ == MAP_FAILED) {
      throw std::runtime_error("mmap failed: " + path);
    }
  }

  ~MappedFile() {
    if (data_ && data_ != MAP_FAILED) {
      munmap(const_cast<char *>(data_), size_);
    }
    if (fd_ >= 0) close(fd_);
  }

  const char *data() const { return data_; }
  std::size_t size() const { return size_; }

 private:
  int fd_ = -1;
  const char *data_ = nullptr;
  std::size_t size_ = 0;
};

double parse_number(const char *&p, const char *end) {
  while (p < end && !(*p == '-' || (*p >= '0' && *p <= '9'))) ++p;
  if (p >= end) throw std::runtime_error("unexpected end of numeric data");

  char *next = nullptr;
  double value = std::strtod(p, &next);
  if (next == p) throw std::runtime_error("number parser stalled");
  const char *q = next;

  if (q < end && *q == '`') {
    ++q;
    while (q < end && ((*q >= '0' && *q <= '9') || *q == '.')) ++q;
  }
  if (q + 1 < end && q[0] == '*' && q[1] == '^') {
    char *exponent_end = nullptr;
    const long exponent = std::strtol(q + 2, &exponent_end, 10);
    if (exponent_end == q + 2) {
      throw std::runtime_error("malformed Mathematica exponent");
    }
    value *= std::pow(10.0, static_cast<double>(exponent));
    q = exponent_end;
  }
  p = q;
  return value;
}

struct Summary {
  std::uint64_t source_rows = 0;
  std::uint64_t selected_rows = 0;
  long double source_sx = 0;
  long double source_sy = 0;
  long double source_sxx = 0;
  long double source_syy = 0;
  long double source_sxy = 0;
  long double sum_x = 0;
  long double sum_y = 0;
  double min_x = std::numeric_limits<double>::infinity();
  double max_x = -std::numeric_limits<double>::infinity();
  double min_y = std::numeric_limits<double>::infinity();
  double max_y = -std::numeric_limits<double>::infinity();
};

Summary export_csv(const std::string &path, bool strong_only) {
  MappedFile file(path);
  const char *p = file.data();
  const char *end = p + file.size();
  Summary summary;

  std::cout << "conditional_probability,ko_relevance\n";
  while (true) {
    while (p < end && !(*p == '-' || (*p >= '0' && *p <= '9'))) ++p;
    if (p >= end) break;
    const double x = parse_number(p, end);
    const double y = parse_number(p, end);
    ++summary.source_rows;
    summary.source_sx += x;
    summary.source_sy += y;
    summary.source_sxx += static_cast<long double>(x) * x;
    summary.source_syy += static_cast<long double>(y) * y;
    summary.source_sxy += static_cast<long double>(x) * y;
    if (!std::isfinite(x) || !std::isfinite(y)) {
      throw std::runtime_error("non-finite value encountered");
    }
    if (x < 0.0 || x > 1.0 || y < -1.0 || y > 1.0) {
      throw std::runtime_error("value outside expected measure bounds");
    }

    if (strong_only && !(x > 0.5 && y > 0.0)) continue;

    std::printf("%.17g,%.17g\n", x, y);
    ++summary.selected_rows;
    summary.sum_x += x;
    summary.sum_y += y;
    summary.min_x = std::min(summary.min_x, x);
    summary.max_x = std::max(summary.max_x, x);
    summary.min_y = std::min(summary.min_y, y);
    summary.max_y = std::max(summary.max_y, y);
  }
  return summary;
}

}  // namespace

int main(int argc, char **argv) {
  if (argc != 3 || (std::string(argv[1]) != "--strong-only" &&
                    std::string(argv[1]) != "--all")) {
    std::cerr << "usage: export_ko_pairs (--strong-only|--all) Pairs.nb\n";
    return 2;
  }
  try {
    const bool strong_only = std::string(argv[1]) == "--strong-only";
    const Summary s = export_csv(argv[2], strong_only);
    if (s.source_rows != 10000000) {
      throw std::runtime_error("expected 10000000 rows, found " +
                               std::to_string(s.source_rows));
    }
    const std::uint64_t expected_selected = strong_only ? 3750436 : 10000000;
    if (s.selected_rows != expected_selected) {
      throw std::runtime_error("unexpected selected row count: " +
                               std::to_string(s.selected_rows));
    }
    const long double n = static_cast<long double>(s.selected_rows);
    const long double source_n = static_cast<long double>(s.source_rows);
    const long double source_mean_x = s.source_sx / source_n;
    const long double source_mean_y = s.source_sy / source_n;
    const long double source_var_x =
        s.source_sxx / source_n - source_mean_x * source_mean_x;
    const long double source_var_y =
        s.source_syy / source_n - source_mean_y * source_mean_y;
    const long double source_cov =
        s.source_sxy / source_n - source_mean_x * source_mean_y;
    const long double source_slope = source_cov / source_var_x;
    const long double source_intercept =
        source_mean_y - source_slope * source_mean_x;
    const long double source_correlation =
        source_cov / std::sqrt(source_var_x * source_var_y);
    std::cerr << std::setprecision(17)
              << "source_rows=" << s.source_rows << '\n'
              << "selected_rows=" << s.selected_rows << '\n'
              << "source_mean_x=" << static_cast<double>(source_mean_x) << '\n'
              << "source_mean_y=" << static_cast<double>(source_mean_y) << '\n'
              << "source_correlation="
              << static_cast<double>(source_correlation) << '\n'
              << "source_intercept=" << static_cast<double>(source_intercept)
              << '\n'
              << "source_slope=" << static_cast<double>(source_slope) << '\n'
              << "min_x=" << s.min_x << '\n'
              << "max_x=" << s.max_x << '\n'
              << "mean_x=" << static_cast<double>(s.sum_x / n) << '\n'
              << "min_y=" << s.min_y << '\n'
              << "max_y=" << s.max_y << '\n'
              << "mean_y=" << static_cast<double>(s.sum_y / n) << '\n';
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
  return 0;
}
