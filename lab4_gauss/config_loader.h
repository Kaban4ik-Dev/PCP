#pragma once
#include <algorithm>
#include <cctype>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>

// ============================================================================
//                      Параметры устройств CPU и GPU
// ============================================================================
struct DeviceSpecs {
  // CPU
  float cpu_freq_ghz = 1.3;      // Частота работы процессора, Гц
  float ddr_bandwidth = 42.6;     // Пропускная способность ОЗУ, ГБ/с
  float cpu_cycles_per_op = 1.0; // Количество тактов на операцию сложения
  unsigned cpu_vector_size = 8;   // Размер вектора операции (AVX)

  // GPU
  float gpu_core_freq_ghz = 3.0; // Частота работы ядра GPU, Гц
  float gpu_ops_per_cycle = 16.0; 
  float vram_freq_ghz = 28.0;    // Частота работы видеопамяти, Гц
  int vram_bus_bytes = 16;        // Ширина шины GPU, Байт
  bool is_uma = false;            // Флаг наличия интегрированной графики

  // PCIe
  float pcie_expected_gbps = 7.0; // Скорость работы шины PCIe, ГБ/с

  // Параметры фильтра Гаусса и конвейера
  int gaussian_radius = 3;
  float gaussian_sigma = 1.0f;
  int img_width = 4096;
  int img_height = 4096;
  int img_channels = 3;
  float pipeline_chunk_mb = 16.0f;
  std::string jpeg_path = "";
  std::string output_in_path = "input_preview.jpg";
  std::string output_out_path = "output_blur.jpg";
};


// ============================================================================
// Поддерживается:
// - строки key = value
// - комментарии # и ;
// - пустые строки
// - регистронезависимые имена ключей (приводятся к нижнему регистру)
//
// Пример config.ini:
//   cpu_freq_ghz      = 1.3
//   ddr_bandwidth    = 42.6
//   gpu_core_freq_ghz = 3.0
//   is_uma           = true
// ============================================================================

namespace cfg {
// Функция удаления лишних символов
inline std::string trim(const std::string &s) {
  size_t a = s.find_first_not_of(" \t\r\n");
  size_t b = s.find_last_not_of(" \t\r\n");
  if (a == std::string::npos)
    return "";
  return s.substr(a, b - a + 1);
}

// Функция приведения к нижнему регистру
inline std::string lower(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(),
                 [](unsigned char c) { return std::tolower(c); });
  return s;
}

// Функция загрузки файла конфигурации
inline bool load_config(const std::string &path, DeviceSpecs &specs) {
  std::ifstream f(path);
  if (!f.is_open()) {
    std::printf(
        "[WARN] config '%s' не найден — используются значения по умолчанию\n",
        path.c_str());
    return false;
  }

  std::unordered_map<std::string, std::string> kv;
  std::string line;
  while (std::getline(f, line)) {
    // Удаление комментариев и пустых строк
    size_t hash = line.find_first_of("#;");
    if (hash != std::string::npos)
      line = line.substr(0, hash);

    line = trim(line);
    if (line.empty())
      continue;

    size_t eq = line.find('=');
    if (eq == std::string::npos)
      continue;

    std::string key = lower(trim(line.substr(0, eq)));
    std::string val = trim(line.substr(eq + 1));
    kv[key] = val;
  }

  // Лямбда извлечения float
  auto get_f = [&](const char *key, float def) -> float {
    auto it = kv.find(key);
    if (it == kv.end())
      return def;
    try {
      return std::stof(it->second);
    } catch (...) {
      return def;
    }
  };
  // Лямбда извлечения int
  auto get_i = [&](const char *key, int def) -> int {
    auto it = kv.find(key);
    if (it == kv.end())
      return def;
    try {
      return std::stoi(it->second);
    } catch (...) {
      return def;
    }
  };
  // Лямбда извлечения bool
  auto get_b = [&](const char *key, bool def) -> bool {
    auto it = kv.find(key);
    if (it == kv.end())
      return def;
    std::string v = lower(it->second);
    if (v == "true" || v == "1" || v == "yes")
      return true;
    if (v == "false" || v == "0" || v == "no")
      return false;
    return def;
  };

  specs.cpu_freq_ghz = get_f("cpu_freq_ghz", specs.cpu_freq_ghz);
  specs.ddr_bandwidth = get_f("ddr_bandwidth", specs.ddr_bandwidth);
  specs.cpu_cycles_per_op =
      get_f("cpu_cycles_per_add", specs.cpu_cycles_per_op);
  specs.cpu_vector_size = get_i("cpu_vector_size", specs.cpu_vector_size);

  specs.gpu_core_freq_ghz = get_f("gpu_core_freq_ghz", specs.gpu_core_freq_ghz);
  specs.gpu_ops_per_cycle = get_f("gpu_ops_per_cycle", specs.gpu_ops_per_cycle);
  specs.vram_freq_ghz = get_f("vram_freq_ghz", specs.vram_freq_ghz);
  specs.vram_bus_bytes = get_i("vram_bus_bytes", specs.vram_bus_bytes);
  specs.is_uma = get_b("is_uma", specs.is_uma);

  specs.pcie_expected_gbps =
      get_f("pcie_expected_gbps", specs.pcie_expected_gbps);
  specs.gaussian_radius = get_i("gaussian_radius", specs.gaussian_radius);
  specs.gaussian_sigma = get_f("gaussian_sigma", specs.gaussian_sigma);
  specs.img_width = get_i("img_width", specs.img_width);
  specs.img_height = get_i("img_height", specs.img_height);
  specs.img_channels = get_i("img_channels", specs.img_channels);
  specs.pipeline_chunk_mb = get_f("pipeline_chunk_mb", specs.pipeline_chunk_mb);

  auto it_jpg = kv.find("jpeg_path");
  if (it_jpg != kv.end())
    specs.jpeg_path = it_jpg->second;

  std::printf("[INFO] Загружен config '%s'\n", path.c_str());
  return true;
}

} // namespace cfg
