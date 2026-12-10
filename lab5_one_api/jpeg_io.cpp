#include "jpeg_io.h"

#include <cstdio>
#include <cstdlib>
#include <csetjmp>
#include <cstring>
#include <algorithm>
#include <cmath>

#include <jpeglib.h>

// ---------- Обработчик ошибок libjpeg (без exit/longjmp наружу) ----------
namespace
{

    struct JpegErrorMgr
    {
        jpeg_error_mgr pub;
        jmp_buf        jump;
        char           msg[JMSG_LENGTH_MAX];
    };

    void jpeg_error_exit(j_common_ptr cinfo)
    {
        JpegErrorMgr* err = reinterpret_cast<JpegErrorMgr*>(cinfo->err);
        (*cinfo->err->format_message)(cinfo, err->msg);
        longjmp(err->jump, 1);
    }

    void jpeg_output_message(j_common_ptr cinfo)
    {
        char buf[JMSG_LENGTH_MAX];
        (*cinfo->err->format_message)(cinfo, buf);
        std::fprintf(stderr, "[libjpeg] %s\n", buf);
    }

    // Безопасное преобразование float [0..1] -> байт [0..255]
    // Специальные значения и значения вне диапазона отсекаются
    inline unsigned char float01_to_byte(float v)
    {
        if (!(v > 0.0f)) return 0;      // также отсекает NaN и -inf
        if (v >= 1.0f)   return 255;    // также отсекает +inf
        return (unsigned char)std::lround(v * 255.0f);
    }

    // Безопасное преобразование байт [0..255] -> float [0..1]
    inline float byte_to_float01(unsigned char b)
    {
        return (float)b * (1.0f / 255.0f);
    }

} // namespace


// Функция чтения изображения JPEG в RGB (3 байта на пиксель, построчно сверху вниз)
// Возвращает true при успехе
bool load_jpeg_rgb(const std::string& path, std::vector<unsigned char>& rgb, int& width, int& height)
{
    FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp)
    {
        std::fprintf(stderr, "[ERR] Не удалось открыть %s\n", path.c_str());
        return false;
    }

    jpeg_decompress_struct cinfo{};
    JpegErrorMgr jerr{};
    cinfo.err = jpeg_std_error(&jerr.pub);
    jerr.pub.error_exit = jpeg_error_exit;
    jerr.pub.output_message = jpeg_output_message;

    if (setjmp(jerr.jump))
    {
        std::fprintf(stderr, "[ERR] libjpeg: %s\n", jerr.msg);
        jpeg_destroy_decompress(&cinfo);
        std::fclose(fp);
        return false;
    }

    jpeg_create_decompress(&cinfo);
    jpeg_stdio_src(&cinfo, fp);
    jpeg_read_header(&cinfo, TRUE);

    cinfo.out_color_space = JCS_RGB;
    jpeg_start_decompress(&cinfo);

    width = (int)cinfo.output_width;
    height = (int)cinfo.output_height;
    const int ch = cinfo.output_components;

    const size_t row_stride = (size_t)width * ch;
    rgb.resize(row_stride * height);

    while (cinfo.output_scanline < cinfo.output_height)
    {
        JSAMPROW row = rgb.data() + (size_t)cinfo.output_scanline * row_stride;
        jpeg_read_scanlines(&cinfo, &row, 1);
    }

    jpeg_finish_decompress(&cinfo);
    jpeg_destroy_decompress(&cinfo);
    std::fclose(fp);
    return true;
}

// Функция сохранения изображения JPEG из RGB с заданным качеством (0..100)
// Возвращает true при успехе
bool save_jpeg_rgb(const std::string& path, const unsigned char* rgb, int width, int height, int quality)
{
    FILE* fp = std::fopen(path.c_str(), "wb");
    if (!fp)
    {
        std::fprintf(stderr, "[ERR] Не удалось открыть %s для записи\n", path.c_str());
        return false;
    }

    jpeg_compress_struct cinfo{};
    JpegErrorMgr jerr{};
    cinfo.err = jpeg_std_error(&jerr.pub);
    jerr.pub.error_exit = jpeg_error_exit;
    jerr.pub.output_message = jpeg_output_message;

    if (setjmp(jerr.jump))
    {
        std::fprintf(stderr, "[ERR] libjpeg: %s\n", jerr.msg);
        jpeg_destroy_compress(&cinfo);
        std::fclose(fp);
        return false;
    }

    jpeg_create_compress(&cinfo);
    jpeg_stdio_dest(&cinfo, fp);

    cinfo.image_width = (JDIMENSION)width;
    cinfo.image_height = (JDIMENSION)height;
    cinfo.input_components = 3;
    cinfo.in_color_space = JCS_RGB;

    jpeg_set_defaults(&cinfo);
    jpeg_set_quality(&cinfo, quality, TRUE);
    jpeg_start_compress(&cinfo, TRUE);

    const size_t row_stride = (size_t)width * 3;
    while (cinfo.next_scanline < cinfo.image_height)
    {
        JSAMPROW row = const_cast<JSAMPROW>(
            rgb + (size_t)cinfo.next_scanline * row_stride);
        jpeg_write_scanlines(&cinfo, &row, 1);
    }

    jpeg_finish_compress(&cinfo);
    jpeg_destroy_compress(&cinfo);
    std::fclose(fp);
    return true;
}

// Функция чтения изображения JPEG в float-RGB (3 float на пиксель, [0..1])
// Возвращает true при успехе
bool load_jpeg_rgb_float(const std::string& path, std::vector<float>& rgb_f, int& width, int& height)
{
    std::vector<unsigned char> rgb_b;
    if (!load_jpeg_rgb(path, rgb_b, width, height)) return false;

    const size_t n = (size_t)width * height;
    rgb_f.resize(n * 3);
    for (size_t i = 0; i < n * 3; ++i) {
        rgb_f[i] = byte_to_float01(rgb_b[i]);
    }
    return true;
}

// Функция сохранения изображения JPEG из float-RGB ([0..1], 3 float на пиксель)
// Возвращает true при успехе
bool save_jpeg_rgb_float(const std::string& path, const std::vector<float>& rgb_f, int width, int height, int quality)
{
    const size_t n = (size_t)width * height;
    if (rgb_f.size() < n * 3)
    {
        std::fprintf(stderr, "[ERR] save_jpeg_rgb_float: недостаточный размер (ожидалось %zu, получено %zu)\n",
            n * 3, rgb_f.size());
        return false;
    }

    std::vector<unsigned char> rgb_b(n * 3);
    for (size_t i = 0; i < n * 3; ++i)
    {
        rgb_b[i] = float01_to_byte(rgb_f[i]);
    }
    return save_jpeg_rgb(path, rgb_b.data(), width, height, quality);
}