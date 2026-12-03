#include "jpeg_io.h"

#include <cstdio>
#include <cstdlib>
#include <csetjmp>
#include <cstring>
#include <algorithm>
#include <cmath>

#include <jpeglib.h>

// ---------- Обработчик ошибок libjpeg (без exit/longjmp наружу) ----------
namespace {

    struct JpegErrorMgr {
        jpeg_error_mgr pub;
        jmp_buf        jump;
        char           msg[JMSG_LENGTH_MAX];
    };

    void jpeg_error_exit(j_common_ptr cinfo) {
        JpegErrorMgr* err = reinterpret_cast<JpegErrorMgr*>(cinfo->err);
        (*cinfo->err->format_message)(cinfo, err->msg);
        longjmp(err->jump, 1);
    }

    void jpeg_output_message(j_common_ptr cinfo) {
        char buf[JMSG_LENGTH_MAX];
        (*cinfo->err->format_message)(cinfo, buf);
        std::fprintf(stderr, "[libjpeg] %s\n", buf);
    }

} // namespace

// ---------- Декодирование ----------
bool load_jpeg_rgb(const std::string& path,
    std::vector<unsigned char>& rgb,
    int& width, int& height)
{
    FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) {
        std::fprintf(stderr, "[ERR] Не удалось открыть %s\n", path.c_str());
        return false;
    }

    jpeg_decompress_struct cinfo{};
    JpegErrorMgr jerr{};
    cinfo.err = jpeg_std_error(&jerr.pub);
    jerr.pub.error_exit = jpeg_error_exit;
    jerr.pub.output_message = jpeg_output_message;

    if (setjmp(jerr.jump)) {
        std::fprintf(stderr, "[ERR] libjpeg: %s\n", jerr.msg);
        jpeg_destroy_decompress(&cinfo);
        std::fclose(fp);
        return false;
    }

    jpeg_create_decompress(&cinfo);
    jpeg_stdio_src(&cinfo, fp);
    jpeg_read_header(&cinfo, TRUE);

    cinfo.out_color_space = JCS_RGB;   // всегда RGB
    jpeg_start_decompress(&cinfo);

    width = (int)cinfo.output_width;
    height = (int)cinfo.output_height;
    const int ch = cinfo.output_components;   // 3 после JCS_RGB

    const size_t row_stride = (size_t)width * ch;
    rgb.resize(row_stride * height);

    while (cinfo.output_scanline < cinfo.output_height) {
        JSAMPROW row = rgb.data() + (size_t)cinfo.output_scanline * row_stride;
        jpeg_read_scanlines(&cinfo, &row, 1);
    }

    jpeg_finish_decompress(&cinfo);
    jpeg_destroy_decompress(&cinfo);
    std::fclose(fp);
    return true;
}

// ---------- Кодирование ----------
bool save_jpeg_rgb(const std::string& path,
    const unsigned char* rgb,
    int width, int height,
    int quality)
{
    FILE* fp = std::fopen(path.c_str(), "wb");
    if (!fp) {
        std::fprintf(stderr, "[ERR] Не удалось открыть %s для записи\n", path.c_str());
        return false;
    }

    jpeg_compress_struct cinfo{};
    JpegErrorMgr jerr{};
    cinfo.err = jpeg_std_error(&jerr.pub);
    jerr.pub.error_exit = jpeg_error_exit;
    jerr.pub.output_message = jpeg_output_message;

    if (setjmp(jerr.jump)) {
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
    while (cinfo.next_scanline < cinfo.image_height) {
        JSAMPROW row = const_cast<JSAMPROW>(
            rgb + (size_t)cinfo.next_scanline * row_stride);
        jpeg_write_scanlines(&cinfo, &row, 1);
    }

    jpeg_finish_compress(&cinfo);
    jpeg_destroy_compress(&cinfo);
    std::fclose(fp);
    return true;
}

// ---------- Обёртки под float-RGBA ----------
bool load_jpeg_rgba_float(const std::string& path,
    std::vector<float>& rgba,
    int& width, int& height)
{
    std::vector<unsigned char> rgb;
    if (!load_jpeg_rgb(path, rgb, width, height)) return false;

    const size_t n = (size_t)width * height;
    rgba.resize(n * 4);
    for (size_t i = 0; i < n; ++i) {
        rgba[i * 4 + 0] = (float)rgb[i * 3 + 0];
        rgba[i * 4 + 1] = (float)rgb[i * 3 + 1];
        rgba[i * 4 + 2] = (float)rgb[i * 3 + 2];
        rgba[i * 4 + 3] = 255.0f;      // альфа = непрозрачный
    }
    return true;
}

bool save_jpeg_from_rgba_float(const std::string& path,
    const std::vector<float>& rgba,
    int width, int height,
    int quality)
{
    const size_t n = (size_t)width * height;
    if (rgba.size() < n * 4) {
        std::fprintf(stderr, "[ERR] save_jpeg_from_rgba_float: недостаточный размер\n");
        return false;
    }

    std::vector<unsigned char> rgb(n * 3);
    for (size_t i = 0; i < n; ++i) {
        for (int c = 0; c < 3; ++c) {
            float v = rgba[i * 4 + c];
            v = std::min(255.0f, std::max(0.0f, v));
            rgb[i * 3 + c] = (unsigned char)std::lround(v);
        }
    }
    return save_jpeg_rgb(path, rgb.data(), width, height, quality);
}