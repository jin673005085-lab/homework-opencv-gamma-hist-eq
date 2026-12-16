#pragma once

#include <opencv2/opencv.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace dip {

// 检查输入图像是否为非空的 8 位单通道或三通道图像
inline void validateUint8Image(const cv::Mat& src, const std::string& funcName) {
    if (src.empty()) {
        throw std::invalid_argument(funcName + ": 输入图像为空，请检查图片路径或读取是否成功。");
    }
    if (src.depth() != CV_8U) {
        throw std::invalid_argument(
            funcName + ": 仅支持 8 位无符号图像 (CV_8U)，当前图像深度编号为 " +
            std::to_string(src.depth()) + "。");
    }
    if (src.channels() != 1 && src.channels() != 3) {
        throw std::invalid_argument(
            funcName + ": 仅支持单通道或三通道图像，当前通道数为 " +
            std::to_string(src.channels()) + "。");
    }
}

// 检查 gamma 参数是否合法（必须为有限正数）
inline void validateGamma(double gamma, const std::string& funcName) {
    if (!std::isfinite(gamma) || gamma <= 0.0) {
        throw std::invalid_argument(
            funcName + ": gamma 参数必须大于 0 且为有限实数，当前值为 " +
            std::to_string(gamma) + "。");
    }
}

// 格式化 gamma 数值（如 0.4、0.25、1.0、2.2），用于标注和文件名
inline std::string formatGamma(double gamma, int maxPrecision = 3) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(maxPrecision) << gamma;
    std::string text = oss.str();
    const std::size_t dotPos = text.find('.');
    if (dotPos != std::string::npos) {
        while (text.size() > dotPos + 2 && text.back() == '0') {
            text.pop_back();
        }
    }
    return text;
}

// 建立 256 级 gamma 矫正查找表（uchar 数组）
inline std::array<uchar, 256> buildGammaLutArray(double gamma) {
    validateGamma(gamma, "buildGammaLutArray");

    std::array<uchar, 256> lut{};
    for (int i = 0; i < 256; ++i) {
        // 1. 下标归一化到 [0, 1]
        const double normalized = static_cast<double>(i) / 255.0;
        // 2. 执行幂次变换 Output = Input ^ gamma
        const double output = std::pow(normalized, gamma);
        // 3. 反归一化并做 saturate_cast 防止溢出
        lut[static_cast<std::size_t>(i)] = cv::saturate_cast<uchar>(output * 255.0);
    }
    return lut;
}

// 方法A：使用 ptr<uchar>(row) 逐像素计算 gamma 矫正（支持 1 通道和 3 通道）
inline cv::Mat gammaCorrectionPixelWise(const cv::Mat& src, double gamma) {
    validateUint8Image(src, "gammaCorrectionPixelWise");
    validateGamma(gamma, "gammaCorrectionPixelWise");

    cv::Mat dst(src.size(), src.type());
    const int totalCols = src.cols * src.channels();

    for (int row = 0; row < src.rows; ++row) {
        const uchar* srcPtr = src.ptr<uchar>(row);
        uchar* dstPtr = dst.ptr<uchar>(row);
        for (int col = 0; col < totalCols; ++col) {
            // 1. 像素值归一化到 [0, 1]
            const double normalized = static_cast<double>(srcPtr[col]) / 255.0;
            // 2. 做 gamma 变换：Output = Input ^ gamma
            const double output = std::pow(normalized, gamma);
            // 3. 乘以 255 并做 saturate_cast<uchar> 防止溢出
            dstPtr[col] = cv::saturate_cast<uchar>(output * 255.0);
        }
    }
    return dst;
}

// 方法B：查表法实现 gamma 矫正（使用 ptr<uchar>(row) 遍历读表）
inline cv::Mat gammaCorrectionLut(const cv::Mat& src, double gamma) {
    validateUint8Image(src, "gammaCorrectionLut");
    const std::array<uchar, 256> lut = buildGammaLutArray(gamma);

    cv::Mat dst(src.size(), src.type());
    const int totalCols = src.cols * src.channels();

    for (int row = 0; row < src.rows; ++row) {
        const uchar* srcPtr = src.ptr<uchar>(row);
        uchar* dstPtr = dst.ptr<uchar>(row);
        for (int col = 0; col < totalCols; ++col) {
            dstPtr[col] = lut[srcPtr[col]];
        }
    }
    return dst;
}

// 使用 cv::absdiff 与 cv::countNonZero 统计两幅图像不同元素个数（0 表示完全一致）
inline int countDiffElements(const cv::Mat& a, const cv::Mat& b) {
    if (a.size() != b.size() || a.type() != b.type()) {
        throw std::invalid_argument("countDiffElements: 两幅图像尺寸或类型不一致。");
    }
    cv::Mat diff;
    cv::absdiff(a, b, diff);
    if (!diff.isContinuous()) {
        diff = diff.clone();
    }
    // cv::countNonZero 要求单通道，reshape(1) 后逐通道检查每个元素
    return cv::countNonZero(diff.reshape(1));
}

// 解析相对输入路径：优先当前工作目录，若从 build/ 运行则回退检查上一级目录
inline std::string resolveRelativeInput(const std::string& relativePath) {
    namespace fs = std::filesystem;
    if (fs::exists(relativePath)) {
        return relativePath;
    }
    const fs::path inputPath(relativePath);
    if (inputPath.is_relative()) {
        const fs::path parentRelative = fs::path("..") / inputPath;
        if (fs::exists(parentRelative)) {
            return parentRelative.generic_string();
        }
    }
    return relativePath;
}

// 解析并创建输出目录：优先当前目录 output/，若从 build/ 运行则使用 ../output/
inline std::string resolveOutputDir(const std::string& customDir = "") {
    namespace fs = std::filesystem;
    fs::path outDir;
    if (!customDir.empty()) {
        outDir = fs::path(customDir);
    } else if (fs::exists("images") || !fs::exists("../images")) {
        outDir = fs::path("output");
    } else {
        outDir = fs::path("..") / "output";
    }
    fs::create_directories(outDir);
    return outDir.generic_string();
}

// 加载 8 位图像（若存在 Alpha 通道则转为 BGR，支持可选强制灰度读取）
inline cv::Mat loadImageUint8(const std::string& path, bool forceGray = false) {
    const int flags = forceGray ? cv::IMREAD_GRAYSCALE : cv::IMREAD_UNCHANGED;
    cv::Mat img = cv::imread(path, flags);
    if (img.empty()) {
        throw std::runtime_error("无法读取图像文件: " + path);
    }
    if (img.channels() == 4) {
        cv::cvtColor(img, img, cv::COLOR_BGRA2BGR);
    }
    validateUint8Image(img, "loadImageUint8");
    return img;
}

// 将单通道图转为 3 通道 BGR，便于统一拼接和彩色标注
inline cv::Mat ensureBgr(const cv::Mat& img) {
    if (img.channels() == 3) {
        return img.clone();
    }
    if (img.channels() == 1) {
        cv::Mat bgr;
        cv::cvtColor(img, bgr, cv::COLOR_GRAY2BGR);
        return bgr;
    }
    throw std::invalid_argument("ensureBgr: 仅支持 1 通道或 3 通道图像。");
}

// 为图像按目标宽度等比缩放并在顶部添加深色标题栏，避免遮挡图像本身
inline cv::Mat annotatePanel(const cv::Mat& img, const std::string& label, int targetWidth = 0) {
    cv::Mat panel = ensureBgr(img);
    if (targetWidth > 0 && panel.cols != targetWidth) {
        const double scale = static_cast<double>(targetWidth) / static_cast<double>(panel.cols);
        const int targetHeight = std::max(1, static_cast<int>(std::lround(panel.rows * scale)));
        const int interp = (scale < 1.0) ? cv::INTER_AREA : cv::INTER_LINEAR;
        cv::resize(panel, panel, cv::Size(targetWidth, targetHeight), 0.0, 0.0, interp);
    }

    constexpr int kHeaderHeight = 36;
    cv::Mat withHeader;
    cv::copyMakeBorder(panel, withHeader, kHeaderHeight, 0, 0, 0,
                       cv::BORDER_CONSTANT, cv::Scalar(32, 32, 32));
    cv::putText(withHeader, label, cv::Point(10, 25),
                cv::FONT_HERSHEY_SIMPLEX, 0.65, cv::Scalar(240, 240, 240), 1, cv::LINE_AA);
    return withHeader;
}

// 将若干同尺寸标注面板按指定列数拼接成网格对比图
inline cv::Mat buildGridMontage(const std::vector<cv::Mat>& panels, int cols, int gap = 12) {
    if (panels.empty() || cols <= 0) {
        throw std::invalid_argument("buildGridMontage: 面板列表不能为空且列数必须大于 0。");
    }
    const int cellW = panels.front().cols;
    const int cellH = panels.front().rows;
    const int numPanels = static_cast<int>(panels.size());
    const int rows = (numPanels + cols - 1) / cols;

    const int totalW = cols * cellW + (cols + 1) * gap;
    const int totalH = rows * cellH + (rows + 1) * gap;
    cv::Mat canvas(totalH, totalW, CV_8UC3, cv::Scalar(20, 20, 20));

    for (int idx = 0; idx < numPanels; ++idx) {
        const int r = idx / cols;
        const int c = idx % cols;
        const int x = gap + c * (cellW + gap);
        const int y = gap + r * (cellH + gap);

        cv::Mat resized;
        if (panels[idx].size() != cv::Size(cellW, cellH)) {
            cv::resize(panels[idx], resized, cv::Size(cellW, cellH));
        } else {
            resized = panels[idx];
        }
        resized.copyTo(canvas(cv::Rect(x, y, cellW, cellH)));
    }
    return canvas;
}

}  // namespace dip
