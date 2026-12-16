#include "common.hpp"

#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

// 对 8 位单通道或三通道图像执行直方图均衡
// mode = 0: 通道分离法（B/G/R 各自独立均衡化后合并）
// mode = 1: 亮度通道法（转到 YCrCb 后仅对 Y 通道均衡化，再转回 BGR）
cv::Mat equalizeHist3C(const cv::Mat& src, int mode) {
    // 1. 严格输入校验：非空、8 位深度、1 或 3 通道
    if (src.empty()) {
        throw std::invalid_argument("equalizeHist3C: 输入图像为空，无法进行直方图均衡。");
    }
    if (src.depth() != CV_8U) {
        throw std::invalid_argument(
            "equalizeHist3C: 仅支持 8 位无符号图像 (CV_8U)，当前深度编号为 " +
            std::to_string(src.depth()) + "。");
    }

    // 单通道灰度图直接调用 OpenCV 原生 equalizeHist
    if (src.channels() == 1) {
        cv::Mat dst;
        cv::equalizeHist(src, dst);
        return dst;
    }

    if (src.channels() != 3) {
        throw std::invalid_argument(
            "equalizeHist3C: 仅支持 1 通道或 3 通道图像，当前通道数为 " +
            std::to_string(src.channels()) + "。");
    }

    if (mode == 0) {
        // 模式 0：通道分离法（直接对 B/G/R 三个颜色通道各自均衡）
        std::vector<cv::Mat> bgrChannels;
        cv::split(src, bgrChannels);
        for (int c = 0; c < 3; ++c) {
            cv::equalizeHist(bgrChannels[static_cast<std::size_t>(c)],
                             bgrChannels[static_cast<std::size_t>(c)]);
        }
        cv::Mat dst;
        cv::merge(bgrChannels, dst);
        return dst;
    }

    if (mode == 1) {
        // 模式 1：亮度通道法（转换到 YCrCb 色彩空间，仅均衡 Y 亮度通道以保持色度）
        cv::Mat ycrcb;
        cv::cvtColor(src, ycrcb, cv::COLOR_BGR2YCrCb);

        std::vector<cv::Mat> ycrcbChannels;
        cv::split(ycrcb, ycrcbChannels);
        cv::equalizeHist(ycrcbChannels[0], ycrcbChannels[0]);
        cv::merge(ycrcbChannels, ycrcb);

        cv::Mat dst;
        cv::cvtColor(ycrcb, dst, cv::COLOR_YCrCb2BGR);
        return dst;
    }

    throw std::invalid_argument(
        "equalizeHist3C: 无效的 mode=" + std::to_string(mode) +
        "，仅支持 0（通道分离法）或 1（YCrCb 亮度通道法）。");
}

namespace {

struct Ex2Options {
    std::string imagePath;
    bool forceGray = false;
    bool showWindow = false;
    bool runSelfTest = false;
    std::string outDir;
};

void printUsage(const char* progName) {
    std::cout << "用法: " << progName
              << " [图片路径] [--gray] [--show] [--self-test] [--out-dir 目录]\n"
              << "默认读取相对路径 images/color_test.jpg。\n";
}

Ex2Options parseArgs(int argc, char** argv) {
    Ex2Options opts;
    std::vector<std::string> positional;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--show") {
            opts.showWindow = true;
        } else if (arg == "--gray") {
            opts.forceGray = true;
        } else if (arg == "--self-test") {
            opts.runSelfTest = true;
        } else if (arg == "--help" || arg == "-h") {
            printUsage(argv[0]);
            std::exit(0);
        } else if (arg == "--out-dir") {
            if (i + 1 >= argc) {
                throw std::invalid_argument("--out-dir 缺少目录参数。");
            }
            opts.outDir = argv[++i];
        } else if (!arg.empty() && arg[0] == '-') {
            throw std::invalid_argument("未知选项: " + arg);
        } else {
            positional.push_back(arg);
        }
    }

    if (positional.size() > 1) {
        throw std::invalid_argument("位置参数过多，请使用 --help 查看用法。");
    }

    const std::string rawPath = positional.empty() ? "images/color_test.jpg" : positional[0];
    opts.imagePath = dip::resolveRelativeInput(rawPath);
    return opts;
}

// 使用 cv::calcHist 绘制直方图曲线（彩色图绘制 B/G/R 三条曲线，灰度图绘制单条曲线）
cv::Mat drawHistImage(const cv::Mat& img, const std::string& title) {
    if (img.empty() || img.depth() != CV_8U) {
        throw std::invalid_argument("drawHistImage: 仅支持非空 CV_8U 图像。");
    }

    constexpr int kWidth = 640;
    constexpr int kHeight = 400;
    constexpr int kLeft = 56;
    constexpr int kRight = 24;
    constexpr int kTop = 52;
    constexpr int kBottom = 46;

    const int plotW = kWidth - kLeft - kRight;
    const int plotH = kHeight - kTop - kBottom;

    cv::Mat canvas(kHeight, kWidth, CV_8UC3, cv::Scalar(255, 255, 255));

    // 绘制背景网格线与坐标轴
    for (int gx = 0; gx <= 4; ++gx) {
        const int x = kLeft + (gx * plotW) / 4;
        cv::line(canvas, cv::Point(x, kTop), cv::Point(x, kTop + plotH),
                 cv::Scalar(230, 230, 230), 1);
        const int binLabel = (gx == 4) ? 255 : gx * 64;
        cv::putText(canvas, std::to_string(binLabel), cv::Point(x - 12, kTop + plotH + 22),
                    cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(80, 80, 80), 1, cv::LINE_AA);
    }
    for (int gy = 1; gy <= 4; ++gy) {
        const int y = kTop + (gy * plotH) / 4;
        cv::line(canvas, cv::Point(kLeft, y), cv::Point(kLeft + plotW, y),
                 cv::Scalar(235, 235, 235), 1);
    }
    cv::rectangle(canvas, cv::Rect(kLeft, kTop, plotW, plotH), cv::Scalar(90, 90, 90), 1);

    // 标题与横轴说明
    cv::putText(canvas, title, cv::Point(kLeft, 30),
                cv::FONT_HERSHEY_SIMPLEX, 0.72, cv::Scalar(30, 30, 30), 2, cv::LINE_AA);
    cv::putText(canvas, "Intensity (0 - 255)", cv::Point(kLeft + plotW / 2 - 70, kHeight - 8),
                cv::FONT_HERSHEY_SIMPLEX, 0.48, cv::Scalar(70, 70, 70), 1, cv::LINE_AA);

    std::vector<cv::Mat> planes;
    cv::split(img, planes);

    constexpr int histSize = 256;
    const float range[] = {0.0f, 256.0f};
    const float* histRange[] = {range};

    std::vector<cv::Mat> hists(planes.size());
    double globalMax = 1.0;
    double interiorMax = 0.0;
    for (std::size_t c = 0; c < planes.size(); ++c) {
        cv::calcHist(&planes[c], 1, nullptr, cv::Mat(), hists[c], 1, &histSize, histRange, true, false);
        for (int i = 0; i < histSize; ++i) {
            const double val = static_cast<double>(hists[c].at<float>(i));
            globalMax = std::max(globalMax, val);
            if (i > 0 && i < histSize - 1) {
                interiorMax = std::max(interiorMax, val);
            }
        }
    }
    // 当首尾溢出尖峰（0 或 255）远高于主体分布时，按主体峰值缩放纵轴以保持曲线清晰可读
    const double scaleMax =
        (interiorMax > 0.0 && globalMax > interiorMax * 2.5)
            ? (interiorMax * 1.15)
            : globalMax;

    const std::vector<cv::Scalar> colors = (planes.size() == 1)
        ? std::vector<cv::Scalar>{cv::Scalar(50, 50, 50)}
        : std::vector<cv::Scalar>{
              cv::Scalar(220, 90, 30),   // B 通道（蓝）
              cv::Scalar(40, 170, 40),   // G 通道（绿）
              cv::Scalar(35, 45, 225)    // R 通道（红）
          };

    const std::vector<std::string> names = (planes.size() == 1)
        ? std::vector<std::string>{"Gray"}
        : std::vector<std::string>{"B", "G", "R"};

    // 绘制各通道直方图折线
    const double binStep = static_cast<double>(plotW) / static_cast<double>(histSize - 1);
    for (std::size_t c = 0; c < hists.size(); ++c) {
        for (int i = 1; i < histSize; ++i) {
            const double v0 = std::min(1.0, static_cast<double>(hists[c].at<float>(i - 1)) / scaleMax);
            const double v1 = std::min(1.0, static_cast<double>(hists[c].at<float>(i)) / scaleMax);
            const int x0 = kLeft + static_cast<int>(std::lround((i - 1) * binStep));
            const int x1 = kLeft + static_cast<int>(std::lround(i * binStep));
            const int y0 = kTop + plotH - static_cast<int>(std::lround(v0 * (plotH - 8)));
            const int y1 = kTop + plotH - static_cast<int>(std::lround(v1 * (plotH - 8)));
            cv::line(canvas, cv::Point(x0, y0), cv::Point(x1, y1), colors[c], 2, cv::LINE_AA);
        }

        // 右上角绘制图例
        const int lx = kWidth - kRight - static_cast<int>((hists.size() - c) * 58);
        cv::line(canvas, cv::Point(lx, 24), cv::Point(lx + 18, 24), colors[c], 3, cv::LINE_AA);
        cv::putText(canvas, names[c], cv::Point(lx + 22, 29),
                    cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(40, 40, 40), 1, cv::LINE_AA);
    }

    return canvas;
}

// 验证边界输入检查与单通道兼容行为
void runSelfTests() {
    std::cout << "=== 运行 equalizeHist3C 边界校验自检 ===\n";

    // 1. 空图检查
    bool caughtEmpty = false;
    try {
        equalizeHist3C(cv::Mat(), 0);
    } catch (const std::invalid_argument& e) {
        caughtEmpty = true;
        std::cout << "  [通过] 空图像校验触发报错: " << e.what() << "\n";
    }
    if (!caughtEmpty) {
        throw std::runtime_error("自检失败：空图像未触发异常。");
    }

    // 2. 非 8 位图像检查（CV_16UC3 / CV_32FC3）
    bool caughtNon8U = false;
    try {
        cv::Mat img16(16, 16, CV_16UC3, cv::Scalar(100, 200, 300));
        equalizeHist3C(img16, 1);
    } catch (const std::invalid_argument& e) {
        caughtNon8U = true;
        std::cout << "  [通过] 非8位图像校验触发报错: " << e.what() << "\n";
    }
    if (!caughtNon8U) {
        throw std::runtime_error("自检失败：非 8 位图像未触发异常。");
    }

    // 3. 单通道图像正常处理检查
    cv::Mat gray(32, 32, CV_8UC1);
    cv::randu(gray, 20, 120);
    const cv::Mat grayEq0 = equalizeHist3C(gray, 0);
    const cv::Mat grayEq1 = equalizeHist3C(gray, 1);
    cv::Mat grayRef;
    cv::equalizeHist(gray, grayRef);
    if (dip::countDiffElements(grayEq0, grayRef) != 0 ||
        dip::countDiffElements(grayEq1, grayRef) != 0) {
        throw std::runtime_error("自检失败：单通道图像直方图均衡结果与 cv::equalizeHist 不一致。");
    }
    std::cout << "  [通过] 单通道 CV_8UC1 图像可正常均衡并与原生 equalizeHist 完全一致。\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Ex2Options opts = parseArgs(argc, argv);

        if (opts.runSelfTest) {
            runSelfTests();
        }

        const std::string outDir = dip::resolveOutputDir(opts.outDir);
        const cv::Mat src = dip::loadImageUint8(opts.imagePath, opts.forceGray);

        std::cout << "=== 练习 2：三通道直方图均衡（通道分离法 vs 亮度通道法）===\n";
        std::cout << "输入图像: " << opts.imagePath
                  << " | 尺寸: " << src.cols << "x" << src.rows
                  << " | 通道数: " << src.channels() << "\n";

        const cv::Mat resMode0 = equalizeHist3C(src, 0);
        const cv::Mat resMode1 = equalizeHist3C(src, 1);

        const std::string origPath = outDir + "/ex2_original.png";
        const std::string mode0Path = outDir + "/ex2_mode0_bgr_split.png";
        const std::string mode1Path = outDir + "/ex2_mode1_ycrcb_y.png";

        if (!cv::imwrite(origPath, src) ||
            !cv::imwrite(mode0Path, resMode0) ||
            !cv::imwrite(mode1Path, resMode1)) {
            throw std::runtime_error("保存均衡化结果图像失败。");
        }
        std::cout << "已保存原图与两种模式结果:\n"
                  << "  " << origPath << "\n"
                  << "  " << mode0Path << "\n"
                  << "  " << mode1Path << "\n";

        // 绘制并保存三张图像各自的 B/G/R（或灰度）直方图
        const cv::Mat histOrig = drawHistImage(src, "Histogram - Original");
        const cv::Mat histMode0 = drawHistImage(resMode0, "Histogram - Mode 0 (BGR Split)");
        const cv::Mat histMode1 = drawHistImage(resMode1, "Histogram - Mode 1 (YCrCb Y)");

        const std::string histOrigPath = outDir + "/ex2_hist_original.png";
        const std::string histMode0Path = outDir + "/ex2_hist_mode0.png";
        const std::string histMode1Path = outDir + "/ex2_hist_mode1.png";

        if (!cv::imwrite(histOrigPath, histOrig) ||
            !cv::imwrite(histMode0Path, histMode0) ||
            !cv::imwrite(histMode1Path, histMode1)) {
            throw std::runtime_error("保存直方图图像失败。");
        }
        std::cout << "已保存三张直方图曲线:\n"
                  << "  " << histOrigPath << "\n"
                  << "  " << histMode0Path << "\n"
                  << "  " << histMode1Path << "\n";

        // 额外拼接一张图像对比图和一张直方图对比图，方便作业报告插入
        const int panelW = std::min(480, src.cols);
        const cv::Mat imgComparison = dip::buildGridMontage({
            dip::annotatePanel(src, "Original", panelW),
            dip::annotatePanel(resMode0, "Mode 0: BGR Split Equalize", panelW),
            dip::annotatePanel(resMode1, "Mode 1: YCrCb Y Equalize", panelW)
        }, 3);
        const cv::Mat histComparison = dip::buildGridMontage({
            histOrig, histMode0, histMode1
        }, 3);

        const std::string imgCmpPath = outDir + "/ex2_comparison.png";
        const std::string histCmpPath = outDir + "/ex2_hist_comparison.png";
        if (!cv::imwrite(imgCmpPath, imgComparison) ||
            !cv::imwrite(histCmpPath, histComparison)) {
            throw std::runtime_error("保存对比图失败。");
        }
        std::cout << "已保存对比图:\n"
                  << "  " << imgCmpPath << "\n"
                  << "  " << histCmpPath << "\n";

        if (opts.showWindow) {
            cv::imshow("Exercise 2 - Image Comparison", imgComparison);
            cv::imshow("Exercise 2 - Histogram Comparison", histComparison);
            std::cout << "图形窗口已打开，按任意键退出...\n";
            cv::waitKey(0);
            cv::destroyAllWindows();
        }
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "[错误] " << ex.what() << "\n";
        return 1;
    }
}
