#include "common.hpp"

#include <cmath>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

struct Ex1Options {
    std::string imagePath;
    double customGamma = 0.4;
    bool hasCustomGamma = false;
    bool forceGray = false;
    bool showWindow = false;
    std::string outDir;
};

bool tryParsePositiveDouble(const std::string& text, double& value) {
    try {
        std::size_t idx = 0;
        const double parsed = std::stod(text, &idx);
        if (idx != text.size() || !std::isfinite(parsed) || parsed <= 0.0) {
            return false;
        }
        value = parsed;
        return true;
    } catch (...) {
        return false;
    }
}

void printUsage(const char* progName) {
    std::cout << "用法: " << progName
              << " [图片路径] [gamma值] [--gray] [--show] [--out-dir 目录]\n"
              << "示例:\n"
              << "  " << progName << "\n"
              << "  " << progName << " images/color_test.jpg 0.4\n"
              << "  " << progName << " images/ex3_dark_hidden_text.jpg 0.4 --gray --show\n";
}

Ex1Options parseArgs(int argc, char** argv) {
    Ex1Options opts;
    std::vector<std::string> positional;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--show") {
            opts.showWindow = true;
        } else if (arg == "--gray") {
            opts.forceGray = true;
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

    if (positional.size() >= 1) {
        double maybeGamma = 0.0;
        // 如果只传了一个位置参数且不是现有文件路径，而是合法正数，则视为 gamma 值
        if (positional.size() == 1 &&
            !std::filesystem::exists(dip::resolveRelativeInput(positional[0])) &&
            tryParsePositiveDouble(positional[0], maybeGamma)) {
            opts.customGamma = maybeGamma;
            opts.hasCustomGamma = true;
        } else {
            opts.imagePath = positional[0];
        }
    }

    if (positional.size() >= 2) {
        if (!tryParsePositiveDouble(positional[1], opts.customGamma)) {
            throw std::invalid_argument("非法的 gamma 值: " + positional[1]);
        }
        opts.hasCustomGamma = true;
    }

    if (positional.size() > 2) {
        throw std::invalid_argument("位置参数过多，请使用 --help 查看用法。");
    }

    if (opts.imagePath.empty()) {
        // 默认优先查找 images/color_test.jpg，其次 images/ex3_dark_hidden_text.jpg
        const std::string colorCandidate = dip::resolveRelativeInput("images/color_test.jpg");
        const std::string darkCandidate = dip::resolveRelativeInput("images/ex3_dark_hidden_text.jpg");
        if (std::filesystem::exists(colorCandidate)) {
            opts.imagePath = colorCandidate;
        } else if (std::filesystem::exists(darkCandidate)) {
            opts.imagePath = darkCandidate;
        } else {
            opts.imagePath = colorCandidate;
        }
    } else {
        opts.imagePath = dip::resolveRelativeInput(opts.imagePath);
    }

    return opts;
}

// 对比单次结果一致性和 OpenCV 官方 cv::LUT 一致性，并返回单次与多次平均耗时
void verifyAndBenchmark(const cv::Mat& src, double gamma) {
    const double tickFreq = cv::getTickFrequency();

    // 单次运行并校验结果一致性
    const int64 tA0 = cv::getTickCount();
    const cv::Mat dstA = dip::gammaCorrectionPixelWise(src, gamma);
    const int64 tA1 = cv::getTickCount();
    const double singleMsA = (tA1 - tA0) * 1000.0 / tickFreq;

    const int64 tB0 = cv::getTickCount();
    const cv::Mat dstB = dip::gammaCorrectionLut(src, gamma);
    const int64 tB1 = cv::getTickCount();
    const double singleMsB = (tB1 - tB0) * 1000.0 / tickFreq;

    // 构造 OpenCV cv::LUT 所需的 1x256 CV_8UC1 查找表矩阵
    const std::array<uchar, 256> lutArray = dip::buildGammaLutArray(gamma);
    cv::Mat lutMat(1, 256, CV_8UC1);
    std::copy(lutArray.begin(), lutArray.end(), lutMat.ptr<uchar>(0));

    cv::Mat dstCvLut;
    const int64 tC0 = cv::getTickCount();
    cv::LUT(src, lutMat, dstCvLut);
    const int64 tC1 = cv::getTickCount();
    const double singleMsCvLut = (tC1 - tC0) * 1000.0 / tickFreq;

    const int diffAB = dip::countDiffElements(dstA, dstB);
    const int diffBCv = dip::countDiffElements(dstB, dstCvLut);

    // 多次重复计时（20 次）以获得更稳定的平均耗时对比
    constexpr int kRepeat = 20;
    cv::Mat sinkA;
    const int64 loopA0 = cv::getTickCount();
    for (int i = 0; i < kRepeat; ++i) {
        sinkA = dip::gammaCorrectionPixelWise(src, gamma);
    }
    const int64 loopA1 = cv::getTickCount();
    const double avgMsA = (loopA1 - loopA0) * 1000.0 / (tickFreq * kRepeat);

    cv::Mat sinkB;
    const int64 loopB0 = cv::getTickCount();
    for (int i = 0; i < kRepeat; ++i) {
        sinkB = dip::gammaCorrectionLut(src, gamma);
    }
    const int64 loopB1 = cv::getTickCount();
    const double avgMsB = (loopB1 - loopB0) * 1000.0 / (tickFreq * kRepeat);

    cv::Mat sinkC;
    const int64 loopC0 = cv::getTickCount();
    for (int i = 0; i < kRepeat; ++i) {
        cv::LUT(src, lutMat, sinkC);
    }
    const int64 loopC1 = cv::getTickCount();
    const double avgMsCvLut = (loopC1 - loopC0) * 1000.0 / (tickFreq * kRepeat);
    if (sinkA.empty() || sinkB.empty() || sinkC.empty()) {
        throw std::runtime_error("计时循环输出异常。");
    }

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "------------------------------------------------------------\n";
    std::cout << "Gamma = " << dip::formatGamma(gamma) << " 一致性与性能测试:\n";
    std::cout << "  absdiff + countNonZero(方法A vs 方法B)  = " << diffAB
              << (diffAB == 0 ? " (完全一致)" : " (存在差异!)") << "\n";
    std::cout << "  absdiff + countNonZero(方法B vs cv::LUT) = " << diffBCv
              << (diffBCv == 0 ? " (与官方 cv::LUT 完全一致)" : " (存在差异!)") << "\n";
    std::cout << "  方法A (逐像素 ptr+pow) : 单次 = " << singleMsA
              << " ms, " << kRepeat << "次平均 = " << avgMsA << " ms\n";
    std::cout << "  方法B (手写 256 LUT)   : 单次 = " << singleMsB
              << " ms, " << kRepeat << "次平均 = " << avgMsB << " ms\n";
    std::cout << "  官方  (cv::LUT 对照)   : 单次 = " << singleMsCvLut
              << " ms, " << kRepeat << "次平均 = " << avgMsCvLut << " ms\n";
    if (avgMsB > 0.0) {
        std::cout << "  加速比 (方法A / 方法B) : " << std::setprecision(2)
                  << (avgMsA / avgMsB) << "x\n";
    }

    if (diffAB != 0 || diffBCv != 0) {
        throw std::runtime_error("Gamma 矫正一致性校验失败！");
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Ex1Options opts = parseArgs(argc, argv);
        const std::string outDir = dip::resolveOutputDir(opts.outDir);

        const cv::Mat src = dip::loadImageUint8(opts.imagePath, opts.forceGray);
        std::cout << "=== 练习 1：Gamma 矫正（方法 A 逐像素 vs 方法 B 查表法）===\n";
        std::cout << "输入图像: " << opts.imagePath
                  << " | 尺寸: " << src.cols << "x" << src.rows
                  << " | 通道数: " << src.channels()
                  << (src.channels() == 1 ? " (单通道灰度图)" : " (3通道彩色图)") << "\n";

        // 对基准 gamma 值运行一致性检验与耗时对比
        verifyAndBenchmark(src, opts.customGamma);

        // 对题目要求的三组 gamma 值生成结果图并验证一致性
        const std::vector<double> presetGammas = {0.4, 1.0, 2.2};
        std::vector<cv::Mat> panels;
        const int panelWidth = std::min(480, src.cols);
        panels.push_back(dip::annotatePanel(src, "Original", panelWidth));

        for (double g : presetGammas) {
            const cv::Mat resA = dip::gammaCorrectionPixelWise(src, g);
            const cv::Mat resB = dip::gammaCorrectionLut(src, g);
            const int diff = dip::countDiffElements(resA, resB);
            if (diff != 0) {
                throw std::runtime_error("预设 gamma=" + dip::formatGamma(g) + " 方法A与方法B不一致。");
            }

            const std::string gStr = dip::formatGamma(g);
            const std::string outPath = outDir + "/ex1_gamma_" + gStr + ".png";
            if (!cv::imwrite(outPath, resB)) {
                throw std::runtime_error("保存结果失败: " + outPath);
            }
            std::cout << "已保存: " << outPath << " (方法A/B 差异像素元素数 = " << diff << ")\n";
            panels.push_back(dip::annotatePanel(resB, "gamma = " + gStr, panelWidth));
        }

        // 若命令行指定了非预设的自定义 gamma，也单独保存一张结果图
        if (opts.hasCustomGamma) {
            bool isPreset = false;
            for (double g : presetGammas) {
                if (std::abs(opts.customGamma - g) < 1e-9) {
                    isPreset = true;
                    break;
                }
            }
            if (!isPreset) {
                const cv::Mat customRes = dip::gammaCorrectionLut(src, opts.customGamma);
                const std::string gStr = dip::formatGamma(opts.customGamma);
                const std::string customPath = outDir + "/ex1_gamma_custom_" + gStr + ".png";
                if (!cv::imwrite(customPath, customRes)) {
                    throw std::runtime_error("保存自定义 gamma 结果失败: " + customPath);
                }
                std::cout << "已保存自定义结果: " << customPath << "\n";
                panels.push_back(dip::annotatePanel(customRes, "custom gamma = " + gStr, panelWidth));
            }
        }

        const int gridCols = (panels.size() <= 4) ? 2 : 3;
        const cv::Mat comparison = dip::buildGridMontage(panels, gridCols);
        const std::string cmpPath = outDir + "/ex1_comparison.png";
        if (!cv::imwrite(cmpPath, comparison)) {
            throw std::runtime_error("保存对比图失败: " + cmpPath);
        }
        std::cout << "已保存对比图: " << cmpPath << "\n";

        if (opts.showWindow) {
            cv::imshow("Exercise 1 - Gamma Correction Comparison", comparison);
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
