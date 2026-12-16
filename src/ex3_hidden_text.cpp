#include "common.hpp"

#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct Ex3Options {
    std::string imagePath;
    bool showWindow = false;
    std::string outDir;
};

struct TrackbarContext {
    const cv::Mat* src = nullptr;
    std::string winName;
    std::string outDir;
    double currentGamma = 0.25;
    cv::Mat currentResult;
};

void printUsage(const char* progName) {
    std::cout << "用法: " << progName
              << " [图片路径] [--show] [--out-dir 目录]\n"
              << "默认读取相对路径 images/ex3_dark_hidden_text.jpg。\n"
              << "加上 --show 参数后将启用滑动条实时交互调参窗口。\n";
}

Ex3Options parseArgs(int argc, char** argv) {
    Ex3Options opts;
    std::vector<std::string> positional;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--show") {
            opts.showWindow = true;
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

    const std::string rawPath =
        positional.empty() ? "images/ex3_dark_hidden_text.jpg" : positional[0];
    opts.imagePath = dip::resolveRelativeInput(rawPath);
    return opts;
}

// 仅在 YCrCb 的亮度通道 Y 上做直方图均衡（保留颜色信息）
cv::Mat equalizeLuminanceY(const cv::Mat& src) {
    if (src.channels() == 1) {
        cv::Mat dst;
        cv::equalizeHist(src, dst);
        return dst;
    }
    cv::Mat ycrcb;
    cv::cvtColor(src, ycrcb, cv::COLOR_BGR2YCrCb);
    std::vector<cv::Mat> ch;
    cv::split(ycrcb, ch);
    cv::equalizeHist(ch[0], ch[0]);
    cv::merge(ch, ycrcb);
    cv::Mat dst;
    cv::cvtColor(ycrcb, dst, cv::COLOR_YCrCb2BGR);
    return dst;
}

// 仅在 YCrCb 的亮度通道 Y 上做 CLAHE 自适应局部对比度增强
cv::Mat applyClaheLuminanceY(const cv::Mat& src, double clipLimit = 3.0) {
    cv::Ptr<cv::CLAHE> clahe = cv::createCLAHE(clipLimit, cv::Size(8, 8));
    if (src.channels() == 1) {
        cv::Mat dst;
        clahe->apply(src, dst);
        return dst;
    }
    cv::Mat ycrcb;
    cv::cvtColor(src, ycrcb, cv::COLOR_BGR2YCrCb);
    std::vector<cv::Mat> ch;
    cv::split(ycrcb, ch);
    clahe->apply(ch[0], ch[0]);
    cv::merge(ch, ycrcb);
    cv::Mat dst;
    cv::cvtColor(ycrcb, dst, cv::COLOR_YCrCb2BGR);
    return dst;
}

// 滑动条回调：实时更新 gamma 矫正结果并显示
void onGammaTrackbar(int pos, void* userdata) {
    auto* ctx = static_cast<TrackbarContext*>(userdata);
    if (ctx == nullptr || ctx->src == nullptr) {
        return;
    }
    const int clampedPos = std::max(1, pos);
    if (pos < 1) {
        cv::setTrackbarPos("Gamma x100", ctx->winName, clampedPos);
    }
    ctx->currentGamma = static_cast<double>(clampedPos) / 100.0;
    ctx->currentResult = dip::gammaCorrectionLut(*ctx->src, ctx->currentGamma);

    const std::string label =
        "gamma = " + dip::formatGamma(ctx->currentGamma) + "  (Press S to save, Q/ESC to quit)";
    const int viewW = std::min(1100, ctx->currentResult.cols);
    const cv::Mat preview = dip::annotatePanel(ctx->currentResult, label, viewW);
    cv::imshow(ctx->winName, preview);
}

void runInteractiveMode(const cv::Mat& src, const std::string& outDir, double initialGamma) {
    TrackbarContext ctx;
    ctx.src = &src;
    ctx.winName = "Exercise 3 - Interactive Gamma";
    ctx.outDir = outDir;
    ctx.currentGamma = initialGamma;

    const int initSlider = std::clamp(static_cast<int>(std::lround(initialGamma * 100.0)), 1, 300);
    cv::namedWindow(ctx.winName, cv::WINDOW_AUTOSIZE);
    cv::createTrackbar("Gamma x100", ctx.winName, nullptr, 300, onGammaTrackbar, &ctx);
    cv::setTrackbarPos("Gamma x100", ctx.winName, initSlider);
    onGammaTrackbar(initSlider, &ctx);

    std::cout << "已进入交互模式：拖动滑动条实时调节 gamma，按 's' 保存当前图像，按 'q' 或 ESC 退出。\n";
    while (true) {
        const int key = cv::waitKey(30);
        if (key == 27 || key == 'q' || key == 'Q') {
            break;
        }
        if ((key == 's' || key == 'S') && !ctx.currentResult.empty()) {
            const std::string snapPath =
                outDir + "/ex3_interactive_gamma_" + dip::formatGamma(ctx.currentGamma) + ".png";
            if (cv::imwrite(snapPath, ctx.currentResult)) {
                std::cout << "已保存交互截图: " << snapPath << "\n";
            }
        }
        if (cv::getWindowProperty(ctx.winName, cv::WND_PROP_VISIBLE) < 1.0) {
            break;
        }
    }
    cv::destroyAllWindows();
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Ex3Options opts = parseArgs(argc, argv);
        const std::string outDir = dip::resolveOutputDir(opts.outDir);

        const cv::Mat src = dip::loadImageUint8(opts.imagePath, false);
        std::cout << "=== 练习 3：Gamma 矫正提取暗图隐藏文字 ===\n";
        std::cout << "输入图像: " << opts.imagePath
                  << " | 尺寸: " << src.cols << "x" << src.rows
                  << " | 通道数: " << src.channels() << "\n";

        // 1. 遍历指定 gamma 值（复用练习 1 的查表法 gammaCorrectionLut）
        const std::vector<double> gammas = {0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6};
        std::vector<cv::Mat> sweepPanels;
        const int gridCellW = std::min(480, src.cols);
        sweepPanels.push_back(dip::annotatePanel(src, "Original", gridCellW));

        cv::Mat bestSingleGammaImg;
        constexpr double kBestGamma = 0.25;

        for (double g : gammas) {
            const cv::Mat corrected = dip::gammaCorrectionLut(src, g);
            const std::string gStr = dip::formatGamma(g);
            const std::string outPath = outDir + "/ex3_gamma_" + gStr + ".png";
            if (!cv::imwrite(outPath, corrected)) {
                throw std::runtime_error("保存结果图失败: " + outPath);
            }
            std::cout << "已保存: " << outPath << "\n";
            sweepPanels.push_back(dip::annotatePanel(corrected, "gamma = " + gStr, gridCellW));

            if (std::abs(g - kBestGamma) < 1e-6) {
                bestSingleGammaImg = corrected;
            }
        }

        const cv::Mat gammaGrid = dip::buildGridMontage(sweepPanels, 4);
        const std::string gridPath = outDir + "/ex3_gamma_grid.png";
        if (!cv::imwrite(gridPath, gammaGrid)) {
            throw std::runtime_error("保存 gamma 网格对比图失败: " + gridPath);
        }
        std::cout << "已保存多参数对比图: " << gridPath << "\n";

        // 2. 额外增强尝试 A：先做 gamma 矫正，再在亮度通道 Y 上做直方图均衡 / CLAHE
        const cv::Mat gammaBase = dip::gammaCorrectionLut(src, 0.3);
        const cv::Mat gammaThenHistEq = equalizeLuminanceY(gammaBase);
        const cv::Mat gammaThenClahe = applyClaheLuminanceY(gammaBase, 3.0);

        const std::string histEqPath = outDir + "/ex3_gamma_histeq.png";
        const std::string clahePath = outDir + "/ex3_gamma_clahe.png";
        if (!cv::imwrite(histEqPath, gammaThenHistEq) ||
            !cv::imwrite(clahePath, gammaThenClahe)) {
            throw std::runtime_error("保存后处理增强结果失败。");
        }
        std::cout << "已保存组合增强结果:\n"
                  << "  " << histEqPath << " (gamma=0.3 + Y通道直方图均衡)\n"
                  << "  " << clahePath << " (gamma=0.3 + Y通道 CLAHE)\n";

        // 3. 额外增强尝试 B：对右半部分局部暗区单独做增强（避免左侧高光过曝）
        cv::Mat roiEnhancedFull = src.clone();
        const cv::Rect rightHalfRect(src.cols / 2, 0, src.cols - src.cols / 2, src.rows);
        const cv::Mat rightHalfSrc = src(rightHalfRect);
        const cv::Mat rightHalfGamma = dip::gammaCorrectionLut(rightHalfSrc, 0.25);
        const cv::Mat rightHalfClahe = applyClaheLuminanceY(rightHalfGamma, 3.0);
        rightHalfClahe.copyTo(roiEnhancedFull(rightHalfRect));

        // 同时保存右侧偏中间文字疑似区域的局部放大对比图，便于人眼核对文字细节
        const cv::Rect textRegionRect(
            static_cast<int>(src.cols * 0.52),
            static_cast<int>(src.rows * 0.22),
            static_cast<int>(src.cols * 0.45),
            static_cast<int>(src.rows * 0.48));
        const cv::Mat roiZoomGamma = bestSingleGammaImg(textRegionRect);
        const cv::Mat roiZoomClahe = rightHalfClahe(
            cv::Rect(textRegionRect.x - rightHalfRect.x,
                     textRegionRect.y,
                     textRegionRect.width,
                     textRegionRect.height));

        const std::string roiFullPath = outDir + "/ex3_roi_enhanced.png";
        const std::string roiZoomPath = outDir + "/ex3_roi_zoom.png";
        const cv::Mat roiZoomCompare = dip::buildGridMontage({
            dip::annotatePanel(src(textRegionRect), "ROI Original", 520),
            dip::annotatePanel(roiZoomGamma, "ROI gamma = " + dip::formatGamma(kBestGamma), 520),
            dip::annotatePanel(roiZoomClahe, "ROI gamma=0.25 + CLAHE", 520)
        }, 3);

        if (!cv::imwrite(roiFullPath, roiEnhancedFull) ||
            !cv::imwrite(roiZoomPath, roiZoomCompare)) {
            throw std::runtime_error("保存局部区域增强结果失败。");
        }
        std::cout << "已保存右半局部增强结果:\n"
                  << "  " << roiFullPath << "\n"
                  << "  " << roiZoomPath << "\n";

        // 4. 综合对比图：单一 gamma vs gamma+直方图均衡 vs 右半区局部增强
        const int cmpW = std::min(560, src.cols);
        const cv::Mat methodsCompare = dip::buildGridMontage({
            dip::annotatePanel(bestSingleGammaImg, "Gamma = " + dip::formatGamma(kBestGamma), cmpW),
            dip::annotatePanel(gammaThenHistEq, "Gamma 0.3 + Y HistEq", cmpW),
            dip::annotatePanel(gammaThenClahe, "Gamma 0.3 + Y CLAHE", cmpW),
            dip::annotatePanel(roiEnhancedFull, "Right-Half ROI Enhanced", cmpW)
        }, 2);
        const std::string methodsCmpPath = outDir + "/ex3_methods_comparison.png";
        if (!cv::imwrite(methodsCmpPath, methodsCompare)) {
            throw std::runtime_error("保存方法对比图失败: " + methodsCmpPath);
        }
        std::cout << "已保存增强方法对比图: " << methodsCmpPath << "\n";

        // 5. 保存最佳结果图 output/ex3_best.png
        const std::string bestPath = outDir + "/ex3_best.png";
        if (!cv::imwrite(bestPath, bestSingleGammaImg)) {
            throw std::runtime_error("保存最佳结果图失败: " + bestPath);
        }
        std::cout << "已保存最佳结果图: " << bestPath << " (当前预设 gamma = " << dip::formatGamma(kBestGamma) << ")\n";

        if (opts.showWindow) {
            runInteractiveMode(src, outDir, kBestGamma);
        }
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "[错误] " << ex.what() << "\n";
        return 1;
    }
}
