# 作业 · Gamma 矫正与三通道直方图均衡（C++17 / OpenCV）

《数字图像处理》第十一周课堂练习。使用 **C++17 + OpenCV + CMake** 实现图像 Gamma 矫正（逐像素与查表法对比）、三通道直方图均衡（BGR 分通道 vs YCrCb 亮度通道对比）以及低照度暗图隐藏文字提取。

> 三个程序均支持无图形界面环境运行，结果自动保存至 `output/` 目录；命令行附加 `--show` 参数时可启用 `cv::imshow` 窗口展示与滑动条交互调参。

---

## 一、实验结果展示

### 练习 1：Gamma 矫正（方法 A 逐像素 vs 方法 B 查表法）

对不同 `gamma` 值进行幂律灰度映射并验证算法一致性与性能（测试图 `images/ex3_dark_hidden_text.jpg`，`1281×720`）：

![练习1不同Gamma值效果对比](output/ex1_comparison.png)

- **一致性验证**：`cv::absdiff` + `cv::countNonZero` 校验**方法 A vs 方法 B = 0**、**方法 B vs 官方 `cv::LUT` = 0**（单通道灰度与 3 通道彩色均完全一致）。
- **性能对比（Release `-O3`，`cv::getTickCount` 实测）**：

| 输入模式 | 图像尺寸 | 方法 A（逐像素 `pow`）单次 / 20次平均 | 方法 B（手写 256 LUT）单次 / 20次平均 | 官方 `cv::LUT` 单次 / 20次平均 | 方法 B 加速比 |
| --- | --- | --- | --- | --- | ---: |
| 3 通道彩色 | `1281×720×3` | 63.5206 ms / 65.8776 ms | 1.6283 ms / 1.7208 ms | 2.4193 ms / 0.2370 ms | **38.28x** |
| 1 通道灰度 | `1281×720×1` | 13.9746 ms / 20.8206 ms | 0.2992 ms / 0.6327 ms | 0.8322 ms / 0.1038 ms | **32.91x** |

---

### 练习 2：三通道直方图均衡（`equalizeHist3C`）

实现了 `cv::Mat equalizeHist3C(const cv::Mat& src, int mode)`，支持单通道（直接均衡）与 3 通道图像（`mode = 0` 通道分离法、`mode = 1` YCrCb 亮度通道法），并对空图与非 8 位图像做严格校验报错。

- 运行 `.\build\ex2_hist_eq.exe` 后会在 `output/` 生成：
  - 图像结果：`ex2_original.png`、`ex2_mode0_bgr_split.png`、`ex2_mode1_ycrcb_y.png`、`ex2_comparison.png`
  - 直方图曲线：`ex2_hist_original.png`、`ex2_hist_mode0.png`、`ex2_hist_mode1.png`、`ex2_hist_comparison.png`
- 注：因测试图 `images/color_test.jpg` 需由本人另行放入 `images/` 目录，当前仓库已完成代码构建及 OpenCV 样本图（`baboon.jpg` 彩色/灰度）与 `--self-test` 边界检查验证；放入 `images/color_test.jpg` 后无参运行即可生成对应结果图。

---

### 练习 3：提取暗图隐藏文字

遍历 `gamma = 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6` 进行暗部提亮，并与“Gamma + Y 通道直方图均衡 / CLAHE”、“右半区局部增强”方案对比：

| 多参数 Gamma 扫描网格对比 | 增强方式综合对比 |
| :---: | :---: |
| ![多参数Gamma对比网格](output/ex3_gamma_grid.png) | ![增强方法对比](output/ex3_methods_comparison.png) |

| 最佳单一 Gamma 结果（`gamma = 0.25`，`output/ex3_best.png`） | 画面右侧偏中间文字区域放大对比 |
| :---: | :---: |
| ![最佳Gamma结果](output/ex3_best.png) | ![右侧暗部隐藏文字局部放大](output/ex3_roi_zoom.png) |

- **最佳参数**：**`gamma = 0.25`**（`gamma = 0.20 ~ 0.30` 均可清晰读出文字，`0.25` 在提升暗部对比度与控制背景块状伪影、避免左侧高光过曝之间最均衡）。
- **隐藏文字位置与内容**：位于画面右侧偏中间的石柱与拱门暗部区域，内容为 **“李竹老师超级帅”**。

---

## 二、项目代码与算法原理详解

### 1. 公共模块设计（`src/common.hpp`）

三个练习共享以下基础组件：
- **输入合法性检查（`validateUint8Image`、`validateGamma`）**：确保输入 `cv::Mat` 非空、深度为 `CV_8U`（8 位无符号整数）、通道数为 1 或 3，且 `gamma > 0` 为有限实数；若图像带 Alpha 通道（4 通道），读取时先转为 3 通道 BGR。
- **相对路径自适应解析（`resolveRelativeInput`、`resolveOutputDir`）**：优先按当前目录的 `images/` 与 `output/` 解析；若用户在 `build/` 子目录下运行，也能自动回退定位 `../images/` 与 `../output/`。
- **网格标注拼接（`annotatePanel`、`buildGridMontage`）**：先在图像顶部拓展 36 像素深色标题栏再写入文字标签，避免文字遮挡原图有效像素。

### 2. 练习 1 原理：Gamma 幂律变换与 LUT 查表加速（`src/ex1_gamma.cpp`）

#### （1）数学模型
Gamma 矫正是典型的非线性点运算（Power-Law Transformation）：

$$
I_{\text{out}}(x, y) = \operatorname{clip}_{[0,255]}\left(\operatorname{round}\left(255 \times \left(\frac{I_{\text{in}}(x, y)}{255.0}\right)^{\gamma}\right)\right)
$$

- 当 `gamma < 1` 时（如 `0.4`、`0.25`），映射曲线在低灰度区斜率远大于 1，能够将压缩在 `[0, 30]` 的暗部灰度显著拉开，增强阴影细节；代价是高光区域斜率变小，亮部层次有所压缩。
- 当 `gamma = 1` 时，输入输出呈线性恒等映射。
- 当 `gamma > 1` 时（如 `2.2`），曲线下凹，暗部被压暗，亮部对比度增强。

#### （2）指针遍历与 1/3 通道统一处理
OpenCV 中 `cv::Mat` 每行像素在内存中连续排列：单通道为 `[P0, P1, ...]`，3 通道为交错的 `[B0, G0, R0, B1, G1, R1, ...]`（行与行之间可能存在对齐填充，但单行内所有通道字节连续）。代码通过：
```cpp
const uchar* srcPtr = src.ptr<uchar>(row);
uchar* dstPtr = dst.ptr<uchar>(row);
const int totalCols = src.cols * src.channels();
```
直接取得行首指针并顺序遍历 `totalCols` 个字节：
- 相比 `at<uchar>(row, col)` / `at<cv::Vec3b>(row, col)` 省去了每次访问的二维坐标乘加与边界断言开销；
- 对 3 通道图像相当于对 B、G、R 三个通道独立执行完全相同的标量映射，单通道与三通道共用同一套遍历逻辑。

#### （3）方法 A vs 方法 B（LUT）复杂度与一致性保证
- **方法 A（逐像素计算）**：对整幅图像共执行 `W × H × C` 次浮点除法、`std::pow` 幂运算与取整饱和截断。对于 `1281×720×3` 图像，需要调用约 **276 万次** `std::pow`（耗时 ~65 ms）。
- **方法 B（256 级查找表 LUT）**：由于 `CV_8U` 像素值域固定只有 `0 ~ 255` 共 256 种离散取值，预先计算好长度 256 的 `std::array<uchar, 256> lut`，对每个像素只需 `O(1)` 数组下标查表 `dstPtr[col] = lut[srcPtr[col]]`。将 `std::pow` 调用次数从 `W × H × C` 骤降为固定的 **256 次**，实测速度提升 **30 ~ 40 倍**。
- **零误差一致性**：方法 A 与方法 B 使用完全相同的 `double` 归一化、`std::pow` 幂运算及 `cv::saturate_cast<uchar>`（四舍五入并截断至 `[0, 255]`），且 `cv::countNonZero` 仅支持单通道，因此用 `cv::absdiff` 求绝对差后调用 `diff.reshape(1)` 统计全部通道的差异元素个数，实测与方法 A、方法 B、官方 `cv::LUT` 三者完全一致（差异为 0）。

### 3. 练习 2 原理：单/三通道直方图均衡与色彩保真（`src/ex2_hist_eq.cpp`）

#### （1）直方图均衡化本质
直方图均衡化通过统计灰度概率密度 `p(r_k) = n_k / (W × H)` 并计算累积分布函数（CDF）：

$$
s_k = \operatorname{round}\left(255 \sum_{j=0}^{k} p(r_j)\right)
$$

把原本集中在局部窄区间的灰度级尽可能均匀展宽到整个 `[0, 255]` 动态范围，从而提升图像全局对比度。

#### （2）模式 0（BGR 通道分离法）为何会偏色
在 BGR 色彩空间中，像素呈现什么颜色取决于 **B、G、R 三个分量的相对比例**。模式 0 对 B、G、R 通道各自独立统计直方图并均衡化，等价于对三个通道施加了**三条互不相同的非线性拉伸曲线**。例如某一通道原分布较集中而被大幅度拉伸、另一通道变化较小，就会直接破坏原始 `B:G:R` 比例，导致画面白平衡偏移、局部或整体偏色。

#### （3）模式 1（YCrCb 亮度通道法）为何能保持颜色
`YCrCb` 色彩空间将亮度信息（`Y`）与色度信息（红差分量 `Cr`、蓝差分量 `Cb`）解耦。模式 1 通过 `cv::cvtColor(..., COLOR_BGR2YCrCb)` 转换后，仅对亮度通道 `Y` 调用 `cv::equalizeHist`，保持 `Cr` 和 `Cb` 不变再反变换回 BGR：
- 仅重新分配了明暗层次与对比度；
- 色相与相对色度比例得以保留，避免了明显色偏（仅在极端高光或暗部像素反变换回 BGR 时可能因超出色域发生极少量 `[0, 255]` 截断）。

#### （4）直方图绘制（`drawHistImage`）
调用 `cv::calcHist` 统计 256 个灰度级的像素频数。若 `YCrCb -> BGR` 反变换导致首尾 `0` 或 `255` 出现极少数截断尖峰，代码检测当首尾峰值超过主体分布（`1..254`）最大值的 2.5 倍时，按主体峰值自适应缩放纵轴，防止主体曲线被压缩贴底，保证 B/G/R 三条曲线分布清晰可读。

### 4. 练习 3 原理：暗图动态范围拉伸与文字提取（`src/ex3_hidden_text.cpp`）

- **暗图隐藏文字的物理成因**：`ex3_dark_hidden_text.jpg` 右侧区域严重曝光不足，背景石壁与隐藏文字的像素灰度被压缩在极窄的低灰阶区间（约 `0 ~ 15`），人眼和普通线性显示无法分辨微弱的灰度差。
- **Gamma 拉伸与后续增强对比**：
  - 取 `gamma < 1` 时（如 `0.25`），对于低灰度像素（如灰度 `3` 与 `6`），归一化值分别为 `0.0118` 与 `0.0235`，经 `x^0.25` 映射后分别跃升为 `0.329`（灰度 `84`）与 `0.392`（灰度 `100`），微弱灰阶差被放大数倍，文字随之浮现。
  - **组合增强与局部增强**：由于原始 JPEG 在极暗区域已存在 8-bit 量化与 8×8 DCT 压缩块，单纯进一步减小 `gamma` 或全局 Y 通道直方图均衡会同时放大块状伪影并使左侧走廊高光过曝。代码额外对比了“Gamma + CLAHE（限制对比度的自适应直方图均衡）”以及“仅针对右半区 ROI 单独增强”，既保护了左侧亮区又放大了右侧文字细节。
- **实时调参交互（`--show`）**：通过 `cv::createTrackbar` 绑定 `Gamma x100` 滑块（`1 ~ 300`），每次拖动实时重建 256 级 LUT 并刷新画面（得益于方法 B 仅约 1.7 ms 的耗时，可做到无卡顿实时预览）。

---

## 三、目录结构

```text
project/
├── .gitignore
├── CMakeLists.txt           # C++17 构建配置（find_package(OpenCV REQUIRED)，开启 -Wall -Wextra）
├── README.md                # 本说明文档
├── src/
│   ├── common.hpp           # 公共头文件（输入校验、Gamma 方法A/B、LUT、拼接与路径解析）
│   ├── ex1_gamma.cpp        # 练习1：Gamma 矫正（逐像素 vs 查表法对比与基准测试）
│   ├── ex2_hist_eq.cpp      # 练习2：三通道直方图均衡（通道分离法 vs YCrCb 亮度通道法）
│   └── ex3_hidden_text.cpp  # 练习3：暗图 Gamma 矫正提取隐藏文字与交互调参
├── images/
│   ├── ex3_dark_hidden_text.jpg  # 原暗图（1281x720）
│   └── color_test.jpg            # （请自行放入彩色测试图）
└── output/                  # 所有生成的结果图与对比图
```

---

## 四、编译与运行方法

在 `project/` 目录下执行：

```powershell
# 1. CMake 配置与编译（本机已验证 MSYS2 UCRT64 g++ 15.2.0 + Ninja + OpenCV 4.13.0）
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build

# 若使用 Visual Studio 2022 + MSVC 预编译 OpenCV，可改用：
# cmake -S . -B build -G "Visual Studio 17 2022" -DOpenCV_DIR="D:/opencv/opencv/build/x64/vc16/lib"
# cmake --build build --config Release

# 2. 运行三个程序（默认无界面保存结果至 output/；加 --show 启用图形窗口）
.\build\ex1_gamma.exe
.\build\ex1_gamma.exe images/color_test.jpg 0.4 --gray

.\build\ex2_hist_eq.exe
.\build\ex2_hist_eq.exe images/color_test.jpg --self-test --show

.\build\ex3_hidden_text.exe
.\build\ex3_hidden_text.exe --show
```
