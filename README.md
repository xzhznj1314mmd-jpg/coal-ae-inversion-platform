# 煤岩声发射/微震多方法定位与震源反演综合平台 (V1.3)

面向中国矿业大学《煤岩地球物理学》课程研究与煤岩微破裂科研分析的纯 Python 交互式平台（Streamlit + Plotly + Matplotlib），在一套软件中完整整合 **试样几何建模标定** 与 **5 类经典地球物理定位及震源反演方法**，内置 90 个真实 6 通道煤岩声发射精选样例（仅 0.55 MB），同时支持直接流式解析原始 PAC PCI-2 AEwin `.DTA` 二进制文件。

## 核心功能模块

1. **试样几何建模、表面选点标定与自动调检（第 1 页）**
   - 支持 **长方体 / 立方体（X×Y×Z）**、**圆柱体（ΦD×H）**、**球体（ΦD）** 三类试样参数化建模；
   - 自动识别 `.DTA` 活跃通道，支持 **2D 表面/侧面展开图点击选点** + 3D 实时预览（含外法向箭头）+ 标定表 CSV 导入/导出；
   - 内置 **4 项自动标定调检**：贴面合法性检查、阵型 GDOP/共面度/SiGMA 条件数体检、实测通道到时残差反查（自动发现接反通道）、已知点断铅标定精度验证；
   - 内置矢量化 **AIC / STA-LTA** P 波初至自动拾取与初动极性/幅值提取。
2. **贝叶斯反演定位（Averbuch et al., 2025 3D 扩展 + 2D 原文复现）**
   - 在试样实体域内联合反演微破裂空间位置与等效 P 波波速 $P(x_s, y_s, z_s, V_p \mid D)$；
   - 输出 `X-Y / X-Z / Y-Z` 边缘后验云图、`P(Vp | D)` 波速后验分布，并附南极冰山 2D TDOA vs TDOA+Azimuth 原文复现。
3. **非线性概率定位（NonLinLoc 风格 Oct-Tree + EDT/L2）**
   - 纯 Python 复现 Lomax (2000, 2005) 八叉树（Oct-Tree）自适应重要性采样与抗粗差等差时（EDT）似然函数；
   - 输出 3D 后验概率采样云图与 68% / 95% 置信误差椭球。
4. **双差相对重定位（HypoDD / `relocDD-py` 风格 + 波形互相关 WCC）**
   - 自动配对邻近事件，结合目录到时差与 P 波波形互相关精确时差（WCC），通过稀疏阻尼 LSQR 迭代重定位；
   - 同屏对比重定位前后 3D 微破裂空间分布与双差残差收敛曲线。
5. **P 波初动极性震源机制反演（FOCMEC / HASH / `SKHASH` 风格）**
   - 基于 Aki & Richards P 波辐射花样开展全震源球网格搜索 + HASH 随机位置扰动不确定度评估；
   - 绘制带可行解云的沙滩球，并提供 16 台站标准验证算例对比。
6. **全矩张量反演（SiGMA 法，适配实验室试样替代地壳尺度的 gCAP）**
   - 针对地壳层状模型 gCAP 与实验室有限试样物理边界不匹配的问题，采用 6 通道 **SiGMA 全矩张量反演（Ohtsu 1995）**；
   - 自动过滤有效 6 通道事件，输出 Vavryčuk (2015) `ISO / CLVD / DC` 分解、Ohtsu 剪切比例 `X` 与裂纹类型分类（剪切 / 混合 / 张拉压缩）、Hudson 源型菱形图、全矩张量沙滩球及一键 CSV 综合导出。

## 本地快速启动

1. 安装依赖（Python 3.9–3.13）：
   ```bash
   pip install -r requirements.txt
   ```
2. 启动软件（Windows 可直接双击 `run_app.bat`，或命令行运行）：
   ```bash
   streamlit run app.py
   ```

## Streamlit Community Cloud 在线部署指南（免费生成在线网址）

1. 访问 [share.streamlit.io](https://share.streamlit.io/) 并使用 GitHub 账号登录；
2. 点击 **Create app** → **Deploy a public app from GitHub**；
3. 选择本仓库、分支 `main`、主文件 `app.py`，点击 **Deploy**（仓库已内置 `requirements.txt` 与 Linux 中文字体清单 `packages.txt`，约 1–2 分钟即可生成免安装的在线交互网址）。
