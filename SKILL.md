---
name: paper-figure-studio
description: 用 Python 和 Matplotlib 复现或改绘三类论文图。适用于 AgentBias/GAVEL 风格的多面板实验图、带边际分布和残差的预测诊断图，以及用 SHAP 贡献和交互强度绘制的环形网络图。
---

# Paper Figure Studio

先选与研究问题相符的版式。三种版式都用白底和 Matplotlib 自带的 DejaVu Sans。英文标题用粗体，正文用常规体，数学符号用同族斜体。[原图、绘图数据和运行命令见 README](README.md)。

## 比较多个实验结果

用 [agentbias_style.py](scripts/agentbias_style.py) 的 `four_panels()` 建立 2 × 2 面板。`with four_panels() as (fig, axes):` 内完成绘图与导出。画布为 7.12 × 5.35 英寸。标题 9 pt，轴标题 8 pt，图例 7 pt。子图按阅读顺序标 a–d，标题左对齐。

同一方法在各面板保持同色同形。蓝色 `#0F4D92` 配虚线、空心方块；红色 `#B64342` 配实线、空心圆；灰色 `#6C757D` 配菱形对照点。按需调用 `panel_legend(ax)` 把图例放在轴下。差值图加灰色零线。画配对差值的区间时，直接使用配对分析给出的上下界。标注单位、置信水平和比较对象。

参考 [AgentBias 原始 Python 代码](examples/agentbias/plot_figure4.py) 中的折线、区间带、误差棒和注释位置。换数据时，用新数据计算阈值、差值和注释。复现论文原图直接运行 [render.py](examples/agentbias/render.py)。

## 检查预测误差

用 [prediction.py](scripts/prediction.py)。CSV 每行一条预测，列为 `split,observed,predicted`。`split` 使用 `train` 和 `test`。图例写清预测来自训练内、折外还是独立测试。页脚可写划分单位。小量纲数据用 `--digits` 指定 RMSE 和 MAE 的小数位。

主图横轴为观测值，纵轴为预测值。灰色 `#A9A9A9` 表示训练集，酒红 `#973E40` 表示测试集。虚线是两者相等的位置，实线是测试集上以观测值解释预测值的拟合线。上方和右侧的直方图共享各组分箱，每组面积归一。下方残差为观测减预测。脚本从输入重算 R²、RMSE、MAE、测试集斜率和预测与观测的标准差比。

## 看哪些特征共同影响模型预测

用 [interactions.py](scripts/interactions.py)。节点表含 `feature,label,mean_abs_shap`，可用 `angle` 指定位置（度，正右方为 0，逆时针递增）。边表含 `first,second,mean_abs_interaction`，每对特征写一行。两表使用同一模型、样本和输出尺度。

节点值是各样本 |SHAP| 的均值。节点面积随贡献增大，填色由浅青 `#E2F0EF` 加深至 `#46A498`。边值是各样本 SHAP 交互项绝对值的均值。边越强，线越粗，颜色越接近深红 `#99191F`。两条色标分别标出数值和模型输出单位。绝对值只表示强度。未提供的边留空；若只展示部分边，在图注写明选择标准。

## 导出

脚本路径相对于本 skill 目录。将新图输出到研究项目中，保留绘图输入表。交付 PNG 预览和嵌入字体的矢量 PDF。在论文最终尺寸检查图例、误差棒、色标和长标签是否完整。
