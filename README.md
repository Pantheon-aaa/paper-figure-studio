# Paper Figure Studio

用 Python 画三类论文图。仓库收录 AgentBias 原始四面板图、两张美国县域流动性研究图，以及复现三张图的代码和数据。三图的英文字体都是 **DejaVu Sans**。

| AgentBias 四面板实验图 | 观测、预测与残差 | SHAP 特征交互网络 |
| --- | --- | --- |
| [![AgentBias 四面板](previews/agentbias.png)](previews/agentbias.pdf) | [![测试集预测与残差](previews/prediction.png)](previews/prediction.pdf) | [![县域特征交互网络](previews/interactions.png)](previews/interactions.pdf) |
| 两种方法的趋势、差值和配对区间 | 训练集与留出州的预测误差 | 特征贡献大小和两两交互强度 |

点击预览可打开矢量 PDF。

## 作为 Codex skill 使用

以下命令可在 PowerShell、macOS 或 Linux 终端运行。

```powershell
git clone https://github.com/Pantheon-aaa/paper-figure-studio.git "$HOME/.codex/skills/paper-figure-studio"
cd "$HOME/.codex/skills/paper-figure-studio"
python -m pip install -r requirements.txt
```

在新对话里可以直接说：

> 用 $paper-figure-studio，把我的预测结果画成第二张图的样式。按州标明训练和测试样本，输出 PNG 和 PDF。

## 从示例数据复现

在仓库根目录运行。图像写入 `build/`。

```shell
python examples/agentbias/render.py --out build
python scripts/prediction.py --data examples/county/predictions.csv --out build/prediction --title "Gradient boosting + friendship" --target rank --train-label "Train (32 states)" --test-label "Test (17 states)" --footer "Six county features; held-out states" --tick-step 10
python scripts/interactions.py --features examples/county/features.csv --edges examples/county/interactions.csv --unit "rank points" --out build/interactions
```

三张 PNG 已在 Python 3.12、Matplotlib 3.10.8、NumPy 1.26.4、pandas 2.3.3 和 SciPy 1.17.1 下与原图逐像素核对。

**AgentBias。** [原始绘图脚本](examples/agentbias/plot_figure4.py) 包含论文使用的样式、标注和配对 bootstrap 算法。[复现入口](examples/agentbias/render.py) 调用原脚本的四个面板函数，从[绘图汇总表](examples/agentbias/data)读取点估计和区间端点。复现图片只需这些汇总值；重新抽样计算区间需要原始逐次实验记录。

**县域预测。** [预测表](examples/county/predictions.csv) 含 2,008 个训练县和 954 个测试县。训练和测试覆盖的州互不重叠。横纵轴的单位都是成年收入排名的百分位点。灰点用训练内预测，红点用留出州预测。

**县域交互。** [节点表](examples/county/features.csv)和[边表](examples/county/interactions.csv)来自同一梯度提升树在 954 个测试县上的 SHAP 值。节点显示六个特征的平均绝对贡献。边显示十五对特征的平均绝对交互值。县域研究使用 Opportunity Insights 的[流动性和县域特征数据](https://opportunityinsights.org/data/)及 [Social Capital Atlas](https://www.socialcapital.org/)。

## 用自己的数据画图

两张县域图都支持更换 CSV、标题和单位。字段和配色见 [SKILL.md](SKILL.md)。AgentBias 的可复用版式在 [agentbias_style.py](scripts/agentbias_style.py)。下面的片段放在自己的绘图脚本中；将仓库的 `scripts/` 加入 Python 导入路径，或把该文件与 `paper_style.py` 放在绘图脚本旁。

```python
from agentbias_style import BASELINE, COMPARISON, four_panels, panel_legend

with four_panels() as (fig, axes):
    ax = axes[0, 0]
    ax.plot(x, baseline, label="Baseline", **BASELINE)
    ax.plot(x, comparison, label="Comparison", **COMPARISON)
    ax.set(xlabel="Sample size", ylabel="Accuracy")
    ax.set_title("a  Accuracy", loc="left")
    panel_legend(ax)
    # 以相同方式填写另外三个面板。
    fig.savefig("experiment.pdf")
    fig.savefig("experiment.png", dpi=220)
```
