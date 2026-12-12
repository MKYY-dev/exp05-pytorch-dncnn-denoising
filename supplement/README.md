# DnCNN 独立验证与完整图像测试

232 张 BSDS500 图像用于训练，BSD68 独立验证。200 张 BSDS500 测试图的平均 PSNR 从 20.1724 dB 变为 26.9838 dB，增益为 +6.8114 dB。

数据来自 [Berkeley BSDS500](https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/resources.html) 和 [DnCNN 的 BSD68](https://github.com/cszn/DnCNN/tree/master/testsets/BSD68)。合并训练及验证目录，剔除与 BSD68 的 32×32 灰度缩略图 RMSE ≤ 10 的图片。独立测试目录使用相同筛查。该筛查不能保证发现所有近似图像。

17 个卷积层，隐藏宽度 32，Adam 初始学习率 0.001，第 8 轮起为 0.0002。每批 12 个 32×32 图块，10 轮共更新 800 次。验证取中心 96×96 图块，测试使用完整图像，噪声标准差为 25/255，评估前不截断像素。按验证 PSNR 保存权重 dn_best.pth。dnrun.txt 中列出每轮训练 MSE 和验证 PSNR。dn_test.csv 按测试文件名排序，每行两列对应含噪、去噪 PSNR。

![训练和验证](dncurve.png)

![测试样例](dn_examples.png)

## 复现方法

补充实验使用 Python 3.12、PyTorch 2.6.0 CPU。请在仓库根目录运行以下命令。下载脚本从公开来源获取输入文件，数据集使用须遵守原作者的条款。再次运行会覆盖当前目录下同名结果，建议在新副本中运行。

```bash
cd supplement
python -m pip install -r requirements.txt
python download.py
python dntrain.py
```

原始实验脚本和结果仍在仓库根目录。
