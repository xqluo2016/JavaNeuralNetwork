# 用 Java 从零实现神经网络

这个项目用 Java 数组实现前向计算和反向传播。你可以从一个 JUnit 测试开始，跟踪一组输入如何变成预测，再观察预测误差怎样改变权重和偏置。核心代码只依赖 JDK。

配套教材[《用 Java 学神经网络》第一卷 · 全连接网络](docs/book/index.html)共 11 章，包含[反向传播手算与梯度检验](docs/book/05-backprop.html)、[Xavier 初始化对照实验](docs/book/07-xavier.html)和章末练习。

GitHub 文件页会显示 HTML 源码。下载或克隆仓库后，用新版浏览器打开 `docs/book/index.html` 即可离线阅读。公式使用原生 MathML，无需安装插件或启动服务器。

## 快速开始

先跑一次七段数码管识别。项目使用 Java 8 语言级别和 JUnit 4。准备支持 Java 8 编译目标的 JDK，用 IDE 导入 [pom.xml](pom.xml)，运行 [SevenDigitTest](src/test/java/com/luoxq/ann/SevenDigitTest.java) 中的 `testSigmoidNeuralNetwork()`。也可以在仓库根目录用 Maven 运行同一个方法。

```sh
mvn "-Dtest=SevenDigitTest#testSigmoidNeuralNetwork" test
```

对比控制台中 `Before training` 和 `After training` 两行。`Total absolute error` 是十个数字的全部输出与目标值之间的绝对误差总和，训练 1,000 轮后应小于 1。`Predictions for 0-9` 依次列出网络对数字 0 到 9 的预测。

## 跟踪一个样本

打开上面的测试类，找到数字 8 的输入 `x[8]`。七个灯段全部点亮，输入就是七个 1。目标向量 `expect[8]` 有十个元素，只有下标 8 对应的值为 1。这种表示类别的方法叫独热编码。

在共用的 `test(NeuralNetwork nn)` 方法中，给 `nn.train(x[sample], expect[sample])` 设置条件断点 `sample == 8`。进入 [SigmoidNeuralNetwork](src/main/java/com/luoxq/ann/SigmoidNeuralNetwork.java)，按以下顺序观察一次训练。

1. **计算预测**。`feedforward` 先计算加权输入 `z = W × x + b`，再逐元素计算 `sigmoid(z) = 1 / (1 + exp(-z))`。数组 `zs` 和 `xs` 分别保留各层的加权输入和激活值。
2. **比较目标**。输出层给出十个独立的分数。预测类别取最高分的下标，各分数之和不一定为 1。观察输出下标 8 的分数，以及它与目标值 1 的差距。
3. **传回误差**。`train(input, expected)` 计算 `expected - output`，再调用 `train(cost)`。后者从输出层开始，利用 Sigmoid 导数和连接权重，逐层计算传向输入端的误差信号。
4. **更新参数**。代码把 `dw` 和 `db` 分别乘以学习率，再加到权重和偏置上。处理完全部十个训练样本就完成一轮（epoch）。

`train(cost)` 依赖最近一次前向计算保存的中间结果。单独调用它之前，必须先用同一样本调用 `feedforward`。两个训练方法都返回传向输入端的误差向量，串联网络会把它交给前一段网络继续反向传播。

### 为什么要控制初始权重

当加权输入的绝对值很大时，Sigmoid 的输出接近 0 或 1，导数接近 0。即使预测错了，权重也可能只改变很少。项目采用 Xavier 正态初始化，按每层的输入、输出维数确定权重分布，均值为 0，方差为 `2 / (输入维数 + 输出维数)`，偏置从 0 开始。[字体实验的初始化对照](docs/experiments.md#初始化对照实验)记录了这项改动前后的差异。

## 主要类与接口

| 类 | 主要职责 |
|---|---|
| [SingleLinearNeuron](src/main/java/com/luoxq/ann/SingleLinearNeuron.java) 和 [SingleSigmoidNeuron](src/main/java/com/luoxq/ann/SingleSigmoidNeuron.java) | 从单个输入学习权重和偏置，分别拟合直线和 Sigmoid 曲线。 |
| [NeuralNetwork](src/main/java/com/luoxq/ann/NeuralNetwork.java) | 提供统一的预测、训练和学习率设置接口，方便替换网络实现。 |
| [AbstractNeuralNetwork](src/main/java/com/luoxq/ann/AbstractNeuralNetwork.java) | 提供从目标输出计算误差并调用反向传播的通用流程。 |
| [SigmoidNeuralNetwork](src/main/java/com/luoxq/ann/SigmoidNeuralNetwork.java) | 实现全连接层、Xavier 初始化、Sigmoid 激活和逐样本反向传播。 |
| [LinkedNeuralNetwork](src/main/java/com/luoxq/ann/LinkedNeuralNetwork.java) | 依次执行子网络，训练时按相反方向传递误差。相邻网络的输出与输入维数应一致。 |
| [ParallelNeuralNetwork](src/main/java/com/luoxq/ann/ParallelNeuralNetwork.java) | 按各分支的输入宽度切分向量，按原顺序拼接输出。各分支在同一线程依次执行。 |
| [DataRecord](src/main/java/com/luoxq/ann/DataRecord.java) | 保存标签、输入、目标输出和目标类别下标。评估代码可用 `correct` 记录最近一次预测结果。 |
| [Math](src/main/java/com/luoxq/ann/Math.java) | 实现向量运算、激活函数、求最大值下标和样本打乱。与 JDK 同名时可写完整类名 `com.luoxq.ann.Math`。 |

## 继续学习

| 想观察什么 | JUnit 入口 | 关注点 |
|---|---|---|
| 单个神经元如何学习 | [SingleLinearNeuronTest](src/test/java/com/luoxq/ann/SingleLinearNeuronTest.java) 和 [SingleSigmoidNeuronTest](src/test/java/com/luoxq/ann/SingleSigmoidNeuronTest.java) | 两个测试都从零开始训练，对比第 1 轮及每 10 轮打印的权重 `W` 和偏置 `B`。 |
| 初始参数是否符合预期 | [SigmoidNeuralNetworkTest](src/test/java/com/luoxq/ann/SigmoidNeuralNetworkTest.java) | 检查每层的权重方差、零偏置和多个随机网络的平均输出。 |
| 网络如何组合 | [SevenDigitTest](src/test/java/com/luoxq/ann/SevenDigitTest.java) | 运行整个测试类，[比较三种连接方式](docs/experiments.md#七段数码管)。 |
| 能否识别新图片 | [MnistTest](src/test/java/com/luoxq/ann/MnistTest.java) | 比较两种网络在 [MNIST 测试集](docs/experiments.md#手写数字)上的准确率。 |
| 能否识别未见过的字体 | [FontRecognizerTest](src/test/java/com/luoxq/ann/FontRecognizerTest.java) | 默认检查保存的特征数据。训练需[手动启用](docs/experiments.md#字体识别)。 |

[实验方法与测试结果](docs/experiments.md)列出了数据来源、测试条件和实测结果。微信公众号「逻辑编程」也有相关内容。

## About

Learn how a neural network trains by stepping through the JUnit tests. Start with `SevenDigitTest`, then explore handwritten digit recognition and classification of characters in a held-out font.


