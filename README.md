# 用 Java 从零实现神经网络

这是一个学习神经网络的自学笔记项目。内容随作者自学逐步更新。

核心代码只依赖 JDK，用 Java 数组实现前向计算和反向传播。这样作者和读者可以看到从头到尾整个计算过程，理解神经网络的底层逻辑。

通过七段数码管、手写数字和跨字体字符识别实验，你可以观察网络如何从样本中学习，理解权重和偏置如何影响预测。

**[在线阅读《用 Java 学神经网络》第一卷 · 全连接网络](https://xqluo2016.github.io/JavaNeuralNetwork/book/)**

## 项目目录

| 位置 | 内容 |
| --- | --- |
| [src/main/java/com/luoxq/ann/](src/main/java/com/luoxq/ann/) | 单个神经元、全连接网络、串联与并联网络，以及基础数学运算 |
| [src/main/java/com/luoxq/ann/app/](src/main/java/com/luoxq/ann/app/) | MNIST 数据加载、字体样本生成、字形特征提取与识别 |
| [src/main/resources/](src/main/resources/) | MNIST 图像与标签、字体识别的训练和测试数据 |
| [src/test/java/com/luoxq/ann/](src/test/java/com/luoxq/ann/) | JUnit 单元测试和识别实验，可从 [SevenDigitTest](src/test/java/com/luoxq/ann/SevenDigitTest.java) 入手 |
| [docs/book/](docs/book/) | 配套教材《用 Java 学神经网络》第一卷 · 全连接网络，共 14 章，从手动训练讲起 |
| [docs/experiments.md](docs/experiments.md) | 实验方法、复现步骤和测试结果 |

下载或克隆仓库后，用浏览器打开 [docs/book/index.html](docs/book/index.html) 即可离线阅读教材。GitHub 文件页显示的是 HTML 源码。
