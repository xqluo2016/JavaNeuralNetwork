package com.luoxq.ann;

/**
 * 用单个神经元拟合一元线性函数 {@code f(x) = w * x + b}。
 * 训练时根据每个样本的预测误差调整权重 {@code w} 和偏置 {@code b}。
 */
public class SingleLinearNeuron {

    private static final long serialVersionUID = 1578550361939502383L;

    double w;
    double b;

    public SingleLinearNeuron(double weight, double bias) {
        this.w = weight;
        this.b = bias;
    }

    /** 计算输入 x 对应的预测值。 */
    public double f(double x) {
        return w * x + b;
    }

    /**
     * 返回带符号的残差 f(x) - y。训练使用的损失是该残差的绝对值。
     */
    public double residual(double x, double y) {
        return f(x) - y;
    }

    /** 返回绝对误差的负梯度，依次对应权重和偏置。残差为零时取零向量。 */
    public double[] negativeGradient(double x, double y) {
        double error = residual(x, y);
        double sign = error == 0 ? 0 : error / Math.abs(error);
        double weightDirection = -x * sign;
        double biasDirection = -1 * sign;
        return new double[]{weightDirection, biasDirection};
    }

    public void train(double[][] data, double learningRate) {
        for (int i = 0; i < data.length; i++) {
            double x = data[i][0];
            double y = data[i][1];
            double[] direction = negativeGradient(x, y);
            w += direction[0] * learningRate;
            b += direction[1] * learningRate;
        }
    }

}
