package com.luoxq.ann;

import java.io.Serializable;

/**
 * 定义神经网络的公共接口，供训练和预测代码统一调用单个网络或组合网络。
 * 调用方可以查询各层维数、设置学习率，并根据目标输出或后续网络传回的误差训练网络。
 * <p>
 * Created by luoxq on 2017/5/18.
 */
public interface NeuralNetwork extends Serializable {

    /**
     * 这个神经网络所做的计算功能，对于输入in,计算输出。
     *
     * @param in 输入向量（数组）。数组的长度也就是向量的维数代表这个神经网络接受的输入参数维数。
     * @return 计算的结果向量
     */
    double[] feedforward(double[] in);

    /**
     * 训练函数
     *
     * @param in     输入向量
     * @param expect 期望的输出向量
     * @return 反向传播之后的损失向量，可以用作前置神经网络的损失向量。
     */
    double[] train(double[] in, double[] expect);

    /**
     * 训练函数
     *
     * @param cost 损失向量，即根据某输入向量计算出来的输出向量与期望的输出向量之差值。
     * @return 反向传播之后的损失向量，可以用作前置神经网络的损失向量。
     */
    double[] train(double[] cost);


    /**
     * 学习率 用来控制训练时每次调整的大小。
     */
    double getLearningRate();

    void setLearningRate(double learningRate);

    /**
     * 输入维数。
     */
    int getInputSize();

    int getOutputSize();

    /**
     * @return 从输入层到输出层的各层维数。修改返回的数组不会影响网络。
     */
    int[] getShape();

    String toJson();
}
