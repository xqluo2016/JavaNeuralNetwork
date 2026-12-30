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
     * 对输入向量进行前向计算。
     *
     * @param input 输入向量，长度等于 {@link #getInputSize()}。
     * @return 计算的结果向量
     */
    double[] feedforward(double[] input);

    /**
     * 使用一个带标签的样本训练网络。先进行前向计算，再用期望输出减去实际输出，
     * 并将得到的误差信号交给 {@link #train(double[])}。
     *
     * @param input    输入向量
     * @param expected 期望的输出向量
     * @return 传向输入端的误差向量，长度等于 {@link #getInputSize()}
     */
    double[] train(double[] input, double[] expected);

    /**
     * 根据最近一次前向计算保存的中间结果反向传播并更新参数。
     * 调用前应对同一样本执行 {@link #feedforward(double[])}。
     * 串联时，后一段网络的返回值可直接传给前一段网络。
     *
     * @param outputSignal 输出端的误差向量。最后一层使用期望值减去预测值。
     * @return 传向输入端的误差向量
     */
    double[] train(double[] outputSignal);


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
     * 串联网络只统计一次相邻网络的共享层。并联网络逐层累加分支宽度，
     * 较短分支的输出宽度保留至最后一层。
     *
     * @return 从输入层到输出层的各层维数。修改返回的数组不会影响网络。
     */
    int[] getShape();

    String describeNetwork();
}
