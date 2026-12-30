package com.luoxq.ann;

/**
 * 为子类提供按期望输出训练的通用流程。先计算网络输出，再将期望值与实际值之差传给子类进行反向传播。
 * <p>
 * Created by luoxq on 2017/5/21.
 */
public abstract class AbstractNeuralNetwork implements NeuralNetwork {

    public double[] train(double[] input, double[] expected) {
        double[] output = feedforward(input);
        double[] outputSignal = Math.sub(expected, output);
        return train(outputSignal);
    }

}
