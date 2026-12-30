package com.luoxq.ann;

import java.text.NumberFormat;
import java.util.Arrays;

import static com.luoxq.ann.Math.*;

/**
 * 使用 Sigmoid 激活函数的全连接前馈网络。
 * 各层的神经元数量由输入层到输出层依次指定。训练时通过反向传播调整各层的权重和偏置。
 */
public class SigmoidNeuralNetwork implements NeuralNetwork {

    private static final long serialVersionUID = 1578550361939502383L;

    int[] shape;
    int layers;
    double learningRate = 1;
    double[][][] weights;
    double[][] bias;
    double[][] zs;
    double[][] xs;

    int inputSize;
    int outputSize;

    public SigmoidNeuralNetwork() {
    }

    /**
     * 按层宽构建全连接网络。例如 {@code new SigmoidNeuralNetwork(784, 50, 10)}
     * 接收 784 个输入，经过 50 个隐藏神经元，输出 10 个独立的 Sigmoid 分数。
     * 每层权重按 Xavier 正态分布初始化，偏置从零开始。
     *
     * @param shape 从输入层到输出层的宽度，包含输入层和输出层
     */
    public SigmoidNeuralNetwork(int... shape) {
        this.shape = shape.clone();
        this.inputSize = shape[0];
        this.outputSize = shape[shape.length - 1];
        layers = shape.length;
        weights = new double[layers][][];
        bias = new double[layers][];
        //First layer is input layer, no w
        weights[0] = new double[0][0];
        bias[0] = new double[0];
        zs = new double[layers][];
        xs = new double[layers][];
        for (int i = 1; i < layers; i++) {
            int fanIn = this.shape[i - 1];
            int fanOut = this.shape[i];
            weights[i] = new double[fanOut][fanIn];
            bias[i] = new double[fanOut];
            // Xavier 正态初始化，权重方差为 2 / (fanIn + fanOut)，偏置保持为零。
            double stdDev = java.lang.Math.sqrt(2.0 / (fanIn + fanOut));
            for (double[] row : weights[i]) {
                for (int j = 0; j < fanIn; j++) {
                    row[j] = rand.nextGaussian() * stdDev;
                }
            }
        }
    }

    @Override
    public int[] getShape() {
        return shape == null ? new int[0] : shape.clone();
    }

    public int getLayers(){
        return layers;
    }

    public String describeNetwork() {
        return "{type:'" + this.getClass().getName() + "', shape:" + Arrays.toString(shape) + ",weights:"
                + Arrays.deepToString(weights) + ",b:" + Arrays.deepToString(bias) + "}";
    }

    static String toString(double[] d) {
        NumberFormat nf = NumberFormat.getInstance();
        nf.setMaximumFractionDigits(2);
        nf.setMinimumFractionDigits(2);
        StringBuilder sb = new StringBuilder();
        for (double dd : d) {
            sb.append(nf.format(dd)).append(",");
        }
        return sb.toString();
    }

    @Override
    public double[] feedforward(double[] input) {
        zs[0] = xs[0] = input;
        for (int i = 1; i < layers; i++) {
            zs[i] = add(weightedSums(xs[i - 1], weights[i]), bias[i]);
            xs[i] = sigmoid(zs[i]);
        }
        return xs[layers - 1];
    }


    double[] weightedSums(double[] x, double[][] weight) {
        int neuronCount = weight.length;
        double[] sums = new double[neuronCount];
        for (int i = 0; i < neuronCount; i++) {
            sums[i] = dot(weight[i], x);
        }
        return sums;
    }

    @Override
    public double[] train(double[] input, double[] expected) {
        double[] output = feedforward(input);
        double[] outputSignal = sub(expected, output);
        return train(outputSignal);
    }

    @Override
    public double[] train(double[] outputSignal) {
        double[] signal = outputSignal;
        double[][][] weightDirections = new double[layers][][];
        double[][] biasDirections = new double[layers][];
        weightDirections[0] = new double[0][0];
        biasDirections[0] = new double[0];
        for (int i = layers - 1; i > 0; i--) {
            double[] slopes = sigmoidPrime(zs[i]);
            double[] delta = mul(signal, slopes);
            weightDirections[i] = weightUpdateDirection(xs[i - 1], delta);
            biasDirections[i] = delta;
            signal = propagateSignal(weights[i], delta);
        }
        weights = add(weights, mul(weightDirections, learningRate));
        bias = add(bias, mul(biasDirections, learningRate));
        return signal;
    }

    @Override
    public int getInputSize() {
        return inputSize;
    }

    @Override
    public int getOutputSize() {
        return outputSize;
    }

    public double getLearningRate() {
        return learningRate;
    }

    public void setLearningRate(double learningRate) {
        this.learningRate = learningRate;
    }

    // 按输入位置汇总各神经元传回的信号。
    double[] propagateSignal(double[][] w, double[] delta) {
        int inputCount = w[0].length;
        double[] inputSignal = new double[inputCount];
        for (int i = 0; i < inputCount; i++) {
            for (int j = 0; j < delta.length; j++) {
                inputSignal[i] += w[j][i] * delta[j];
            }
        }
        return inputSignal;
    }

    // 每行是一个神经元的权重更新方向，尚未乘学习率。
    double[][] weightUpdateDirection(double[] x, double[] delta) {
        int neuronCount = delta.length;
        int inputCount = x.length;
        double[][] directions = new double[neuronCount][inputCount];
        for (int neuron = 0; neuron < neuronCount; neuron++) {
            double[] row = directions[neuron];
            double neuronSignal = delta[neuron];
            for (int input = 0; input < inputCount; input++) {
                row[input] = neuronSignal * x[input];
            }
        }
        return directions;
    }


}
