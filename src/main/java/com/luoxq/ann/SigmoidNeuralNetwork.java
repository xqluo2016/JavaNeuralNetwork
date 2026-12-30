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

    public String toJson() {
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
    public double[] feedforward(double[] in) {
        zs[0] = xs[0] = in;
        for (int i = 1; i < layers; i++) {
            zs[i] = add(wx(xs[i - 1], weights[i]), bias[i]);
            xs[i] = sigmoid(zs[i]);
        }
        return xs[layers - 1];
    }


    double[] wx(double[] x, double[][] weight) {
        int numberOfNeron = weight.length;
        double[] wx = new double[numberOfNeron];
        for (int i = 0; i < numberOfNeron; i++) {
            wx[i] = dot(weight[i], x);//SUM(w*x)
        }
        return wx;
    }

    @Override
    public double[] train(double[] in, double[] expect) {
        double[] y = feedforward(in);
        double[] cost = sub(expect, y);
        return train(cost);
    }

    public double[] train(double[] cost) {
        double[][][] dw = new double[layers][][];
        double[][] db = new double[layers][];
        dw[0] = new double[0][0];
        db[0] = new double[0];
        for (int i = layers - 1; i > 0; i--) {
            double[] sp = signmoidPrime(zs[i]);
            cost = mul(cost, sp);
            dw[i] = dw(xs[i - 1], cost);
            db[i] = cost;
            cost = dx(weights[i], cost);
        }
        weights = add(weights, mul(dw, learningRate));
        bias = add(bias, mul(db, learningRate));
        return cost;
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

    //derivative of x is w*c and sum for each x
    double[] dx(double[][] w, double[] c) {
        int numberOfX = w[0].length;
        double[] v = new double[numberOfX];
        for (int i = 0; i < numberOfX; i++) {
            for (int j = 0; j < c.length; j++) {
                v[i] += w[j][i] * c[j];
            }
        }
        return v;
    }

    //derivative of w is x*c for each c and each x
    double[][] dw(double[] x, double[] c) {
        int numberOfNeuron = c.length;
        int numberOfIn = x.length;
        double[][] dw = new double[numberOfNeuron][numberOfIn];
        for (int neuron = 0; neuron < numberOfNeuron; neuron++) {
            double[] dwn = dw[neuron];
            double cn = c[neuron];
            for (int input = 0; input < numberOfIn; input++) {
                dwn[input] = cn * x[input];
            }
        }
        return dw;
    }


}
