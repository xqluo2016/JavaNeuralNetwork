package com.luoxq.ann;

import org.junit.Test;

import static org.junit.Assert.assertEquals;

/** 用教材指定的权重检查手算示例。构造函数已将所有偏置设为零。 */
public class BookExamplesTest {
    private SigmoidNeuralNetwork wateringNetwork() {
        SigmoidNeuralNetwork net = new SigmoidNeuralNetwork(2, 2, 1);
        net.weights[1] = new double[][]{{1, -0.5}, {0, 0.5}};
        net.weights[2] = new double[][]{{1, -1}};
        return net;
    }

    @Test
    public void adjustOneWeightByHand() {
        SigmoidNeuralNetwork net = wateringNetwork();
        // 上路权重、甲的分数、乙的分数、平均半平方损失
        double[][] rows = {
            {1, 0.4425, 0.3463, 0.1077},
            {2, 0.5668, 0.3887, 0.0847},
            {3, 0.6833, 0.4328, 0.0719},
            {4, 0.7806, 0.4780, 0.0692},
            {5, 0.8543, 0.5236, 0.0738}
        };
        for (double[] row : rows) {
            net.weights[2][0][0] = row[0];
            double a = net.feedforward(new double[]{1, 2})[0];
            double b = net.feedforward(new double[]{0, 3})[0];
            assertEquals(row[1], a, 0.00005);
            assertEquals(row[2], b, 0.00005);
            assertEquals(row[3], ((1 - a) * (1 - a) + b * b) / 4, 0.00005);
        }
    }

    @Test
    public void combineTwoTemperatureThresholds() {
        SigmoidNeuralNetwork net = new SigmoidNeuralNetwork(1, 2, 1);
        net.weights[1] = new double[][]{{10}, {10}};
        net.bias[1] = new double[]{-5, -15};
        net.weights[2] = new double[][]{{10, -10}};
        net.bias[2][0] = -5;
        double[] expected = {0.0072, 0.4999, 0.9924, 0.4999, 0.0072};
        for (int i = 0; i < expected.length; i++) {
            assertEquals(expected[i], net.feedforward(new double[]{i * 0.5})[0], 0.00005);
        }
    }

    @Test
    public void trainOnFirstWateringRecord() {
        SigmoidNeuralNetwork net = wateringNetwork();
        double[] input = {1, 2};
        net.setLearningRate(0.5);
        assertEquals(0.442491, net.feedforward(input)[0], 0.0000005);
        double[] signal = net.train(input, new double[]{1});
        assertEquals(0.034383, signal[0], 0.0000005);
        assertEquals(-0.030712, signal[1], 0.0000005);
        assertEquals(0.483439, net.feedforward(input)[0], 0.0000005);
    }
}
