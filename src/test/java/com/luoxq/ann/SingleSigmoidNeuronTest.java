package com.luoxq.ann;

import org.junit.Test;

import java.util.Locale;
import java.util.Random;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;

/**
 * 用已知参数的 Sigmoid 神经元生成样本，观察另一个神经元从零开始训练时权重和偏置的变化。
 */
public class SingleSigmoidNeuronTest {

    private final Random random = new Random(42);
    protected SingleSigmoidNeuron target = new SingleSigmoidNeuron(3, 3);

    @Test
    public void updateDirectionMatchesNegativeGradientOfAbsoluteError() {
        double w = 0.5, b = -1, h = 1e-5;
        SingleSigmoidNeuron neuron = new SingleSigmoidNeuron(w, b);
        for (double x : new double[]{2, -1}) {
            double y = x > 0 ? 1 : 0;
            double[] direction = neuron.negativeGradient(x, y);
            // train() 用加法更新参数，因此 negativeGradient() 返回负梯度。
            double dw = (loss(w + h, b, x, y) - loss(w - h, b, x, y)) / (2 * h);
            double db = (loss(w, b + h, x, y) - loss(w, b - h, x, y)) / (2 * h);
            assertEquals(-dw, direction[0], 1e-9);
            assertEquals(-db, direction[1], 1e-9);
        }
    }

    private static double loss(double w, double b, double x, double y) {
        return Math.abs(new SingleSigmoidNeuron(w, b).residual(x, y));
    }

    public double[][] generateTrainingData(int size) {
        double[][] data = new double[size][];
        for (int i = 0; i < data.length; i++) {
            // 在目标曲线的中点 x = -1 两侧采样，覆盖斜率最大的区域。
            double x = random.nextDouble() * 4 - 3;
            double y = target.f(x);
            data[i] = new double[]{x, y};
        }
        return data;
    }

    @Test
    public void test() {
        SingleSigmoidNeuron n = new SingleSigmoidNeuron(0, 0);
        double rate = 0.05;
        int epoch = 50;
        int trainingSize = 200;
        System.out.printf(Locale.ROOT, "%nSingle sigmoid neuron | Learning rate %s | Target W=%.2f B=%.2f%n",
                rate, target.w, target.b);
        for (int i = 1; i <= epoch; i++) {
            double[][] data = generateTrainingData(trainingSize);
            n.train(data, rate);
            if (i == 1 || i % 10 == 0 || i == epoch) {
                System.out.printf(Locale.ROOT, "Epoch %3d/%d | W=%.6f | B=%.6f%n", i, epoch, n.w, n.b);
            }
        }
        assertTrue("Weight: " + n.w, Math.abs(n.w - target.w) < 0.1);
        assertTrue("Bias: " + n.b, Math.abs(n.b - target.b) < 0.1);
    }
}
