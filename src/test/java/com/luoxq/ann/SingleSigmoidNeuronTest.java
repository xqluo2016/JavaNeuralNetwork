package com.luoxq.ann;

import org.junit.Test;

import java.util.Locale;
import java.util.Random;

/**
 * 用已知参数的 Sigmoid 神经元生成样本，观察另一个神经元从零开始训练时权重和偏置的变化。
 */
public class SingleSigmoidNeuronTest {


    protected SingleSigmoidNeuron target = new SingleSigmoidNeuron(3, 3);

    public double[][] generateTrainingData(int size) {
        Random rand = new Random(System.nanoTime());
        double[][] data = new double[size][];
        for (int i = 0; i < data.length; i++) {
            double x = rand.nextDouble() * 100;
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
        assert (Math.abs(n.w - 3) < 0.1);
        assert (Math.abs(n.b - 3) < 0.1);
    }
}
