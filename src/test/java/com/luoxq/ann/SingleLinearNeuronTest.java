package com.luoxq.ann;

import org.junit.Test;

import java.util.Locale;
import java.util.Random;

/**
 * 用已知直线生成随机训练样本，检查单个线性神经元能否从样本中学到目标权重和偏置。
 */
public class SingleLinearNeuronTest {

    protected SingleLinearNeuron target = new SingleLinearNeuron(3, 3);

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
        SingleLinearNeuron n = new SingleLinearNeuron(0, 0);
        //target: y = 3*x + 3;
        double rate = 0.001;
        int epoch = 100;
        int trainingSize = 200;
        System.out.printf(Locale.ROOT, "%nSingle linear neuron | Learning rate %s | Target W=%.2f B=%.2f%n",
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
