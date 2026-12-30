package com.luoxq.ann;

import org.junit.Test;

import java.util.Arrays;
import java.util.Locale;

import static org.junit.Assert.assertTrue;

/**
 * 用七段数码管的亮灭状态表示数字 0 到 9，检验单个网络、串联网络和含并联分支的网络能否学会识别这些数字。
 */
public class SevenDigitTest {

    private static final double[][] x = {
            {1, 1, 1, 0, 1, 1, 1},
            {0, 0, 1, 0, 0, 1, 0},
            {1, 0, 1, 1, 1, 0, 1},
            {1, 0, 1, 1, 0, 1, 1},
            {0, 1, 1, 1, 0, 1, 0},
            {1, 1, 0, 1, 0, 1, 1},
            {1, 1, 0, 1, 1, 1, 1},
            {1, 0, 1, 0, 0, 1, 0},
            {1, 1, 1, 1, 1, 1, 1},
            {1, 1, 1, 1, 0, 1, 1}
    };

    private static final double[][] expect = {
            {1, 0, 0, 0, 0, 0, 0, 0, 0, 0},
            {0, 1, 0, 0, 0, 0, 0, 0, 0, 0},
            {0, 0, 1, 0, 0, 0, 0, 0, 0, 0},
            {0, 0, 0, 1, 0, 0, 0, 0, 0, 0},
            {0, 0, 0, 0, 1, 0, 0, 0, 0, 0},
            {0, 0, 0, 0, 0, 1, 0, 0, 0, 0},
            {0, 0, 0, 0, 0, 0, 1, 0, 0, 0},
            {0, 0, 0, 0, 0, 0, 0, 1, 0, 0},
            {0, 0, 0, 0, 0, 0, 0, 0, 1, 0},
            {0, 0, 0, 0, 0, 0, 0, 0, 0, 1}
    };

    @Test
    public void testSigmoidNeuralNetwork() {
        NeuralNetwork nn = new SigmoidNeuralNetwork(7, 10, 10);
        test("Fully connected", nn);
    }

    @Test
    public void testLinkedNeuralNetwork() {
        SigmoidNeuralNetwork s1 = new SigmoidNeuralNetwork(7, 10);
        SigmoidNeuralNetwork s2 = new SigmoidNeuralNetwork(10, 10);

        NeuralNetwork nn = new LinkedNeuralNetwork(s1, s2);
        test("Linked", nn);
    }

    @Test
    public void testParallelNeuralNetwork() {
        SigmoidNeuralNetwork s1 = new SigmoidNeuralNetwork(5, 5);
        SigmoidNeuralNetwork s2 = new SigmoidNeuralNetwork(5, 5);

        NeuralNetwork p = new ParallelNeuralNetwork(s1, s2);
        NeuralNetwork nn = new LinkedNeuralNetwork(new SigmoidNeuralNetwork(7, 10), p);
        test("Linked with parallel branches", nn);
    }

    private void test(String configuration, NeuralNetwork nn) {
        int epochs = 1000;
        double rate = 5;
        nn.setLearningRate(rate);
        System.out.printf(Locale.ROOT, "%nSeven-segment digits | %s | Epochs %,d | Learning rate %s%n",
                configuration, epochs, nn.getLearningRate());
        check("Before training", nn);
        for (int epoch = 0; epoch < epochs; epoch++) {
            for (int sample = 0; sample < x.length; sample++)
                nn.train(x[sample], expect[sample]);
        }
        double cost = check("After training", nn);
        assertTrue(configuration + " expected total absolute error below 1, got " + cost, cost < 1);
    }


    private double check(String stage, NeuralNetwork nn) {
        double cost = 0;
        int[] predictions = new int[x.length];
        for (int i = 0; i < x.length; i++) {
            double[] y = nn.feedforward(x[i]);
            predictions[i] = Math.maxIndex(y);
            double[] exp = expect[i];
            cost += getCost(y, exp);
        }
        System.out.printf(Locale.ROOT, "%-15s | Total absolute error %.6f | Predictions for 0-9: %s%n",
                stage, cost, Arrays.toString(predictions));
        return cost;
    }

    double getCost(double[] y, double[] exp) {
        double cost = 0;
        for (int j = 0; j < y.length; j++) {
            double diff = Math.abs(y[j] - exp[j]);
            cost += diff;
        }
        return cost;
    }

}
