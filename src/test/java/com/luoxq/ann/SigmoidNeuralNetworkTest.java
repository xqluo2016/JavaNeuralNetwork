package com.luoxq.ann;

import org.junit.Test;

import java.util.Arrays;
import java.util.Locale;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;

/**
 * 检查各层的 Xavier 初始化、零偏置和随机网络的平均输出。
 */
public class SigmoidNeuralNetworkTest {

    @Test
    public void initializesEachLayerWithXavierVarianceAndZeroBias() {
        int[] shape = {512, 256, 128};
        SigmoidNeuralNetwork network = new SigmoidNeuralNetwork(shape);
        for (int layer = 1; layer < shape.length; layer++) {
            double sum = 0;
            double sumSquares = 0;
            for (double[] row : network.weights[layer]) {
                for (double weight : row) {
                    sum += weight;
                    sumSquares += weight * weight;
                }
            }
            int count = shape[layer - 1] * shape[layer];
            double expected = 2.0 / (shape[layer - 1] + shape[layer]);
            double mean = sum / count;
            assertEquals(0, mean, 0.05 * java.lang.Math.sqrt(expected));
            assertEquals(expected, sumSquares / count - mean * mean, 0.08 * expected);
            for (double bias : network.bias[layer]) {
                assertEquals(0, bias, 0);
            }
        }
    }

    @Test
    public void meanInitialOutputIsNearOneHalf() {
        double total = 0;
        int count = 100;
        double[] in = new double[900];
        Arrays.fill(in, 1);
        for (int i = 0; i < count; i++) {
            SigmoidNeuralNetwork n = new SigmoidNeuralNetwork(900, 30, 30, 1);
            double v = n.feedforward(in)[0];
            total += v;
        }
        total /= count;
        System.out.printf(Locale.ROOT, "%nSigmoid initialization | %d networks | Mean output %.6f | Target 0.5%n",
                count, total);
        assertTrue("Expected mean output within 0.1 of 0.5, got " + total, Math.abs(total - 0.5) < 0.1);
    }
}
