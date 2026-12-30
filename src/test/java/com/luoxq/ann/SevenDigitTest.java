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

    private static final double[][] targets = {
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
        trainAndEvaluate("Fully connected", nn);
    }

    @Test
    public void testLinkedNeuralNetwork() {
        SigmoidNeuralNetwork s1 = new SigmoidNeuralNetwork(7, 10);
        SigmoidNeuralNetwork s2 = new SigmoidNeuralNetwork(10, 10);

        NeuralNetwork nn = new LinkedNeuralNetwork(s1, s2);
        trainAndEvaluate("Linked", nn);
    }

    @Test
    public void testParallelNeuralNetwork() {
        SigmoidNeuralNetwork s1 = new SigmoidNeuralNetwork(5, 5);
        SigmoidNeuralNetwork s2 = new SigmoidNeuralNetwork(5, 5);

        NeuralNetwork p = new ParallelNeuralNetwork(s1, s2);
        NeuralNetwork nn = new LinkedNeuralNetwork(new SigmoidNeuralNetwork(7, 10), p);
        trainAndEvaluate("Linked with parallel branches", nn);
    }

    private void trainAndEvaluate(String configuration, NeuralNetwork nn) {
        int epochs = 1000;
        double rate = 5;
        nn.setLearningRate(rate);
        System.out.printf(Locale.ROOT, "%nSeven-segment digits | %s | Epochs %,d | Learning rate %s%n",
                configuration, epochs, nn.getLearningRate());
        evaluate("Before training", nn);
        for (int epoch = 0; epoch < epochs; epoch++) {
            for (int sample = 0; sample < x.length; sample++)
                nn.train(x[sample], targets[sample]);
        }
        double totalAbsoluteError = evaluate("After training", nn);
        assertTrue(configuration + " expected total absolute error below 1, got " + totalAbsoluteError, totalAbsoluteError < 1);
    }


    private double evaluate(String stage, NeuralNetwork nn) {
        double totalAbsoluteError = 0;
        int[] predictions = new int[x.length];
        for (int i = 0; i < x.length; i++) {
            double[] prediction = nn.feedforward(x[i]);
            predictions[i] = Math.maxIndex(prediction);
            double[] target = targets[i];
            totalAbsoluteError += sumAbsoluteErrors(prediction, target);
        }
        System.out.printf(Locale.ROOT, "%-15s | Total absolute error %.6f | Predictions for 0-9: %s%n",
                stage, totalAbsoluteError, Arrays.toString(predictions));
        return totalAbsoluteError;
    }

    double sumAbsoluteErrors(double[] prediction, double[] target) {
        double totalAbsoluteError = 0;
        for (int j = 0; j < prediction.length; j++) {
            double diff = Math.abs(prediction[j] - target[j]);
            totalAbsoluteError += diff;
        }
        return totalAbsoluteError;
    }

}
