package com.luoxq.ann.app;

import com.luoxq.ann.DataRecord;
import com.luoxq.ann.Math;
import com.luoxq.ann.SigmoidNeuralNetwork;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Locale;
import java.util.Random;

/** 从固定的训练集和测试集加载字体特征，用 Sigmoid 全连接网络识别可打印 ASCII 字符。 */
public class FontRecognizer {
    private static final double RATE = 0.5;
    private final SigmoidNeuralNetwork nn = new SigmoidNeuralNetwork(GlyphFeatures.INPUTS, 192, FontDataset.CLASSES);
    private final double[] mean = new double[GlyphFeatures.INPUTS];
    private final Random random = new Random(42);
    private int trainedEpochs;
    private FontDataset training;
    private FontDataset testSet;

    public void loadData() {
        try {
            FontDataset train = FontDataset.load(FontDataset.TRAIN);
            FontDataset test = FontDataset.load(FontDataset.TEST);
            for (String family : train.families) {
                if (family.equalsIgnoreCase(test.families[0])) {
                    throw new IOException("Test font family found in training set: " + family);
                }
            }
            training = train;
            testSet = test;
            // 只从训练集估计均值，保留文件中的原始特征供其他实验使用。
            Arrays.fill(mean, 0);
            for (DataRecord d : training.samples) {
                for (int i = 0; i < mean.length; i++) {
                    mean[i] += d.input[i] / training.samples.length;
                }
            }
        } catch (IOException e) {
            throw new UncheckedIOException("Cannot load font features", e);
        }
        System.out.printf("Training fonts: %d | Training samples: %d | Test font: %s | Test samples: %d%n",
                training.families.length, training.samples.length, getTestFamily(), testSet.samples.length);
    }

    public String getTestFamily() {
        return testSet.families[0];
    }

    public String getTrainingFamily(int fontIndex) {
        return training.families[fontIndex];
    }

    /** 返回处理后的训练特征，每个样本包含 176 个输入值。 */
    public DataRecord[] getData() {
        return training.samples;
    }

    public DataRecord[] getTestData() {
        return testSet.samples;
    }

    /** 返回留出字体上预测正确的字符数。 */
    public int test(boolean print) {
        return evaluate(testSet.samples, print);
    }

    private int evaluate(DataRecord[] data, boolean print) {
        int correct = 0;
        for (DataRecord d : data) {
            int prediction = Math.maxIndex(nn.feedforward(Math.sub(d.input, mean)));
            d.correct = prediction == d.maxIndex;
            if (d.correct) {
                correct++;
            } else if (print) {
                System.out.printf("'%s' -> '%c'%n", d.label, 32 + prediction);
            }
        }
        return correct;
    }

    /** 只打乱训练索引，保留原始样本与字体、特征的对应关系。返回最后一轮的测试准确率。 */
    public double train(int epochs) {
        if (training == null) {
            throw new IllegalStateException("Call loadData() before training");
        }
        System.out.printf("SigmoidNeuralNetwork %s | Initial learning rate %s | Training samples %d | Test samples %d%n",
                Arrays.toString(nn.getShape()), RATE, training.samples.length, testSet.samples.length);
        List<Integer> order = new ArrayList<>();
        for (int i = 0; i < training.samples.length; i++) {
            order.add(i);
        }
        double accuracy = report("Before training");
        for (int epoch = 1; epoch <= epochs; epoch++) {
            long start = System.nanoTime();
            Collections.shuffle(order, random);
            nn.setLearningRate(RATE / (1 + 0.15 * trainedEpochs));
            for (int i : order) {
                DataRecord d = training.samples[i];
                double[] input = Math.sub(d.input, mean);
                if (Math.maxIndex(nn.feedforward(input)) != d.maxIndex) {
                    nn.train(input, d.output);
                }
            }
            trainedEpochs++;
            double seconds = (System.nanoTime() - start) / 1_000_000_000.0;
            accuracy = report(String.format(Locale.ROOT, "Epoch %d/%d (%.3f s)", epoch, epochs, seconds));
        }
        return accuracy;
    }

    private double report(String stage) {
        int trainingCorrect = evaluate(training.samples, false);
        int testCorrect = test(false);
        double accuracy = (double) testCorrect / testSet.samples.length;
        System.out.printf(Locale.ROOT, "%s | Train %6.2f%% (%d/%d) | Test %6.2f%% (%d/%d)%n",
                stage, 100.0 * trainingCorrect / training.samples.length, trainingCorrect, training.samples.length,
                100.0 * accuracy, testCorrect, testSet.samples.length);
        return accuracy;
    }
}
