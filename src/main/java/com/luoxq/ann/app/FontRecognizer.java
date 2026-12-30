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

    /**
     * 从类路径读取两份固定特征文件，检查训练集中是否混入测试字体家族。
     * 仅从训练样本计算逐维均值，训练和测试时共用该均值。
     *
     * @throws UncheckedIOException 数据文件无法读取、格式不符或字体家族重叠时抛出
     */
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
        System.out.printf(Locale.ROOT, "%nFont data | Training: %,d fonts, %,d samples | Test: %s, %,d samples%n",
                training.families.length, training.samples.length, getTestFamily(), testSet.samples.length);
    }

    public String getTestFamily() {
        return testSet.families[0];
    }

    public String getTrainingFamily(int fontIndex) {
        return training.families[fontIndex];
    }

    /** 返回处理后的训练特征，每个样本包含 176 个输入值。 */
    public DataRecord[] getTrainingData() {
        return training.samples;
    }

    public DataRecord[] getTestData() {
        return testSet.samples;
    }

    /** 返回留出字体上预测正确的字符数。 */
    public int test(boolean print) {
        int correct = evaluate(testSet.samples, print);
        if (print) {
            System.out.printf(Locale.ROOT, "%s | Test accuracy %.2f%% (%d/%d correct)%n",
                    getTestFamily(), 100.0 * correct / testSet.samples.length, correct, testSet.samples.length);
        }
        return correct;
    }

    private int evaluate(DataRecord[] data, boolean print) {
        int correct = 0;
        for (DataRecord d : data) {
            int prediction = Math.maxIndex(nn.feedforward(Math.sub(d.input, mean)));
            d.correct = prediction == d.targetIndex;
            if (d.correct) {
                correct++;
            } else if (print) {
                System.out.printf(Locale.ROOT, "Expected %s | Predicted %s%n",
                        displayCharacter(d.label.charAt(0)), displayCharacter((char) (32 + prediction)));
            }
        }
        return correct;
    }

    private static String displayCharacter(char c) {
        return c == ' ' ? "<space>" : Character.toString(c);
    }

    /**
     * 调用 {@link #loadData()} 后训练指定轮数。每轮打乱训练索引，
     * 仅对当前分类错误的训练样本更新参数。重复调用会延续已有权重和学习率衰减进度。
     *
     * @param epochs 本次追加的训练轮数
     * @return 最后一轮的测试准确率，范围为 0 到 1。传入 0 时返回训练前的准确率。
     */
    public double train(int epochs) {
        if (training == null) {
            throw new IllegalStateException("Call loadData() before training");
        }
        System.out.printf(Locale.ROOT, "Font recognition | %s | SigmoidNeuralNetwork %s%n",
                getTestFamily(), Arrays.toString(nn.getShape()));
        List<Integer> order = new ArrayList<>();
        for (int i = 0; i < training.samples.length; i++) {
            order.add(i);
        }
        int lastEpoch = trainedEpochs + epochs;
        double accuracy = report(trainedEpochs == 0 ? "Before training" : "After epoch " + trainedEpochs, "");
        for (int epoch = 1; epoch <= epochs; epoch++) {
            long start = System.nanoTime();
            Collections.shuffle(order, random);
            nn.setLearningRate(RATE / (1 + 0.15 * trainedEpochs));
            for (int i : order) {
                DataRecord d = training.samples[i];
                double[] input = Math.sub(d.input, mean);
                if (Math.maxIndex(nn.feedforward(input)) != d.targetIndex) {
                    nn.train(input, d.targetOutput);
                }
            }
            trainedEpochs++;
            double seconds = (System.nanoTime() - start) / 1_000_000_000.0;
            accuracy = report("Epoch " + trainedEpochs + "/" + lastEpoch,
                    String.format(Locale.ROOT, " | Learning rate %.6f | Training time %.3f s",
                            nn.getLearningRate(), seconds));
        }
        return accuracy;
    }

    private double report(String stage, String details) {
        int trainingCorrect = evaluate(training.samples, false);
        int testCorrect = test(false);
        double accuracy = (double) testCorrect / testSet.samples.length;
        System.out.printf(Locale.ROOT, "%-15s | Train accuracy %6.2f%% (%,d/%,d) | Test accuracy %6.2f%% (%,d/%,d)%s%n",
                stage, 100.0 * trainingCorrect / training.samples.length, trainingCorrect, training.samples.length,
                100.0 * accuracy, testCorrect, testSet.samples.length, details);
        return accuracy;
    }
}
