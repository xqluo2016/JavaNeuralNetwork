package com.luoxq.ann.app;

import com.luoxq.ann.DataRecord;
import org.junit.Ignore;
import org.junit.Test;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Locale;
import java.util.Random;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;

/** 检查分类器能否学习简单字形，并提供按字体家族划分的调参实验。 */
public class GlyphClassifierTest {
    @Test
    public void learnsBlankAndTwoStrokePositions() {
        int size = FontSampleGenerator.SIZE;
        double[] pixels = new double[size * size];
        float[] space = GlyphFeatures.features(pixels);
        Arrays.fill(pixels, 10 * size + 2, 10 * size + 12, 1);
        float[] high = GlyphFeatures.features(pixels);
        Arrays.fill(pixels, 0);
        Arrays.fill(pixels, 30 * size + 2, 30 * size + 12, 1);
        float[] low = GlyphFeatures.features(pixels);
        GlyphClassifier model = new GlyphClassifier(new int[]{GlyphFeatures.INPUTS, 32, 3});
        for (int i = 0; i < 100; i++) {
            model.train(space, 0, 0.02f);
            model.train(high, 1, 0.02f);
            model.train(low, 2, 0.02f);
        }
        assertEquals(0, model.predict(space));
        assertEquals(1, model.predict(high));
        assertEquals(2, model.predict(low));
    }

    @Ignore("手动比较网络结构和学习率，保留测试字体不参与选参")
    @Test
    public void compareConfigurations() {
        FontRecognizer r = new FontRecognizer();
        r.loadData();
        DataRecord[] data = r.getTrainingData();
        List<String> families = Arrays.asList("Arial", "Georgia", "Tahoma", "Courier New",
                "Cambria", "Trebuchet MS", "Consolas", "Calibri");
        List<Integer> train = new ArrayList<>();
        List<Integer> validation = new ArrayList<>();
        float[][] x = new float[data.length][];
        for (int i = 0; i < data.length; i++) {
            x[i] = new float[data[i].input.length];
            for (int j = 0; j < x[i].length; j++) {
                x[i][j] = (float) data[i].input[j];
            }
            boolean heldOut = families.contains(r.getTrainingFamily(i / 95));
            (heldOut ? validation : train).add(i);
        }
        assertTrue("Need training and validation fonts", !train.isEmpty() && !validation.isEmpty());
        int n = GlyphFeatures.INPUTS;
        System.out.printf(Locale.ROOT, "GlyphClassifier | Training samples: %,d | Validation samples: %,d%n",
                train.size(), validation.size());
        int epochs = 12;
        int[][] shapes = {{n, 95}, {n, 96, 95}, {n, 128, 64, 95}, {n, 192, 95}};
        for (int[] shape : shapes) {
            for (float rate : new float[]{0.025f, 0.008f}) {
                GlyphClassifier model = new GlyphClassifier(shape);
                Random random = new Random(42);
                List<Integer> order = new ArrayList<>(train);
                for (int epoch = 1; epoch <= epochs; epoch++) {
                    Collections.shuffle(order, random);
                    for (int i : order) {
                        model.train(x[i], data[i].targetIndex, rate / (1 + 0.15f * (epoch - 1)));
                    }
                    if (epoch % 4 == 0) {
                        long correct = validation.stream().filter(i -> model.predict(x[i]) == data[i].targetIndex).count();
                        System.out.printf(Locale.ROOT,
                                "%s | Initial rate %.3f | Epoch %d/%d | Validation accuracy %.3f%% (%,d/%,d)%n",
                                Arrays.toString(shape), rate, epoch, epochs, 100.0 * correct / validation.size(),
                                correct, validation.size());
                    }
                }
            }
        }
    }
}
