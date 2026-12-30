package com.luoxq.ann;

import com.luoxq.ann.app.Mnist;
import org.junit.BeforeClass;
import org.junit.Ignore;
import org.junit.Test;

import javax.imageio.ImageIO;
import java.awt.image.BufferedImage;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.Arrays;
import java.util.Locale;

import static com.luoxq.ann.Math.maxIndex;
import static org.junit.Assert.assertTrue;

/**
 * 在 MNIST 手写数字数据集上评估三层和四层网络。
 * 预热后分别记录各网络训练前后的测试集准确率，并检查训练后的最佳准确率是否超过 80%。
 */
public class MnistTest {

    /**
     * 随机导出 20 张白底黑字的训练图像，供人工核对灰度和标签。
     * 文件名由样本序号和数字标签组成。
     */
    @Ignore("手动运行，导出 MNIST 样本图像")
    @Test
    public void exportSampleImages() throws IOException {
        Mnist mnist = new Mnist();
        mnist.load();
        mnist.shuffle();
        Path directory = Files.createTempDirectory(Files.createDirectories(Paths.get("target")), "mnist-samples-");
        int sampleCount = 20;
        for (int i = 0; i < sampleCount; i++) {
            DataRecord sample = mnist.getTrainingData(i);
            BufferedImage image = new BufferedImage(28, 28, BufferedImage.TYPE_BYTE_GRAY);
            for (int y = 0; y < 28; y++) {
                for (int x = 0; x < 28; x++) {
                    int gray = (int) java.lang.Math.round(sample.input[y * 28 + x] * 255);
                    image.getRaster().setSample(x, y, 0, 255 - gray);
                }
            }
            Path output = directory.resolve(i + "_" + sample.label + ".png");
            assertTrue("No PNG writer available", ImageIO.write(image, "png", output.toFile()));
        }
        System.out.printf(Locale.ROOT, "%nMNIST | Saved %d sample images to %s%n",
                sampleCount, directory.toAbsolutePath());
    }

    @BeforeClass
    public static void warmUp() {
        int epochs = 1;
        double rate = 1;
        int[] shape = {28 * 28, 50, 10};
        NeuralNetwork nn = new SigmoidNeuralNetwork(shape);
        nn.setLearningRate(rate);
        trainAndCheck("Warm-up", epochs, nn);
    }

    @Test
    public void test3Layers() {
        int epochs = 10;
        double rate = 1;
        int[] shape = {28 * 28, 50, 10};
        NeuralNetwork nn = new SigmoidNeuralNetwork(shape);
        nn.setLearningRate(rate);
        trainAndCheck("3 layers", epochs, nn);
    }

    @Test
    public void test4Layers() {
        int epochs = 10;
        double rate = 1;
        int[] shape = {28 * 28, 20, 20, 10};
        NeuralNetwork nn = new SigmoidNeuralNetwork(shape);
        nn.setLearningRate(rate);
        trainAndCheck("4 layers", epochs, nn);
    }

    private static void trainAndCheck(String run, int epochs, NeuralNetwork nn) {
        System.out.printf(Locale.ROOT, "%nMNIST | %s | Network %s | Learning rate %s%n",
                run, Arrays.toString(nn.getShape()), nn.getLearningRate());
        Mnist mnist = new Mnist();
        mnist.load();
        mnist.shuffle();
        DataRecord[] data = mnist.getTrainingSlice(0, 60000);
        DataRecord[] testData = mnist.getTestSlice(0, 10000);
        System.out.printf(Locale.ROOT, "%-15s | Test accuracy %s%n", "Before training",
                accuracy(test(nn, testData), testData.length));
        int bestCorrect = 0;
        int bestEpoch = 1;
        for (int epoch = 1; epoch <= epochs; epoch++) {
            long start = System.nanoTime();
            Math.shuffle(data);
            for (int sample = 0; sample < data.length; sample++) {
                DataRecord row = data[sample];
                if (!row.correct)
                    nn.train(row.input, row.targetOutput);
            }
            double seconds = (System.nanoTime() - start) / 1_000_000_000.0;
            int correct = test(nn, testData);
            if (correct > bestCorrect) {
                bestCorrect = correct;
                bestEpoch = epoch;
            }
            System.out.printf(Locale.ROOT, "%-15s | Test accuracy %s | Training time %.3f s%n",
                    "Epoch " + epoch + "/" + epochs, accuracy(correct, testData.length), seconds);
        }
        System.out.printf(Locale.ROOT, "Best test accuracy %s at epoch %d%n",
                accuracy(bestCorrect, testData.length), bestEpoch);
        assertTrue(run + " expected best test accuracy above 80%, got " + accuracy(bestCorrect, testData.length),
                bestCorrect > 0.8 * testData.length);
    }

    private static String accuracy(int correct, int total) {
        return String.format(Locale.ROOT, "%6.2f%% (%,d/%,d correct)", 100.0 * correct / total, correct, total);
    }

    private static int test(NeuralNetwork nn, DataRecord[] data) {
        int correct = 0;
        for (int sample = 0; sample < data.length; sample++) {
            DataRecord row = data[sample];
            if (maxIndex(nn.feedforward(row.input)) == row.targetIndex) {
                correct++;
                row.correct = true;
            } else {
                row.correct = false;
            }
        }
        return correct;
    }
}
