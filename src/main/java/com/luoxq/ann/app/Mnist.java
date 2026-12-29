package com.luoxq.ann.app;

import com.luoxq.ann.DataRecord;

import java.io.DataInputStream;
import java.util.Random;
import java.util.zip.GZIPInputStream;

/**
 * 读取压缩的 MNIST 手写数字图像和标签，将像素值归一化到 0 至 1，
 * 并将数字标签转换为十维独热向量。训练集和测试集可分别按范围取样。
 * <p>
 * Created by luoxq on 17/4/15.
 */
public class Mnist {

    DataRecord[] trainingSet;
    DataRecord[] testSet;

    public void shuffle() {
        Random rand = new Random();
        for (int i = 0; i < trainingSet.length; i++) {
            int x = rand.nextInt(trainingSet.length);
            DataRecord d = trainingSet[i];
            trainingSet[i] = trainingSet[x];
            trainingSet[x] = trainingSet[i];
        }
    }

    public DataRecord getTrainingData(int idx) {
        return trainingSet[idx];
    }

    public DataRecord[] getTrainingSlice(int start, int count) {
        DataRecord[] ret = new DataRecord[count];
        System.arraycopy(trainingSet, start, ret, 0, count);
        return ret;
    }

    public DataRecord getTestData(int idx) {
        return testSet[idx];
    }

    public DataRecord[] getTestSlice(int start, int count) {
        DataRecord[] ret = new DataRecord[count];
        System.arraycopy(testSet, start, ret, 0, count);
        return ret;
    }


    public void load() {
        trainingSet = load("/train-images-idx3-ubyte.gz", "/train-labels-idx1-ubyte.gz");
        testSet = load("/t10k-images-idx3-ubyte.gz", "/t10k-labels-idx1-ubyte.gz");
        if (trainingSet.length != 60000 || testSet.length != 10000) {
            throw new RuntimeException("Unexpected training/test input size: " + trainingSet.length + "/" + testSet.length);
        }
    }

    private DataRecord[] load(String imgFile, String labelFile) {
        byte[][] images = loadImages(imgFile);
        byte[] labels = loadLabels(labelFile);
        if (images.length != labels.length) {
            throw new RuntimeException("Images and label doesn't match: " + imgFile + " " + labelFile);
        }
        int len = images.length;
        DataRecord[] data = new DataRecord[len];
        for (int i = 0; i < len; i++) {
            data[i] = new DataRecord();
            data[i].label = Integer.toString(0xff & labels[i]);
            data[i].input = dataToInput(images[i]);
            data[i].output = labelToOutput(labels[i]);
            data[i].maxIndex = labels[i];
        }
        return data;
    }

    private double[] labelToOutput(byte label) {
        double[] o = new double[10];
        o[label] = 1;
        return o;
    }

    private double[] dataToInput(byte[] b) {
        double[] d = new double[b.length];
        for (int i = 0; i < b.length; i++) {
            d[i] = (b[i] & 0xff) / 255.0;
        }
        return d;
    }

    private byte[][] loadImages(String imgFile) {
        try (DataInputStream in = new DataInputStream(new GZIPInputStream(this.getClass().getResourceAsStream(imgFile)));) {
            int magic = in.readInt();
            if (magic != 0x00000803) {
                throw new RuntimeException("wrong magic: 0x" + Integer.toHexString(magic));
            }
            int count = in.readInt();
            int rows = in.readInt();
            int cols = in.readInt();
            if (rows != 28 || cols != 28) {
                throw new RuntimeException("Unexpected row and col count: " + rows + "x" + cols);
            }
            byte[][] data = new byte[count][rows * cols];
            for (int i = 0; i < count; i++) {
                in.readFully(data[i]);
            }
            return data;
        } catch (Exception ex) {
            throw new RuntimeException("Failed to read file: " + imgFile, ex);
        }
    }

    private byte[] loadLabels(String labelFile) {
        try (DataInputStream in = new DataInputStream(new GZIPInputStream(this.getClass().getResourceAsStream(labelFile)));) {
            int magic = in.readInt();
            if (magic != 0x00000801) {
                throw new RuntimeException("wrong magic: 0x" + Integer.toHexString(magic));
            }
            int count = in.readInt();
            byte[] data = new byte[count];
            in.readFully(data);
            return data;
        } catch (Exception ex) {
            throw new RuntimeException("Failed to read file: " + labelFile, ex);
        }
    }

}
