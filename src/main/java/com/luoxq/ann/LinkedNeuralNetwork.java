package com.luoxq.ann;

import java.util.stream.IntStream;

/**
 * 将多个网络首尾相接，前一个网络的输出作为后一个网络的输入。
 * 相邻网络的输出和输入维数应一致。训练时，误差从最后一个网络逐级传回第一个网络。
 * <p>
 * Created by luoxq on 2017/5/21.
 */
public class LinkedNeuralNetwork implements NeuralNetwork {
    private static final long serialVersionUID = 1578550361939502383L;

    NeuralNetwork[] networks;

    public LinkedNeuralNetwork(NeuralNetwork... networks) {
        this.networks = networks;
    }

    @Override
    public double[] feedforward(double[] in) {
        double[] out = in;
        for (NeuralNetwork n : networks) {
            out = n.feedforward(out);
        }
        return out;
    }

    @Override
    public double[] train(double[] in, double[] expect) {
        double[] out = feedforward(in);
        double[] delta = Math.sub(expect, out);
        return train(delta);
    }

    @Override
    public double[] train(double[] cost) {
        double[] delta = cost;
        for (int i = networks.length - 1; i >= 0; i--) {
            NeuralNetwork n = networks[i];
            delta = n.train(delta);
        }
        return delta;
    }

    @Override
    public double getLearningRate() {
        return networks[0].getLearningRate();
    }

    @Override
    public void setLearningRate(double learningRate) {
        for (NeuralNetwork n : networks) {
            n.setLearningRate(learningRate);
        }
    }

    @Override
    public int getInputSize() {
        return networks[0].getInputSize();
    }

    @Override
    public int getOutputSize() {
        return networks[networks.length - 1].getOutputSize();
    }

    @Override
    public int[] getShape() {
        IntStream.Builder shape = IntStream.builder();
        boolean first = true;
        for (NeuralNetwork network : networks) {
            int[] part = network.getShape();
            if (part.length == 0) {
                continue;
            }
            // 相邻网络的输出层和输入层只计一次。
            for (int i = first ? 0 : 1; i < part.length; i++) {
                shape.add(part[i]);
            }
            first = false;
        }
        return shape.build().toArray();
    }

    @Override
    public String toJson() {
        StringBuilder buf = new StringBuilder("{class: '" + this.getClass().getName() + "', networks:[");
        for (NeuralNetwork n : networks) {
            buf.append(n.toJson()).append(",");
        }
        if (buf.charAt(buf.length() - 1) == ',') {
            buf.setLength(buf.length() - 1);
        }
        buf.append("]}");
        return buf.toString();
    }
}
