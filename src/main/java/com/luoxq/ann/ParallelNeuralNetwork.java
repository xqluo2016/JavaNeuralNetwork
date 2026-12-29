package com.luoxq.ann;

/**
 * 按各子网络的输入维数切分输入向量，将各分支的输出按原顺序拼接。
 * 反向传播时按输出维数切分误差。各分支依次执行，适用于分别处理不同组的输入特征。
 * <p>
 * Created by luoxq on 2017/5/21.
 */
public class ParallelNeuralNetwork extends AbstractNeuralNetwork implements NeuralNetwork {
    private static final long serialVersionUID = 1578550361939502383L;

    private final NeuralNetwork[] networks;
    private final int inputSize;
    private final int outputSize;

    public ParallelNeuralNetwork(NeuralNetwork... networks) {
        this.networks = networks;
        int inSize = 0;
        int outSize = 0;
        for (NeuralNetwork n : networks) {
            inSize += n.getInputSize();
            outSize += n.getOutputSize();
        }
        this.inputSize = inSize;
        this.outputSize = outSize;
    }

    @Override
    public double[] feedforward(double[] input) {
        double[] output = new double[outputSize];

        int inPos = 0;
        int outPos = 0;

        for (NeuralNetwork n : networks) {
            int inSize = n.getInputSize();
            double[] in = new double[inSize];
            System.arraycopy(input, inPos, in, 0, inSize);

            double[] out = n.feedforward(in);
            int outSize = out.length;
            System.arraycopy(out, 0, output, outPos, outSize);

            inPos += inSize;
            outPos += outSize;
        }
        return output;
    }

    @Override
    public double[] train(double[] cost) {
        double[] delta = new double[inputSize];

        int cpos = 0;
        int dpos = 0;

        for (NeuralNetwork n : networks) {
            int cSize = n.getOutputSize();
            double[] c = new double[cSize];
            System.arraycopy(cost, cpos, c, 0, cSize);

            double[] d = n.train(c);
            int dSize = d.length;
            System.arraycopy(d, 0, delta, dpos, dSize);

            cpos += cSize;
            dpos += dSize;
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
        return inputSize;
    }

    @Override
    public int getOutputSize() {
        return outputSize;
    }

    @Override
    public int[] getShape() {
        int[][] shapes = new int[networks.length][];
        int depth = 0;
        for (int i = 0; i < networks.length; i++) {
            shapes[i] = networks[i].getShape();
            depth = java.lang.Math.max(depth, shapes[i].length);
        }

        int[] shape = new int[depth];
        for (int[] branch : shapes) {
            if (branch.length == 0) {
                continue;
            }
            // 较短分支的输出保持到所有分支计算完成。
            for (int i = 0; i < depth; i++) {
                shape[i] += branch[java.lang.Math.min(i, branch.length - 1)];
            }
        }
        return shape;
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
