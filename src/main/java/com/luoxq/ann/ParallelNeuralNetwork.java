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

        int inputOffset = 0;
        int outputOffset = 0;

        for (NeuralNetwork n : networks) {
            int inSize = n.getInputSize();
            double[] branchInput = new double[inSize];
            System.arraycopy(input, inputOffset, branchInput, 0, inSize);

            double[] branchOutput = n.feedforward(branchInput);
            int outSize = branchOutput.length;
            System.arraycopy(branchOutput, 0, output, outputOffset, outSize);

            inputOffset += inSize;
            outputOffset += outSize;
        }
        return output;
    }

    @Override
    public double[] train(double[] outputSignal) {
        double[] inputSignal = new double[inputSize];

        int outputOffset = 0;
        int inputOffset = 0;

        for (NeuralNetwork n : networks) {
            int branchOutputSize = n.getOutputSize();
            double[] branchOutputSignal = new double[branchOutputSize];
            System.arraycopy(outputSignal, outputOffset, branchOutputSignal, 0, branchOutputSize);

            double[] branchInputSignal = n.train(branchOutputSignal);
            int branchInputSize = branchInputSignal.length;
            System.arraycopy(branchInputSignal, 0, inputSignal, inputOffset, branchInputSize);

            outputOffset += branchOutputSize;
            inputOffset += branchInputSize;
        }
        return inputSignal;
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
    public String describeNetwork() {
        StringBuilder buf = new StringBuilder("{class: '" + this.getClass().getName() + "', networks:[");
        for (NeuralNetwork n : networks) {
            buf.append(n.describeNetwork()).append(",");
        }
        if (buf.charAt(buf.length() - 1) == ',') {
            buf.setLength(buf.length() - 1);
        }
        buf.append("]}");
        return buf.toString();
    }
}
