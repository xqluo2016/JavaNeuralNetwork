package com.luoxq.ann;

import org.junit.Test;

import static org.junit.Assert.assertArrayEquals;

/**
 * 验证网络返回的各层维数，覆盖串联时的共享层、不同深度的并联分支以及形状数组的防御性复制。
 */
public class NeuralNetworkShapeTest {
    @Test
    public void sigmoidProtectsItsShape() {
        int[] sizes = {2, 5, 3};
        NeuralNetwork network = new SigmoidNeuralNetwork(sizes);
        sizes[0] = 9;
        network.getShape()[1] = 9;
        assertArrayEquals(new int[]{2, 5, 3}, network.getShape());
    }

    @Test
    public void linkedCountsSharedLayersOnce() {
        NeuralNetwork network = new LinkedNeuralNetwork(
                new SigmoidNeuralNetwork(2, 4, 3),
                new SigmoidNeuralNetwork(3, 3, 1));
        assertArrayEquals(new int[]{2, 4, 3, 3, 1}, network.getShape());
    }

    @Test
    public void parallelSumsWidthsAndRetainsShorterBranchOutput() {
        NeuralNetwork network = new ParallelNeuralNetwork(
                new SigmoidNeuralNetwork(2, 3),
                new LinkedNeuralNetwork(new SigmoidNeuralNetwork(4, 5),
                        new SigmoidNeuralNetwork(5, 1)));
        assertArrayEquals(new int[]{6, 8, 4}, network.getShape());
    }
}
