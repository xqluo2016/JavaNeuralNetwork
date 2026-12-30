package com.luoxq.ann;

import static com.luoxq.ann.Math.sigmoid;
import static com.luoxq.ann.Math.sigmoidPrime;

/**
 * 在单个线性神经元的加权输入上应用 Sigmoid 函数，演示如何拟合非线性关系。
 * 复用父类的训练流程，在计算梯度时考虑激活函数的导数。
 * <p>
 * Created by luoxq on 17/4/9.
 */
public class SingleSigmoidNeuron extends SingleLinearNeuron {

    private static final long serialVersionUID = 1578550361939502383L;

    public SingleSigmoidNeuron(double weight, double bias) {
        super(weight, bias);
    }

    @Override
    public double f(double x) {
        return sigmoid(weightedInput(x));
    }

    double weightedInput(double x) {
        return x * w + b;
    }

    @Override
    public double[] negativeGradient(double x, double y) {
        double[] direction = super.negativeGradient(x, y);
        double slope = activationDerivative(weightedInput(x));
        direction[0] *= slope;
        direction[1] *= slope;
        return direction;
    }

    protected double activationDerivative(double z) {
        return sigmoidPrime(z);
    }

}
