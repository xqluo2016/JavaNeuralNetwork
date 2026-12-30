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

    public double f(double x) {
        return sigmoid(z(x));
    }

    double z(double x) {
        return x * w + b;
    }

    @Override
    public double[] gradient(double x, double y) {
        double[] g = super.gradient(x, y);
        double slope = dz(z(x));
        g[0] *= slope;
        g[1] *= slope;
        return g;
    }

    protected double dz(double z) {
        return sigmoidPrime(z);
    }
}
