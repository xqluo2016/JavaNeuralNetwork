package com.luoxq.ann.app;

import java.util.Random;

/**
 * 仅供历史对照实验使用的字符分类器。
 * 隐藏层使用 ReLU，输出层用 softmax 和交叉熵训练。
 */
final class GlyphClassifier {
    private final float[][] activation;
    private final float[][] delta;
    private final float[][] weights;
    private final float[][] bias;

    GlyphClassifier(int[] shape) {
        Random random = new Random(42);
        activation = new float[shape.length][];
        delta = new float[shape.length][];
        weights = new float[shape.length][];
        bias = new float[shape.length][];
        for (int l = 1; l < shape.length; l++) {
            int n = shape[l];
            activation[l] = new float[n];
            delta[l] = new float[n];
            bias[l] = new float[n];
            weights[l] = new float[shape[l - 1] * n];
            double scale = Math.sqrt(2.0 / shape[l - 1]);
            for (int i = 0; i < weights[l].length; i++) {
                weights[l][i] = (float) (random.nextGaussian() * scale);
            }
        }
    }

    int predict(float[] input) {
        activation[0] = input;
        int last = activation.length - 1;
        for (int l = 1; l <= last; l++) {
            float[] prev = activation[l - 1], out = activation[l], w = weights[l];
            int n = out.length;
            System.arraycopy(bias[l], 0, out, 0, n);
            for (int i = 0; i < prev.length; i++) {
                float x = prev[i];
                if (x == 0) continue;
                int offset = i * n;
                for (int j = 0; j < n; j++) {
                    out[j] += x * w[offset + j];
                }
            }
            if (l < last) {
                for (int j = 0; j < n; j++) {
                    out[j] = Math.max(0, out[j]);
                }
            }
        }
        float[] scores = activation[last];
        int best = 0;
        for (int i = 1; i < scores.length; i++) {
            if (scores[i] > scores[best]) best = i;
        }
        return best;
    }

    void train(float[] input, int label, float rate) {
        int best = predict(input);
        int last = activation.length - 1;
        float[] scores = activation[last], error = delta[last];
        float sum = 0;
        for (int i = 0; i < scores.length; i++) {
            error[i] = (float) Math.exp(scores[i] - scores[best]);
            sum += error[i];
        }
        for (int i = 0; i < scores.length; i++) {
            error[i] = (i == label ? 1 : 0) - error[i] / sum;
        }
        for (int l = last; l > 0; l--) {
            float[] prev = activation[l - 1], w = weights[l], grad = delta[l];
            int n = grad.length;
            for (int j = 0; j < n; j++) {
                bias[l][j] += rate * grad[j];
            }
            for (int i = 0; i < prev.length; i++) {
                if (prev[i] == 0) {
                    if (l > 1) delta[l - 1][i] = 0;
                    continue;
                }
                float step = rate * prev[i];
                int offset = i * n;
                float back = 0;
                for (int j = 0; j < n; j++) {
                    if (l > 1) back += w[offset + j] * grad[j];
                    w[offset + j] += step * grad[j];
                }
                if (l > 1) delta[l - 1][i] = back;
            }
        }
    }
}
