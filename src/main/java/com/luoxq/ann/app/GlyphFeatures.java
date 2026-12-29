package com.luoxq.ann.app;

import static com.luoxq.ann.app.FontSampleGenerator.SIZE;

/** 将灰度字形编码为 144 个缩放后的像素特征和 32 个边界特征。 */
final class GlyphFeatures {
    private static final int GRID = 12;
    private static final int BINS = 8;
    static final int INPUTS = GRID * GRID + 4 * BINS;

    static float[] features(double[] pixels) {
        int left = SIZE, top = SIZE, right = -1, bottom = -1;
        for (int p = 0; p < pixels.length; p++) {
            if (pixels[p] > 0.1) {
                left = Math.min(left, p % SIZE);
                right = Math.max(right, p % SIZE);
                top = Math.min(top, p / SIZE);
                bottom = Math.max(bottom, p / SIZE);
            }
        }
        float[] result = new float[INPUTS];
        if (right < 0) {
            return result; // 空格
        }
        int width = right - left + 1;
        int height = bottom - top + 1;
        // 按像素覆盖面积缩放，保留细笔画。
        for (int y = 0; y < height; y++) {
            for (int x = 0; x < width; x++) {
                double value = pixels[(top + y) * SIZE + left + x];
                for (int j = y * GRID / height; j * height < (y + 1) * GRID; j++) {
                    int dy = Math.min((j + 1) * height, (y + 1) * GRID) - Math.max(j * height, y * GRID);
                    for (int i = x * GRID / width; i * width < (x + 1) * GRID; i++) {
                        int dx = Math.min((i + 1) * width, (x + 1) * GRID) - Math.max(i * width, x * GRID);
                        result[j * GRID + i] += value * dx * dy;
                    }
                }
            }
        }
        double norm = 0;
        for (float v : result) {
            norm += v * v;
        }
        float scale = (float) (5 / Math.sqrt(norm));
        for (int i = 0; i < GRID * GRID; i++) {
            result[i] *= scale;
        }
        double[] geometry = {width / 24.0, height / 24.0, (top - 8) / 25.0, (bottom - 16) / 24.0};
        for (int k = 0; k < geometry.length; k++) {
            for (int b = 0; b < BINS; b++) {
                double d = geometry[k] * (BINS - 1) - b;
                result[GRID * GRID + k * BINS + b] = (float) Math.exp(-d * d);
            }
        }
        return result;
    }
}
