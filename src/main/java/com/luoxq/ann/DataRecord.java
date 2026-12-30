package com.luoxq.ann;

import java.io.Serializable;

/**
 * 保存一个分类样本的输入向量、目标输出和标签。
 * {@code targetIndex} 表示目标类别的下标，{@code correct} 可用于记录最近一次预测是否正确。
 * <p>
 * Created by luoxq on 2017/5/26.
 */
public class DataRecord implements Serializable {
    private static final long serialVersionUID = 1578550361939502383L;

    public String label;
    public double[] input;
    public double[] targetOutput;
    public int targetIndex;
    public boolean correct;
}
