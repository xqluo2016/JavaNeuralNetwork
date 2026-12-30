package com.luoxq.ann.app;

import com.luoxq.ann.DataRecord;
import org.junit.Test;

import java.util.Arrays;
import java.util.HashSet;
import java.util.Set;

import static org.junit.Assert.*;

/** 检查洗牌只重排训练样本，不覆盖记录或改动测试集。 */
public class MnistShuffleTest {
    @Test
    public void preservesEveryTrainingRecord() {
        Mnist mnist = new Mnist();
        mnist.trainingSet = new DataRecord[32];
        Arrays.setAll(mnist.trainingSet, i -> new DataRecord());
        mnist.testSet = new DataRecord[]{new DataRecord(), new DataRecord()};
        DataRecord[] original = mnist.trainingSet.clone();
        DataRecord[] test = mnist.testSet.clone();
        Set<DataRecord> records = new HashSet<>(Arrays.asList(original));

        boolean reordered = false;
        for (int round = 0; round < 3; round++) {
            mnist.shuffle();
            reordered |= !Arrays.equals(original, mnist.trainingSet);
            assertEquals(original.length, mnist.trainingSet.length);
            assertEquals(records, new HashSet<>(Arrays.asList(mnist.trainingSet)));
            assertArrayEquals(test, mnist.testSet);
        }
        assertTrue(reordered);
    }
}
