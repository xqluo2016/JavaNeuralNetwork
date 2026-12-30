package com.luoxq.ann;

import org.junit.Test;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

import static org.junit.Assert.*;

/** 检查字符识别训练使用的列表，包括有放回采样后的重复记录。 */
public class CharRecognitionNetworkTest {
    @Test
    public void shufflesActiveSamplesWithoutChangingTheirCounts() {
        CharRecognitionNetwork network = new CharRecognitionNetwork();
        for (int i = 0; i < 32; i++) {
            network.allTrainingData.add(new DataRecord());
        }
        network.testData.add(new DataRecord());
        network.testData.add(new DataRecord());
        List<DataRecord> test = new ArrayList<>(network.testData);
        checkShuffle(network);

        List<DataRecord> original = new ArrayList<>(network.allTrainingData);
        network.trainingData = new ArrayList<>(original.subList(0, 16));
        network.trainingData.add(original.get(0));
        checkShuffle(network);
        assertEquals(original, network.allTrainingData);
        assertEquals(test, network.testData);
    }

    private static void checkShuffle(CharRecognitionNetwork network) {
        List<DataRecord> before = new ArrayList<>(network.trainingData);
        boolean reordered = false;
        for (int round = 0; round < 3; round++) {
            network.shuffleTrainingData();
            reordered |= !before.equals(network.trainingData);
            assertEquals(before.size(), network.trainingData.size());
            for (DataRecord record : before) {
                assertEquals(Collections.frequency(before, record),
                        Collections.frequency(network.trainingData, record));
            }
        }
        assertTrue(reordered);
    }
}
