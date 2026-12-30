package com.luoxq.ann;

import com.luoxq.ann.app.FontRecognizer;
import com.luoxq.ann.app.FontSampleGenerator;
import org.junit.Ignore;
import org.junit.Test;

import javax.imageio.ImageIO;
import java.awt.Font;
import java.awt.GraphicsEnvironment;
import java.awt.image.BufferedImage;
import java.io.File;
import java.io.IOException;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;
import java.util.stream.IntStream;

import static com.luoxq.ann.app.FontSampleGenerator.SIZE;
import static org.junit.Assert.*;

/**
 * 检查磁盘数据的字体分组、特征和标签。训练实验和样本预览按需手动运行。
 * <p>
 * Created by luoxq on 2017/7/12.
 */
public class FontRecognizerTest {
    private static final int CHARACTERS = 95;

    @Test
    public void loadsSeparateFontFeatures() {
        FontRecognizer r = new FontRecognizer();
        r.loadData();
        DataRecord[] training = r.getTrainingData();
        DataRecord[] test = r.getTestData();
        assertEquals(CHARACTERS, test.length);
        assertTrue(training.length >= CHARACTERS);
        assertEquals(0, training.length % CHARACTERS);
        assertEquals("Verdana", r.getTestFamily());
        checkSamples(test);
        checkSamples(training);
        for (int start = 0; start < training.length; start += CHARACTERS) {
            assertNotEquals(r.getTestFamily(), r.getTrainingFamily(start / CHARACTERS));
            boolean different = false;
            for (int i = 0; i < CHARACTERS; i++) {
                DataRecord sample = training[start + i];
                assertNotSame(test[i], sample);
                if (!Arrays.equals(test[i].input, sample.input)) {
                    different = true;
                }
            }
            assertTrue("Training font duplicates the test font", different);
        }
    }

    @Ignore("手动检查本机可用字体和原始灰度图像")
    @Test
    public void checkFontCoverage() {
        FontSampleGenerator r = new FontSampleGenerator();
        r.loadData();
        checkPixels(r.getTrainingData());
        checkPixels(r.getTestData());
        List<String> logical = Arrays.asList(Font.DIALOG, Font.DIALOG_INPUT, Font.SANS_SERIF,
                Font.SERIF, Font.MONOSPACED);
        int expected = 0;
        for (Font font : GraphicsEnvironment.getLocalGraphicsEnvironment().getAllFonts()) {
            String family = font.getFamily(Locale.ROOT);
            if (logical.contains(family) || !IntStream.range(32, 127).allMatch(font::canDisplay)) {
                continue;
            }
            if ("Verdana".equalsIgnoreCase(font.getFontName(Locale.ROOT))) {
                assertEquals("Verdana", r.getTestFamily());
            }
            if (!r.getTestFamily().equalsIgnoreCase(family)) {
                expected++;
            }
        }
        assertEquals(expected - r.getDuplicateCount(), r.getTrainingData().length / CHARACTERS);
    }

    private static void checkSamples(DataRecord[] samples) {
        for (int i = 0; i < samples.length; i++) {
            DataRecord d = samples[i];
            assertEquals(176, d.input.length);
            assertEquals(i % CHARACTERS, d.targetIndex);
            assertEquals(32 + d.targetIndex, d.label.charAt(0));
            assertEquals(CHARACTERS, d.targetOutput.length);
            assertEquals(1.0, d.targetOutput[d.targetIndex], 0.0);
            for (double feature : d.input) {
                assertTrue(Double.isFinite(feature) && feature >= 0);
            }
        }
    }

    private static void checkPixels(DataRecord[] samples) {
        boolean hasGray = false;
        for (int i = 0; i < samples.length; i++) {
            DataRecord sample = samples[i];
            assertEquals(i % CHARACTERS, sample.targetIndex);
            assertEquals(32 + sample.targetIndex, sample.label.charAt(0));
            assertEquals(1.0, sample.targetOutput[sample.targetIndex], 0.0);
            assertEquals(SIZE * SIZE, sample.input.length);
            for (double pixel : sample.input) {
                assertTrue(pixel >= 0 && pixel <= 1);
                hasGray |= pixel > 0 && pixel < 1;
            }
        }
        assertTrue("Expected intermediate gray levels", hasGray);
    }

    @Ignore("手动运行跨字体识别实验")
    @Test
    public void test() {
        FontRecognizer r = new FontRecognizer();
        r.loadData();
        double accuracy = r.train(8);
        assertEquals(r.test(false) / (double) CHARACTERS, accuracy, 0.0);
    }

    /** 每行对应一个字符，每列对应一种字体，最右列为测试字体。 */
    @Ignore("手动导出字体样本预览")
    @Test
    public void viewData() throws IOException {
        FontSampleGenerator r = new FontSampleGenerator();
        r.loadData();
        DataRecord[] training = r.getTrainingData();
        int columns = training.length / CHARACTERS + 1;
        BufferedImage img = new BufferedImage(SIZE * columns, SIZE * CHARACTERS, BufferedImage.TYPE_BYTE_GRAY);
        for (int col = 0; col < columns; col++) {
            for (int row = 0; row < CHARACTERS; row++) {
                DataRecord sample = col == columns - 1 ? r.getTestData()[row] : training[col * CHARACTERS + row];
                for (int i = 0; i < sample.input.length; i++) {
                    int gray = (int) java.lang.Math.round(sample.input[i] * 255);
                    img.getRaster().setSample(col * SIZE + i % SIZE, row * SIZE + i / SIZE, 0, gray);
                }
            }
        }
        File file = File.createTempFile("font", ".png");
        assertTrue("No PNG writer available", ImageIO.write(img, "png", file));
        System.out.printf(Locale.ROOT, "Saved font preview to %s | Last column: %s%n",
                file.getAbsolutePath(), r.getTestFamily());
    }
}
