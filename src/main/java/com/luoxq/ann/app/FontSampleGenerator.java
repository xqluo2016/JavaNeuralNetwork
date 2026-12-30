package com.luoxq.ann.app;

import com.luoxq.ann.DataRecord;
import java.awt.Color;
import java.awt.Font;
import java.awt.Graphics2D;
import java.awt.GraphicsEnvironment;
import java.awt.RenderingHints;
import java.awt.image.BufferedImage;
import java.util.ArrayList;
import java.util.Arrays;
import java.io.IOException;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.Comparator;
import java.util.List;
import java.util.Locale;
import java.util.stream.IntStream;

/**
 * 用支持全部 95 个可打印 ASCII 字符的系统字体生成样本。
 * 留出一个字体家族用于测试，其余字体的每种字形样式都参与训练。
 * <p>
 * Created by luoxq on 2017/4/22.
 */
public class FontSampleGenerator {
    public static final int SIZE = 50;
    private static final int FIRST = 32;
    private static final int CLASSES = 95;
    private static final String TEST_FAMILY = "Verdana";
    private DataRecord[] trainingData;
    private DataRecord[] testData;
    private final List<Font> trainingFonts = new ArrayList<>();
    private int duplicateCount;
    private String testFamily;
    private Font heldOut;

    public String getTestFamily() {
        return testFamily;
    }

    public int getDuplicateCount() {
        return duplicateCount;
    }

    public String getTrainingFamily(int fontIndex) {
        return trainingFonts.get(fontIndex).getFamily(Locale.ROOT);
    }

    public void loadData() {
        List<Font> fonts = availableFonts();
        if (fonts.isEmpty()) {
            throw new IllegalStateException("No installed font supports printable ASCII");
        }
        // 优先使用 Verdana 常规体。未安装时按字体名称选择固定的替代字体。
        fonts.sort(Comparator.comparing(font -> font.getFontName(Locale.ROOT)));
        Font testFont = fonts.stream()
                .filter(font -> TEST_FAMILY.equalsIgnoreCase(font.getFontName(Locale.ROOT)))
                .findFirst()
                .orElse(fonts.get(0));
        heldOut = testFont;
        testFamily = testFont.getFamily(Locale.ROOT);
        fonts.removeIf(font -> testFamily.equalsIgnoreCase(font.getFamily(Locale.ROOT)));
        if (fonts.isEmpty()) {
            throw new IllegalStateException("Need two font families supporting printable ASCII");
        }
        testData = new DataRecord[CLASSES];
        render(testFont, testData);
        trainingFonts.clear();
        duplicateCount = 0;
        List<DataRecord> records = new ArrayList<>();
        for (Font font : fonts) {
            DataRecord[] samples = new DataRecord[CLASSES];
            render(font, samples);
            if (IntStream.range(0, CLASSES).allMatch(i -> Arrays.equals(samples[i].input, testData[i].input))) {
                System.out.printf(Locale.ROOT, "Excluded %s: all %d glyphs match %s%n",
                        font.getFontName(Locale.ROOT), CLASSES, testFont.getFontName(Locale.ROOT));
                duplicateCount++;
                continue;
            }
            trainingFonts.add(font);
            records.addAll(Arrays.asList(samples));
        }
        if (records.isEmpty()) {
            throw new IllegalStateException("No distinct training fonts available");
        }
        trainingData = records.toArray(new DataRecord[0]);
        System.out.printf(Locale.ROOT, "Rendered fonts | Training: %,d fonts, %,d samples | Test: %s, %,d samples%n",
                trainingFonts.size(), trainingData.length, testFont.getFontName(Locale.ROOT), testData.length);
    }

    private static List<Font> availableFonts() {
        // 排除 Java 逻辑字体，避免它们映射到已选的系统字体。
        List<String> logical = Arrays.asList(Font.DIALOG, Font.DIALOG_INPUT, Font.SANS_SERIF,
                Font.SERIF, Font.MONOSPACED);
        List<Font> fonts = new ArrayList<>();
        for (Font font : GraphicsEnvironment.getLocalGraphicsEnvironment().getAllFonts()) {
            if (!logical.contains(font.getFamily(Locale.ROOT))
                    && IntStream.range(FIRST, FIRST + CLASSES).allMatch(font::canDisplay)) {
                fonts.add(font.deriveFont(SIZE / 2f));
            }
        }
        return fonts;
    }

    private static void render(Font font, DataRecord[] records) {
        BufferedImage image = new BufferedImage(SIZE, SIZE, BufferedImage.TYPE_BYTE_GRAY);
        Graphics2D g = image.createGraphics();
        try {
            g.setFont(font);
            g.setColor(Color.WHITE);
            g.setBackground(Color.BLACK);
            g.setRenderingHint(RenderingHints.KEY_TEXT_ANTIALIASING, RenderingHints.VALUE_TEXT_ANTIALIAS_ON);
            for (int i = 0; i < CLASSES; i++) {
                DataRecord record = new DataRecord();
                record.label = Character.toString((char) (FIRST + i));
                record.targetIndex = i;
                record.targetOutput = new double[CLASSES];
                record.targetOutput[i] = 1;
                g.clearRect(0, 0, SIZE, SIZE);
                g.drawString(record.label, 1, SIZE * 2 / 3);
                record.input = image.getRaster().getSamples(0, 0, SIZE, SIZE, 0, (double[]) null);
                for (int p = 0; p < record.input.length; p++) {
                    record.input[p] /= 255.0;
                }
                records[i] = record;
            }
        } finally {
            g.dispose();
        }
    }

    /** 返回训练集，保留原有的样本查看接口。 */
    public DataRecord[] getTrainingData() {
        return trainingData;
    }

    public DataRecord[] getTestData() {
        return testData;
    }

    /** 在项目根目录运行一次，生成随项目分发的两个数据文件。 */
    public static void main(String[] args) throws IOException {
        Path directory = Paths.get("src", "main", "resources");
        FontSampleGenerator generator = new FontSampleGenerator();
        generator.loadData();
        FontDataset.write(directory.resolve(FontDataset.TRAIN), generator.trainingFonts, generator.trainingData);
        System.out.println("Saved training features to " + directory.resolve(FontDataset.TRAIN).toAbsolutePath());
        FontDataset.write(directory.resolve(FontDataset.TEST), Arrays.asList(generator.heldOut), generator.testData);
        System.out.println("Saved test features to " + directory.resolve(FontDataset.TEST).toAbsolutePath());
    }
}
