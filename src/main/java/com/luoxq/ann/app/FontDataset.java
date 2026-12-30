package com.luoxq.ann.app;

import com.luoxq.ann.DataRecord;

import java.awt.Font;
import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Locale;
import java.util.zip.GZIPInputStream;
import java.util.zip.GZIPOutputStream;

/**
 * 字体特征文件。GZIP 内按字体分组，每组保存字体名、家族名和按 ASCII 顺序排列的
 * 95 个样本。样本由字符编码和 176 个单精度特征组成，读取时恢复独热标签。
 */
final class FontDataset {
    static final String TRAIN = "font-train.bin.gz";
    static final String TEST = "font-test.bin.gz";
    static final int CLASSES = 95;
    private static final int MAGIC = 0x464E5431; // FNT1
    final String[] families;
    final DataRecord[] samples;

    private FontDataset(int count) {
        families = new String[count];
        samples = new DataRecord[count * CLASSES];
    }

    static void write(Path file, List<Font> fonts, DataRecord[] samples) throws IOException {
        try (DataOutputStream out = new DataOutputStream(new BufferedOutputStream(
                new GZIPOutputStream(Files.newOutputStream(file))))) {
            out.writeInt(MAGIC);
            out.writeInt(GlyphFeatures.INPUTS);
            out.writeInt(fonts.size());
            int index = 0;
            for (Font font : fonts) {
                out.writeUTF(font.getFontName(Locale.ROOT));
                out.writeUTF(font.getFamily(Locale.ROOT));
                for (int i = 0; i < CLASSES; i++) {
                    DataRecord sample = samples[index++];
                    out.writeByte(sample.label.charAt(0));
                    for (float value : GlyphFeatures.features(sample.input)) {
                        out.writeFloat(value);
                    }
                }
            }
        }
    }

    static FontDataset load(String name) throws IOException {
        InputStream resource = FontDataset.class.getResourceAsStream("/" + name);
        if (resource == null) {
            throw new IOException("Missing font dataset: " + name);
        }
        try (InputStream stream = resource;
             DataInputStream in = new DataInputStream(new BufferedInputStream(new GZIPInputStream(stream)))) {
            if (in.readInt() != MAGIC || in.readInt() != GlyphFeatures.INPUTS) {
                throw new IOException("Unsupported font dataset: " + name);
            }
            int count = in.readInt();
            if (count < 1 || count > 10000 || (TEST.equals(name) && count != 1)) {
                throw new IOException("Invalid font count: " + count);
            }
            FontDataset data = new FontDataset(count);
            for (int f = 0; f < count; f++) {
                String font = in.readUTF();
                data.families[f] = in.readUTF();
                for (int i = 0; i < CLASSES; i++) {
                    int label = in.readUnsignedByte();
                    if (label != 32 + i) {
                        throw new IOException("Unexpected character in " + font);
                    }
                    DataRecord d = new DataRecord();
                    d.label = Character.toString((char) label);
                    d.targetIndex = i;
                    d.targetOutput = new double[CLASSES];
                    d.targetOutput[i] = 1;
                    d.input = new double[GlyphFeatures.INPUTS];
                    for (int p = 0; p < d.input.length; p++) {
                        d.input[p] = in.readFloat();
                    }
                    data.samples[f * CLASSES + i] = d;
                }
            }
            if (in.read() != -1) {
                throw new IOException("Trailing data in " + name);
            }
            return data;
        }
    }
}
