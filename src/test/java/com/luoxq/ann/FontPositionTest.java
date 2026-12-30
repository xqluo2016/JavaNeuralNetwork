package com.luoxq.ann;

import org.junit.Test;

import javax.imageio.ImageIO;
import java.awt.Color;
import java.awt.Font;
import java.awt.Graphics;
import java.awt.Point;
import java.awt.image.BufferedImage;
import java.io.*;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;

/**
 * 为字符定位实验生成随机排列的汉字灰度图。当前仅实现了图像生成，训练流程尚未完成。
 */
public class FontPositionTest {

    /** 为单张图像预留的样本结构，包含输入向量、目标输出和字符位置列表。 */
    static class KeyImage {
        double[] input;
        double[] output;
        List<Point> points;
    }

    String characters = loadChineseChars();
    Random rand = new Random();


    @Test
    public void generateImage() throws Exception {
        BufferedImage img = generateKeyImage();
    }

    @Test
    public void train() throws Exception {
        List<KeyImage> trainingData = new ArrayList<KeyImage>();
        for (int i = 0; i < 10000; i++) {

        }
    }


    public BufferedImage generateKeyImage() {
        BufferedImage img = new BufferedImage(116, 40, BufferedImage.TYPE_BYTE_GRAY);
        int characterCount = rand.nextInt(3) + 3;
        Graphics g = img.getGraphics();
        g.setColor(Color.WHITE);
        g.fillRect(0, 0, img.getWidth(), img.getHeight());
        int width = 116 / characterCount;
        for (int i = 0; i < characterCount; i++) {
            char ch = characters.charAt(rand.nextInt(characters.length()));
            g.setColor(Color.BLACK);
            g.setFont(new Font("", 0, 20));

            int x = i * width + rand.nextInt(10);
            int y = 20 + rand.nextInt(20);

            g.drawChars(new char[]{ch}, 0, 1, x, y);
        }
        return img;
    }

    public String loadChineseChars() {
        try {
            BufferedReader chars = new BufferedReader(new InputStreamReader(getClass().getResourceAsStream("/chinese_surname.txt")));
            StringBuilder buf = new StringBuilder();
            for (String line = null; (line = chars.readLine()) != null; ) {
                buf.append(line);
            }
            return buf.toString();
        } catch (Exception ex) {
            throw new RuntimeException(ex);
        }
    }
}
