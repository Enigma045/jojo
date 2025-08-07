package data;

import java.io.BufferedReader;
import java.io.FileReader;
import java.util.ArrayList;
import java.util.List;

public class DataReader {

    private final int rows = 28;
    private final int cols = 28;

    public List<Image> readData(String path) {

        List<Image> images = new ArrayList<>();

        try (BufferedReader dataReader = new BufferedReader(new FileReader(path))) {

            String line;

            // ✅ Skip the header line
            dataReader.readLine(); 

            while ((line = dataReader.readLine()) != null) {
                // Skip blank lines
                if (line.trim().isEmpty()) continue;

                String[] lineItems = line.split(",");

                // Each line should contain 1 label + 784 pixel values
                if (lineItems.length != 1 + (rows * cols)) {
                    System.out.println("Skipping malformed line (expected 785 items): " + line);
                    continue;
                }

                double[][] data = new double[rows][cols];

                int label = Integer.parseInt(lineItems[0]);

                int i = 1;

                for (int row = 0; row < rows; row++) {
                    for (int col = 0; col < cols; col++) {
                        data[row][col] = (double) Integer.parseInt(lineItems[i]);
                        i++;
                    }
                }

                images.add(new Image(data, label));
            }

        } catch (Exception e) {
            System.err.println("Error reading data file: " + e.getMessage());
            e.printStackTrace(); // Log the full stack trace
        }

        return images;
    }
}

