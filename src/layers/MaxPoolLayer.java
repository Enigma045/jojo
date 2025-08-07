package layers;

import java.util.ArrayList;
import java.util.List;

public class MaxPoolLayer extends Layer {

    private int _stepSize;
    private int _windowSize;
    private int _inLength;
    private int _inRows;
    private int _inCols;

    List<int[][]> _lastMaxRow;
    List<int[][]> _lastMaxCol;

    public MaxPoolLayer(int stepSize, int windowSize, int inLength, int inRows, int inCols) {
        this._stepSize = stepSize;
        this._windowSize = windowSize;
        this._inLength = inLength;
        this._inRows = inRows;
        this._inCols = inCols;
    }

    public List<double[][]> maxPoolForwardPass(List<double[][]> input) {
        List<double[][]> output = new ArrayList<>();
        _lastMaxRow = new ArrayList<>();
        _lastMaxCol = new ArrayList<>();

        for (double[][] matrix : input) {
            output.add(pool(matrix));
        }

        return output;
    }

    public double[][] pool(double[][] input) {
        int outRows = getOutputRows();
        int outCols = getOutputCols();

        double[][] output = new double[outRows][outCols];
        int[][] maxRows = new int[outRows][outCols];
        int[][] maxCols = new int[outRows][outCols];

        for (int r = 0; r < outRows; r++) {
            for (int c = 0; c < outCols; c++) {
                int startRow = r * _stepSize;
                int startCol = c * _stepSize;
                double max = Double.NEGATIVE_INFINITY;
                int max_i = -1, max_j = -1;

                for (int x = 0; x < _windowSize; x++) {
                    for (int y = 0; y < _windowSize; y++) {
                        int curRow = startRow + x;
                        int curCol = startCol + y;
                        double value = input[curRow][curCol];

                        if (value > max) {
                            max = value;
                            max_i = curRow;
                            max_j = curCol;
                        }
                    }
                }

                output[r][c] = max;
                maxRows[r][c] = max_i;
                maxCols[r][c] = max_j;
            }
        }

        _lastMaxRow.add(maxRows);
        _lastMaxCol.add(maxCols);

        return output;
    }

    @Override
    public double[] getOutput(List<double[][]> input) {
        List<double[][]> outputPool = maxPoolForwardPass(input);
        return _nextLayer.getOutput(outputPool);
    }

    @Override
    public double[] getOutput(double[] input) {
        List<double[][]> matrixList = vectorToMatrix(input, _inLength, _inRows, _inCols);
        return getOutput(matrixList);
    }

    @Override
    public void backpropagation(double[] dld0) {
        List<double[][]> matrixList = vectorToMatrix(dld0, getOutputLength(), getOutputRows(), getOutputCols());
        backpropagation(matrixList);
    }

    @Override
    public void backpropagation(List<double[][]> dld0) {
        List<double[][]> dXdL = new ArrayList<>();

        for (int l = 0; l < dld0.size(); l++) {
            double[][] error = new double[_inRows][_inCols];

            for (int r = 0; r < getOutputRows(); r++) {
                for (int c = 0; c < getOutputCols(); c++) {
                    int max_i = _lastMaxRow.get(l)[r][c];
                    int max_j = _lastMaxCol.get(l)[r][c];

                    if (max_i != -1 && max_j != -1) {
                        error[max_i][max_j] += dld0.get(l)[r][c];
                    }
                }
            }

            dXdL.add(error);
        }

        if (_previousLayer != null) {
            _previousLayer.backpropagation(dXdL);
        }
    }

    @Override
    public int getOutputLength() {
        return _inLength;
    }

    @Override
    public int getOutputRows() {
        return (_inRows - _windowSize) / _stepSize + 1;
    }

    @Override
    public int getOutputCols() {
        return (_inCols - _windowSize) / _stepSize + 1;
    }

    @Override
    public int getOutputElements() {
        return getOutputLength() * getOutputRows() * getOutputCols();
    }

	@Override
	public int getOutputLeangth() {
		// TODO Auto-generated method stub
		return 0;
	}
}
