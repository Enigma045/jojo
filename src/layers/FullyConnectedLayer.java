package layers;

import java.util.List;
import java.util.Random;

public class FullyConnectedLayer extends Layer {

    private final double leak = 0.01;
    private double[][] _weights;
    private int _inLength;
    private int _outLength;
    private double _learningRate;
    private long SEED;

    private double[] lastZ;
    private double[] lastX;

    public FullyConnectedLayer(int inLength, int outLength, long seed, double learningRate) {
        this._inLength = inLength;
        this._outLength = outLength;
        this.SEED = seed;
        this._learningRate = learningRate;

        _weights = new double[_inLength][_outLength];
        setRandomWeights();
    }

    public double[] fullyConnectedForwardPass(double[] input) {
        lastX = input;
        double[] z = new double[_outLength];
        double[] out = new double[_outLength];

        // Weighted sum: z[j] = sum(input[i] * weight[i][j])
        for (int i = 0; i < _inLength; i++) {
            for (int j = 0; j < _outLength; j++) {
                z[j] += input[i] * _weights[i][j];
            }
        }

        lastZ = z;

        // Activation: ReLU(z[j])
        for (int j = 0; j < _outLength; j++) {
            out[j] = reLu(z[j]);
        }

        return out;
    }

    @Override
    public double[] getOutput(List<double[][]> input) {
        double[] vector = matrixTovector(input);
        return getOutput(vector);
    }

    @Override
    public double[] getOutput(double[] input) {
        double[] output = fullyConnectedForwardPass(input);
        return (_nextLayer != null) ? _nextLayer.getOutput(output) : output;
    }

    @Override
    public void backpropagation(double[] dld0) {
        double[] dLdX = new double[_inLength];

        for (int k = 0; k < _inLength; k++) {
            double dLdX_sum = 0;

            for (int j = 0; j < _outLength; j++) {
                double d0dz = derivativeRelu(lastZ[j]);
                double dzdw = lastX[k];
                double dzdx = _weights[k][j];

                double dLdw = dld0[j] * d0dz * dzdw;

                _weights[k][j] -= _learningRate * dLdw;

                dLdX_sum += dld0[j] * d0dz * dzdx;
            }

            dLdX[k] = dLdX_sum;
        }

        if (_previousLayer != null) {
            _previousLayer.backpropagation(dLdX);
        }
    }

    @Override
    public void backpropagation(List<double[][]> dld0) {
        double[] vector = matrixTovector(dld0);
        backpropagation(vector);
    }

    @Override
    public int getOutputLeangth() {
        return 1;
    }

    @Override
    public int getOutputRows() {
        return 1;
    }

    @Override
    public int getOutputCols() {
        return _outLength;
    }

    @Override
    public int getOutputElements() {
        return _outLength;
    }

    public void setRandomWeights() {
        Random random = new Random(SEED);
        for (int i = 0; i < _inLength; i++) {
            for (int j = 0; j < _outLength; j++) {
                _weights[i][j] = random.nextGaussian();  // Optional: scale with 1/sqrt(inLength)
            }
        }
    }

    public double reLu(double input) {
        return Math.max(0, input);
    }

    public double derivativeRelu(double input) {
        return (input > 0) ? 1 : leak;
    }
}
