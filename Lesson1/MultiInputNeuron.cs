public class MultiInputNeuron
{
    private readonly double[] gradient;

    public double[] Weights { get; }
    public double Bias { get; set; }

    public MultiInputNeuron(int featureCount)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(featureCount);
        Weights = new double[featureCount];
        gradient = new double[featureCount];
    }

    public double Predict(double[] inputs)
    {
        if (inputs.Length != Weights.Length)
        {
            throw new ArgumentException("Provide one input per feature.", nameof(inputs));
        }

        double prediction = 0;
        for (int feature = 0; feature < Weights.Length; feature++)
        {
            prediction += inputs[feature] * Weights[feature];
        }

        return prediction + Bias;
    }

    public double MeanLoss(double[][] inputs, double[] targets)
    {
        ValidateRows(inputs, targets);
        double squaredError = 0;
        for (int row = 0; row < inputs.Length; row++)
        {
            double error = Predict(inputs[row]) - targets[row];
            squaredError += error * error;
        }

        return squaredError / inputs.Length;
    }

    public void GradientDescent(double[][] inputs, double[] targets, double learningRate)
    {
        ValidateRows(inputs, targets);
        if (!double.IsFinite(learningRate) || learningRate <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(learningRate));
        }

        Array.Clear(gradient);
        double biasGradient = 0;
        for (int row = 0; row < inputs.Length; row++)
        {
            double error = Predict(inputs[row]) - targets[row];
            for (int feature = 0; feature < Weights.Length; feature++)
            {
                gradient[feature] += 2 * error * inputs[row][feature];
            }

            biasGradient += 2 * error;
        }

        for (int feature = 0; feature < Weights.Length; feature++)
        {
            Weights[feature] -= learningRate * (gradient[feature] / inputs.Length);
        }

        Bias -= learningRate * (biasGradient / inputs.Length);
    }

    private static void ValidateRows(double[][] inputs, double[] targets)
    {
        if (inputs.Length == 0 || inputs.Length != targets.Length)
        {
            throw new ArgumentException("Provide one target per input row and at least one row.");
        }
    }
}
