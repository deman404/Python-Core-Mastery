public class Neuron()
{
    public double Weight { get; set; } = 3.0;
    public double Bias { get; set; } = 0;

    public double Predection(double input)
    {
        return input * Weight + Bias;
    }

    public double ErrorCalc(double expected, double predection)
    {
        return predection - expected;
    }

    // L=(Prediction-Expected)^2

    public double Loss(double _predection, double _expected)
    {
        return Math.Pow((_predection - _expected), 2);
    }

    // w_{new} = w - {Error}/{Input}

    public double Correction(double input, double error)
    {
        double w_new = Weight - (error / input);
        Weight = w_new;
        return Weight;
    }

    public double Discovering(double[] inputs, double[] expected, double step)
    {
        if (!double.IsFinite(step) || step <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(step), "Step must be positive and finite.");
        }

        double currentWeight = Weight;
        double bestWeight = currentWeight;
        double bestLoss = MeanLoss(inputs, expected);

        double leftWeight = currentWeight - step;
        Weight = leftWeight;
        double leftLoss = MeanLoss(inputs, expected);
        if (leftLoss < bestLoss)
        {
            bestWeight = leftWeight;
            bestLoss = leftLoss;
        }

        double rightWeight = currentWeight + step;
        Weight = rightWeight;
        double rightLoss = MeanLoss(inputs, expected);
        if (rightLoss < bestLoss)
        {
            bestWeight = rightWeight;
        }

        Weight = bestWeight;
        return Weight;
    }

    public void GradientDescent(double[] inputs, double[] expected, double learningRate)
    {
        ValidateTrainingData(inputs, expected);
        if (!double.IsFinite(learningRate) || learningRate <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(learningRate), "Learning rate must be positive and finite.");
        }

        double weightGradient = 0;
        double biasGradient = 0;
        for (int i = 0; i < inputs.Length; i++)
        {
            double prediction = Predection(inputs[i]);
            double error = ErrorCalc(expected[i], prediction);
            weightGradient += 2 * error * inputs[i];
            biasGradient += 2 * error;
        }

        Weight -= learningRate * (weightGradient / inputs.Length);
        Bias -= learningRate * (biasGradient / inputs.Length);
    }

    public double MeanLoss(double[] inputs, double[] expected)
    {
        ValidateTrainingData(inputs, expected);

        double totalLoss = 0;
        for (int i = 0; i < inputs.Length; i++)
        {
            double prediction = Predection(inputs[i]);
            totalLoss += Loss(prediction, expected[i]);
        }

        return totalLoss / inputs.Length;
    }

    private static void ValidateTrainingData(double[] inputs, double[] expected)
    {
        if (inputs.Length == 0 || inputs.Length != expected.Length)
        {
            throw new ArgumentException("Provide one expected value per input and at least one input.");
        }
    }
}
