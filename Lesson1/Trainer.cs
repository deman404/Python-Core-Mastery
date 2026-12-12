public class Trainer
{
    public (int Iterations, TrainingStopReason Reason) Train(
        Neuron neuron,
        double[] inputs,
        double[] targets,
        double learningRate,
        int maxIterations = 1_000_000,
        int patience = 5,
        double minimumImprovement = 1e-17)
    {
        double bestWeight = neuron.Weight;
        double bestBias = neuron.Bias;
        var result = Train(
            () => neuron.GradientDescent(inputs, targets, learningRate),
            () => neuron.MeanLoss(inputs, targets),
            () => { bestWeight = neuron.Weight; bestBias = neuron.Bias; },
            maxIterations, patience, minimumImprovement);
        neuron.Weight = bestWeight;
        neuron.Bias = bestBias;
        return result;
    }

    public (int Iterations, TrainingStopReason Reason) Train(
        MultiInputNeuron neuron,
        double[][] inputs,
        double[] targets,
        double learningRate,
        int maxIterations = 1_000_000,
        int patience = 5,
        double minimumImprovement = 1e-17)
    {
        var bestWeights = (double[])neuron.Weights.Clone();
        double bestBias = neuron.Bias;
        var result = Train(
            () => neuron.GradientDescent(inputs, targets, learningRate),
            () => neuron.MeanLoss(inputs, targets),
            () => { neuron.Weights.CopyTo(bestWeights, 0); bestBias = neuron.Bias; },
            maxIterations, patience, minimumImprovement);
        bestWeights.CopyTo(neuron.Weights, 0);
        neuron.Bias = bestBias;
        return result;
    }

    private static (int Iterations, TrainingStopReason Reason) Train(
        Action update, Func<double> measureLoss, Action saveBest,
        int maxIterations, int patience, double minimumImprovement)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(maxIterations);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(patience);
        if (!double.IsFinite(minimumImprovement) || minimumImprovement < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(minimumImprovement));
        }

        double previousLoss = measureLoss();
        if (!double.IsFinite(previousLoss))
        {
            return (0, TrainingStopReason.NonFiniteLoss);
        }

        double bestLoss = previousLoss;
        int stalledIterations = 0;
        int iterations = 0;
        var reason = TrainingStopReason.IterationLimit;

        while (iterations < maxIterations)
        {
            update();
            iterations++;

            double loss = measureLoss();
            if (!double.IsFinite(loss))
            {
                reason = TrainingStopReason.NonFiniteLoss;
                break;
            }

            if (loss < bestLoss)
            {
                bestLoss = loss;
                saveBest();
            }

            double improvement = previousLoss - loss;
            previousLoss = loss;
            stalledIterations = improvement > minimumImprovement ? 0 : stalledIterations + 1;
            if (stalledIterations >= patience)
            {
                reason = TrainingStopReason.InsignificantImprovement;
                break;
            }
        }

        return (iterations, reason);
    }
}

public enum TrainingStopReason
{
    InsignificantImprovement,
    NonFiniteLoss,
    IterationLimit
}
