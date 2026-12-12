using System.Text.Json;
using System.Text.Json.Serialization;

public static class PriceTraining
{
    public const double DefaultLearningRate = 0.05;
    public static string DatasetPath => Path.Combine(AppContext.BaseDirectory, "Lesson1", "house_prices.json");
    public static string MultiInputDatasetPath => Path.Combine(AppContext.BaseDirectory, "Lesson1", "house_prices_multi_input.json");

    public static PriceTrainingResult Run(string dataPath, double learningRate)
    {
        string json = File.ReadAllText(dataPath);
        var rows = JsonSerializer.Deserialize<TrainingRow[]>(json)
            ?? throw new InvalidDataException("The dataset must contain training rows.");

        if (rows.Length < 2)
        {
            throw new InvalidDataException("Provide at least one training row and one test row.");
        }

        int trainingCount = rows.Length - 1;
        var normalizer = new Normalizer();
        bool multipleInputs = rows.Any(row => row.Bedrooms.HasValue || row.AgeYears.HasValue);
        if (multipleInputs && rows.Any(row => !row.Bedrooms.HasValue || !row.AgeYears.HasValue))
        {
            throw new InvalidDataException("Each row must include bedrooms and age_years for multi-input training.");
        }

        double[][] features = rows.Select(row => multipleInputs
            ? new[] { row.Surface, row.Bedrooms!.Value, row.AgeYears!.Value }
            : new[] { row.Surface }).ToArray();
        int featureCount = features[0].Length;
        var scales = new double[featureCount];
        for (int feature = 0; feature < featureCount; feature++)
        {
            double scale = 0;
            for (int row = 0; row < trainingCount; row++)
            {
                scale = Math.Max(scale, Math.Abs(features[row][feature]));
            }

            scales[feature] = scale == 0 ? 1 : scale;
        }

        double priceScale = rows.Take(trainingCount).Max(row => Math.Abs(row.Price));
        var targets = new double[trainingCount];

        foreach (var featureRow in features)
        {
            for (int feature = 0; feature < featureCount; feature++)
            {
                featureRow[feature] = normalizer.Normalize(featureRow[feature], scales[feature]);
            }
        }

        for (int i = 0; i < trainingCount; i++)
        {
            targets[i] = normalizer.Normalize(rows[i].Price, priceScale);
        }

        var neuron = new MultiInputNeuron(featureCount);
        neuron.Weights[0] = 3;
        var trainer = new Trainer();
        var (trainingSteps, stopReason) = trainer.Train(neuron, features[..trainingCount], targets, learningRate);
        if (stopReason == TrainingStopReason.NonFiniteLoss)
        {
            throw new InvalidOperationException("Training diverged. Try a smaller learning rate.");
        }

        var predictions = new List<PricePrediction>();
        var csv = new List<string>();
        string header = "result,surface_m2,target_mad,prediction_mad,error_mad,squared_loss,weight,bias,learning_rate,rmse_mad";
        csv.Add(multipleInputs ? header + ",bedrooms,age_years,bedroom_weight,age_weight" : header);

        var weights = new double[featureCount];
        for (int feature = 0; feature < featureCount; feature++)
        {
            weights[feature] = normalizer.Denormalize(neuron.Weights[feature], priceScale) / scales[feature];
        }

        double weight = weights[0];
        double bias = normalizer.Denormalize(neuron.Bias, priceScale);
        string extraWeights = multipleInputs ? FormattableString.Invariant($",{weights[1]},{weights[2]}") : "";
        double trainingSquaredLoss = 0;
        double testMse = 0;

        for (int i = 0; i < rows.Length; i++)
        {
            double surface = rows[i].Surface;
            double target = rows[i].Price;
            string result = i < trainingCount ? "Training prediction" : "Test prediction";

            double normalizedPrediction = neuron.Predict(features[i]);
            double prediction = normalizer.Denormalize(normalizedPrediction, priceScale);
            double error = prediction - target;
            double loss = error * error;
            predictions.Add(new PricePrediction(result, surface, target, prediction, error, loss,
                rows[i].Bedrooms, rows[i].AgeYears));
            if (i < trainingCount)
            {
                trainingSquaredLoss += loss;
            }
            else
            {
                testMse = loss;
            }

            string extraFeatures = multipleInputs
                ? FormattableString.Invariant($",{rows[i].Bedrooms},{rows[i].AgeYears}{extraWeights}")
                : "";
            csv.Add(FormattableString.Invariant(
                $"{result},{surface},{target},{prediction},{error},{loss},{weight},{bias},{learningRate},{extraFeatures}"));
        }

        double trainingMse = trainingSquaredLoss / trainingCount;
        double testRmse = Math.Sqrt(testMse);
        string summaryFeatures = multipleInputs ? ",," + extraWeights : "";
        csv.Add(FormattableString.Invariant(
            $"Training MSE,,,,,{trainingMse:0.####},{weight},{bias},{learningRate},{summaryFeatures}"));
        csv.Add(FormattableString.Invariant(
            $"Test evaluation,,,,,{testMse:0.####},{weight},{bias},{learningRate},{testRmse:0.####}{summaryFeatures}"));

        return new PriceTrainingResult(trainingSteps, stopReason, trainingMse, testRmse, predictions, csv);
    }
}

public sealed record PriceTrainingResult(
    int TrainingSteps, TrainingStopReason StopReason, double TrainingMse, double TestRmse,
    IReadOnlyList<PricePrediction> Predictions, IReadOnlyList<string> CsvLines);

public sealed record PricePrediction(
    string Result, double Surface, double Target, double Prediction, double Error, double SquaredLoss,
    double? Bedrooms = null, double? AgeYears = null);

file sealed record TrainingRow(
    [property: JsonPropertyName("surface_m2")] double Surface,
    [property: JsonPropertyName("price_mad")] double Price,
    [property: JsonPropertyName("bedrooms")] double? Bedrooms,
    [property: JsonPropertyName("age_years")] double? AgeYears);
