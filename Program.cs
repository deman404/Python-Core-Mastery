using System.Globalization;

bool multipleInputs = args.Contains("--multi-input");
string[] rateArguments = args.Where(arg => arg != "--multi-input").ToArray();
double learningRate = PriceTraining.DefaultLearningRate;
if (rateArguments.Length > 0 && (!double.TryParse(rateArguments[0], NumberStyles.Float, CultureInfo.InvariantCulture, out learningRate)
    || !double.IsFinite(learningRate) || learningRate <= 0))
{
    Console.Error.WriteLine("Enter a positive learning rate, for example: dotnet run -- 0.05");
    return 1;
}

try
{
    string dataPath = multipleInputs ? PriceTraining.MultiInputDatasetPath : PriceTraining.DatasetPath;
    var result = PriceTraining.Run(dataPath, learningRate);
    string outputPath = Path.GetFullPath(multipleInputs ? "house_prices_multi_input_results.csv" : "house_prices_debug_results.csv");
    File.WriteAllLines(outputPath, result.CsvLines);
    Console.Error.WriteLine($"Training steps: {result.TrainingSteps}. Stop reason: {result.StopReason}.");
    Console.WriteLine(outputPath);
    return 0;
}
catch (InvalidOperationException ex)
{
    Console.Error.WriteLine(ex.Message);
    return 1;
}
