using System.Globalization;
using System.IO;
using System.Windows;
using Microsoft.Win32;

namespace ExamPrediction.Wpf;

public partial class MainWindow : Window
{
    private PriceTrainingResult? result;

    public MainWindow()
    {
        InitializeComponent();
        RateBox.Text = PriceTraining.DefaultLearningRate.ToString(CultureInfo.CurrentCulture);
    }

    private async void Train_Click(object sender, RoutedEventArgs e)
    {
        bool parsed = double.TryParse(RateBox.Text, NumberStyles.Float, CultureInfo.CurrentCulture, out double rate)
            || double.TryParse(RateBox.Text, NumberStyles.Float, CultureInfo.InvariantCulture, out rate);
        if (!parsed || !double.IsFinite(rate) || rate <= 0)
        {
            StatusText.Text = "Enter a positive learning rate.";
            RateBox.Focus();
            return;
        }

        TrainButton.IsEnabled = false;
        SaveButton.IsEnabled = false;
        result = null;
        ResultsGrid.ItemsSource = null;
        MetricsText.Text = "";
        StatusText.Text = "Training…";
        bool multipleInputs = MultiInputBox.IsChecked == true;
        string dataPath = multipleInputs ? PriceTraining.MultiInputDatasetPath : PriceTraining.DatasetPath;
        BedroomsColumn.Visibility = AgeColumn.Visibility = multipleInputs ? Visibility.Visible : Visibility.Collapsed;

        try
        {
            var completed = await Task.Run(() => PriceTraining.Run(dataPath, rate));
            result = completed;
            ResultsGrid.ItemsSource = completed.Predictions;
            MetricsText.Text = $"Test RMSE {completed.TestRmse:N2} MAD   |   Training MSE {completed.TrainingMse:N2} MAD²";
            string reason = completed.StopReason == TrainingStopReason.IterationLimit
                ? "Iteration limit reached" : "Training loss stopped improving";
            StatusText.Text = $"{reason} after {completed.TrainingSteps:N0} updates.";
            SaveButton.IsEnabled = true;
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or InvalidOperationException
            or ArgumentException or System.Text.Json.JsonException)
        {
            StatusText.Text = ex.Message;
        }
        finally
        {
            TrainButton.IsEnabled = true;
        }
    }

    private void Save_Click(object sender, RoutedEventArgs e)
    {
        if (result is null)
        {
            return;
        }

        var dialog = new SaveFileDialog
        {
            FileName = "house_prices_results.csv",
            DefaultExt = ".csv",
            Filter = "CSV files (*.csv)|*.csv"
        };
        if (dialog.ShowDialog(this) == true)
        {
            try
            {
                File.WriteAllLines(dialog.FileName, result.CsvLines);
                StatusText.Text = $"Saved {dialog.FileName}";
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
            {
                StatusText.Text = ex.Message;
            }
        }
    }
}
