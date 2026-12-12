
public class Normalizer
{
    public double Normalize(double value, double scale)
    {
        ValidateScale(scale);
        return value / scale;
    }

    public double Denormalize(double value, double scale)
    {
        ValidateScale(scale);
        return value * scale;
    }

    private static void ValidateScale(double scale)
    {
        if (!double.IsFinite(scale) || scale <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(scale), "Scale must be positive and finite.");
        }
    }
}
    
