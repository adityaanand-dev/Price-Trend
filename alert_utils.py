def price_crosses_threshold(df, column='Close', threshold=0.0, direction='above'):
    """Return True if the latest price crosses *threshold* in the specified *direction*.
    *direction*: 'above' or 'below'.
    """
    if df.empty or threshold <= 0:
        return False
    val = df[column].iloc[-1]
    latest = float(val.squeeze() if hasattr(val, 'squeeze') else val)
    return check_price_alert(latest, threshold, direction)


def check_price_alert(current_price, threshold=0.0, direction='above'):
    """Return True if *current_price* breaches *threshold* in *direction* ('above' or 'below')."""
    if current_price is None or threshold is None or threshold <= 0:
        return False
    if str(direction).lower() == 'above':
        return float(current_price) > float(threshold)
    return float(current_price) < float(threshold)
