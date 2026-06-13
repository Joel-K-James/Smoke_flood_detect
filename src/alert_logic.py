
def get_system_status(alerts):

    smoke = alerts.get("smoke", False)
    flood = alerts.get("flood", False)

    if smoke and flood:
        return "CRITICAL", "Smoke and Flood Detected"

    elif smoke:
        return "WARNING", "Smoke Detected"

    elif flood:
        return "WARNING", "Flood Detected"

    else:
        return "NORMAL", "No Hazard Detected"
