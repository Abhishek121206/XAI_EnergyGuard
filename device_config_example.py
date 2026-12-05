"""Template for device_config.py (Wi-Fi and MQTT broker settings).
"""

# Copy this file to device_config.py, fill in your values,
# and upload BOTH boot.py/main.py and device_config.py to the ESP32.
# device_config.py is git-ignored so credentials stay off GitHub.

WIFI_SSID = "your-hotspot-name"
WIFI_PASSWORD = "your-hotspot-password"

# Laptop IP on the hotspot network (Windows Mobile Hotspot = 192.168.137.1)
MQTT_BROKER = "192.168.137.1"
