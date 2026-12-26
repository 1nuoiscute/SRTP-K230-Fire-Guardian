#!/bin/sh
# The guard worker runs this with a timeout and removes the file only on success.
set -eu
exec mosquitto_pub -h "${MQTT_HOST:?}" -t "${MQTT_TOPIC:-srtp/fire}" -q 1 -f "$1"
