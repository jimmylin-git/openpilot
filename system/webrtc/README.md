# Opview compatibility

Enable `dp_dev_opview` and start the vehicle session to run the video stream.
The Opview client receives the usual telemetry, Toyota Auto Brake Hold state
when available, and eGPU status. Auto Hold data is omitted when its source is
invalid or stale.

The optional debug channel provides radar points, device status, acceleration,
onroad events, process changes, and clock synchronization. It does not yet
provide all professional diagnostics, dynamic encoder bitrate, or timing SEI.

Dashy reports experimental mode status, but rejects Opview requests to change
experimental mode or pause Auto Hold. In particular, Toyota Auto Brake Hold
does not implement the other fork's pause mechanism. An App may show its Auto
Hold button when the feature is available; pressing it returns an error.

The stream and Dashy services do not authenticate clients. Use them only on a
trusted network; do not expose their ports to the internet.
