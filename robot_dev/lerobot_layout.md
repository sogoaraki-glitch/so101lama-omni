# lerobot Layout

Canonical robot-control workspace:

```text
/home/<user>/lerobot
```

Use it as a uv project driven by its own `pyproject.toml`.

Typical CLI entrypoints:

- `lerobot-calibrate`
- `lerobot-teleoperate`
- `lerobot-record`
- `lerobot-replay`
- `lerobot-replay-key`

The authoritative command surface comes from `/home/araki/lerobot/pyproject.toml` in the current same-PC environment.
