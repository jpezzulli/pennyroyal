# Grafana Live (optional)

Penny Royal can push a short-term view of a running server to Grafana Live. It
is off until you turn it on, and nothing about inference depends on Grafana
being reachable: if the connection drops, the server keeps serving and the
display comes back when the connection does. The normal Prometheus `/metrics`
endpoint is unchanged and stays the record of history; Live is only what someone
watching right now sees.

## Turn it on

On a direct Flash-Next or Nano launch, add both switches to the recipe
command. Give the path to the token file, keeping the token itself out of
the command and logs.

```text
--grafana-live-url wss://grafana.example.org/api/live/push/pennyroyal \
--grafana-live-token-file /etc/pennyroyal/grafana-live.token
```

For a saved Flash-Next setup, use these keys in the
[settings file](pennyroyal.env.example). Both default to off.

```
PENNY_GRAFANA_LIVE_URL=wss://grafana.example.org/api/live/push/pennyroyal
PENNY_GRAFANA_LIVE_TOKEN_FILE=/etc/pennyroyal/grafana-live.token
```

- `PENNY_GRAFANA_LIVE_URL` — `ws://` or `wss://`, a host or bracketed IPv6, an
  optional numeric port, an optional proxy path in front of the fixed route, and
  a stream id of letters, digits, `-` and `_`. Nothing else: no user name,
  password, query, fragment or space, so no way to smuggle a credential in.
  Give each service its own stream id; two servers on one Grafana otherwise
  write over each other's frames.
- `PENNY_GRAFANA_LIVE_TOKEN_FILE` — the path of the file holding the token, not
  the token. The server reads that file; the configurator and the generated
  launch files carry its path and nothing else. Keep the secret out of `.env`,
  off the command line, and out of anything you paste into an issue.

`./configure-penny` asks for both in the advanced section, and asks for the token
path only once you have given a destination. A blank destination is off; answer
`none` there to clear a saved pair, which blanks both lines so nothing you export
can bring it back. A destination with no token file is refused rather than saved.

## Ask Grafana for a credential

Issue a **dedicated** service-account token and authorise it to publish Live
data. Do not reuse an admin or viewer credential: that token is what anyone who
can reach your Grafana can write your streams with.

Against one isolated Grafana 10.2.6, a WebSocket push returned **403 with a
Viewer token and with an Editor token, and went through with an Admin** token.
That is one version on one setup, measured once — not a claim about Grafana
permissions. Start with the narrowest token authorised to publish and see what
arrives.

## Import the dashboard

Import `configs/pennyroyal/grafana-live.json`, the dashboard beside this guide.
It reads the built-in Grafana Live Measurements data source on the channel
`stream/${stream}/inference`, with a `stream` text box defaulting to
`pennyroyal`, so it follows the stream id you configured. Its panels carry the
ten aggregate numbers, refreshed once a second: no prompts, no request content,
nothing that identifies a customer.

## `wss://` in production

Use `wss://` with a valid TLS certificate for anything that leaves the machine;
plain `ws://` is for a local, trusted Grafana. Behind a reverse proxy, the proxy
path goes in front of the route:
`wss://grafana.example.org/grafana/api/live/push/pennyroyal`.

## Containers

For a container the token path is a path **inside** the container, and you mount
it yourself: no mount, service or port is added for it.

The [Compose file](../../docker/pennyroyal/compose.yaml) defaults to the
3.5.0 image and forwards both settings. Use a Compose override alongside
it to mount the token read-only.

```yaml
# docker/pennyroyal/compose.override.yaml
services:
  pennyroyal:
    volumes:
      - type: bind
        source: /etc/pennyroyal/grafana-live.token   # on the host
        target: /run/secrets/grafana-live.token      # in the container
        read_only: true
        bind:
          create_host_path: false
```

with the two settings naming the container path in `.env`, and
`docker compose -f docker/pennyroyal/compose.yaml -f \
docker/pennyroyal/compose.override.yaml up`.

A generated launch folder does not read that override. Its `run.sh` carries the
two `-e` pairs when the pair was configured at the save, and the bind goes with
them — one `--volume` line of its own, added the same way the mounts above are,
before the `exec docker` at the end:

```bash
docker_args+=(--volume "/etc/pennyroyal/grafana-live.token:/run/secrets/grafana-live.token:ro")
```

For a one-time override with the [3.5.0 launcher](../../docker/pennyroyal/README.md#recipe-switches),
pass both switches after `--` and use the mounted path
`/run/secrets/grafana-live.token`. The host still needs the read-only
mount. The configurator's `--check` reads the saved settings in the
generated folder. It cannot see one-time overrides.

<a id="needs-a-33-frontend"></a>

## Runtime requirements

The Rust server publishes when metrics and both Live settings are enabled.
The supplied Flash-Next and Nano recipes already pass `--enable-metrics`.
