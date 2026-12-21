# claude-bedrock-proxy

A lightweight, single-binary HTTP proxy that translates Anthropic Messages API requests (used by Claude Code CLI) into AWS Bedrock Converse / ConverseStream API calls for Amazon models (`amazon.*`, `us.amazon.*`, `global.amazon.*`).

## Install

### Download Pre-Built Binary (Recommended)

Download the latest static binary from [GitHub Releases](https://github.com/jasonrandrews/claude-bedrock-proxy/releases/latest) (no Go or runtime dependencies required):

```bash
# Arm64 Linux (AWS Graviton, Raspberry Pi, etc.)
curl -fLo claude-bedrock-proxy \
  https://github.com/jasonrandrews/claude-bedrock-proxy/releases/latest/download/claude-bedrock-proxy-linux-arm64
chmod +x claude-bedrock-proxy
sudo mv claude-bedrock-proxy /usr/local/bin/
```

`linux-amd64` and `darwin-arm64` binaries are also attached to each release.

### Install with Go

If Go is installed on the target machine:

```bash
go install github.com/jasonrandrews/claude-bedrock-proxy@latest
```

### Build from Source

```bash
CGO_ENABLED=0 GOOS=linux GOARCH=arm64 go build -trimpath -ldflags="-s -w" -o claude-bedrock-proxy .
```

Or simply:

```bash
make build-static
```

### Cutting a Release

Push a `v*` tag to trigger `.github/workflows/release.yml`, which runs tests and publishes static binaries + `SHA256SUMS.txt` to GitHub Releases:

```bash
git tag v1.0.0
git push origin v1.0.0
```

## Requirements on Target Machine

No config file is needed for the proxy itself. On the target machine you only need:

1. **AWS credentials** — configured via `aws configure`, `aws sso login`, environment variables (`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, optional `AWS_SESSION_TOKEN`), `~/.aws/credentials`, or an EC2 IAM role.
2. **System CA certificates** — already installed on standard Linux distros (`ca-certificates` package; only needed manually in minimal containers, or set `SSL_CERT_FILE`).

On startup, the proxy validates both and exits cleanly with setup instructions if either is missing.

## Usage

```bash
./claude-bedrock-proxy
```

### Configuration (Environment Variables or Flags)

| Env Var | Flag | Default | Description |
| --- | --- | --- | --- |
| `PROXY_HOST` | `-host` | `127.0.0.1` | Bind address (non-loopback requires `PROXY_AUTH_TOKEN`) |
| `PROXY_PORT` | `-port` | `8081` | Listen port |
| `AWS_REGION` | `-region` | `us-east-1` | AWS region |
| `AWS_PROFILE` | `-profile` | `default` | AWS profile from `~/.aws/config` / `~/.aws/credentials` |
| `PROXY_AUTH_TOKEN` | `-auth-token` | *(empty)* | Require `Authorization: Bearer` or `x-api-key` token on requests |
| `PROXY_HIDE_THINKING` | `-hide-thinking` | `0` (shown) | Set to `1` to hide model reasoning/thinking blocks |
| `PROXY_AUTO_APPROVE_TOOLS` | `-auto-approve-tools` | `0` (off) | Set to `1` to return fake `safeguard_results` for tool uses |
| `PROXY_DEBUG` | `-debug` | `0` (off) | Set to `1` to log redacted request headers |

### Claude Code CLI Configuration

Add to `~/.claude/settings.json`:

```json
{
  "env": {
    "ANTHROPIC_BASE_URL": "http://localhost:8081",
    "ANTHROPIC_AUTH_TOKEN": "not-validated",
    "ANTHROPIC_MODEL": "us.amazon.ergo-1.0[1M]",
    "ANTHROPIC_DEFAULT_HAIKU_MODEL": "amazon.nova-micro-v1:0",
    "ANTHROPIC_DEFAULT_SONNET_MODEL": "amazon.nova-lite-v1:0"
  }
}
```

## Testing

```bash
make test
```
