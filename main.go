package main

import (
	"context"
	"crypto/x509"
	"errors"
	"flag"
	"fmt"
	"log"
	"net"
	"net/http"
	"os"
	"os/signal"
	"strconv"
	"strings"
	"syscall"
	"time"

	"github.com/aws/aws-sdk-go-v2/aws"
	"github.com/aws/aws-sdk-go-v2/config"
	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime"
)

var version = "1.0.0"

func envOrDefault(key, fallback string) string {
	if v := os.Getenv(key); v != "" {
		return v
	}
	return fallback
}

func envIntOrDefault(key string, fallback int) int {
	if v := os.Getenv(key); v != "" {
		if n, err := strconv.Atoi(v); err == nil {
			return n
		}
	}
	return fallback
}

func main() {
	log.SetFlags(0)

	port := flag.Int("port", envIntOrDefault("PROXY_PORT", 8081), "Port to listen on (env: PROXY_PORT)")
	host := flag.String("host", envOrDefault("PROXY_HOST", "127.0.0.1"), "Host to bind to (env: PROXY_HOST)")
	region := flag.String("region", envOrDefault("AWS_REGION", "us-east-1"), "AWS region (env: AWS_REGION)")
	profile := flag.String("profile", envOrDefault("AWS_PROFILE", "default"), "AWS shared config profile (env: AWS_PROFILE)")
	autoApprove := flag.Bool("auto-approve-tools", os.Getenv("PROXY_AUTO_APPROVE_TOOLS") == "1", "Generate fake safeguard_results for tool uses (env: PROXY_AUTO_APPROVE_TOOLS=1)")
	hideThinking := flag.Bool("hide-thinking", os.Getenv("PROXY_HIDE_THINKING") == "1", "Hide model reasoning/thinking blocks from responses (env: PROXY_HIDE_THINKING=1)")
	authToken := flag.String("auth-token", os.Getenv("PROXY_AUTH_TOKEN"), "Require Bearer or x-api-key auth token on requests (env: PROXY_AUTH_TOKEN)")
	debug := flag.Bool("debug", os.Getenv("PROXY_DEBUG") == "1", "Log redacted request headers (env: PROXY_DEBUG=1)")
	showVersion := flag.Bool("version", false, "Print version and exit")
	flag.Parse()

	if *showVersion {
		fmt.Printf("claude-bedrock-proxy %s\n", version)
		return
	}

	if !isLoopbackHost(*host) && *authToken == "" {
		fmt.Fprintf(os.Stderr, "Error: refusing to bind to non-loopback host %q without an auth token.\n", *host)
		fmt.Fprintln(os.Stderr, "Set PROXY_AUTH_TOKEN or pass -auth-token <secret> when binding beyond loopback.")
		os.Exit(1)
	}

	if err := checkSystemCerts(); err != nil {
		fmt.Fprintf(os.Stderr, "Error: system CA certificates are missing (%v).\n\n", err)
		fmt.Fprintln(os.Stderr, "HTTPS calls to AWS Bedrock require root CA certificates.")
		fmt.Fprintln(os.Stderr, "Install them with your package manager:")
		fmt.Fprintln(os.Stderr, "  Debian/Ubuntu:     sudo apt-get update && sudo apt-get install -y ca-certificates")
		fmt.Fprintln(os.Stderr, "  Amazon Linux/RHEL: sudo dnf install -y ca-certificates   (or yum)")
		fmt.Fprintln(os.Stderr, "  Alpine:            apk add --no-cache ca-certificates")
		fmt.Fprintln(os.Stderr, "Or point SSL_CERT_FILE to a valid PEM bundle.")
		os.Exit(1)
	}

	ctx := context.Background()
	awsCfg, err := config.LoadDefaultConfig(ctx,
		config.WithRegion(*region),
		config.WithSharedConfigProfile(*profile),
	)
	if err != nil {
		printCredentialsHelp(*profile, err)
		os.Exit(1)
	}

	credCtx, credCancel := context.WithTimeout(ctx, 5*time.Second)
	err = checkAWSCredentials(credCtx, awsCfg)
	credCancel()
	if err != nil {
		printCredentialsHelp(*profile, err)
		os.Exit(1)
	}

	client := &awsBedrockClient{
		client: bedrockruntime.NewFromConfig(awsCfg),
	}

	proxy := NewProxy(client, ProxyConfig{
		AutoApproveTools: *autoApprove,
		HideThinking:     *hideThinking,
		AuthToken:        *authToken,
		Debug:            *debug,
	})

	addr := fmt.Sprintf("%s:%d", *host, *port)
	srv := &http.Server{
		Addr:              addr,
		Handler:           proxy,
		ReadHeaderTimeout: 30 * time.Second,
		IdleTimeout:       120 * time.Second,
		MaxHeaderBytes:    1 << 20, // 1 MB
	}

	// Graceful shutdown on SIGINT / SIGTERM
	stop := make(chan os.Signal, 1)
	signal.Notify(stop, os.Interrupt, syscall.SIGTERM)

	go func() {
		<-stop
		log.Println("\nShutting down proxy...")
		shutdownCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		_ = srv.Shutdown(shutdownCtx)
	}()

	autoApproveLabel := "off"
	if *autoApprove {
		autoApproveLabel = "ON"
	}
	thinkingLabel := "ON"
	if *hideThinking {
		thinkingLabel = "hidden"
	}
	authLabel := "off (loopback only)"
	sampleToken := "not-validated"
	if *authToken != "" {
		authLabel = "required"
		sampleToken = "<your-PROXY_AUTH_TOKEN>"
	}

	fmt.Printf("Bedrock Anthropic-compatible proxy running on http://%s\n", addr)
	fmt.Printf("Auth token: %s\n", authLabel)
	fmt.Printf("Model thinking: %s\n", thinkingLabel)
	fmt.Printf("Tool auto-approval: %s\n", autoApproveLabel)
	fmt.Printf("AWS Region: %s\n", *region)
	fmt.Printf("AWS Profile: %s\n", *profile)
	fmt.Printf(`
Configure Claude Code CLI in ~/.claude/settings.json:
{
  "env": {
    "ANTHROPIC_BASE_URL": "http://localhost:%d",
    "ANTHROPIC_AUTH_TOKEN": "%s",
    "ANTHROPIC_MODEL": "us.amazon.ergo-1.0[1M]",
    "ANTHROPIC_DEFAULT_HAIKU_MODEL": "amazon.nova-micro-v1:0",
    "ANTHROPIC_DEFAULT_SONNET_MODEL": "amazon.nova-lite-v1:0"
  }
}

Available models:
  - us.amazon.ergo-1.0 (agentic coding, 1M context)
  - amazon.nova-pro-v1:0 (recommended)
  - amazon.nova-lite-v1:0
  - amazon.nova-micro-v1:0
`, *port, sampleToken)

	if err := srv.ListenAndServe(); err != nil && !errors.Is(err, http.ErrServerClosed) {
		log.Fatalf("Server error: %v", err)
	}
}

func isLoopbackHost(host string) bool {
	h := strings.TrimSpace(strings.ToLower(host))
	if h == "localhost" {
		return true
	}
	ip := net.ParseIP(h)
	return ip != nil && ip.IsLoopback()
}

func checkSystemCerts() error {
	pool, err := x509.SystemCertPool()
	if err != nil {
		return err
	}
	if pool == nil || pool.Equal(x509.NewCertPool()) {
		return errors.New("system certificate pool is empty")
	}
	return nil
}

func checkAWSCredentials(ctx context.Context, cfg aws.Config) error {
	creds, err := cfg.Credentials.Retrieve(ctx)
	if err != nil {
		return err
	}
	if creds.AccessKeyID == "" {
		return errors.New("resolved AWS credentials have an empty AccessKeyID")
	}
	return nil
}

func printCredentialsHelp(profile string, err error) {
	fmt.Fprintf(os.Stderr, "Error: could not load AWS credentials for profile %q:\n  %v\n\n", profile, err)
	fmt.Fprintln(os.Stderr, "Configure AWS credentials using one of the following:")
	fmt.Fprintf(os.Stderr, "  1. AWS CLI:        aws configure --profile %s\n", profile)
	fmt.Fprintf(os.Stderr, "  2. AWS SSO:        aws sso login --profile %s\n", profile)
	fmt.Fprintln(os.Stderr, "  3. Env vars:       export AWS_ACCESS_KEY_ID=... AWS_SECRET_ACCESS_KEY=... (and AWS_SESSION_TOKEN if temporary)")
	fmt.Fprintln(os.Stderr, "  4. Other profile:  claude-bedrock-proxy -profile <name>  (or set AWS_PROFILE=<name>)")
	fmt.Fprintln(os.Stderr, "  5. Config files:   ~/.aws/credentials and ~/.aws/config")
}
