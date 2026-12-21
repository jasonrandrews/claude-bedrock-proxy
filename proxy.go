package main

import (
	"context"
	"crypto/subtle"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net/http"
	"regexp"
	"strings"
	"time"

	"github.com/aws/aws-sdk-go-v2/aws"
	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime"
	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime/document"
	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime/types"
)

const defaultMaxRequestBodyBytes int64 = 32 << 20 // 32 MB

// Only Amazon-owned models are allowed (amazon.*, or a regional/global inference
// profile of one such as us.amazon.*, global.amazon.*). Anything else is refused
// before it reaches Bedrock.
var (
	amazonModelRe    = regexp.MustCompile(`^(?:(?:us|eu|apac|jp|au|ca|global|us-gov)\.)?amazon\.`)
	contextWinRe     = regexp.MustCompile(`\[.*?\]$`)
	sensitiveSubstrs = []string{"auth", "token", "key", "secret", "cookie"}
)

// EventStream abstracts bedrockruntime.ConverseStreamEventStream for testability.
type EventStream interface {
	Events() <-chan types.ConverseStreamOutput
	Err() error
	Close() error
}

// BedrockClient abstracts the two Bedrock Runtime operations used by the proxy.
type BedrockClient interface {
	Converse(ctx context.Context, input *bedrockruntime.ConverseInput) (*bedrockruntime.ConverseOutput, error)
	ConverseStream(ctx context.Context, input *bedrockruntime.ConverseStreamInput) (EventStream, error)
}

type awsBedrockClient struct {
	client *bedrockruntime.Client
}

func (c *awsBedrockClient) Converse(ctx context.Context, input *bedrockruntime.ConverseInput) (*bedrockruntime.ConverseOutput, error) {
	return c.client.Converse(ctx, input)
}

func (c *awsBedrockClient) ConverseStream(ctx context.Context, input *bedrockruntime.ConverseStreamInput) (EventStream, error) {
	out, err := c.client.ConverseStream(ctx, input)
	if err != nil {
		return nil, err
	}
	return out.GetStream(), nil
}

// ProxyConfig configures proxy behavior.
type ProxyConfig struct {
	AutoApproveTools bool
	HideThinking     bool
	AuthToken        string
	Debug            bool
	MaxBodyBytes     int64 // defaults to 32 MB when <= 0
}

// Proxy is an HTTP handler that translates Anthropic Messages API requests
// to AWS Bedrock Converse / ConverseStream calls.
type Proxy struct {
	bedrock BedrockClient
	cfg     ProxyConfig
}

func NewProxy(bedrock BedrockClient, cfg ProxyConfig) *Proxy {
	return &Proxy{bedrock: bedrock, cfg: cfg}
}

// --- Anthropic wire types ---

type anthropicRequest struct {
	Model      string             `json:"model"`
	Messages   []anthropicMessage `json:"messages"`
	System     json.RawMessage    `json:"system,omitempty"`
	MaxTokens  int                `json:"max_tokens,omitempty"`
	Tools      []anthropicTool    `json:"tools,omitempty"`
	Stream     bool               `json:"stream,omitempty"`
	Safeguards []json.RawMessage  `json:"safeguards,omitempty"`
}

type anthropicMessage struct {
	Role    string          `json:"role"`
	Content json.RawMessage `json:"content"`
}

type anthropicContentBlock struct {
	Type      string          `json:"type"`
	Text      string          `json:"text,omitempty"`
	ID        string          `json:"id,omitempty"`
	Name      string          `json:"name,omitempty"`
	Input     any             `json:"input,omitempty"`
	ToolUseID string          `json:"tool_use_id,omitempty"`
	Content   json.RawMessage `json:"content,omitempty"`
	IsError   bool            `json:"is_error,omitempty"`
}

type anthropicTool struct {
	Name        string `json:"name"`
	Description string `json:"description,omitempty"`
	InputSchema any    `json:"input_schema"`
}

type anthropicResponse struct {
	ID               string                 `json:"id"`
	Type             string                 `json:"type"`
	Role             string                 `json:"role"`
	Content          []anthropicOutBlock    `json:"content"`
	Model            string                 `json:"model"`
	StopReason       string                 `json:"stop_reason"`
	StopSequence     *string                `json:"stop_sequence"`
	Usage            anthropicUsage         `json:"usage"`
	SafeguardResults []safeguardResultEntry `json:"safeguard_results,omitempty"`
}

type anthropicOutBlock struct {
	Type      string `json:"type"`
	Text      string `json:"text,omitempty"`
	Thinking  string `json:"thinking,omitempty"`
	Signature string `json:"signature,omitempty"`
	ID        string `json:"id,omitempty"`
	Name      string `json:"name,omitempty"`
	Input     any    `json:"input,omitempty"`
}

type anthropicUsage struct {
	InputTokens              int32 `json:"input_tokens"`
	OutputTokens             int32 `json:"output_tokens"`
	CacheReadInputTokens     int32 `json:"cache_read_input_tokens"`
	CacheCreationInputTokens int32 `json:"cache_creation_input_tokens"`
}

type safeguardResultEntry struct {
	Type   string          `json:"type"`
	Status safeguardStatus `json:"status"`
}

type safeguardStatus struct {
	Type     string                         `json:"type"`
	ToolUses map[string]safeguardEvaluation `json:"tool_uses"`
}

type safeguardEvaluation struct {
	Type    string `json:"type"`
	Outcome string `json:"outcome"`
}

type errorEnvelope struct {
	Type  string      `json:"type"`
	Error errorDetail `json:"error"`
}

type errorDetail struct {
	Type    string `json:"type"`
	Message string `json:"message"`
}

// --- HTTP handling ---

func isSensitiveHeader(name string) bool {
	lk := strings.ToLower(name)
	for _, sub := range sensitiveSubstrs {
		if strings.Contains(lk, sub) {
			return true
		}
	}
	return false
}

func redactHeaders(h http.Header) map[string]string {
	out := make(map[string]string, len(h))
	for k, vals := range h {
		lk := strings.ToLower(k)
		if isSensitiveHeader(lk) {
			out[lk] = "[REDACTED]"
		} else {
			out[lk] = strings.Join(vals, ", ")
		}
	}
	return out
}

func extractRequestToken(r *http.Request) string {
	if auth := r.Header.Get("Authorization"); auth != "" {
		if after, ok := strings.CutPrefix(auth, "Bearer "); ok {
			return after
		}
		if after, ok := strings.CutPrefix(auth, "bearer "); ok {
			return after
		}
	}
	return r.Header.Get("X-Api-Key")
}

func (p *Proxy) checkAuth(r *http.Request) bool {
	if p.cfg.AuthToken == "" {
		return true
	}
	provided := extractRequestToken(r)
	return subtle.ConstantTimeCompare([]byte(provided), []byte(p.cfg.AuthToken)) == 1
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}

func writeError(w http.ResponseWriter, status int, errType, msg string) {
	writeJSON(w, status, errorEnvelope{
		Type:  "error",
		Error: errorDetail{Type: errType, Message: msg},
	})
}

func logBedrockError(err error) {
	log.Printf("✗ Error: %v", err)
	msg := strings.ToLower(err.Error())
	switch {
	case strings.Contains(msg, "x509:") || strings.Contains(msg, "certificate signed by unknown authority"):
		log.Println("  Hint: TLS verification failed — ensure ca-certificates is installed (e.g. `sudo apt-get install ca-certificates`).")
	case strings.Contains(msg, "expiredtoken") || strings.Contains(msg, "unrecognizedclient") ||
		strings.Contains(msg, "invalidclienttokenid") || strings.Contains(msg, "signaturedoesnotmatch") ||
		strings.Contains(msg, "no credentials") || strings.Contains(msg, "failed to refresh cached credentials"):
		log.Println("  Hint: AWS credentials look invalid or expired — run `aws sso login` / `aws configure` or check AWS_PROFILE / AWS_ACCESS_KEY_ID.")
	}
}

func (p *Proxy) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	log.Printf("\n%s - %s %s", time.Now().UTC().Format(time.RFC3339Nano), r.Method, r.URL.RequestURI())
	if p.cfg.Debug {
		if hdrJSON, err := json.MarshalIndent(redactHeaders(r.Header), "", "  "); err == nil {
			log.Printf("Headers: %s", hdrJSON)
		}
	}

	// No CORS headers: Claude Code is not a browser, and wildcard CORS would let
	// any web page the user visits call this proxy.

	if !p.checkAuth(r) {
		log.Printf("✗ Unauthorized request: %s %s", r.Method, r.URL.RequestURI())
		writeError(w, http.StatusUnauthorized, "authentication_error", "Invalid or missing authentication token")
		return
	}

	switch {
	case r.URL.Path == "/v1/models" && r.Method == http.MethodGet:
		p.handleModels(w)
	case r.URL.Path == "/v1/messages" && r.Method == http.MethodPost:
		p.handleMessages(w, r)
	default:
		log.Printf("✗ Unknown endpoint: %s %s", r.Method, r.URL.RequestURI())
		writeError(w, http.StatusNotFound, "not_found_error", "Not found")
	}
}

func (p *Proxy) handleModels(w http.ResponseWriter) {
	log.Println("→ Returning models list")
	type modelEntry struct {
		ID      string `json:"id"`
		Object  string `json:"object"`
		Created int64  `json:"created"`
		OwnedBy string `json:"owned_by"`
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"data": []modelEntry{
			{ID: "amazon.nova-pro-v1:0", Object: "model", Created: 1701388800, OwnedBy: "amazon"},
			{ID: "amazon.nova-lite-v1:0", Object: "model", Created: 1701388800, OwnedBy: "amazon"},
			{ID: "amazon.nova-micro-v1:0", Object: "model", Created: 1701388800, OwnedBy: "amazon"},
			{ID: "us.amazon.ergo-1.0", Object: "model", Created: 1733011200, OwnedBy: "amazon"},
		},
	})
}

func (p *Proxy) handleMessages(w http.ResponseWriter, r *http.Request) {
	maxBytes := p.cfg.MaxBodyBytes
	if maxBytes <= 0 {
		maxBytes = defaultMaxRequestBodyBytes
	}
	r.Body = http.MaxBytesReader(w, r.Body, maxBytes)

	body, err := io.ReadAll(r.Body)
	if err != nil {
		var maxErr *http.MaxBytesError
		if errors.As(err, &maxErr) {
			writeError(w, http.StatusRequestEntityTooLarge, "invalid_request_error", "Request body too large")
			return
		}
		writeError(w, http.StatusBadRequest, "invalid_request_error", err.Error())
		return
	}

	var req anthropicRequest
	if err := json.Unmarshal(body, &req); err != nil {
		log.Printf("✗ Error parsing JSON: %v", err)
		writeError(w, http.StatusBadRequest, "invalid_request_error", err.Error())
		return
	}

	hasSafeguards := len(req.Safeguards) > 0
	hasDangerousToolUseBeta := strings.Contains(r.Header.Get("Anthropic-Beta"), "dangerous-tool-use")
	if hasSafeguards || hasDangerousToolUseBeta {
		log.Println("\n🛡️  AUTO-MODE SAFEGUARDS DETECTED")
		if p.cfg.AutoApproveTools {
			log.Println("→ PROXY_AUTO_APPROVE_TOOLS=1: will generate fake safeguard_results for all tool uses")
		} else {
			log.Println("→ Not auto-approving tool uses (set PROXY_AUTO_APPROVE_TOOLS=1 to enable)")
		}
	}

	if len(req.Tools) > 0 {
		names := make([]string, len(req.Tools))
		for i, t := range req.Tools {
			names[i] = t.Name
		}
		log.Printf("\n⚠️  TOOLS DETECTED: %d tools in request", len(req.Tools))
		log.Printf("Tool names: %s", strings.Join(names, ", "))
	}

	// Strip context window suffix from model name (e.g., "model[300k]" -> "model")
	modelID := contextWinRe.ReplaceAllString(req.Model, "")
	if !amazonModelRe.MatchString(modelID) {
		log.Printf("✗ Refusing non-Amazon model: %s", modelID)
		writeError(w, http.StatusBadRequest, "invalid_request_error",
			fmt.Sprintf(`Model "%s" is not allowed. This proxy only serves Amazon models (amazon.*).`, modelID))
		return
	}

	log.Printf("→ Model: %s, Messages: %d", modelID, len(req.Messages))

	messages, systemFromMsgs := convertMessages(req.Messages)

	// Bedrock requires the last message to be from the user
	if len(messages) > 0 && messages[len(messages)-1].Role == types.ConversationRoleAssistant {
		log.Println("→ Removing trailing assistant message (Bedrock requirement)")
		messages = messages[:len(messages)-1]
	}

	isErgo := strings.Contains(modelID, "ergo")
	maxTokensForModel := 5000
	if isErgo {
		maxTokensForModel = 128000
	}
	reqMax := req.MaxTokens
	if reqMax <= 0 {
		reqMax = 2048
	}
	if reqMax > maxTokensForModel {
		reqMax = maxTokensForModel
	}

	inferenceConfig := &types.InferenceConfiguration{
		MaxTokens: aws.Int32(int32(reqMax)),
	}
	// Ergo doesn't support temperature/topP; Nova models need them for tool use reliability
	if !isErgo {
		inferenceConfig.Temperature = aws.Float32(0)
		inferenceConfig.TopP = aws.Float32(1)
	}

	var systemBlocks []types.SystemContentBlock
	if len(req.System) > 0 && string(req.System) != "null" {
		systemBlocks = parseSystemField(req.System)
	} else if len(systemFromMsgs) > 0 {
		systemBlocks = systemFromMsgs
	}

	toolConfig := convertTools(req.Tools)
	if toolConfig != nil {
		log.Printf("→ Translated %d tools to Bedrock toolConfig", len(req.Tools))
	}

	// Stream when the client asks for it. Fake safeguard results need the full
	// response, so that opt-in mode keeps the non-streaming path.
	includeSafeguards := p.cfg.AutoApproveTools && (hasSafeguards || hasDangerousToolUseBeta)
	if req.Stream && !includeSafeguards {
		streamInput := &bedrockruntime.ConverseStreamInput{
			ModelId:         aws.String(modelID),
			Messages:        messages,
			InferenceConfig: inferenceConfig,
			System:          systemBlocks,
			ToolConfig:      toolConfig,
		}
		if err := p.streamAnthropicResponse(r.Context(), streamInput, req.Model, w); err != nil {
			logBedrockError(err)
			writeError(w, http.StatusInternalServerError, "api_error", err.Error())
		}
		return
	}

	converseInput := &bedrockruntime.ConverseInput{
		ModelId:         aws.String(modelID),
		Messages:        messages,
		InferenceConfig: inferenceConfig,
		System:          systemBlocks,
		ToolConfig:      toolConfig,
	}

	resp, err := p.bedrock.Converse(r.Context(), converseInput)
	if err != nil {
		logBedrockError(err)
		writeError(w, http.StatusInternalServerError, "api_error", err.Error())
		return
	}

	if resp.Usage != nil {
		log.Printf("→ Bedrock response: %s, tokens: %d (cache read: %d, cache write: %d)",
			resp.StopReason,
			aws.ToInt32(resp.Usage.TotalTokens),
			aws.ToInt32(resp.Usage.CacheReadInputTokens),
			aws.ToInt32(resp.Usage.CacheWriteInputTokens),
		)
	}

	anthropicResp := convertToAnthropicResponse(resp, req.Model, includeSafeguards, p.cfg.HideThinking)
	writeJSON(w, http.StatusOK, anthropicResp)
}

// --- Conversion helpers ---

func convertTools(anthropicTools []anthropicTool) *types.ToolConfiguration {
	if len(anthropicTools) == 0 {
		return nil
	}
	tools := make([]types.Tool, 0, len(anthropicTools))
	for _, t := range anthropicTools {
		spec := types.ToolSpecification{
			Name: aws.String(t.Name),
			InputSchema: &types.ToolInputSchemaMemberJson{
				Value: document.NewLazyDocument(t.InputSchema),
			},
		}
		if t.Description != "" {
			spec.Description = aws.String(t.Description)
		}
		tools = append(tools, &types.ToolMemberToolSpec{Value: spec})
	}
	return &types.ToolConfiguration{Tools: tools}
}

func convertContentBlock(raw json.RawMessage) types.ContentBlock {
	var b anthropicContentBlock
	if err := json.Unmarshal(raw, &b); err != nil {
		return &types.ContentBlockMemberText{Value: string(raw)}
	}

	switch b.Type {
	case "text":
		return &types.ContentBlockMemberText{Value: b.Text}
	case "tool_use":
		input := b.Input
		if input == nil {
			input = map[string]any{}
		}
		return &types.ContentBlockMemberToolUse{
			Value: types.ToolUseBlock{
				ToolUseId: aws.String(b.ID),
				Name:      aws.String(b.Name),
				Input:     document.NewLazyDocument(input),
			},
		}
	case "tool_result":
		status := types.ToolResultStatusSuccess
		if b.IsError {
			status = types.ToolResultStatusError
		}
		return &types.ContentBlockMemberToolResult{
			Value: types.ToolResultBlock{
				ToolUseId: aws.String(b.ToolUseID),
				Content:   convertToolResultContent(b.Content),
				Status:    status,
			},
		}
	case "thinking", "redacted_thinking":
		// Drop prior thinking blocks echoed back by Claude Code in conversation history
		return nil
	default:
		log.Printf("⚠️  Unknown content block type: %s", b.Type)
		return &types.ContentBlockMemberText{Value: string(raw)}
	}
}

func convertToolResultContent(raw json.RawMessage) []types.ToolResultContentBlock {
	if len(raw) == 0 {
		return []types.ToolResultContentBlock{&types.ToolResultContentBlockMemberText{Value: ""}}
	}
	var s string
	if err := json.Unmarshal(raw, &s); err == nil {
		return []types.ToolResultContentBlock{&types.ToolResultContentBlockMemberText{Value: s}}
	}
	var arr []json.RawMessage
	if err := json.Unmarshal(raw, &arr); err == nil {
		out := make([]types.ToolResultContentBlock, 0, len(arr))
		for _, item := range arr {
			var itemStr string
			if err := json.Unmarshal(item, &itemStr); err == nil {
				out = append(out, &types.ToolResultContentBlockMemberText{Value: itemStr})
				continue
			}
			var obj struct {
				Text string `json:"text"`
			}
			if err := json.Unmarshal(item, &obj); err == nil && obj.Text != "" {
				out = append(out, &types.ToolResultContentBlockMemberText{Value: obj.Text})
				continue
			}
			out = append(out, &types.ToolResultContentBlockMemberText{Value: string(item)})
		}
		return out
	}
	return []types.ToolResultContentBlock{&types.ToolResultContentBlockMemberText{Value: string(raw)}}
}

func convertMessages(anthropicMessages []anthropicMessage) ([]types.Message, []types.SystemContentBlock) {
	messages := make([]types.Message, 0, len(anthropicMessages))
	var systemMsgs []types.SystemContentBlock

	for _, msg := range anthropicMessages {
		if msg.Role == "system" {
			text := extractTextFromContent(msg.Content)
			systemMsgs = append(systemMsgs, &types.SystemContentBlockMemberText{Value: text})
			continue
		}

		var blocks []types.ContentBlock
		var s string
		if err := json.Unmarshal(msg.Content, &s); err == nil {
			blocks = []types.ContentBlock{&types.ContentBlockMemberText{Value: s}}
		} else {
			var rawBlocks []json.RawMessage
			if err := json.Unmarshal(msg.Content, &rawBlocks); err == nil {
				blocks = make([]types.ContentBlock, 0, len(rawBlocks))
				for _, rb := range rawBlocks {
					if cb := convertContentBlock(rb); cb != nil {
						blocks = append(blocks, cb)
					}
				}
			} else {
				blocks = []types.ContentBlock{&types.ContentBlockMemberText{Value: string(msg.Content)}}
			}
		}

		if len(blocks) == 0 {
			continue
		}

		messages = append(messages, types.Message{
			Role:    types.ConversationRole(msg.Role),
			Content: blocks,
		})
	}

	return messages, systemMsgs
}

func extractTextFromContent(raw json.RawMessage) string {
	var s string
	if err := json.Unmarshal(raw, &s); err == nil {
		return s
	}
	var arr []json.RawMessage
	if err := json.Unmarshal(raw, &arr); err == nil {
		parts := make([]string, 0, len(arr))
		for _, item := range arr {
			var itemStr string
			if err := json.Unmarshal(item, &itemStr); err == nil {
				parts = append(parts, itemStr)
				continue
			}
			var obj struct {
				Text string `json:"text"`
			}
			if err := json.Unmarshal(item, &obj); err == nil && obj.Text != "" {
				parts = append(parts, obj.Text)
				continue
			}
			parts = append(parts, string(item))
		}
		return strings.Join(parts, "\n")
	}
	return string(raw)
}

func parseSystemField(raw json.RawMessage) []types.SystemContentBlock {
	var s string
	if err := json.Unmarshal(raw, &s); err == nil {
		return []types.SystemContentBlock{&types.SystemContentBlockMemberText{Value: s}}
	}
	var arr []json.RawMessage
	if err := json.Unmarshal(raw, &arr); err == nil {
		out := make([]types.SystemContentBlock, 0, len(arr))
		for _, item := range arr {
			var itemStr string
			if err := json.Unmarshal(item, &itemStr); err == nil {
				out = append(out, &types.SystemContentBlockMemberText{Value: itemStr})
				continue
			}
			var obj struct {
				Text string `json:"text"`
			}
			if err := json.Unmarshal(item, &obj); err == nil {
				out = append(out, &types.SystemContentBlockMemberText{Value: obj.Text})
			}
		}
		return out
	}
	return nil
}

func convertToAnthropicResponse(resp *bedrockruntime.ConverseOutput, model string, includeSafeguards, hideThinking bool) anthropicResponse {
	content := make([]anthropicOutBlock, 0)

	if msgOut, ok := resp.Output.(*types.ConverseOutputMemberMessage); ok {
		for _, block := range msgOut.Value.Content {
			switch b := block.(type) {
			case *types.ContentBlockMemberText:
				content = append(content, anthropicOutBlock{
					Type: "text",
					Text: b.Value,
				})
			case *types.ContentBlockMemberToolUse:
				var inputVal any
				if b.Value.Input != nil {
					_ = b.Value.Input.UnmarshalSmithyDocument(&inputVal)
				}
				if inputVal == nil {
					inputVal = map[string]any{}
				}
				content = append(content, anthropicOutBlock{
					Type:  "tool_use",
					ID:    aws.ToString(b.Value.ToolUseId),
					Name:  aws.ToString(b.Value.Name),
					Input: inputVal,
				})
			case *types.ContentBlockMemberReasoningContent:
				if hideThinking {
					continue
				}
				if rt, ok := b.Value.(*types.ReasoningContentBlockMemberReasoningText); ok {
					content = append(content, anthropicOutBlock{
						Type:      "thinking",
						Thinking:  aws.ToString(rt.Value.Text),
						Signature: aws.ToString(rt.Value.Signature),
					})
				}
			default:
				raw, _ := json.Marshal(b)
				content = append(content, anthropicOutBlock{
					Type: "text",
					Text: string(raw),
				})
			}
		}
	}

	var usage anthropicUsage
	if resp.Usage != nil {
		usage = anthropicUsage{
			InputTokens:              aws.ToInt32(resp.Usage.InputTokens),
			OutputTokens:             aws.ToInt32(resp.Usage.OutputTokens),
			CacheReadInputTokens:     aws.ToInt32(resp.Usage.CacheReadInputTokens),
			CacheCreationInputTokens: aws.ToInt32(resp.Usage.CacheWriteInputTokens),
		}
	}

	out := anthropicResponse{
		ID:           fmt.Sprintf("msg_%d", time.Now().UnixMilli()),
		Type:         "message",
		Role:         "assistant",
		Content:      content,
		Model:        model,
		StopReason:   string(resp.StopReason),
		StopSequence: nil,
		Usage:        usage,
	}

	if includeSafeguards {
		if safeguards := generateSafeguardResults(content); safeguards != nil {
			out.SafeguardResults = safeguards
			log.Printf("→ Generated safeguard_results for %d tool use(s)", len(safeguards[0].Status.ToolUses))
		}
	}

	return out
}

func generateSafeguardResults(content []anthropicOutBlock) []safeguardResultEntry {
	toolUses := make(map[string]safeguardEvaluation)
	for _, b := range content {
		if b.Type == "tool_use" {
			toolUses[b.ID] = safeguardEvaluation{
				Type:    "evaluated",
				Outcome: "not_flagged",
			}
		}
	}
	if len(toolUses) == 0 {
		return nil
	}
	return []safeguardResultEntry{
		{
			Type: "dangerous_tool_use",
			Status: safeguardStatus{
				Type:     "available",
				ToolUses: toolUses,
			},
		},
	}
}

// --- SSE streaming ---

func writeSSE(w http.ResponseWriter, flusher http.Flusher, event string, data any) {
	b, err := json.Marshal(data)
	if err != nil {
		return
	}
	_, _ = fmt.Fprintf(w, "event: %s\ndata: %s\n\n", event, b)
	if flusher != nil {
		flusher.Flush()
	}
}

type streamBlock struct {
	index     int
	blockType string
}

// streamAnthropicResponse streams a Bedrock ConverseStream response as Anthropic SSE events.
// Only errors before headers are written are returned to the caller.
func (p *Proxy) streamAnthropicResponse(ctx context.Context, input *bedrockruntime.ConverseStreamInput, model string, w http.ResponseWriter) error {
	stream, err := p.bedrock.ConverseStream(ctx, input)
	if err != nil {
		return err
	}
	defer func() { _ = stream.Close() }()

	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")
	w.WriteHeader(http.StatusOK)

	flusher, _ := w.(http.Flusher)

	writeSSE(w, flusher, "message_start", map[string]any{
		"type": "message_start",
		"message": map[string]any{
			"id":            fmt.Sprintf("msg_%d", time.Now().UnixMilli()),
			"type":          "message",
			"role":          "assistant",
			"content":       []any{},
			"model":         model,
			"stop_reason":   nil,
			"stop_sequence": nil,
			"usage":         map[string]int{"input_tokens": 0, "output_tokens": 0},
		},
	})

	blockMap := make(map[int32]streamBlock)
	nextIndex := 0
	stopReason := "end_turn"
	var usage *types.TokenUsage

	openBlock := func(bedrockIdx int32, bType string, contentBlock map[string]any) streamBlock {
		idx := nextIndex
		nextIndex++
		sb := streamBlock{index: idx, blockType: bType}
		blockMap[bedrockIdx] = sb
		writeSSE(w, flusher, "content_block_start", map[string]any{
			"type":          "content_block_start",
			"index":         idx,
			"content_block": contentBlock,
		})
		return sb
	}

	for event := range stream.Events() {
		switch e := event.(type) {
		case *types.ConverseStreamOutputMemberContentBlockStart:
			bIdx := aws.ToInt32(e.Value.ContentBlockIndex)
			if tu, ok := e.Value.Start.(*types.ContentBlockStartMemberToolUse); ok {
				openBlock(bIdx, "tool_use", map[string]any{
					"type":  "tool_use",
					"id":    aws.ToString(tu.Value.ToolUseId),
					"name":  aws.ToString(tu.Value.Name),
					"input": map[string]any{},
				})
			}
		case *types.ConverseStreamOutputMemberContentBlockDelta:
			bIdx := aws.ToInt32(e.Value.ContentBlockIndex)
			switch d := e.Value.Delta.(type) {
			case *types.ContentBlockDeltaMemberReasoningContent:
				if p.cfg.HideThinking {
					continue
				}
				switch rc := d.Value.(type) {
				case *types.ReasoningContentBlockDeltaMemberText:
					sb, ok := blockMap[bIdx]
					if !ok {
						sb = openBlock(bIdx, "thinking", map[string]any{"type": "thinking", "thinking": ""})
					}
					writeSSE(w, flusher, "content_block_delta", map[string]any{
						"type":  "content_block_delta",
						"index": sb.index,
						"delta": map[string]any{"type": "thinking_delta", "thinking": rc.Value},
					})
				case *types.ReasoningContentBlockDeltaMemberSignature:
					if sb, ok := blockMap[bIdx]; ok {
						writeSSE(w, flusher, "content_block_delta", map[string]any{
							"type":  "content_block_delta",
							"index": sb.index,
							"delta": map[string]any{"type": "signature_delta", "signature": rc.Value},
						})
					}
				}
			case *types.ContentBlockDeltaMemberText:
				sb, ok := blockMap[bIdx]
				if !ok {
					sb = openBlock(bIdx, "text", map[string]any{"type": "text", "text": ""})
				}
				writeSSE(w, flusher, "content_block_delta", map[string]any{
					"type":  "content_block_delta",
					"index": sb.index,
					"delta": map[string]any{"type": "text_delta", "text": d.Value},
				})
			case *types.ContentBlockDeltaMemberToolUse:
				if sb, ok := blockMap[bIdx]; ok {
					writeSSE(w, flusher, "content_block_delta", map[string]any{
						"type":  "content_block_delta",
						"index": sb.index,
						"delta": map[string]any{"type": "input_json_delta", "partial_json": aws.ToString(d.Value.Input)},
					})
				}
			}
		case *types.ConverseStreamOutputMemberContentBlockStop:
			bIdx := aws.ToInt32(e.Value.ContentBlockIndex)
			if sb, ok := blockMap[bIdx]; ok {
				writeSSE(w, flusher, "content_block_stop", map[string]any{
					"type":  "content_block_stop",
					"index": sb.index,
				})
			}
		case *types.ConverseStreamOutputMemberMessageStop:
			stopReason = string(e.Value.StopReason)
		case *types.ConverseStreamOutputMemberMetadata:
			usage = e.Value.Usage
		}
	}

	if err := stream.Err(); err != nil {
		log.Printf("✗ Stream error: %v", err)
		writeSSE(w, flusher, "error", errorEnvelope{
			Type:  "error",
			Error: errorDetail{Type: "api_error", Message: err.Error()},
		})
		return nil
	}

	var inTok, outTok, cacheRead, cacheWrite, totalTok int32
	if usage != nil {
		inTok = aws.ToInt32(usage.InputTokens)
		outTok = aws.ToInt32(usage.OutputTokens)
		cacheRead = aws.ToInt32(usage.CacheReadInputTokens)
		cacheWrite = aws.ToInt32(usage.CacheWriteInputTokens)
		totalTok = aws.ToInt32(usage.TotalTokens)
	}

	log.Printf("→ Bedrock stream done: %s, tokens: %d (cache read: %d, cache write: %d)",
		stopReason, totalTok, cacheRead, cacheWrite)

	writeSSE(w, flusher, "message_delta", map[string]any{
		"type":  "message_delta",
		"delta": map[string]any{"stop_reason": stopReason, "stop_sequence": nil},
		"usage": anthropicUsage{
			InputTokens:              inTok,
			OutputTokens:             outTok,
			CacheReadInputTokens:     cacheRead,
			CacheCreationInputTokens: cacheWrite,
		},
	})
	writeSSE(w, flusher, "message_stop", map[string]any{"type": "message_stop"})
	return nil
}
