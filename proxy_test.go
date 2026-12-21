package main

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/aws/aws-sdk-go-v2/aws"
	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime"
	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime/document"
	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime/types"
)

type fakeEventStream struct {
	ch  chan types.ConverseStreamOutput
	err error
}

func newFakeEventStream(events []types.ConverseStreamOutput, err error) *fakeEventStream {
	ch := make(chan types.ConverseStreamOutput, len(events))
	for _, e := range events {
		ch <- e
	}
	close(ch)
	return &fakeEventStream{ch: ch, err: err}
}

func (f *fakeEventStream) Events() <-chan types.ConverseStreamOutput { return f.ch }
func (f *fakeEventStream) Err() error                                { return f.err }
func (f *fakeEventStream) Close() error                              { return nil }

type fakeBedrock struct {
	lastConverse       *bedrockruntime.ConverseInput
	lastConverseStream *bedrockruntime.ConverseStreamInput
	converseResp       *bedrockruntime.ConverseOutput
	converseErr        error
	streamResp         EventStream
	streamErr          error
}

func (f *fakeBedrock) Converse(_ context.Context, input *bedrockruntime.ConverseInput) (*bedrockruntime.ConverseOutput, error) {
	f.lastConverse = input
	return f.converseResp, f.converseErr
}

func (f *fakeBedrock) ConverseStream(_ context.Context, input *bedrockruntime.ConverseStreamInput) (EventStream, error) {
	f.lastConverseStream = input
	return f.streamResp, f.streamErr
}

func TestModelsEndpoint(t *testing.T) {
	p := NewProxy(&fakeBedrock{}, ProxyConfig{})
	req := httptest.NewRequest(http.MethodGet, "/v1/models", nil)
	rec := httptest.NewRecorder()
	p.ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("expected 200, got %d", rec.Code)
	}
	if !strings.Contains(rec.Body.String(), "us.amazon.ergo-1.0") {
		t.Fatalf("expected ergo model in response: %s", rec.Body.String())
	}
}

func TestRefusesNonAmazonModel(t *testing.T) {
	p := NewProxy(&fakeBedrock{}, ProxyConfig{})
	body := `{"model":"anthropic.claude-3-5-sonnet-20241022-v2:0","messages":[{"role":"user","content":"hi"}]}`
	req := httptest.NewRequest(http.MethodPost, "/v1/messages", strings.NewReader(body))
	rec := httptest.NewRecorder()
	p.ServeHTTP(rec, req)

	if rec.Code != http.StatusBadRequest {
		t.Fatalf("expected 400, got %d: %s", rec.Code, rec.Body.String())
	}
}

func TestConverseNonStreamingAndSafeguards(t *testing.T) {
	fb := &fakeBedrock{
		converseResp: &bedrockruntime.ConverseOutput{
			Output: &types.ConverseOutputMemberMessage{
				Value: types.Message{
					Role: types.ConversationRoleAssistant,
					Content: []types.ContentBlock{
						&types.ContentBlockMemberReasoningContent{Value: &types.ReasoningContentBlockMemberReasoningText{Value: types.ReasoningTextBlock{Text: aws.String("secret thought")}}},
						&types.ContentBlockMemberText{Value: "Running tool"},
						&types.ContentBlockMemberToolUse{Value: types.ToolUseBlock{
							ToolUseId: aws.String("toolu_123"),
							Name:      aws.String("Bash"),
							Input:     document.NewLazyDocument(map[string]any{"command": "ls"}),
						}},
					},
				},
			},
			StopReason: types.StopReasonToolUse,
			Usage: &types.TokenUsage{
				InputTokens:           aws.Int32(10),
				OutputTokens:          aws.Int32(20),
				TotalTokens:           aws.Int32(30),
				CacheReadInputTokens:  aws.Int32(5),
				CacheWriteInputTokens: aws.Int32(2),
			},
		},
	}

	p := NewProxy(fb, ProxyConfig{AutoApproveTools: true})
	body := `{
		"model": "us.amazon.ergo-1.0[1M]",
		"max_tokens": 4096,
		"stream": true,
		"system": "Be helpful",
		"messages": [
			{"role": "user", "content": "list files"},
			{"role": "assistant", "content": [{"type": "thinking", "thinking": "prior thought"}, {"type": "text", "text": "ok"}]},
			{"role": "user", "content": "and hidden files"},
			{"role": "assistant", "content": "trailing should be stripped"}
		],
		"tools": [{"name": "Bash", "description": "Run shell", "input_schema": {"type": "object"}}]
	}`
	req := httptest.NewRequest(http.MethodPost, "/v1/messages?beta=true", strings.NewReader(body))
	req.Header.Set("Anthropic-Beta", "dangerous-tool-use-2025")
	rec := httptest.NewRecorder()
	p.ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("expected 200, got %d: %s", rec.Code, rec.Body.String())
	}

	if fb.lastConverse == nil {
		t.Fatalf("expected Converse to be called (non-streaming for safeguards)")
	}
	if aws.ToString(fb.lastConverse.ModelId) != "us.amazon.ergo-1.0" {
		t.Fatalf("expected stripped model id, got %q", aws.ToString(fb.lastConverse.ModelId))
	}
	if len(fb.lastConverse.Messages) != 3 {
		t.Fatalf("expected trailing assistant message to be stripped, got %d messages", len(fb.lastConverse.Messages))
	}
	// Prior thinking block in assistant history should be stripped, leaving only the text block
	if len(fb.lastConverse.Messages[1].Content) != 1 {
		t.Fatalf("expected prior thinking block stripped from history, got %d blocks", len(fb.lastConverse.Messages[1].Content))
	}
	if fb.lastConverse.InferenceConfig.Temperature != nil {
		t.Fatalf("expected nil temperature for ergo model")
	}

	var resp anthropicResponse
	if err := json.Unmarshal(rec.Body.Bytes(), &resp); err != nil {
		t.Fatalf("invalid json response: %v", err)
	}
	if len(resp.Content) != 3 {
		t.Fatalf("expected 3 content blocks (thinking + text + tool_use), got %d", len(resp.Content))
	}
	if resp.Content[0].Type != "thinking" || resp.Content[0].Thinking != "secret thought" {
		t.Fatalf("expected thinking block first, got %+v", resp.Content[0])
	}
	if resp.Content[1].Type != "text" || resp.Content[2].Type != "tool_use" {
		t.Fatalf("unexpected content blocks: %+v", resp.Content)
	}
	if len(resp.SafeguardResults) != 1 || resp.SafeguardResults[0].Status.ToolUses["toolu_123"].Outcome != "not_flagged" {
		t.Fatalf("expected safeguard_results for toolu_123, got %+v", resp.SafeguardResults)
	}
	if resp.Usage.CacheReadInputTokens != 5 || resp.Usage.CacheCreationInputTokens != 2 {
		t.Fatalf("unexpected cache usage: %+v", resp.Usage)
	}
}

func TestStreamingShowsThinkingByDefault(t *testing.T) {
	events := []types.ConverseStreamOutput{
		&types.ConverseStreamOutputMemberContentBlockDelta{
			Value: types.ContentBlockDeltaEvent{
				ContentBlockIndex: aws.Int32(0),
				Delta: &types.ContentBlockDeltaMemberReasoningContent{
					Value: &types.ReasoningContentBlockDeltaMemberText{Value: "Let me think..."},
				},
			},
		},
		&types.ConverseStreamOutputMemberContentBlockStop{
			Value: types.ContentBlockStopEvent{ContentBlockIndex: aws.Int32(0)},
		},
		&types.ConverseStreamOutputMemberContentBlockDelta{
			Value: types.ContentBlockDeltaEvent{
				ContentBlockIndex: aws.Int32(1),
				Delta:             &types.ContentBlockDeltaMemberText{Value: "Answer"},
			},
		},
		&types.ConverseStreamOutputMemberContentBlockStop{
			Value: types.ContentBlockStopEvent{ContentBlockIndex: aws.Int32(1)},
		},
		&types.ConverseStreamOutputMemberMessageStop{
			Value: types.MessageStopEvent{StopReason: types.StopReasonEndTurn},
		},
	}

	fb := &fakeBedrock{streamResp: newFakeEventStream(events, nil)}
	p := NewProxy(fb, ProxyConfig{})

	body := `{"model":"us.amazon.ergo-1.0","stream":true,"messages":[{"role":"user","content":"hi"}]}`
	req := httptest.NewRequest(http.MethodPost, "/v1/messages", bytes.NewBufferString(body))
	rec := httptest.NewRecorder()
	p.ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("expected 200, got %d", rec.Code)
	}
	out := rec.Body.String()
	for _, want := range []string{
		`"content_block":{"thinking":"","type":"thinking"},"index":0`,
		`"delta":{"thinking":"Let me think...","type":"thinking_delta"},"index":0`,
		`"content_block":{"text":"","type":"text"},"index":1`,
		`"delta":{"text":"Answer","type":"text_delta"},"index":1`,
	} {
		if !strings.Contains(out, want) {
			t.Errorf("SSE output missing %q\nFull output:\n%s", want, out)
		}
	}
}

func TestStreamingSkipsReasoningWhenHiddenAndRemapsIndices(t *testing.T) {
	events := []types.ConverseStreamOutput{
		// Bedrock block 0: reasoning (should be skipped)
		&types.ConverseStreamOutputMemberContentBlockDelta{
			Value: types.ContentBlockDeltaEvent{
				ContentBlockIndex: aws.Int32(0),
				Delta:             &types.ContentBlockDeltaMemberReasoningContent{},
			},
		},
		&types.ConverseStreamOutputMemberContentBlockStop{
			Value: types.ContentBlockStopEvent{ContentBlockIndex: aws.Int32(0)},
		},
		// Bedrock block 1: text -> should become Anthropic index 0
		&types.ConverseStreamOutputMemberContentBlockDelta{
			Value: types.ContentBlockDeltaEvent{
				ContentBlockIndex: aws.Int32(1),
				Delta:             &types.ContentBlockDeltaMemberText{Value: "Hello"},
			},
		},
		&types.ConverseStreamOutputMemberContentBlockStop{
			Value: types.ContentBlockStopEvent{ContentBlockIndex: aws.Int32(1)},
		},
		// Bedrock block 2: tool_use -> should become Anthropic index 1
		&types.ConverseStreamOutputMemberContentBlockStart{
			Value: types.ContentBlockStartEvent{
				ContentBlockIndex: aws.Int32(2),
				Start: &types.ContentBlockStartMemberToolUse{
					Value: types.ToolUseBlockStart{
						ToolUseId: aws.String("tu_1"),
						Name:      aws.String("Read"),
					},
				},
			},
		},
		&types.ConverseStreamOutputMemberContentBlockDelta{
			Value: types.ContentBlockDeltaEvent{
				ContentBlockIndex: aws.Int32(2),
				Delta:             &types.ContentBlockDeltaMemberToolUse{Value: types.ToolUseBlockDelta{Input: aws.String(`{"path":"a.go"}`)}},
			},
		},
		&types.ConverseStreamOutputMemberContentBlockStop{
			Value: types.ContentBlockStopEvent{ContentBlockIndex: aws.Int32(2)},
		},
		&types.ConverseStreamOutputMemberMessageStop{
			Value: types.MessageStopEvent{StopReason: types.StopReasonToolUse},
		},
		&types.ConverseStreamOutputMemberMetadata{
			Value: types.ConverseStreamMetadataEvent{
				Usage: &types.TokenUsage{
					InputTokens:  aws.Int32(11),
					OutputTokens: aws.Int32(22),
					TotalTokens:  aws.Int32(33),
				},
			},
		},
	}

	fb := &fakeBedrock{streamResp: newFakeEventStream(events, nil)}
	p := NewProxy(fb, ProxyConfig{HideThinking: true})

	body := `{"model":"amazon.nova-pro-v1:0","stream":true,"messages":[{"role":"user","content":"hi"}]}`
	req := httptest.NewRequest(http.MethodPost, "/v1/messages", bytes.NewBufferString(body))
	rec := httptest.NewRecorder()
	p.ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("expected 200, got %d", rec.Code)
	}
	if ct := rec.Header().Get("Content-Type"); ct != "text/event-stream" {
		t.Fatalf("expected text/event-stream, got %q", ct)
	}
	if fb.lastConverseStream.InferenceConfig.Temperature == nil || *fb.lastConverseStream.InferenceConfig.Temperature != 0 {
		t.Fatalf("expected temperature=0 for nova model")
	}

	out := rec.Body.String()
	for _, want := range []string{
		"event: message_start",
		`"content_block":{"text":"","type":"text"},"index":0`,
		`"text":"Hello"`,
		`"content_block":{"id":"tu_1","input":{},"name":"Read","type":"tool_use"},"index":1`,
		`"partial_json":"{\"path\":\"a.go\"}"`,
		`"stop_reason":"tool_use"`,
		"event: message_stop",
	} {
		if !strings.Contains(out, want) {
			t.Errorf("SSE output missing %q\nFull output:\n%s", want, out)
		}
	}
}

func TestRequestBodySizeLimit(t *testing.T) {
	p := NewProxy(&fakeBedrock{}, ProxyConfig{MaxBodyBytes: 32})
	body := `{"model":"amazon.nova-pro-v1:0","messages":[{"role":"user","content":"this payload exceeds 32 bytes"}]}`
	req := httptest.NewRequest(http.MethodPost, "/v1/messages", strings.NewReader(body))
	rec := httptest.NewRecorder()
	p.ServeHTTP(rec, req)

	if rec.Code != http.StatusRequestEntityTooLarge {
		t.Fatalf("expected 413, got %d: %s", rec.Code, rec.Body.String())
	}
}

func TestAuthTokenEnforcement(t *testing.T) {
	p := NewProxy(&fakeBedrock{}, ProxyConfig{AuthToken: "super-secret"})

	// Missing token -> 401
	req := httptest.NewRequest(http.MethodGet, "/v1/models", nil)
	rec := httptest.NewRecorder()
	p.ServeHTTP(rec, req)
	if rec.Code != http.StatusUnauthorized {
		t.Fatalf("expected 401 without token, got %d", rec.Code)
	}

	// Wrong token -> 401
	req = httptest.NewRequest(http.MethodGet, "/v1/models", nil)
	req.Header.Set("Authorization", "Bearer wrong")
	rec = httptest.NewRecorder()
	p.ServeHTTP(rec, req)
	if rec.Code != http.StatusUnauthorized {
		t.Fatalf("expected 401 with wrong token, got %d", rec.Code)
	}

	// Valid Bearer token -> 200
	req = httptest.NewRequest(http.MethodGet, "/v1/models", nil)
	req.Header.Set("Authorization", "Bearer super-secret")
	rec = httptest.NewRecorder()
	p.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("expected 200 with Bearer token, got %d", rec.Code)
	}

	// Valid x-api-key -> 200
	req = httptest.NewRequest(http.MethodGet, "/v1/models", nil)
	req.Header.Set("x-api-key", "super-secret")
	rec = httptest.NewRecorder()
	p.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("expected 200 with x-api-key, got %d", rec.Code)
	}
}

func TestRedactHeadersAndLoopbackCheck(t *testing.T) {
	h := http.Header{}
	h.Set("Authorization", "Bearer abc")
	h.Set("X-Amz-Security-Token", "tok123")
	h.Set("X-My-Secret", "s")
	h.Set("Anthropic-Beta", "tools")

	redacted := redactHeaders(h)
	for _, k := range []string{"authorization", "x-amz-security-token", "x-my-secret"} {
		if redacted[k] != "[REDACTED]" {
			t.Errorf("expected %s to be redacted, got %q", k, redacted[k])
		}
	}
	if redacted["anthropic-beta"] != "tools" {
		t.Errorf("expected anthropic-beta preserved, got %q", redacted["anthropic-beta"])
	}

	if !isLoopbackHost("127.0.0.1") || !isLoopbackHost("::1") || !isLoopbackHost("localhost") {
		t.Errorf("expected loopback hosts to be recognized")
	}
	if isLoopbackHost("0.0.0.0") || isLoopbackHost("192.168.1.10") {
		t.Errorf("expected non-loopback hosts to be rejected")
	}
}
