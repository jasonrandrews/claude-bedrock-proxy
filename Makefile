BINARY := claude-bedrock-proxy

.PHONY: build build-static test clean

test:
	go test -v ./...

build:
	go build -trimpath -ldflags="-s -w" -o $(BINARY) .

build-static:
	CGO_ENABLED=0 GOOS=linux GOARCH=arm64 go build -trimpath -ldflags="-s -w" -o $(BINARY) .

clean:
	rm -f $(BINARY)
