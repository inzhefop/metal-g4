// Minimal HTTP/1.1 server for the local API: one thread per connection, one request per
// connection (Connection: close), Content-Length request bodies, Server-Sent Events responses.
#pragma once
#include <atomic>
#include <functional>
#include <map>
#include <string>

namespace g4 {

struct HttpRequest {
  std::string method, path, query, body;
  std::map<std::string, std::string> headers;  // lower-case names
};

class HttpConn {
 public:
  explicit HttpConn(int fd) : fd_(fd) {}
  // Complete response with a body.
  bool respond(int status, const std::string& content_type, const std::string& body);
  bool respond_json(int status, const std::string& json) { return respond(status, "application/json", json); }
  // Streaming: headers once, then one `data: ...` event per call. Returns false once the client is gone.
  bool begin_events();
  bool event(const std::string& data);
  // True if the client closed the connection (polled without blocking; e.g. a frontend's stop button).
  bool client_gone();

 private:
  bool write_all(const char* p, size_t n);
  int fd_;
  bool dead_ = false;
};

using HttpHandler = std::function<void(const HttpRequest&, HttpConn&)>;

// Serves until `stop` becomes true; returns after in-flight handlers have finished.
void serve_http(const std::string& host, int port, const HttpHandler& handler, const std::atomic<bool>& stop);

}  // namespace g4
