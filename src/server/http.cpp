#include "server/http.h"

#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <thread>

#include "util/common.h"

namespace g4 {

namespace {

constexpr size_t kMaxHeader = 64 << 10;
constexpr size_t kMaxBody = 256 << 20;

const char* reason(int status) {
  switch (status) {
    case 200: return "OK";
    case 204: return "No Content";
    case 400: return "Bad Request";
    case 404: return "Not Found";
    case 405: return "Method Not Allowed";
    case 411: return "Length Required";
    case 413: return "Payload Too Large";
    case 500: return "Internal Server Error";
    case 503: return "Service Unavailable";
    default: return "Unknown";
  }
}

std::string lower(std::string s) {
  for (char& c : s) c = (char)tolower((unsigned char)c);
  return s;
}

const char* kCommonHeaders =
    "Access-Control-Allow-Origin: *\r\n"
    "Access-Control-Allow-Headers: *\r\n"
    "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
    "Connection: close\r\n";

// Reads one request. Returns false (after replying when useful) on malformed / oversized input.
bool read_request(int fd, HttpConn& conn, HttpRequest& req) {
  std::string buf;
  size_t hdr_end = std::string::npos;
  char tmp[16384];
  while (hdr_end == std::string::npos) {
    ssize_t r = recv(fd, tmp, sizeof tmp, 0);
    if (r <= 0) return false;
    buf.append(tmp, (size_t)r);
    hdr_end = buf.find("\r\n\r\n");
    if (hdr_end == std::string::npos && buf.size() > kMaxHeader) {
      conn.respond(413, "text/plain", "header too large\n");
      return false;
    }
  }
  size_t line_end = buf.find("\r\n");
  std::string line = buf.substr(0, line_end);
  size_t sp1 = line.find(' '), sp2 = line.rfind(' ');
  if (sp1 == std::string::npos || sp2 <= sp1) {
    conn.respond(400, "text/plain", "bad request line\n");
    return false;
  }
  req.method = line.substr(0, sp1);
  std::string target = line.substr(sp1 + 1, sp2 - sp1 - 1);
  size_t q = target.find('?');
  req.path = target.substr(0, q);
  if (q != std::string::npos) req.query = target.substr(q + 1);
  size_t p = line_end + 2;
  while (p < hdr_end) {
    size_t e = buf.find("\r\n", p);
    std::string h = buf.substr(p, e - p);
    size_t c = h.find(':');
    if (c != std::string::npos) {
      size_t v = c + 1;
      while (v < h.size() && (h[v] == ' ' || h[v] == '\t')) ++v;
      req.headers[lower(h.substr(0, c))] = h.substr(v);
    }
    p = e + 2;
  }
  if (req.headers.count("transfer-encoding")) {
    conn.respond(411, "text/plain", "chunked request bodies are not supported\n");
    return false;
  }
  size_t len = 0;
  if (auto it = req.headers.find("content-length"); it != req.headers.end()) len = strtoull(it->second.c_str(), nullptr, 10);
  if (len > kMaxBody) {
    conn.respond(413, "text/plain", "body too large\n");
    return false;
  }
  req.body = buf.substr(hdr_end + 4);
  while (req.body.size() < len) {
    ssize_t r = recv(fd, tmp, std::min(sizeof tmp, len - req.body.size()), 0);
    if (r <= 0) return false;
    req.body.append(tmp, (size_t)r);
  }
  req.body.resize(len);
  return true;
}

}  // namespace

bool HttpConn::write_all(const char* p, size_t n) {
  while (!dead_ && n > 0) {
    ssize_t w = send(fd_, p, n, 0);
    if (w < 0 && errno == EINTR) continue;
    if (w <= 0) {
      dead_ = true;
      break;
    }
    p += w;
    n -= (size_t)w;
  }
  return !dead_;
}

bool HttpConn::respond(int status, const std::string& content_type, const std::string& body) {
  std::string h = strf("HTTP/1.1 %d %s\r\nContent-Type: %s\r\nContent-Length: %zu\r\n%s\r\n", status, reason(status),
                       content_type.c_str(), body.size(), kCommonHeaders);
  return write_all(h.data(), h.size()) && write_all(body.data(), body.size());
}

bool HttpConn::begin_events() {
  std::string h = strf("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n%s\r\n",
                       kCommonHeaders);
  return write_all(h.data(), h.size());
}

bool HttpConn::event(const std::string& data) {
  std::string e = "data: " + data + "\n\n";
  return write_all(e.data(), e.size());
}

bool HttpConn::client_gone() {
  if (dead_) return true;
  pollfd p{fd_, POLLIN, 0};
  if (poll(&p, 1, 0) <= 0) return false;
  // The request has been read completely, so readable means EOF (or an error / reset).
  char c;
  ssize_t r = recv(fd_, &c, 1, MSG_PEEK | MSG_DONTWAIT);
  if (r == 0 || (r < 0 && errno != EAGAIN && errno != EWOULDBLOCK)) dead_ = true;
  if (p.revents & (POLLHUP | POLLERR)) dead_ = true;
  return dead_;
}

void serve_http(const std::string& host, int port, const HttpHandler& handler, const std::atomic<bool>& stop) {
  addrinfo hints{}, *res = nullptr;
  hints.ai_family = AF_UNSPEC;
  hints.ai_socktype = SOCK_STREAM;
  hints.ai_flags = AI_PASSIVE;
  const std::string port_s = std::to_string(port);
  int rc = getaddrinfo(host.c_str(), port_s.c_str(), &hints, &res);
  G4_CHECK(rc == 0 && res, "cannot resolve %s: %s", host.c_str(), gai_strerror(rc));
  int lfd = socket(res->ai_family, res->ai_socktype, res->ai_protocol);
  G4_CHECK(lfd >= 0, "socket: %s", strerror(errno));
  int one = 1;
  setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
  if (bind(lfd, res->ai_addr, res->ai_addrlen) != 0) {
    const int e = errno;
    freeaddrinfo(res);
    close(lfd);
    die("cannot listen on %s:%d: %s", host.c_str(), port, strerror(e));
  }
  freeaddrinfo(res);
  G4_CHECK(listen(lfd, 64) == 0, "listen: %s", strerror(errno));

  std::atomic<int> active{0};
  while (!stop) {
    pollfd p{lfd, POLLIN, 0};
    if (poll(&p, 1, 200) <= 0) continue;
    int fd = accept(lfd, nullptr, nullptr);
    if (fd < 0) continue;
    setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof one);
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
    timeval tv{60, 0};  // a client that stalls mid-request does not keep its thread forever
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
    ++active;
    std::thread([fd, &handler, &active] {
      HttpConn conn(fd);
      HttpRequest req;
      try {
        if (read_request(fd, conn, req)) {
          if (req.method == "OPTIONS") conn.respond(204, "text/plain", "");
          else handler(req, conn);
        }
      } catch (const std::exception& e) {
        conn.respond_json(500, strf("{\"error\":{\"message\":\"internal error\",\"type\":\"server_error\"}}"));
        log_info("server: request failed: %s", e.what());
      }
      shutdown(fd, SHUT_WR);
      close(fd);
      --active;
    }).detach();
  }
  close(lfd);
  while (active > 0) std::this_thread::sleep_for(std::chrono::milliseconds(20));
}

}  // namespace g4
